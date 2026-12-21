#!/usr/bin/env python3
"""
Uses a trained pack to find labels that are probably wrong, in the tests and in the training data.

Every labelled polyphone is read by the model. A label is listed when the model's answer is not the
label. Each listed label also gets the answers of pinyin-pro ("modern") and pypinyin, and the
pinyin-pro word around the character, so the review can tell a model error (the dictionaries side with
the label) from a probable label error (model and dictionaries agree on another reading).

Unlike g2p/audit.py, this also finds labels that both dictionaries get wrong the same way, and it ranks
by how sure the model is. Training sentences the model was trained on (--seen) are marked: the model
has partly learnt their labels, so a disagreement there is rarer and stronger evidence.

  python -m g2p.mine <pack folder> [--data build/data] [--seen build/data_seen/train.jsonl] [--out build/mine]

Output in --out:
  tests.tsv     every test error (fp32 model): file, id, text, index, char, label, model, p_model, p_label,
                pinyin_pro, pypinyin, word, offset, neutral_only
  train.tsv     same for train and dev (int8 model), plus `seen`; only p_label < --max-p
  clusters.tsv  train.tsv grouped by (word, char, label, model) (one-character words by character)
  summary.md    counts and the largest groups
"""

import argparse
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .audit import chunks, pypinyin_batch
from .common import ROOT, canon, log, read_jsonl
from .infer import G2P

TESTS = ["test_everyday", "test_cpp", "test_cvte"]
TRAIN = ["dev", "train"]
HEAD = ["file", "id", "text", "index", "char", "label", "model", "p_model", "p_label", "pinyin_pro", "pypinyin",
        "word", "offset", "neutral_only", "seen"]


def neutral_only(p, golds):
    return all(p[:-1] == g[:-1] and "5" in (p[-1], g[-1]) for g in golds)


def disagreements(g2p, rows, name, seen, max_p, batch=4096):
    out, n = [], 0
    t = time.time()
    for s in range(0, len(rows), batch):
        part = rows[s:s + batch]
        for r, probs in zip(part, g2p.probabilities_of([r["text"] for r in part])):
            for i, gold in r["labels"]:
                n += 1
                p = probs.get(i)
                if not p:
                    continue
                golds = gold.split("|")
                best = max(p, key=p.get)
                if best in golds:
                    continue
                p_gold = max(p.get(g, 0.0) for g in golds)
                if p_gold >= max_p:
                    continue
                out.append({"file": name, "id": r["id"], "text": r["text"], "index": i, "char": r["text"][i], "label": gold,
                            "model": best, "p_model": round(p[best], 4), "p_label": round(p_gold, 4),
                            "neutral_only": int(neutral_only(best, golds)), "seen": int(r["text"] in seen)})
        if s // batch % 25 == 0:
            log(f"{name}: {s + len(part)}/{len(rows)} sentences, {len(out)} listed, {time.time() - t:.0f}s")
    return out, n


def add_dictionaries(flags, node):
    if not flags:
        return
    by_text = defaultdict(list)
    for f in flags:
        by_text[f["text"]].append(f)
    texts = list(by_text)
    payload = "\n".join(json.dumps({"t": t, "i": [f["index"] for f in by_text[t]]}, ensure_ascii=False) for t in texts)
    res = subprocess.run(["node", str(ROOT / "scripts/node/pinyin_pro_positions.js"), node, "modern"],
                         input=payload, capture_output=True, text=True, encoding="utf-8", check=True)
    pp = [json.loads(x) for x in res.stdout.splitlines()]
    assert len(pp) == len(texts)
    with ProcessPoolExecutor() as ex:
        py = [x for part in ex.map(pypinyin_batch, chunks(texts, 2000)) for x in part]
    for t, p, q in zip(texts, pp, py):
        for f, a1, (ws, wl) in zip(by_text[t], p["r"], p["w"]):
            f["pinyin_pro"] = canon(a1) if a1 else ""
            f["pypinyin"] = q[f["index"]] if q else ""
            f["word"], f["offset"] = t[ws:ws + wl], f["index"] - ws


def write(path, flags):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(HEAD) + "\n")
        for x in flags:
            if "\t" not in x["text"]:
                f.write("\t".join(str(x.get(h, "")) for h in HEAD) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack")
    ap.add_argument("--data", default="build/data")
    ap.add_argument("--seen", default="", help="train.jsonl the pack was trained on")
    ap.add_argument("--node", default="build/node")
    ap.add_argument("--out", default="build/mine")
    ap.add_argument("--test-model", default="model.onnx")
    ap.add_argument("--train-model", default="model.int8.onnx")
    ap.add_argument("--max-p", type=float, default=0.2, help="train/dev: list a label only if the model gives it less than this")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seen = {r["text"] for r in read_jsonl(Path(a.seen))} if a.seen else set()
    log(f"{len(seen)} sentences seen in training")

    stats = {}
    g = G2P(a.pack, a.test_model)
    tests = []
    for name in TESTS:
        if (data / f"{name}.jsonl").exists():
            f, n = disagreements(g, read_jsonl(data / f"{name}.jsonl", a.limit), name, seen, 1.01)
            tests += f
            stats[name] = (n, len(f), sum(x["neutral_only"] for x in f))
    add_dictionaries(tests, a.node)
    write(out / "tests.tsv", tests)

    g = G2P(a.pack, a.train_model)
    train = []
    for name in TRAIN:
        f, n = disagreements(g, read_jsonl(data / f"{name}.jsonl", a.limit), name, seen, a.max_p)
        train += f
        stats[name] = (n, len(f), sum(x["neutral_only"] for x in f))
    add_dictionaries(train, a.node)
    train.sort(key=lambda x: x["p_label"])
    write(out / "train.tsv", train)

    groups = defaultdict(list)
    for x in train:
        if x["neutral_only"]:
            continue
        w = x.get("word", "")
        key = (w, x["offset"]) if len(w) >= 2 else (x["char"], 0)
        groups[key + (x["label"], x["model"])].append(x)
    with open(out / "clusters.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("count\tseen\tword\tchar\tlabel\tmodel\tpinyin_pro agrees with model\tpypinyin agrees with model\tmean p_model\tsources\texamples\n")
        for (w, o, gold, m), v in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            srcs = Counter(x["id"].split("/")[0] for x in v)
            ex = " / ".join(f"{x['text'][:x['index']]}[{x['char']}]{x['text'][x['index'] + 1:]}" for x in v[:4])
            f.write("\t".join(map(str, [len(v), sum(x["seen"] for x in v), w, w[o], gold, m,
                                        sum(x.get("pinyin_pro") == m for x in v), sum(x.get("pypinyin") == m for x in v),
                                        round(sum(x["p_model"] for x in v) / len(v), 3),
                                        ", ".join(f"{s} {k}" for s, k in srcs.most_common()), ex])) + "\n")

    L = ["# Model-based label mining", "", f"Tests: every error of {a.test_model}. Train and dev: {a.train_model}, "
         f"labels the model gives less than {a.max_p}.", "",
         "| file | labels | listed | of which neutral tone only |", "|---|---|---|---|"]
    L += [f"| {k} | {n} | {m} | {z} |" for k, (n, m, z) in stats.items()]
    both = [x for x in train if not x["neutral_only"] and x.get("pinyin_pro") == x["model"] == x.get("pypinyin")]
    L += ["", f"Train/dev labels where the model, pinyin-pro and pypinyin all give the same other reading: {len(both)} "
          f"({sum(x['seen'] for x in both)} in sentences seen in training).", "",
          f"{len(groups)} groups. Largest:", "", "| count | seen | word | label -> model | pinyin-pro / pypinyin agree with model |",
          "|---|---|---|---|---|"]
    for (w, o, gold, m), v in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:50]:
        L.append(f"| {len(v)} | {sum(x['seen'] for x in v)} | {w} ({w[o]}) | {gold} -> {m} | "
                 f"{sum(x.get('pinyin_pro') == m for x in v)} / {sum(x.get('pypinyin') == m for x in v)} |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log("\n".join(L[:14]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
