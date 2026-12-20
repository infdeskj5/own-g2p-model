#!/usr/bin/env python3
"""
Finds labels that are probably wrong, for review before training.

Every label of build/data is compared with two dictionary systems that know nothing of the labels:
pinyin-pro (+ its "modern" dictionary) and pypinyin (with its phrase dictionary). A label is flagged
when both give the same other reading, that reading is in the readings table, and the difference is not
only a neutral tone. Flags are grouped by the pinyin-pro word around the character, so one check can
settle hundreds of sentences (提供 gong4 -> gong1). Single-character words are grouped by character.

Output in --out:
  flagged.tsv   every flag: id, text, index, char, label, both systems, word, offset in the word
  clusters.tsv  flags inside words of 2+ characters: count, word, char, label, both systems, sources, examples
  singles.tsv   flags on one-character words (weaker evidence: often the dictionary is the one wrong)
  summary.md    agreement per source and the largest groups
"""

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .common import ROOT, canon, log, read_jsonl

FILES = ["train", "dev", "test_cpp", "test_cvte", "test_everyday"]


def pypinyin_batch(texts):
    from pypinyin import Style, lazy_pinyin
    out = []
    for t in texts:
        p = lazy_pinyin(t, style=Style.TONE3, neutral_tone_with_five=True, errors=lambda x: list(x))
        out.append([canon(x) for x in p] if len(p) == len(t) else None)
    return out


def chunks(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="build/data")
    ap.add_argument("--node", default="build/node", help="folder with node_modules/pinyin-pro and @pinyin-pro/data")
    ap.add_argument("--out", default="build/audit")
    ap.add_argument("--limit", type=int, default=0, help="first N sentences of each file (smoke test)")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table = json.loads((data / "readings.json").read_text(encoding="utf-8"))

    rows = []
    for f in FILES:
        for r in read_jsonl(data / f"{f}.jsonl", a.limit):
            r["file"] = f
            rows.append(r)
    log(f"{len(rows)} sentences")

    payload = "\n".join(json.dumps({"t": r["text"], "i": [i for i, _ in r["labels"]]}, ensure_ascii=False) for r in rows)
    res = subprocess.run(["node", str(ROOT / "scripts/node/pinyin_pro_positions.js"), a.node, "modern"],
                         input=payload, capture_output=True, text=True, encoding="utf-8", check=True)
    pp = [json.loads(x) for x in res.stdout.splitlines()]
    assert len(pp) == len(rows), (len(pp), len(rows))
    log("pinyin-pro done")
    with ProcessPoolExecutor() as ex:
        py = [x for part in ex.map(pypinyin_batch, chunks([r["text"] for r in rows], 5000)) for x in part]
    log("pypinyin done")

    stats = defaultdict(Counter)
    clusters, singles = defaultdict(list), defaultdict(list)
    flagged = open(out / "flagged.tsv", "w", encoding="utf-8", newline="\n")
    flagged.write("id\ttext\tindex\tchar\tlabel\tdictionaries\tword\toffset\n")
    for r, p, q in zip(rows, pp, py):
        src = r["id"].split("/")[0] + ("" if r["file"] == "train" else f" ({r['file']})")
        text = r["text"]
        for (i, gold), a1, (ws, wl) in zip(r["labels"], p["r"], p["w"]):
            a1 = canon(a1)
            a2 = q[i] if q else None
            golds = set(gold.split("|"))
            s = stats[src]
            s["labels"] += 1
            s["pinyin-pro agrees"] += a1 in golds
            s["pypinyin agrees"] += a2 in golds
            if a1 is None or a1 != a2 or a1 in golds or a1 not in table.get(text[i], []):
                continue
            if all(a1[:-1] == g[:-1] and "5" in (a1[-1], g[-1]) for g in golds):
                s["neutral tone only"] += 1
                continue
            s["flagged"] += 1
            if "\t" not in text:
                flagged.write(f"{r['id']}\t{text}\t{i}\t{text[i]}\t{gold}\t{a1}\t{text[ws:ws + wl]}\t{i - ws}\n")
            example = f"{text[:i]}[{text[i]}]{text[i + 1:]}"
            if wl >= 2:
                clusters[text[ws:ws + wl], i - ws, gold, a1].append((src, example))
            else:
                singles[text[i], gold, a1].append((src, example))

    flagged.close()

    def write(path, groups, head, key):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\t".join(head) + "\n")
            for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1])):
                srcs = Counter(s for s, _ in v)
                ex = " / ".join(e for _, e in v[:4])
                f.write("\t".join(map(str, [len(v)] + key(k) + [", ".join(f"{s} {n}" for s, n in srcs.most_common()), ex])) + "\n")

    write(out / "clusters.tsv", clusters, ["count", "word", "char", "label", "dictionaries", "sources", "examples"],
          lambda k: [k[0], k[0][k[1]], k[2], k[3]])
    write(out / "singles.tsv", singles, ["count", "char", "label", "dictionaries", "sources", "examples"],
          lambda k: list(k))

    L = ["# Label audit", "", "| source | labels | pinyin-pro agrees | pypinyin agrees | both disagree alike | of which neutral tone only |",
         "|---|---|---|---|---|---|"]
    for src, s in sorted(stats.items()):
        n = max(1, s["labels"])
        L.append(f"| {src} | {s['labels']} | {100 * s['pinyin-pro agrees'] / n:.2f}% | {100 * s['pypinyin agrees'] / n:.2f}% "
                 f"| {s['flagged'] + s['neutral tone only']} | {s['neutral tone only']} |")
    L += ["", f"{len(clusters)} word groups ({sum(map(len, clusters.values()))} labels), "
          f"{len(singles)} single-character groups ({sum(map(len, singles.values()))} labels).", "",
          "## Largest word groups", "", "| count | word | label -> dictionaries | sources |", "|---|---|---|---|"]
    for k, v in sorted(clusters.items(), key=lambda kv: -len(kv[1]))[:60]:
        L.append(f"| {len(v)} | {k[0]} ({k[0][k[1]]}) | {k[2]} -> {k[3]} | {', '.join(f'{s} {n}' for s, n in Counter(s for s, _ in v).most_common(3))} |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log("\n".join(L[:12]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
