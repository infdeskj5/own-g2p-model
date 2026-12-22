#!/usr/bin/env python3
"""
Scores a pack (see infer.py) on the test files of build/data and writes a Markdown report.

Test sets: CPP test (mainland readings, one character per sentence), a held-out 1% of CVTE-Poly and
"everyday" (AISHELL-3 test transcripts with the hand corrections). Each labelled polyphone counts once;
"neutral tone ignored" also accepts an answer that differs from the gold only by a neutral tone.

  python -m g2p.evaluate <pack folder> [--model model.int8.onnx] [--data build/data] [--out report.md]
"""

import argparse
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from .common import read_jsonl
from .infer import G2P

TESTS = {"test_everyday": "Everyday (AISHELL-3 test, corrected)", "test_cpp": "CPP test", "test_cvte": "CVTE-Poly held out"}
# Same test set and gold (Transliteration study, 2026-12-17): g2pW v3 run on every occurrence.
REFERENCE = {"test_everyday": {"g2pW v3 (pinyin-mnn g2pw-model-v3), CPP polyphones, on the gold before the 2026-12-21 review": 98.38,
                               "own-g2p-v2 (rbt6), CPP polyphones, on the gold before the 2026-12-22 review (same gold: own-g2p-v1 98.97)": 98.92}}


def right(p, gold, lenient):
    golds = gold.split("|")
    return p in golds or (lenient and p is not None and any(p[:-1] == g[:-1] and "5" in (p[-1], g[-1]) for g in golds))


def score(g2p, data, limit=0):
    data = Path(data)
    cpp = set((data / "cpp_polyphones.txt").read_text(encoding="utf-8").strip())
    results = {}
    for name in TESTS:
        path = data / f"{name}.jsonl"
        if not path.exists():
            continue
        rows = read_jsonl(path, limit)
        if not rows:
            continue
        t = time.time()
        preds = g2p.readings_of([r["text"] for r in rows])
        ms = 1000 * (time.time() - t) / len(rows)
        items = [(r["text"][i], gold, p[i], r["text"], i) for r, p in zip(rows, preds) for i, gold in r["labels"]]
        groups = {"all polyphones": items, "CPP polyphones": [x for x in items if x[0] in cpp],
                  "other polyphones": [x for x in items if x[0] not in cpp]}
        res = {"sentences": len(rows), "ms_per_sentence": round(ms, 2), "groups": {}}
        for g, xs in groups.items():
            if xs:
                res["groups"][g] = {"n": len(xs), "exact": 100 * sum(right(x[2], x[1], False) for x in xs) / len(xs),
                                    "lenient": 100 * sum(right(x[2], x[1], True) for x in xs) / len(xs)}
        wrong = defaultdict(Counter)
        n_char = Counter(x[0] for x in items)
        examples = {}
        for c, gold, p, text, i in items:
            if not right(p, gold, True):
                wrong[c][f"{gold} -> {p}"] += 1
                examples.setdefault(c, f"{text[:i]}[{c}]{text[i + 1:]}")
        res["errors"] = [(c, sum(e.values()), n_char[c], e.most_common(2), examples[c])
                         for c, e in sorted(wrong.items(), key=lambda kv: -sum(kv[1].values()))[:30]]
        results[name] = res
    return results


def markdown(all_results, title="Test results"):
    """all_results: {model name: score()}"""
    L = [f"## {title}", "", "Each cell: exact / neutral tone ignored (labels).", ""]
    names = list(all_results)
    for test, label in TESTS.items():
        if not any(test in r for r in all_results.values()):
            continue
        first = next(r[test] for r in all_results.values() if test in r)
        groups = list(first["groups"])
        L += [f"### {label}", "", "| model | " + " | ".join(f"{g} ({first['groups'][g]['n']})" for g in groups) + " | ms / sentence |",
              "|---|" + "---|" * (len(groups) + 1)]
        for n in names:
            r = all_results[n].get(test)
            if r:
                L.append(f"| {n} | " + " | ".join(f"{r['groups'][g]['exact']:.2f}% / {r['groups'][g]['lenient']:.2f}%" for g in groups)
                         + f" | {r['ms_per_sentence']} |")
        for ref, v in REFERENCE.get(test, {}).items():
            L.append(f"| reference: {ref} | | {v:.2f}% (exact) | | |")
        r = all_results[names[0]][test]
        L += ["", f"Most frequent errors ({names[0]}):", "", "| char | errors / labels | most common: gold -> predicted | example |", "|---|---|---|---|"]
        L += [f"| {c} | {n} / {m} | {', '.join(f'{x} ({k}x)' for x, k in e)} | {ex} |" for c, n, m, e, ex in r["errors"][:20]]
        L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack")
    ap.add_argument("--model", default="model.int8.onnx")
    ap.add_argument("--data", default="build/data")
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    md = markdown({a.model: score(G2P(a.pack, a.model), a.data, a.limit)})
    if a.out:
        Path(a.out).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
