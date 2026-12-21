#!/usr/bin/env python3
"""
Builds the training and test data from the public sources, with the corrections in data/corrections.

Sources (pinned, see common.py):
  cpp       CPP (g2pM): 99k sentences, one labelled character each, mainland readings
  cvte      CVTE-Poly: 845k sentences, several labelled characters each
  aishell3  AISHELL-3 transcripts: a reading for every character, written from recordings.
            train -> training data (polyphones only); test -> the "everyday" benchmark

Readings table (which characters are polyphones and which readings they have):
  CVTE-Poly's POLYPHONIC_CHARS.txt (from a corrected CC-CEDICT) + CPP's, then data/candidates.tsv
  replaces the entry of a character. A label outside the table is dropped and counted in stats.md.

Corrections, applied in this order to every source (data/corrections/README.md):
  items.tsv     one sentence, one position
  patterns.tsv  a regular expression with one group that marks the character, and its reading

Output in --out: train.jsonl, dev.jsonl, test_cpp.jsonl, test_cvte.jsonl, test_everyday.jsonl
(one JSON per line: {"id", "text", "labels": [[index, reading], ...]}; in test files a reading may be
"a|b" when both are right), readings.json, labels.txt, corrections_applied.tsv, stats.md.
"""

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .common import (AISHELL, CPP, CPP_CHARS, CVTE, ROOT, canon, fetch, is_hanzi, log, read_lines, unmark,
                     write_jsonl)

CORR = ROOT / "data" / "corrections"


# ---------------------------------------------------------------- readings table

def load_table(work, overrides=ROOT / "data" / "candidates.tsv"):
    table = defaultdict(list)
    for url, name in ((CVTE + "POLYPHONIC_CHARS.txt", "cvte_chars.txt"), (CPP_CHARS, "cpp_chars.txt")):
        for line in read_lines(fetch(url, work / name)):
            parts = line.split("\t")
            if len(parts) >= 2 and len(parts[0]) == 1:
                py = canon(parts[1])
                if py and py not in table[parts[0]]:
                    table[parts[0]].append(py)
    if Path(overrides).exists():
        for row in tsv(overrides):
            table[row["char"]] = [canon(p) for p in row["readings"].split()]
    return {c: sorted(r) for c, r in table.items() if r}


def cpp_polyphones(work):
    t = defaultdict(set)
    for line in read_lines(fetch(CPP_CHARS, work / "cpp_chars.txt")):
        c, py = line.split("\t")[:2]
        t[c].add(canon(py))
    return sorted(c for c, r in t.items() if len(r) > 1)


def tsv(path):
    lines = [x for x in read_lines(path) if x.strip() and not x.startswith("#")]
    head = lines[0].split("\t")
    return [dict(zip(head, x.split("\t"))) for x in lines[1:]]


# ---------------------------------------------------------------- sources

def load_cpp(work):
    for split in ("train", "dev", "test"):
        sents = read_lines(fetch(CPP + f"{split}.sent", work / f"cpp/{split}.sent"))
        golds = read_lines(fetch(CPP + f"{split}.lb", work / f"cpp/{split}.lb"))
        assert len(sents) == len(golds)
        for k, (s, g) in enumerate(zip(sents, golds)):
            m = unmark(s)
            if m and len(m[1]) == 1:
                yield {"id": f"cpp/{split}/{k}", "split": split, "text": m[0], "labels": [[m[1][0], canon(g)]]}


def load_cvte(work):
    sents = read_lines(fetch(CVTE + "CVTE-poly/train.sent", work / "cvte/train.sent"))
    golds = read_lines(fetch(CVTE + "CVTE-poly/train.lb", work / "cvte/train.lb"))
    assert len(sents) == len(golds)
    for k, (s, g) in enumerate(zip(sents, golds)):
        m, pys = unmark(s), g.split()
        if m and len(m[1]) == len(pys):
            h = int(hashlib.md5(m[0].encode("utf-8")).hexdigest(), 16) % 100
            split = "test" if h == 0 else "dev" if h == 1 else "train"
            yield {"id": f"cvte/{k}", "split": split, "text": m[0], "labels": [[i, canon(p)] for i, p in zip(m[1], pys)]}


def load_aishell(work, split):
    """Sentences once each; every character labelled with the transcript's reading."""
    seen = set()
    for line in read_lines(fetch(AISHELL + f"{split}/content.txt", work / f"aishell3/{split}.txt")):
        name, _, rest = line.partition("\t")
        parts = rest.split()
        chars, pys = parts[::2], [canon(p) for p in parts[1::2]]
        text = "".join(chars)
        if len(chars) != len(pys) or len(text) != len(chars) or text in seen or not all(map(is_hanzi, text)):
            continue
        seen.add(text)
        yield {"id": f"aishell3/{split}/{name}", "split": split, "text": text, "labels": [[i, p] for i, p in enumerate(pys)]}


def sandhi_fix(text, labels, table):
    """
    Speech transcripts write a third tone said as a second one (before a 2nd or 3rd tone) as a second
    tone. Undone when only the third-tone reading exists; dropped when both exist.
    """
    tones = {i: p[-1] for i, p in labels}
    out = []
    for i, p in labels:
        r = table.get(text[i], [])
        if p[-1] == "2" and tones.get(i + 1) in ("2", "3"):
            three = p[:-1] + "3"
            if three in r and p in r:
                continue
            if three in r:
                p = three
        out.append([i, p])
    return out


# ---------------------------------------------------------------- corrections

class Corrections:
    def __init__(self, table):
        self.table = table
        self.items = {}
        for f in sorted(CORR.glob("items*.tsv")):
            for row in tsv(f):
                key = (row["text"], int(row["index"]))
                assert row["text"][int(row["index"])] == row["char"], f"{f.name}: {row}"
                new = "?" if row["new"] == "?" else "|".join(sorted(canon(x) for x in re.split(r"[/|]", row["new"])))
                self.items[key] = (new, f.name, row.get("note", ""))
        self.patterns = []
        if (CORR / "patterns.tsv").exists():
            for row in tsv(CORR / "patterns.tsv"):
                rx = re.compile(row["pattern"])
                assert rx.groups == 1, row
                self.patterns.append((rx, canon(row["new"]), row.get("only", "*") or "*", row.get("note", "")))
        self.used = Counter()
        self.log = []
        self.errors = []

    def apply(self, row):
        text, out = row["text"], []
        hits = {}
        for n, (rx, new, only, _) in enumerate(self.patterns):
            if only != "*" and not row["id"].startswith(only):
                continue
            for m in rx.finditer(text):
                hits.setdefault(m.start(1), (new, n))
        for i, p in row["labels"]:
            new, why = p, None
            if (text, i) in self.items:
                new, why, _ = self.items[(text, i)]
                self.used["items", (text, i)] += 1
            elif i in hits and "|" not in p:
                new, n = hits[i]
                why = f"patterns.tsv: {self.patterns[n][0].pattern}"
                self.used["patterns", n] += 1
            if new == "?":
                if why:
                    self.log.append((row["id"], text, i, text[i], p, "?", why))
                continue
            if new != p:
                # A neutral tone the table lacks (打量 liang5): accept the table's tones of that syllable.
                known = self.table.get(text[i], [])
                asked = new
                parts = [x for y in new.split("|") for x in
                         ([y] if y in known or y[-1] != "5" else [k for k in known if k[:-1] == y[:-1]])]
                new = "|".join(x for x in parts if x in known)
                if not new:
                    self.errors.append(f"{why}: {text[i]} {p} -> {asked} not in the table {known} ({row['id']}: {text})")
                    continue
                if new != p:
                    self.log.append((row["id"], text, i, text[i], p, new, why))
            out.append([i, new])
        row["labels"] = out
        return row

    def unused(self):
        a = [f"items: {t} @{i}" for (t, i) in self.items if self.used["items", (t, i)] == 0]
        b = [f"patterns.tsv: {rx.pattern}" for n, (rx, *_rest) in enumerate(self.patterns) if self.used["patterns", n] == 0]
        return a + b


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="build/sources", help="download folder")
    ap.add_argument("--out", default="build/data")
    ap.add_argument("--cap", type=int, default=6000,
                    help="CVTE-Poly training sentences are kept while one of their (character, reading) pairs has fewer labels than this")
    ap.add_argument("--boost", default=str(ROOT / "data" / "boost.tsv"),
                    help="char<TAB>cap: a higher cap for characters the model still gets wrong (empty = none)")
    ap.add_argument("--no-cvte", action="store_true")
    ap.add_argument("--no-aishell", action="store_true")
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    table = load_table(work)
    poly = {c for c, r in table.items() if len(r) > 1}
    corr = Corrections(table)
    outside, dropped_sandhi = Counter(), Counter()

    def clean(row, sandhi=False):
        text = row["text"]
        labels = [[i, p] for i, p in row["labels"] if p]
        if sandhi:  # needs the tones of every neighbour, polyphone or not
            n = sum(text[i] in poly for i, _ in labels)
            labels = [x for x in sandhi_fix(text, labels, table) if text[x[0]] in poly]
            dropped_sandhi[row["id"].split("/")[0]] += n - len(labels)
        else:
            labels = [x for x in labels if text[x[0]] in poly]
        keep = []
        for i, p in labels:
            if p in table[text[i]] or (text, i) in corr.items:
                keep.append([i, p])
            else:
                outside[f"{text[i]} {p}"] += 1
        row["labels"] = keep
        row = corr.apply(row)
        return row if row["labels"] else None

    rows = defaultdict(list)  # (source, split) -> rows
    sources = [("cpp", load_cpp(work), False)]
    if not a.no_cvte:
        sources.append(("cvte", load_cvte(work), False))
    if not a.no_aishell:
        sources.append(("aishell3", load_aishell(work, "train"), True))
    for name, it, sandhi in sources:
        for row in it:
            if row := clean(row, sandhi):
                rows[name, row.pop("split")].append(row)
        log(name, {k[1]: len(v) for k, v in rows.items() if k[0] == name})

    # Everyday benchmark: transcript readings that the table lists (with the third-tone form after a
    # sandhi), 一 and 不 left out (their tone follows a rule), then the hand corrections.
    everyday = []
    for row in load_aishell(work, "test"):
        text, labels, pys = row["text"], [], [p for _, p in row["labels"]]
        for i, p in row["labels"]:
            c = text[i]
            if c not in poly or c in "一不":
                continue
            ok = {p}
            if p[-1] == "2" and i + 1 < len(pys) and pys[i + 1][-1] in "23":
                ok.add(p[:-1] + "3")
            ok &= set(table[c])
            if ok or (text, i) in corr.items:
                labels.append([i, "|".join(sorted(ok)) or p])
        row["labels"] = labels
        row = corr.apply(row)
        if row["labels"]:
            row.pop("split")
            everyday.append(row)

    if corr.errors:
        sys.exit("corrections that give a reading the table lacks (add it to data/candidates.tsv or fix the correction):\n"
                 + "\n".join(corr.errors))

    tests = {"test_cpp": rows["cpp", "test"], "test_cvte": rows.get(("cvte", "test"), []), "test_everyday": everyday}
    held = {r["text"] for v in tests.values() for r in v}
    dev_rows = [r for k, v in rows.items() if k[1] == "dev" for r in v if r["text"] not in held]
    held |= {r["text"] for r in dev_rows}

    # Training rows: one per sentence; labels merged, a position with two different labels dropped.
    merged, conflicts = {}, []
    order = [("cpp", "train"), ("aishell3", "train"), ("cvte", "train")]
    for key in order:
        for r in rows.get(key, []):
            if r["text"] in held:
                continue
            m = merged.setdefault(r["text"], {"id": r["id"], "text": r["text"], "labels": {}, "bad": set()})
            for i, p in r["labels"]:
                if m["labels"].get(i, p) != p:
                    conflicts.append((r["text"], i, m["labels"][i], p, m["id"], r["id"]))
                    m["bad"].add(i)
                m["labels"][i] = p
    boost = {r["char"]: int(r["cap"]) for r in tsv(Path(a.boost))} if a.boost and Path(a.boost).exists() else {}
    pair_count, train, capped = Counter(), [], 0
    cvte_rows = []
    for m in merged.values():
        r = {"id": m["id"], "text": m["text"],
             "labels": sorted([i, p] for i, p in m["labels"].items() if i not in m["bad"] and "|" not in p)}
        if not r["labels"]:
            continue
        if r["id"].startswith("cvte"):
            cvte_rows.append(r)
        else:
            train.append(r)
            pair_count.update((r["text"][i], p) for i, p in r["labels"])
    random.Random(1313).shuffle(cvte_rows)
    for r in cvte_rows:
        pairs = [(r["text"][i], p) for i, p in r["labels"]]
        if any(pair_count[x] < boost.get(x[0], a.cap) for x in pairs):
            train.append(r)
            pair_count.update(pairs)
        else:
            capped += 1
    random.Random(7).shuffle(train)

    labels = sorted({p for c in poly for p in table[c]})
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "dev.jsonl", dev_rows)
    for name, v in tests.items():
        write_jsonl(out / f"{name}.jsonl", v)
    (out / "readings.json").write_text(json.dumps(table, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    (out / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    (out / "cpp_polyphones.txt").write_text("".join(cpp_polyphones(work)) + "\n", encoding="utf-8")
    with open(out / "corrections_applied.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("id\ttext\tindex\tchar\told\tnew\tby\n")
        for x in corr.log:
            f.write("\t".join(map(str, x)) + "\n")
    with open(out / "conflicts.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("text\tindex\tfirst\tsecond\tfirst id\tsecond id\n")
        for x in conflicts:
            f.write("\t".join(map(str, x)) + "\n")

    # ---- stats
    char_count = Counter(r["text"][i] for r in train for i, _ in r["labels"])
    by = Counter(x[6].split(":")[0] for x in corr.log)  # file name
    L = ["# Data", "",
         f"Readings table: {len(table)} characters, **{len(poly)} with 2+ readings**, {len(labels)} distinct readings "
         f"among them (the model's labels).", "",
         "| file | sentences | labels |", "|---|---|---|"]
    for name, v in [("train", train), ("dev", dev_rows)] + list(tests.items()):
        L.append(f"| {name} | {len(v)} | {sum(len(r['labels']) for r in v)} |")
    src = Counter(r["id"].split("/")[0] for r in train)
    L += ["", f"Training sentences by source: {dict(src)}. CVTE-Poly sentences left out by the cap of {a.cap} per "
          f"(character, reading): {capped} ({len(boost)} characters with a higher cap, data/boost.tsv). Position conflicts between sources (dropped): {len(conflicts)}.", "",
          f"Corrections applied: {len(corr.log)} ({dict(by)}). Labels dropped as unclear after a sandhi: {dict(dropped_sandhi)}.", ""]
    stale = corr.unused()
    if stale:
        L += [f"Corrections that matched nothing ({len(stale)}):", ""] + [f"- {x}" for x in stale[:50]] + [""]
    buckets = Counter()
    for c in poly:
        n = char_count[c]
        buckets["0" if n == 0 else "1-19" if n < 20 else "20-199" if n < 200 else "200+"] += 1
    L += [f"Polyphones by training labels: {dict(sorted(buckets.items()))}.", "",
          "Polyphones without any training label: " + "".join(sorted(c for c in poly if not char_count[c])), "",
          "## Labels outside the readings table (dropped)", "", "| char reading | count |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in outside.most_common(60)]
    L += ["", "## Training labels per character (top 40)", "", "| char | labels | readings |", "|---|---|---|"]
    per_char = defaultdict(Counter)
    for (c, p), m in pair_count.items():
        per_char[c][p] = m
    for c, n in char_count.most_common(40):
        L.append(f"| {c} | {n} | {', '.join(f'{p} {m}' for p, m in per_char[c].most_common())} |")
    (out / "stats.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log("\n".join(L[:12]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
