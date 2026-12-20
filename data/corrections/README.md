# Corrections to the source data

The public datasets contain wrong labels. `python -m g2p.prepare` applies these files to every source
(training and test data alike) and logs each change in `build/data/corrections_applied.tsv`.

| file | what | format |
|---|---|---|
| `items*.tsv` | one sentence, one position | `text  index  char  old  new  note`; `new` = `?` drops the label, `a/b` accepts both (tests only) |
| `patterns.tsv` | every occurrence in a context | `pattern  new  only  note`; one regex group marks the character |
| `../candidates.tsv` | the readings a character can have | `char  readings  note` |

Indexes count characters from 0. Readings use numbered tones, `v` for ü (`lv4`), `5` for the neutral tone.

## Where the corrections come from

- `items_aishell3_test.tsv`: 952 cases of the AISHELL-3 test transcripts, each checked by hand against
  the Xiandai Hanyu Cidian reading during the pinyin accuracy study of 2026-12-17 (820 wrong transcript
  readings, 137 unclear ones left out). That test set is this project's "everyday" benchmark.
- `patterns.tsv` and further `items_*.tsv`: from the audit workflow (`audit` job of `data.yml`), which
  lists every label that both pypinyin and pinyin-pro contradict inside a dictionary word, grouped by
  word. Each group is checked against a dictionary before it becomes a rule.

Rule of thumb: the target is the mainland standard (Xiandai Hanyu Cidian, 7th ed.; 普通话异读词审音表),
in citation tones (no tone sandhi; 一 and 不 keep yi1 and bu4).
