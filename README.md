# own-g2p-model

A polyphone model for Mandarin (mainland standard readings, simplified text), inspired by
[g2pW](https://github.com/GitYCC/g2pW), in ONNX for Android.

Why a new model: g2pW (and the pinyin-mnn `g2pw-model-v3` retrain) knows only the 623 characters of CPP,
347 of them with 2+ readings, so 的 了 得 着 一 … outside them fall back to a dictionary; it runs once per
polyphone; and its BERT-base weights are 148–193 MB. This model:

- covers **every polyphone of the readings table**: CVTE-Poly's corrected CC-CEDICT list ∪ CPP's
  (≈ 700 characters with 2+ readings, see `build/data/stats.md`), plus `data/candidates.tsv`;
- reads the whole sentence **once** and gives a reading for every character (token classification,
  scores masked to the character's own readings);
- uses a small encoder (`hfl/rbt3`, 3 layers, vocabulary cut to single characters) and is exported to
  ONNX fp32 and int8;
- is trained on **corrected** data: CPP + CVTE-Poly + AISHELL-3 training transcripts, after the fixes in
  `data/corrections` (see its README).

## Workflows (all heavy work runs on GitHub)

| workflow | what | time |
|---|---|---|
| `Tests` (`ci.yml`) | parsers and correction files, on every push | < 1 min |
| `Build data and audit labels` (`data.yml`) | builds the data; the audit lists labels that pypinyin and pinyin-pro both contradict, grouped by word | ~10 + ~30 min |
| `Train, export and release` (`train.yml`) | `smoke`: tiny run end to end. `full`: trains in rounds of 5 h that hand over a checkpoint and start the next round themselves, then exports, scores and publishes a release | smoke ~15 min; full several rounds |

Typical loop: run `data.yml` → review `audit/clusters.tsv` → add rules to `data/corrections/patterns.tsv`
or `items_*.tsv` → run `data.yml` again (check `stats.md` and `corrections_applied.tsv`) → `train.yml` full.

## Benchmarks

`g2p.evaluate` scores on three test sets: **everyday** (AISHELL-3 test transcripts with 952 hand
corrections, the same set and gold as the 2026-12-17 study, where g2pW v3 scored 98.38% on CPP's
polyphones), **CPP test** (only sentences whose target is really a polyphone) and a held-out 1% of
**CVTE-Poly**. Each is split into CPP's polyphones and the others.

## Using the model (Android)

Release zip: `model.int8.onnx` (or `model.onnx`), `vocab.txt`, `labels.txt`, `readings.json`,
`manifest.json`, `README.md`. `g2p/infer.py` is the reference implementation (numpy + onnxruntime) and
`docs/android.md` shows the same steps in Kotlin with `onnxruntime-android`.

## Layout

```
g2p/common.py     pinned sources, downloads, pinyin spelling
g2p/prepare.py    sources + corrections -> build/data
g2p/audit.py      labels contradicted by pypinyin and pinyin-pro
g2p/model.py      encoder + reading head, vocabulary, batching
g2p/train.py      resumable training (CPU or CUDA)
g2p/export.py     ONNX fp32 + int8, checks, scores, pack
g2p/infer.py      reference runtime
g2p/evaluate.py   test-set scores
data/             corrections and readings overrides (reviewed by hand)
```

Locally only the light parts make sense: `python -m pytest tests`.

## Licences of the data and models

CPP (g2pM): Apache-2.0. g2pW code: Apache-2.0. hfl/rbt3: Apache-2.0. AISHELL-3: Apache-2.0.
CVTE-Poly (NewZsh/polyphone): no licence stated in the repository; fine for private use, check before
distributing a model trained on it (`--no-cvte` leaves it out).
