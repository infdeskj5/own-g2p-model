Files that GitHub Actions runs in this repository kept as workflow artifacts, moved here to free the artifact storage quota. Each zip is the artifact exactly as GitHub served it. The name says which artifact and which run made it: `<artifact>-run<run id>.zip`. The run is at `https://github.com/infdeskj5/own-g2p-model/actions/runs/<run id>`. The table at the end gives each run's workflow, commit, date and size, and `SHA256SUMS.txt` holds the checksums.

These are data builds, label audits and test packs, not models for apps. The models are in the `own-g2p-v*` releases.

## Data builds (workflow "Build data and audit labels", `data.yml`)

Each `data` zip is `build/data` as `python -m g2p.prepare` wrote it at that commit: `train.jsonl`, `dev.jsonl`, the three test sets, `readings.json`, `labels.txt`, `stats.md`, `corrections_applied.tsv`, `conflicts.tsv`. They can be rebuilt from the commit at any time; they are kept to show what each correction round changed.

- **`data-run50577633624.zip`** and **`data-run50578243377.zip`**. CVTE-Poly cap 6000, with only the 962 hand corrections of the AISHELL-3 test set (`items_aishell3_test.tsv`). 645,063 training sentences. The two runs differ only in the audit code, not in the data.
- **`data-run50578878622.zip`**. Same data, built for the third audit (the one that wrote `flagged.tsv`).
- **`data-run50579182596.zip`**. First build with the reviewed audit corrections: 4,247 corrections applied (3,285 from `items_audit.tsv`, 962 from `items_aishell3_test.tsv`). This is the data the first full training (`own-g2p-v1`) starts from, except that the training uses cap 2000.

## Label audits (workflow "Build data and audit labels", `data.yml`)

Labels that both pypinyin and pinyin-pro (+ "modern" dictionary) contradict, before any audit correction.

- **`audit-run50577633624.zip`**. First audit. Its word groups are empty: the pinyin-pro script did not join the words of `segment()` (fixed in the next commit). The single-character groups and the agreement table are valid.
- **`audit-run50578243377.zip`**. `summary.md`, `clusters.tsv` (1,143 word groups, 6,663 labels) and `singles.tsv` (364 groups, 37,875 labels). The 192 largest word groups were reviewed by hand into `data/corrections/audit_decisions.tsv` (114 fix, 78 keep).
- **`audit-run50578878622.zip`**. The same audit plus `flagged.tsv`, every flagged label with its sentence. `python -m g2p.decide` read it to write `data/corrections/items_audit.tsv`.

## Training smoke test (workflow "Train, export and release", `train.yml`)

- **`smoke-pack-run50577636667.zip`** (about 250 MB). `build/release` of a smoke run: 3,000 training sentences, one epoch, so the scores mean nothing. It holds a full pack (`model.onnx`, `model.int8.onnx`, `vocab.txt`, `labels.txt`, `readings.json`, `manifest.json`), both zips and `report.md`. It shows the pipeline works end to end: ONNX fp32 equal to PyTorch, int8 model 28.7 MB.

## Model-based label mining (workflow "Mine label errors with a trained model", `mine.yml`)

`build/mine` of `python -m g2p.mine`: `tests.tsv` (every test error of the pack, with pinyin-pro and pypinyin readings), `train.tsv` (training and dev labels the model gives less than 0.2), `clusters.tsv` (the same grouped by word) and `summary.md`.

- **`mine-run50735271419.zip`**. Smoke run, 300 sentences per file.
- **`mine-run50735478718.zip`**. Full run with own-g2p-v1 on the cap-6000 data: 869 test errors, 4,238 training/dev flags in 1,293 groups. Reviewed into `data/corrections/items_tests_review.tsv` and `items_mined.tsv`.

## Data build after the v1 error review (workflow "Build data and audit labels", `data.yml`)

- **`data-run50739879643.zip`**. `build/data` with cap 6000 and 6,589 corrections (2,027 from `items_mined.tsv`, 326 from `items_tests_review.tsv`, 3,283 from `items_audit.tsv`, 953 from `items_aishell3_test.tsv`). Built only to check that every correction applies.

## Training checkpoints of own-g2p-v1 (workflow "Train, export and release", `train.yml`)

`build/train` at the end of each training round: `state.pt` (weights, optimizer and schedule, to resume), `best.pt` (best dev weights), `config.json`, `vocab.txt`, `labels.txt`, `readings.json`. The finished model is in the `own-g2p-v1` release; these are kept only to resume or fine-tune from v1.

- **`checkpoint-run50579303804.zip`** (about 476 MB). Round 1 of own-g2p-v1 (hfl/rbt3, cap 2000, 2 epochs): stopped at step 15,948 of 27,114, dev 97.95%.
- **`checkpoint-run50606089584.zip`** (about 476 MB). Round 2, training finished: step 27,114, best dev 98.54%.

## Training checkpoint of own-g2p-v2 (workflow "Train, export and release", `train.yml`)

Same contents as the v1 checkpoints. Only the last round is kept: the checkpoints of rounds 1 to 3 (runs 50742629998, 50790315993, 50846709401) were deleted, since the last one holds the finished training. Kept to fine-tune from v2 (for example on corrected labels) without training rbt6 again from the start.

- **`checkpoint-run50904222966.zip`** (about 823 MB). Round 4 of own-g2p-v2 (hfl/rbt6 rev 460e5cea, cap 6000 + `data/boost.tsv`, 3 epochs), training finished: step 65,253, best dev 98.99% (step 48,000).

## Model-based label mining with own-g2p-v2 (workflow "Mine label errors with a trained model", `mine.yml`)

- **`mine-run50968243390.zip`**. Full run with own-g2p-v2 on the cap-6000 data: 515 test errors, 1,845 training/dev flags. The ones the v1 review had not seen were reviewed into `data/corrections/items_tests_review_v2.tsv` and `items_mined_v2.tsv`.

## Training checkpoint of own-g2p-v3 (workflow "Train, export and release", `train.yml`)

Fine-tuning of own-g2p-v2 (`init_checkpoint` = `checkpoint-run50904222966.zip`, 1 epoch, lr 2e-5, head lr 2e-4) on the data with the corrections of 2026-12-22. Only the last round is kept (round 1, run 50983295900, was deleted). The `own-g2p-v3` release is the last weights of this checkpoint (`state.pt`), not `best.pt` (`best.pt` = the unchanged v2 weights, the step-0 dev score was never beaten).

- **`checkpoint-run51037537644.zip`** (about 823 MB). Round 2, training finished: step 21,753 of 21,753.

## Data build, label audit and mining of 2026-12-23 (workflows `data.yml` and `mine.yml`)

- **`data-run51222126360.zip`**. `build/data` with cap 6000 and the corrections up to commit 508c7a5 (before the second audit review).
- **`audit-run51222126360.zip`**. Label audit of that data: 780 word groups (3,170 labels), 339 one-character groups (38,856 labels). Reviewed into `data/corrections/items_audit_v3.tsv` and `items_audit_v3_aishell.tsv`.
- **`mine-run51222120980.zip`**. Mining with own-g2p-v3: 441 test errors, 597 training/dev flags. Reviewed into `items_tests_review_v3.tsv` and `items_mined_v3.tsv`.

The `checkpoint-pack` of run 51223551073 (own-g2p-v3 exported again with per-channel int8, output layer fp32) was deleted, not archived: it only measured the new quantization (int8 loss on everyday CPP polyphones 0.10 -> 0.03 points; int8 zip 29.6 -> 45.8 MB, the per-channel weights compress less).

## Training checkpoint of own-g2p-v4 (workflow "Train, export and release", `train.yml`)

Fine-tuning of the own-g2p-v3 weights (`checkpoint-run51037537644.zip`, `--init-from last`, 1 epoch, lr 2e-5, head lr 2e-4) on the data with the corrections of 2026-12-23, checkpoint chosen on the whole dev. Round 1 (run 51230554074) was deleted. `best.pt` = step 12,000 (dev 99.18%, the own-g2p-v4 release), `state.pt` = the last step 21,753 (dev 99.17%).

- **`checkpoint-run51279653877.zip`** (about 823 MB). Round 2, training finished.

Deleted, not archived (2026-12-24): the `soup-pack` artifacts of runs 51455861913 and 51467487909 (the second one is the `own-g2p-v5` release) the `checkpoint-pack` of run 51452026372 (v4 last weights, scored only) and the `mine` artifact of run 51452033689 (mining with own-g2p-v4: its training part used the v4 int8 model on a CPU without VNNI and is wrong).

## own-g2p-v5: int8, fp16 and fp32 on the same gold (workflow "Score released packs", `evaluate.yml`)

`own-g2p-fp16.zip` was added to the `own-g2p-v5` release by `fp16.yml` (run 51701430124): the fp32 weights stored as float16 (`g2p/fp16.py`), 95.1 MB, agreeing with fp32 on 100% of the 98,434 dev polyphones.

- **`evaluation-run51702166827.zip`**. One `g2p/evaluate.py` report per model of `own-g2p-v5`, on the test files of commit `d2b8137`. CPP polyphones, exact, fp32 / fp16 / int8: everyday 99.18 / 99.18 / 99.15%, CPP test 98.72 / 98.72 / 98.53%, CVTE 99.09 / 99.09 / 99.06%. fp16 gives the same answers as fp32 at the same speed (3.4 ms per everyday sentence on the 4-vCPU runner); int8 0.9 ms.
