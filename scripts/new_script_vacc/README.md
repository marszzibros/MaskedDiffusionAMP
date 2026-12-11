# dbaasp1210

Training on the corpora built from the 2026-12-10 DBAASP rebuild (`molecular_dataset/dataset/data/dbaasp/amp.csv`):
amide+BRICS and plain BRICS, both with Xiaohan's DFS label order. Nothing here edits `training/` or `amp_diffusion/`.

| | |
|---|---|
| `entry.py` | checks the data root, then runs the real `training.train` / `training.sample` |
| `arm_job.sh` | one arm at one training seed: train, then sample every cell at every sampling seed |
| `run_all.sh` | submits the matrix (`--dry` prints it and the cost) |

## The data

`data/` is the new dataset; the previous `data/` was moved aside to `data_old/` (untracked, not read by anything).

```
data/
  dbaasp/amp.csv, amp_activity.csv     the 2026-12-10 tables
  xh/            corpus/ vocab/ report.json   plain BRICS, 24,174 molecules, vocab 528
  amide_brics/   corpus/ vocab/               amide_brics, 24,175 molecules, vocab 399 (Xiaohan's 5e47866)
```

`--tokenizer xh` means plain BRICS and `--tokenizer amide` means amide_brics, as in `variants.py`; the data behind
the names are the new ones, so plain `python -m training.train --tokenizer xh|amide` trains on them too. Only
`--order dfs` exists: no raw-order corpus was built for the new data, so `--order raw` has nothing to read. If a
vocabulary is refitted, refit it in place (`data/<xh|amide_brics>/vocab/safe_vocab.csv`).

## The check: the amp_id trap

The trainer joins the peptide table, the activity table and the corpus on `amp_id`. The new corpora use the new
table's ids. Of the 10,656 molecules the old and new `amp.csv` share, **23 kept the same `amp_id`**; an old id points to
a different molecule in the new table in 20,630 of 20,653 cases. Pairing a corpus with the wrong tables raises no
error and gives almost every molecule another molecule's species, MIC bin and target labels. `entry.py` checks on every
run that each corpus `amp_id` is the same molecule in the tables beside it, refusing to start otherwise
(`python scripts/dbaasp1210/entry.py check` runs just that, without torch). Plain `python -m training.train` does not
check, so it is only as safe as what is in `data/`: do not mix the old `data_old/` tables with these corpora.

## Recipe

Same as `scripts/seed_sweep`: 200 epochs, 768 wide, 8 blocks, 8 heads, 500 steps, repair on and off, sampling seeds
0 1 2, 256 samples per cell. Two differences, both on purpose:

* **`BATCH=16`, not 64.** Xiaohan's `train.py` (f0059b0) now sets `accumulate_grad_batches=4`, which has no flag, so
  `--batch_size 64` would train at an effective batch of 256 and take a quarter of the optimizer steps. 16 x 4 = 64 is
  what the old arms trained with. It also cuts the peak memory of a micro-batch four-fold.
* **No scoring by default (`SCORE=0`).** The jobs write the sample CSVs and stop. `SCORE=1` runs `evaluation/run.py`
  (Xiaohan's, the same as on GitHub) on every cell, which needs PyTDC (`tdc`); that is not installed in the local
  `.venv` and no dependency file on this branch lists it, so check the VACC environment first.

## Run it (VACC login node)

```bash
bash scripts/dbaasp1210/run_all.sh --dry                  # the matrix and the cost
TSEEDS=0 bash scripts/dbaasp1210/run_all.sh               # pilot: 4 arms, one seed (~85 GPU-h)
bash scripts/dbaasp1210/run_all.sh                        # 12 jobs (~255 GPU-h)
```

Runs land in `output/dbaasp1210/<tokenizer>_dfs_<schedule>_seed<N>/`, which cannot collide with the old arms.
Jobs are resumable: resubmit one that hit the wall clock and it picks up at the first missing cell.

Cost: 10.6 GPU-h per training was measured on the old corpora (44,4xx examples); these have 52,202, so about 12.5.
Sampling is taken as 16 min per cell as before. Not measured on the new data.

## Before the full matrix

* **Memory on the BRICS corpus.** Its longest molecule is 1,369 tokens (1,042 in the old BRICS corpus; amide_brics is
  860 in both). `max_length` is the longest molecule, so a batch of the longest ones is about 1.7x larger. Run one
  `xh` arm first and watch the first epochs.
* **Environment.** `pyproject.toml` and `uv.lock` are not in the GitHub branch any more (a149140 removed them), so
  `uv sync` on a fresh checkout has nothing to read. An existing `.venv` is unaffected.
* The GPU path has not been exercised from here (the workstation driver is too old for the pinned torch). The data
  wiring, training step, checkpoint, sampling and the job script's loop and resume logic were run on CPU with a tiny model.

## Getting it to VACC

What VACC needs is `data/` as it is here (the tables, `xh/`, `amide_brics/`) and `scripts/dbaasp1210/`. Whichever way
they get there, run on VACC:

```bash
python scripts/dbaasp1210/entry.py check        # 24,174 + 24,175 molecules, every amp_id matched, "data root ok"
bash scripts/dbaasp1210/run_all.sh --dry
```

The old `data/` that the repository tracks differs from this one (other tables, an old `xh`, the raw and `_old`
corpora), so a `git pull` onto a VACC checkout that still has the old `data/` brings those changes in only once they are
committed; until then, `rsync -a --exclude='.~lock*' data/ VACC:<repo>/data/` and the same for `scripts/dbaasp1210/`.
Run `check` after either, because a half-updated `data/` is exactly the mismatch it exists to catch.
