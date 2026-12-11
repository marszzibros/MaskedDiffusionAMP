#!/bin/bash
# Submit the new-data runs: tokenizer x schedule, each trained at TSEEDS training seeds, labels DFS-ordered.
#
#   bash scripts/dbaasp1210/run_all.sh --dry                 # print the matrix, cost and disk; submit nothing
#   bash scripts/dbaasp1210/run_all.sh                       # all 12 (2 tokenizers x 2 schedules x 3 seeds)
#   TSEEDS=0 bash scripts/dbaasp1210/run_all.sh              # one seed of each arm, as a pilot
#   TOKENIZERS=amide SCHEDULES=two TSEEDS=0 bash scripts/dbaasp1210/run_all.sh
#
# Run it on the VACC login node: sbatch is not on the workstation. Everything is overridable from the environment, and
# the exports reach the job because sbatch passes the environment on by default; the knobs are listed in arm_job.sh.
cd "$(dirname "$0")/../.."
mkdir -p logs

TOKENIZERS=${TOKENIZERS:-"amide xh"}       # amide = amide_brics; xh = plain BRICS (both are the new data)
SCHEDULES=${SCHEDULES:-"single two"}
TSEEDS=${TSEEDS:-"0 1 2"}

export EPOCHS=${EPOCHS:-200}
export SAVE_EVERY=${SAVE_EVERY:-200}       # 200 = keep only model-final.ckpt (1.0 GB per run)
export BATCH=${BATCH:-16}                  # x4 accumulation (train.py) = 64
export HIDDEN=${HIDDEN:-768}
export BLOCKS=${BLOCKS:-8}
export HEADS=${HEADS:-8}
export N=${N:-256}
export STEPS=${STEPS:-500}
export SAMPLE_SEEDS=${SAMPLE_SEEDS:-"0 1 2"}
export BASE_ETAS=${BASE_ETAS:-"5 20"}
export TOPO_ETAS=${TOPO_ETAS:-"0 10 20"}
export CHEM_ETAS=${CHEM_ETAS:-"0 10 20"}
export GRAMMAR=${GRAMMAR:-"on off"}
export ATTN=${ATTN:-auto}
export SCORE=${SCORE:-0}
export OUT_ROOT=${OUT_ROOT:-output/dbaasp1210}

DRY=""
[ "$1" = "--dry" ] && DRY=1
for t in $TOKENIZERS; do case $t in amide|xh) ;; *) echo "unknown tokenizer '$t' (amide or xh)"; exit 2;; esac; done
for s in $SCHEDULES; do case $s in single|two) ;; *) echo "unknown schedule '$s' (single or two)"; exit 2;; esac; done
if [ -z "$DRY" ] && ! command -v sbatch >/dev/null; then
    echo "sbatch not found: submit from the VACC login node (use --dry here)"; exit 2
fi

# ---- cost ----
# Training: 10.6 GPU-h per run was measured on the old corpora (44,4xx examples); the new ones have 52,202, and an epoch
# is a pass over them, so about 12.5 GPU-h. Sampling: 16 min per 256-sample cell at 500 steps, as measured before.
n_ss=0; for _ in $SAMPLE_SEEDS; do n_ss=$((n_ss+1)); done
n_g=0;  for _ in $GRAMMAR; do n_g=$((n_g+1)); done
n_b=0;  for _ in $BASE_ETAS; do n_b=$((n_b+1)); done
n_t=0;  for _ in $TOPO_ETAS; do n_t=$((n_t+1)); done
n_c=0;  for _ in $CHEM_ETAS; do n_c=$((n_c+1)); done
cells_single=$(( n_b * n_g * n_ss ))
cells_two=$(( n_t * n_c * n_g * n_ss ))

jobs=0; cells=0
for t in $TOKENIZERS; do for s in $SCHEDULES; do for d in $TSEEDS; do
    jobs=$((jobs+1))
    if [ "$s" = single ]; then cells=$((cells+cells_single)); else cells=$((cells+cells_two)); fi
done; done; done

train_h=$(( jobs * 125 / 10 ))
sample_h=$(( cells * 16 / 60 ))
echo "data: data/ (24,175 amide_brics / 24,174 BRICS molecules, 52,202 training examples)   labels: DFS"
echo "jobs: $jobs   cells: $cells   (single arm $cells_single cells, two arm $cells_two cells)   effective batch $BATCH x 4 = $((BATCH * 4))"
echo "cost: ~${train_h} GPU-h training + ~${sample_h} GPU-h sampling = ~$(( train_h + sample_h )) GPU-h"
echo "per job: single ~$(( 125 / 10 + cells_single * 16 / 60 ))h, two ~$(( 125 / 10 + cells_two * 16 / 60 ))h  (wall limit 48h)"
n_ck=1; [ "$SAVE_EVERY" -lt "$EPOCHS" ] && n_ck=$(( EPOCHS / SAVE_EVERY ))
echo "disk: ~$(( jobs * n_ck )) GB of checkpoints ($n_ck per run at SAVE_EVERY=$SAVE_EVERY), into $OUT_ROOT/"
echo "      free now: $(df -BG --output=avail . | tail -1 | tr -d ' G') GB"
echo

for t in $TOKENIZERS; do
  for s in $SCHEDULES; do
    for d in $TSEEDS; do
      name="AMP1210_${t}_${s}_s${d}"
      if [ -n "$DRY" ]; then
        echo "would submit: $name   -> $OUT_ROOT/${t}_dfs_${s}_seed${d}"
      else
        sbatch --job-name="$name" --output="logs/%x_%j.out" \
          scripts/dbaasp1210/arm_job.sh "$t" "$s" "$d"
      fi
    done
  done
done
