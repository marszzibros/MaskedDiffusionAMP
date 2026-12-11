#!/bin/bash
# One arm at one training seed on the 2026-12-10 DBAASP data: train, then sample every sweep cell at every sampling seed.
# Submitted by run_all.sh, from the repo root:
#   sbatch scripts/dbaasp1210/arm_job.sh TOKENIZER SCHEDULE TSEED
# TOKENIZER is amide (amide_brics) or xh (plain BRICS: the name is the variants.py slot, the data are the new ones).
# Labels are DFS-ordered; no raw-order corpus was built for the new data.
#
# Same recipe as scripts/seed_sweep/arm_job.sh, with three differences:
#   * python scripts/dbaasp1210/entry.py, which first checks that the corpora in data/ and the peptide/activity tables
#     there are from the same DBAASP rebuild (the pre-rebuild tables carry other molecules under the same amp_id)
#   * BATCH defaults to 16, not 64: train.py now accumulates 4 micro-batches (accumulate_grad_batches=4 has no flag), so
#     16 x 4 = 64 is the batch the old arms trained with, at a quarter of the peak memory. The BRICS corpus has molecules
#     of 1,369 tokens, against 1,042 in the old one.
#   * scoring is off (SCORE=0): the samples are written and scoring is left for later. SCORE=1 runs evaluation/run.py
#     (Xiaohan's) on every cell as the old sweep did; it imports PyTDC (tdc), so that has to be in the environment.
#
# Resumable: training is skipped when model-final.ckpt exists, a cell when its .csv exists, so a job that hits the wall
# clock can simply be resubmitted.

#SBATCH --partition=nvgpu
#SBATCH --constraint="GPU_SKU:RTX6000"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
#SBATCH --time=1-23:59:59
#SBATCH --job-name=AMP1210

set -e
TOKENIZER=$1; SCHEDULE=$2; TSEED=$3
[ -n "$TSEED" ] || { echo "usage: arm_job.sh {amide|xh} {single|two} TSEED"; exit 2; }
ORDER=dfs

VENV=${VENV:-.venv}
ATTN=${ATTN:-auto}
EPOCHS=${EPOCHS:-200}
SAVE_EVERY=${SAVE_EVERY:-200}              # 200 = only model-final.ckpt; each one is 1.0 GB
BATCH=${BATCH:-16}                         # x accumulate_grad_batches (4, in train.py) = 64
HIDDEN=${HIDDEN:-768}
BLOCKS=${BLOCKS:-8}
HEADS=${HEADS:-8}
N=${N:-256}                                # samples per cell
STEPS=${STEPS:-500}
SAMPLE_SEEDS=${SAMPLE_SEEDS:-"0 1 2"}
BASE_ETAS=${BASE_ETAS:-"5 20"}             # single schedule: only base_eta does anything
TOPO_ETAS=${TOPO_ETAS:-"0 10 20"}          # two schedule
CHEM_ETAS=${CHEM_ETAS:-"0 10 20"}
GRAMMAR=${GRAMMAR:-"on off"}
SCORE=${SCORE:-0}
OUT_ROOT=${OUT_ROOT:-output/dbaasp1210}    # a folder of its own: the run names would otherwise match the old arms'

RUN=$OUT_ROOT/${TOKENIZER}_${ORDER}_${SCHEDULE}_seed${TSEED}

cd "${SLURM_SUBMIT_DIR:-.}"

module load cuda/13.0.2
source "$VENV/bin/activate"
export PYTHONUNBUFFERED=1 AMP_ATTN_BACKEND=$ATTN

DATA_ROOT=${AMP_DATA:-data}
for f in dbaasp/amp.csv dbaasp/amp_activity.csv; do
    [ -s "$DATA_ROOT/$f" ] || { echo "missing $DATA_ROOT/$f"; exit 3; }
done
FOLDER=$([ "$TOKENIZER" = amide ] && echo amide_brics || echo xh)
for f in corpus/modified_amp_safe.csv vocab/safe_vocab.csv; do
    [ -s "$DATA_ROOT/$FOLDER/$f" ] || { echo "missing $DATA_ROOT/$FOLDER/$f"; exit 3; }
done

echo "== $TOKENIZER / $ORDER labels / $SCHEDULE / train seed $TSEED -> $RUN"
echo "== data $DATA_ROOT   effective batch $BATCH x 4 = $((BATCH * 4))   ${BLOCKS}x${HEADS}x${HIDDEN}   $EPOCHS epochs"
echo "== node $(hostname)  job ${SLURM_JOB_ID:-local}  $(date -Is)"
python -c "import torch; (torch.zeros(1, device='cuda') + 1).item(); print('GPU ok:', torch.cuda.get_device_name(0))"

# ---- train (skipped when this run already finished) ----
if [ ! -f "$RUN/model-final.ckpt" ]; then
    python scripts/dbaasp1210/entry.py train \
        --tokenizer "$TOKENIZER" --order "$ORDER" --schedule "$SCHEDULE" \
        --epochs "$EPOCHS" --batch_size "$BATCH" \
        --hidden_size "$HIDDEN" --n_blocks "$BLOCKS" --n_heads "$HEADS" \
        --attn_backend "$ATTN" --save_every "$SAVE_EVERY" --num_samples 0 \
        --seed "$TSEED" --no_wandb \
        --out_dir "$RUN" ${TRAIN_EXTRA:-}
else
    echo "== training already done, skipping"
fi

# ---- sample every cell, once per sampling seed ----
# One folder per sampling seed, so sweep*/steps*.csv finds every cell and the seed is recoverable from the path.
# Written to a .tmp name and renamed, so a job killed mid-cell leaves no half file that a resubmit would skip.
sample_cell() {            # $1 cell path (no extension), rest: flags
    local cell="$1"; shift
    if [ ! -s "$cell.csv" ]; then
        python scripts/dbaasp1210/entry.py sample \
            --checkpoint_path "$RUN/model-final.ckpt" --num_samples "$N" --batch_size 64 \
            --steps "$STEPS" --seed "$SSEED" --attn_backend "$ATTN" \
            --output_file "$cell.csv.tmp" "$@"
        mv "$cell.csv.tmp" "$cell.csv"
    fi
    if [ "$SCORE" = 1 ] && [ ! -f "$cell.txt" ]; then
        python evaluation/run.py "$cell.csv" > "$cell.txt"
    fi
}

for SSEED in $SAMPLE_SEEDS; do
    SWEEP="$RUN/sweep_seed${SSEED}"
    mkdir -p "$SWEEP"
    for g in $GRAMMAR; do
        if [ "$g" = off ]; then g_flags="--no_grammar_check"; suffix="_nogrammar"
        else g_flags=""; suffix=""; fi
        if [ "$SCHEDULE" = single ]; then
            # no token classes, so topo and chem etas are inert; pin them to 0 and vary base
            for b in $BASE_ETAS; do
                sample_cell "$SWEEP/steps${STEPS}_b${b}${suffix}" \
                    --topo_eta 0 --chem_eta 0 --base_eta "$b" $g_flags
            done
        else
            # base eta tracks chem, as the existing sweep_eta cells do, so the grids are comparable
            for t in $TOPO_ETAS; do
                for c in $CHEM_ETAS; do
                    sample_cell "$SWEEP/steps${STEPS}_t${t}_c${c}_b${c}${suffix}" \
                        --topo_eta "$t" --chem_eta "$c" --base_eta "$c" $g_flags
                done
            done
        fi
    done
done

echo "== done $(date -Is): $(ls "$RUN"/sweep_seed*/steps*.csv 2>/dev/null | wc -l) sample files under $RUN"
