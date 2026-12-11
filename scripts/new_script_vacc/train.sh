#!/bin/bash
# Train one arm on the new data. From the repo root:
#
#   sbatch scripts/new_script_vacc/train.sh amide dfs two          # TOKENIZER ORDER SCHEDULE [SEED]
#
#   TOKENIZER  amide | xh        xh is plain BRICS
#   ORDER      dfs | raw         raw is the unordered folders
#   SCHEDULE   two | single
#
# Writes output/dbaasp1210/<tokenizer>_<order>_<schedule>_seed<SEED>/model-final.ckpt. A finished run is skipped, so a job
# that hit the wall clock can just be resubmitted. Then sample with
#   python -m training.sample --checkpoint_path <that .ckpt> --num_samples 256 --output_file samples.csv

#SBATCH --partition=nvgpu
#SBATCH --constraint="GPU_SKU:RTX6000"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
#SBATCH --time=1-23:59:59

set -e
TOKENIZER=$1; ORDER=$2; SCHEDULE=$3; SEED=${4:-0}
[ -n "$SCHEDULE" ] || { echo "usage: sbatch train.sh {amide|xh} {dfs|raw} {two|single} [SEED]"; exit 2; }

EPOCHS=${EPOCHS:-200}
BATCH=${BATCH:-16}                 # train.py accumulates 4 batches, so 16 is an effective batch of 64
RUN=output/dbaasp1210/${TOKENIZER}_${ORDER}_${SCHEDULE}_seed${SEED}

cd "${SLURM_SUBMIT_DIR:-.}"
module load cuda/13.0.2
source .venv/bin/activate
export PYTHONUNBUFFERED=1 AMP_ATTN_BACKEND=auto

echo "== $TOKENIZER / $ORDER / $SCHEDULE / seed $SEED -> $RUN   ($(hostname), $(date -Is))"
python -c "import torch; (torch.zeros(1, device='cuda') + 1).item(); print('GPU ok:', torch.cuda.get_device_name(0))"

if [ -f "$RUN/model-final.ckpt" ]; then echo "== already trained, nothing to do"; exit 0; fi

python -m training.train \
    --tokenizer "$TOKENIZER" --order "$ORDER" --schedule "$SCHEDULE" \
    --epochs "$EPOCHS" --batch_size "$BATCH" --hidden_size 768 --n_blocks 8 --n_heads 8 \
    --save_every "$EPOCHS" --num_samples 0 --no_wandb --attn_backend auto \
    --seed "$SEED" --out_dir "$RUN" ${EXTRA:-}

echo "== done $(date -Is): $RUN/model-final.ckpt"
