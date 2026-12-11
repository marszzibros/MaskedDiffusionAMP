#!/bin/bash
# Submit every arm on the new data: tokenizer x order x schedule = 8 jobs. From the repo root:
#
#   bash scripts/new_script_vacc/run_all.sh --dry       # only print the sbatch lines
#   bash scripts/new_script_vacc/run_all.sh             # submit
#
# Narrow it down with e.g.  TOKENIZERS=amide ORDERS=dfs bash scripts/new_script_vacc/run_all.sh
# More seeds:               SEEDS="0 1 2" bash scripts/new_script_vacc/run_all.sh
cd "$(dirname "$0")/../.."
mkdir -p logs

for t in ${TOKENIZERS:-amide xh}; do for o in ${ORDERS:-dfs raw}; do for s in ${SCHEDULES:-two single}; do for d in ${SEEDS:-0}; do
    cmd="sbatch --job-name=AMP_${t}_${o}_${s}_s${d} --output=logs/%x_%j.out scripts/new_script_vacc/train.sh $t $o $s $d"
    echo "$cmd"
    [ "$1" = "--dry" ] || $cmd
done; done; done; done
