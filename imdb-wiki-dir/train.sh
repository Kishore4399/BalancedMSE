#!/bin/bash
#SBATCH --job-name=IMDB_BMSE_retrain
#SBATCH --partition=gpu-h100,gpu,defq
#SBATCH --time=999:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --output=./log/output/%x_%j.log
#SBATCH --error=./log/error/%x_%j.log

# Retrain every pretrained RankSim checkpoint (all methods x all seeds) with fc-only and BN+fc.
# A RankSim run folder is "<method config>_<YYYY-MM-DD-HH:MM:SS.ffffff>": the timestamp is the seed/run,
# everything before it identifies the method. Results go into each run folder (next to ckpt.best.pth.tar).
#
#   sbatch train.sh            # run everything
#   DRY_RUN=1 bash train.sh    # only list what would run

CKPT_ROOT="${CKPT_ROOT:-/isilon/datalake/dma_research/scratch/damalab/Tools/ranksim-imbalanced-regression/imdb-wiki-dir/checkpoint}"
DATA_DIR="${DATA_DIR:-/isilon/datalake/dma_research/scratch/damalab/Tools/ranksim-imbalanced-regression/imdb-wiki-dir/data}"
MODES="fc bnfc"              # fc = last layer only, bnfc = BN + last layer
RETRAIN_SPLIT="train"        # train / val / calib
BALANCE="none"               # none / sampler / subset (subset also needs --subset_per_bin)
N_SEEDS=5

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"   # sbatch runs a spooled copy, so use the submit dir

# group run folders by method (timestamp stripped); skip RankSim's own retrain_fc runs
declare -A RUNS
for ckpt in "$CKPT_ROOT"/*/ckpt.best.pth.tar; do
    run=$(basename "$(dirname "$ckpt")")
    [[ $run == *retrain* ]] && continue
    method=$(echo "$run" | sed -E 's/_[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9:.]+$//')
    RUNS[$method]+="$ckpt"$'\n'
done

echo "Found methods:"
for method in "${!RUNS[@]}"; do
    n=$(printf '%s' "${RUNS[$method]}" | grep -c .)
    echo "  [$n seeds] $method"
    [[ $n -ne $N_SEEDS ]] && echo "    WARNING: expected $N_SEEDS seeds, found $n (all $n will be run)"
done

failed=()
for method in "${!RUNS[@]}"; do
    while IFS= read -r ckpt; do
        [[ -z $ckpt ]] && continue
        for mode in $MODES; do
            echo "=== $mode | $(basename "$(dirname "$ckpt")")"
            [[ -n $DRY_RUN ]] && continue
            python train.py \
                --dataset imdb_wiki \
                --data_dir "$DATA_DIR" \
                --pretrained "$ckpt" \
                --retrain "$mode" \
                --retrain_split "$RETRAIN_SPLIT" \
                --balance "$BALANCE" \
                --bmse \
                --imp bmc \
                --init_noise_sigma 10.0 \
                --sigma_lr 0.01 \
                --optimizer adam \
                --lr 0.0001 \
                --epoch 10 \
                --batch_size 256 \
                --balanced_metric \
                --workers 8 \
                --store_name bmc_rrt \
                || failed+=("$mode | $ckpt")
        done
    done <<< "${RUNS[$method]}"
done

if (( ${#failed[@]} )); then
    echo "FAILED runs:"; printf '  %s\n' "${failed[@]}"; exit 1
fi
echo "All runs finished."
