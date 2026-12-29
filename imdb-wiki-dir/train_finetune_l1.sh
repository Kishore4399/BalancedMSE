#!/bin/bash
#SBATCH --job-name=IMDB_FINETUNE_L1
#SBATCH --partition=gpu-h100,gpu,gpu-mig
#SBATCH --time=999:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --output=./log/output/%x_%A_%a.log
#SBATCH --error=./log/error/%x_%A_%a.log

# Supervised fine-tuning of the pretrained model with the training labels (control for FBMC): L1 through the head, the
# head trained too (ADAPT=all). Inputs as in the FBMC runs: every image gets the pretraining augmentation (resize,
# RandomCrop(padding=16), horizontal flip); AUGMIX=1 adds the same AugMix on top (ops augmix, width 1, depth 3,
# alpha 2, severity 1), AUGMIX=0 does not. Same optimizer, epochs, schedule, val selection and outputs as FBMC.
#   EPOCH=30 bash train_finetune_l1.sh 'imdb_wiki_resnet50_adam_l1_0.001_256_2026*'          # glob(s) of run folders under CKPT_ROOT, quoted
#   AUGMIX=0 LR=1e-5 bash train_finetune_l1.sh '...'                                     # only without AugMix, smaller lr
#   ADAPT=backbone bash train_finetune_l1.sh '...'                                       # head frozen, as FBMC
#   OBJECTIVES="l1 sqrt_inv" bash train_finetune_l1.sh '...'                             # also square-root-inverse weighted L1
#   DRY_RUN=1: only list the tasks; LOCAL=1: run here without sbatch; MAX_PARALLEL=4: at most 4 tasks at a time

CKPT_ROOT="${CKPT_ROOT:-/isilon/datalake/dma_research/scratch/damalab/Tools/ranksim-imbalanced-regression/imdb-wiki-dir/checkpoint}"  # a folder, no glob here
DATA_DIR="${DATA_DIR:-/isilon/datalake/dma_research/scratch/damalab/Tools/ranksim-imbalanced-regression/imdb-wiki-dir/data}"  # must contain imdb_wiki.csv and the images
OBJECTIVES="${OBJECTIVES:-l1}"      # l1 / sqrt_inv / bmc; several = one task each
AUGMIX="${AUGMIX:-0 1}"            # 0: crop + flip only (as pretraining); 1: AugMix of the FBMC runs on top; both = two tasks
ADAPT="${ADAPT:-all}"              # all: backbone + head; backbone: head frozen (as FBMC)
SELECT="${SELECT:-val}"            # val: the epoch with the best val bMAE / last: the last epoch
EPOCH="${EPOCH:-90}"
SCHEDULE="${SCHEDULE:-60 80}"      # epochs at which the lr is multiplied by LR_GAMMA
LR_GAMMA="${LR_GAMMA:-0.1}"
LR="${LR:-1e-4}"
EXTRA="${EXTRA:-}"

# ---------- submit mode: find runs, write task list, submit an array job ----------
if [[ -z $SLURM_ARRAY_TASK_ID ]]; then
    (( $# )) || { echo "usage: bash train_finetune_l1.sh '<run folder glob>' [...]"; exit 1; }
    SCRIPT="$(realpath "$0")"
    cd "$(dirname "$SCRIPT")" || exit 1
    shopt -s nullglob
    mkdir -p log/output log/error log/tasks
    TASK_LIST="$PWD/log/tasks/finetune_$(date +%Y%m%d-%H%M%S).txt"
    : > "$TASK_LIST"
    for tpl in "$@"; do
        n=0
        [[ $tpl == /* ]] && pattern=$tpl || pattern="$CKPT_ROOT/$tpl"   # absolute glob or relative to CKPT_ROOT
        for ckpt in $pattern/ckpt.best.pth.tar; do
            for obj in $OBJECTIVES; do for aug in $AUGMIX; do
                echo "$obj $aug $ckpt" >> "$TASK_LIST"
            done; done
            n=$((n + 1))
        done
        echo "[$n runs] $tpl"
    done
    N=$(wc -l < "$TASK_LIST")
    (( N )) || { echo "No checkpoints matched (CKPT_ROOT=$CKPT_ROOT)"; rm -f "$TASK_LIST"; exit 1; }
    echo "$N tasks, list: $TASK_LIST"
    awk '{n=split($3,p,"/"); printf "  %3d  %-8s augmix=%s %s\n", NR-1, $1, $2, p[n-1]}' "$TASK_LIST"
    [[ -n $DRY_RUN ]] && { rm -f "$TASK_LIST"; exit 0; }
    if [[ -n $LOCAL ]]; then   # already on a GPU node: run the tasks here, one after another
        for ((i = 0; i < N; i++)); do
            SLURM_ARRAY_TASK_ID=$i TASK_LIST="$TASK_LIST" bash "$SCRIPT" || echo "task $i failed"
        done
        exit 0
    fi
    sbatch --array=0-$((N - 1))${MAX_PARALLEL:+%$MAX_PARALLEL} --export=ALL,TASK_LIST="$TASK_LIST" "$SCRIPT"
    exit $?
fi

# ---------- task mode ----------
read -r obj aug ckpt < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASK_LIST")
echo "Task $SLURM_ARRAY_TASK_ID: objective=$obj augmix=$aug adapt=$ADAPT ckpt=$ckpt"
python train_fbmc_density.py \
    --dataset imdb_wiki \
    --adapt "$ADAPT" \
    --data_dir "$DATA_DIR" \
    --pretrained "$ckpt" \
    --objective "$obj" \
    $( [[ $aug == 0 ]] && echo --no_augmix ) \
    --select "$SELECT" \
    --epoch "$EPOCH" \
    --schedule $SCHEDULE \
    --lr_gamma "$LR_GAMMA" \
    --loss l1 \
    --balanced_metric \
    --optimizer adam \
    --lr "$LR" \
    --batch_size 256 \
    --workers 8 \
    --store_name finetune \
    $EXTRA
