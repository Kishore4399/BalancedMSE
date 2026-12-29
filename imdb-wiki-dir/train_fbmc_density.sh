#!/bin/bash
#SBATCH --job-name=IMDB_FBMC_DENSITY
#SBATCH --partition=gpu-h100,gpu,gpu-mig
#SBATCH --time=999:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --output=./log/output/%x_%A_%a.log
#SBATCH --error=./log/error/%x_%A_%a.log

# train_fbmc_density.py on pretrained checkpoints, one Slurm array task per (checkpoint, objective, density, lambda, tau, smoothing, lr gamma).
#   LOCAL=1 LAMBDAS=0.1 SMOOTHS=2 AGE_RANGE="0 99" bash train_fbmc_density.sh 'imdb_wiki_resnet50_sqrt_inv_reg100.0_il2.0_adam_l1_0.001_256_2026*' 'imdb_wiki_resnet50_adam_l1_0.001_256_2026*'      # glob(s) of run folders under CKPT_ROOT, quoted
# LAMBDAS=0.1 SMOOTHS=2 AGE_RANGE="0 99" CKPT_ROOT="/isilon/datalake/dma_research/scratch/damalab/Tools/ConR/imdb-wiki-dir/checkpoint" bash train_fbmc_density.sh '_sqrt_inv_ConR_4.0_w=1.0_0.00025_64_2026-*' 
#   LAMBDAS="0.05 0.1 0.2" bash train_fbmc_density.sh '...'       # one task per lambda (keep it < 1)
#   SMOOTHS="0 2" bash train_fbmc_density.sh '...'                 # without / with LDS + FDS smoothing of n_y, mu_y
#   AGE_RANGE="0 99" SMOOTHS=2 bash train_fbmc_density.sh '...'    # FDS buckets + smoothing
#   REG_WEIGHTS="0.1 1" ADAPT=all bash train_fbmc_density.sh '...'  # + L1 on the labels, head trained too (this branch)
#   DENSITIES="none batch" bash train_fbmc_density.sh '...'        # ablations of the density term
#   OBJECTIVES="l1 sqrt_inv bmc" bash train_fbmc_density.sh '...'  # supervised controls, same trainable parameters
#   EXTRA="--no_augmix" bash train_fbmc_density.sh '...'           # any further train_fbmc_density.py options
#   DRY_RUN=1: only list the tasks; LOCAL=1: run here without sbatch; MAX_PARALLEL=4: at most 4 tasks at a time
# Which runs to start, in which order: ../README_density.md

CKPT_ROOT="${CKPT_ROOT:-/isilon/datalake/dma_research/scratch/damalab/Tools/ranksim-imbalanced-regression/imdb-wiki-dir/checkpoint}"  # a folder, no glob here
DATA_DIR="${DATA_DIR:-/isilon/datalake/dma_research/scratch/damalab/Tools/ranksim-imbalanced-regression/imdb-wiki-dir/data}"  # must contain imdb_wiki.csv and the images
OBJECTIVES="${OBJECTIVES:-fbmc}"   # fbmc / l1 / sqrt_inv / bmc; several = one task each
DENSITIES="${DENSITIES:-proto}"    # proto (the method) / batch / none (ablations; fbmc only); several = one task each
LAMBDAS="${LAMBDAS:-0.2}"          # weight(s) of the density term, < 1
TAUS="${TAUS:-1}"                  # bandwidth(s) relative to the mean squared feature distance (fixed: 1)
SMOOTHS="${SMOOTHS:-0}"            # sigma(s) of the LDS / FDS smoothing of n_y / mu_y (proto only), 0 = off
AGE_RANGE="${AGE_RANGE:-}"          # e.g. "0 99": ages outside share the first / last prototype (proto only), empty = off
SELECT="${SELECT:-val}"            # val: the epoch with the best val bMAE / last: the last epoch
EPOCH="${EPOCH:-30}"
SCHEDULE="${SCHEDULE:-60 80}"        # epochs at which the lr is multiplied by LR_GAMMAS
LR_GAMMAS="${LR_GAMMAS:-0.1}"      # e.g. "0.1 0.5"; several = one task each
REG_WEIGHTS="${REG_WEIGHTS:-1}"    # weight(s) of the L1 term on the labels (fbmc only), 0 = off; several = one task each
ADAPT="${ADAPT:-all}"              # all: backbone + head (the head learns from the L1 term); backbone: head frozen
LR="${LR:-1e-4}"
EXTRA="${EXTRA:-}"

# ---------- submit mode: find runs, write task list, submit an array job ----------
if [[ -z $SLURM_ARRAY_TASK_ID ]]; then
    (( $# )) || { echo "usage: bash train_fbmc_density.sh '<run folder glob>' [...]"; exit 1; }
    SCRIPT="$(realpath "$0")"
    cd "$(dirname "$SCRIPT")" || exit 1
    shopt -s nullglob
    mkdir -p log/output log/error log/tasks
    TASK_LIST="$PWD/log/tasks/tasks_$(date +%Y%m%d-%H%M%S).txt"
    : > "$TASK_LIST"
    for tpl in "$@"; do
        n=0
        [[ $tpl == /* ]] && pattern=$tpl || pattern="$CKPT_ROOT/$tpl"   # absolute glob or relative to CKPT_ROOT
        for ckpt in $pattern/ckpt.best.pth.tar; do
            for gam in $LR_GAMMAS; do for obj in $OBJECTIVES; do
                if [[ $obj != fbmc ]]; then echo "$obj - - - - $gam - $ckpt" >> "$TASK_LIST"; continue; fi
                for dens in $DENSITIES; do for lam in $LAMBDAS; do for tau in $TAUS; do for sm in $SMOOTHS; do
                for reg in $REG_WEIGHTS; do
                    echo "$obj $dens $lam $tau $sm $gam $reg $ckpt" >> "$TASK_LIST"
                done; done; done; done; done
            done; done
            n=$((n + 1))
        done
        echo "[$n runs] $tpl"
    done
    N=$(wc -l < "$TASK_LIST")
    (( N )) || { echo "No checkpoints matched (CKPT_ROOT=$CKPT_ROOT)"; rm -f "$TASK_LIST"; exit 1; }
    echo "$N tasks, list: $TASK_LIST"
    awk '{n=split($8,p,"/"); printf "  %3d  %-8s density=%-5s lambda=%-4s tau=%-5s smooth=%-3s gamma=%-4s reg=%-4s %s\n", NR-1, $1, $2, $3, $4, $5, $6, $7, p[n-1]}' "$TASK_LIST"
    [[ -n $DRY_RUN ]] && { rm -f "$TASK_LIST"; exit 0; }
    if [[ -n $LOCAL ]]; then   # already on a GPU node (srun / salloc / workstation): run the tasks here, one after another
        for ((i = 0; i < N; i++)); do
            SLURM_ARRAY_TASK_ID=$i TASK_LIST="$TASK_LIST" bash "$SCRIPT" || echo "task $i failed"
        done
        exit 0
    fi
    sbatch --array=0-$((N - 1))${MAX_PARALLEL:+%$MAX_PARALLEL} --export=ALL,TASK_LIST="$TASK_LIST" "$SCRIPT"
    exit $?
fi

# ---------- task mode ----------
read -r obj dens lam tau sm gam reg ckpt < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASK_LIST")
echo "Task $SLURM_ARRAY_TASK_ID: objective=$obj density=$dens lambda=$lam tau=$tau smooth=$sm gamma=$gam reg=$reg adapt=$ADAPT ckpt=$ckpt"
python train_fbmc_density.py \
    --dataset imdb_wiki \
    --adapt "$ADAPT" \
    --data_dir "$DATA_DIR" \
    --pretrained "$ckpt" \
    --objective "$obj" \
    $( [[ $obj == fbmc ]] && echo --density "$dens" --fbmc_lambda "$lam" --fbmc_tau "$tau" --smooth_sigma "$sm" --reg_weight "$reg" ${AGE_RANGE:+--age_range $AGE_RANGE} ) \
    --select "$SELECT" \
    --epoch "$EPOCH" \
    --schedule $SCHEDULE \
    --lr_gamma "$gam" \
    --loss l1 \
    --balanced_metric \
    --optimizer adam \
    --lr "$LR" \
    --batch_size 256 \
    --workers 8 \
    --store_name densityAll \
    $EXTRA
