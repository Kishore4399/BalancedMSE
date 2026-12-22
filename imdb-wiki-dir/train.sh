#!/bin/bash
#SBATCH --job-name=IMDB_BMSE_retrain
#SBATCH --partition=gpu-h100,gpu,gpu-mig,defq
#SBATCH --time=999:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --output=./log/output/%x_%A_%a.log
#SBATCH --error=./log/error/%x_%A_%a.log

# Retrain pretrained checkpoints with fc-only and BN+fc, one Slurm array task per (checkpoint, mode).
#
# Pass one or more glob templates for run-folder names under CKPT_ROOT (quote them!):
#   CUDA_VISIBLE_DEVICES=0 LOCAL=1 MODES=fc bash train.sh 'imdb_wiki_resnet50_adam_l1_0.001_256_2026-*' 'imdb_wiki_resnet50_lds_gau_5_2.0_fds_gau_5_2.0_0_1_0.9_adam_l1_0.001_256_2026*' 'imdb_wiki_resnet50_sqrt_inv_reg100.0_il2.0_adam_l1_0.001_256_2026*'
# A template may also be an absolute path glob, e.g. '/path/to/checkpoint/imdb_wiki_resnet50_adam_*'
#   DRY_RUN=1 bash train.sh '...'        # only list matched runs/tasks, submit nothing
#   MAX_PARALLEL=4 bash train.sh '...'   # at most 4 tasks running at the same time
#
# Run directly on GPUs that are already allocated (no sbatch): add LOCAL=1, the tasks then run here one after another.
#   CUDA_VISIBLE_DEVICES=0 LOCAL=1 MODES=fc bash train.sh 'imdb_wiki_resnet50_adam_l1_0.001_256_2026-*'
#   (keep it running after logout: prefix with nohup and append > log/train_local.log 2>&1 &)
# Do not put such a command (bash train.sh ...) uncommented in this file: it would call itself forever.
#   AUGMIX=1 MODES=fc bash train.sh '<FBMC run folder glob>'   # Balanced MSE head on top of FBMC, AugMix-ed inputs
# Each matched folder must contain ckpt.best.pth.tar; results go into a subfolder of it.
# bash train.sh 'imdb_wiki_resnet50_adam_l1_0.001_256_2026-*' 'imdb_wiki_resnet50_sqrt_inv_reg100.0_il2.0_adam_l1_0.001_256_2026*'
# CKPT_ROOT="/isilon/datalake/dma_research/scratch/damalab/Tools/ConR/imdb-wiki-dir/checkpoint" bash train.sh '_sqrt_inv_ConR_4.0_w=1.0_0.00025_64_2026*'

CKPT_ROOT="${CKPT_ROOT:-/isilon/datalake/dma_research/scratch/damalab/Tools/ranksim-imbalanced-regression/imdb-wiki-dir/checkpoint}"  # a folder, no glob here
DATA_DIR="${DATA_DIR:-/isilon/datalake/dma_research/scratch/damalab/Tools/ranksim-imbalanced-regression/imdb-wiki-dir/data}"
MODES="${MODES:-fc}"                  # fc = last layer only, bnfc = BN + last layer
RETRAIN_SPLIT="${RETRAIN_SPLIT:-train}"    # train / val / calib
BALANCE="${BALANCE:-none}"                 # none / sampler / subset (subset also needs --subset_per_bin)
AUGMIX="${AUGMIX:-0}"                      # 1: train on AugMix-ed images A(x) (e.g. head retraining on an FBMC checkpoint)

# ---------- submit mode: find runs, write task list, submit an array job ----------
if [[ -z $SLURM_ARRAY_TASK_ID ]]; then
    (( $# )) || { echo "usage: bash train.sh '<run folder glob>' [...]"; exit 1; }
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
            for mode in $MODES; do echo "$mode $ckpt" >> "$TASK_LIST"; done
            n=$((n + 1))
        done
        echo "[$n runs] $tpl"
    done
    N=$(wc -l < "$TASK_LIST")
    (( N )) || { echo "No checkpoints matched (CKPT_ROOT=$CKPT_ROOT)"; rm -f "$TASK_LIST"; exit 1; }
    echo "$N tasks (modes: $MODES), list: $TASK_LIST"
    awk '{n=split($2,p,"/"); printf "  %3d  %-5s %s\n", NR-1, $1, p[n-1]}' "$TASK_LIST"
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

# ---------- task mode: one (mode, checkpoint) per array task ----------
read -r mode ckpt < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASK_LIST")
echo "Task $SLURM_ARRAY_TASK_ID: mode=$mode ckpt=$ckpt"
# python train.py \
#     --dataset imdb_wiki \
#     --data_dir "$DATA_DIR" \
#     --pretrained "$ckpt" \
#     --retrain "$mode" \
#     --retrain_split "$RETRAIN_SPLIT" \
#     --balance "$BALANCE" \
#     $( [[ $AUGMIX == 1 ]] && echo --augmix ) \
#     --bmse \
#     --imp bni \
#     --init_noise_sigma 10.0 \
#     --sigma_lr 0.01 \
#     --optimizer adam \
#     --lr 0.0001 \
#     --epoch 30 \
#     --batch_size 256 \
#     --balanced_metric \
#     --workers 8 \
#     --store_name bmc_rrt


python train.py \
    --dataset imdb_wiki \
    --data_dir "$DATA_DIR" \
    --pretrained "$ckpt" \
    --retrain "$mode" \
    --retrain_split "$RETRAIN_SPLIT" \
    --balance "$BALANCE" \
    $( [[ $AUGMIX == 1 ]] && echo --augmix ) \
    --optimizer adam \
    --lr 0.0001 \
    --epoch 30 \
    --batch_size 256 \
    --balanced_metric \
    --workers 8

python train.py \
    --dataset imdb_wiki \
    --data_dir "$DATA_DIR" \
    --pretrained "$ckpt" \
    --retrain "$mode" \
    --retrain_split "$RETRAIN_SPLIT" \
    --balance "$BALANCE" \
    $( [[ $AUGMIX == 1 ]] && echo --augmix ) \
    --lds \
    --reweight sqrt_inv \
    --optimizer adam \
    --lr 0.0001 \
    --epoch 30 \
    --batch_size 256 \
    --balanced_metric \
    --workers 8