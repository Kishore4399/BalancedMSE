#!/bin/bash
#SBATCH --job-name=FOMO_FBMC_CENTER
#SBATCH --partition=gpu-h100,gpu,defq
#SBATCH --time=999:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --output=./log/output/%x_%A_%a.log
#SBATCH --error=./log/error/%x_%A_%a.log

# train_fbmc_center.py on pretrained checkpoints, one Slurm array task per (checkpoint, mode, split, negatives). Same
# submission logic as train_augmix_2stage.sh. FBMC with label-centre targets: every AugMix-ed training image is pulled
# towards the pre-computed feature centre of its age (mean teacher feature of the clean training images of that age,
# cached next to the checkpoint as fbmc_bin_centers_<dataset>.pt) instead of the teacher feature of the same image; no
# teacher forward pass during training. FBMC_NEGATIVES: batch (default, BMC: the centres of the labels of the batch) /
# all (the centres of all training ages once each); several = one task each. The pretrained head stays frozen. At
# most MAX_STEPS steps, val evaluation + model selection (bMAE) every EVAL_EVERY steps, early stopping after PATIENCE
# evaluations without improvement; tau learned as log tau (FBMC_TAU initial value, FBMC_TAU_LR its lr).
#
# Pass one or more glob templates for run-folder names under CKPT_ROOT (quote them!):
#   bash train_fbmc_center.sh 'fomo300k_resnet18_3d_adam_l1_0.00025_64_2026*'
# A template may also be an absolute path glob, e.g. '/path/to/checkpoint/fomo300k_resnet18_3d_*'
#   DRY_RUN=1 bash train_fbmc_center.sh '...'        # only list matched runs/tasks, submit nothing
#   MAX_PARALLEL=4 bash train_fbmc_center.sh '...'   # at most 4 tasks running at the same time
#   MODES="bn backbone" bash train_fbmc_center.sh '...'        # what is adapted
#   RETRAIN_SPLIT="train calib" bash train_fbmc_center.sh '...'  # one task per split; calib / val: no AugMix
#   FBMC_NEGATIVES="batch all" bash train_fbmc_center.sh '...'  # one task per denominator
#   EXTRA="--fbmc_dist l1" bash train_fbmc_center.sh '...'     # any further train_fbmc_center.py options
#
# Run directly on GPUs that are already allocated (no sbatch): add LOCAL=1, the tasks then run here one after another.
#   CUDA_VISIBLE_DEVICES=0 LOCAL=1 FBMC_TAU=0.1 FBMC_TAU_LR=1e-5 \
#       bash train_fbmc_center.sh 'fomo300k_resnet18_3d_sqrt_inv_reg100.0_il2.0_adam_l1_0.00025_64_2026*' \
#                      'fomo300k_resnet18_3d_adam_l1_0.00025_64_2026*'
#   (keep it running after logout: prefix with nohup and append > log/train_fbmc_center_local.log 2>&1 &)
# Do not put such a command (bash train_fbmc_center.sh ...) uncommented in this file: it would call itself forever.
# Each matched folder must contain ckpt.best.pth.tar; results go into a subfolder of it.
# 3D AugMix: op set --aug_ops (default mri; mri_safe leaves out blur / anisotropy), e.g. EXTRA="--aug_ops mri_safe".

CKPT_ROOT="${CKPT_ROOT:-/isilon/datalake/dma_research/scratch/damalab/Tools/ranksim-imbalanced-regression/fomo300k-dir/checkpoint}"  # a folder, no glob here
DATA_DIR="${DATA_DIR:-/isilon/datalake/dma_research/scratch/damalab/Data/Shihua/FOMO300K/npy_96x96x96}"  # preprocessed .npy cache
CSV_PATH="${CSV_PATH:-./data/fomo300k.csv}"   # split CSV (the data_split.csv of a --calib_frac pretraining run wins)
BATCH_SIZE="${BATCH_SIZE:-64}"             # 3D volumes: 64 per batch (as the pretraining)
MODES="${MODES:-bn}"                 # bn = BN gamma / beta, backbone = whole backbone (the head is always frozen)
RETRAIN_SPLIT="${RETRAIN_SPLIT:-train}"  # training split(s): train (AugMix) / val / calib (no AugMix); targets always the train-set age centres; several = one task each
MAX_STEPS="${MAX_STEPS:-10000}"            # maximum training steps
EVAL_EVERY="${EVAL_EVERY:-50}"             # val evaluation + model selection every N steps
PATIENCE="${PATIENCE:-10}"                 # early stopping: stop after PATIENCE evaluations without val bMAE improvement (0: off)
LR="${LR:-0.001}"                         # lr of the adapted parameters (BN gamma / beta or backbone)
FBMC_TAU="${FBMC_TAU:-0.1}"                # FBMC temperature (initial value), relative to the mean distance between age centres
FBMC_TAU_LR="${FBMC_TAU_LR:-1e-5}"         # lr of the learnable log tau (tau = exp(log tau))
FIX_FBMC_TAU="${FIX_FBMC_TAU:-0}"          # 1: tau fixed at FBMC_TAU
FBMC_DIST="${FBMC_DIST:-l2}"               # FBMC distance: l2 (squared Euclidean) / l1
FBMC_NEGATIVES="${FBMC_NEGATIVES:-batch}"  # denominator: batch (BMC, label centres of the batch) / all (all age centres); several = one task each
EXTRA="${EXTRA:-}"

# ---------- submit mode: find runs, write task list, submit an array job ----------
if [[ -z $SLURM_ARRAY_TASK_ID ]]; then
    (( $# )) || { echo "usage: bash train_fbmc_center.sh '<run folder glob>' [...]"; exit 1; }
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
            for mode in $MODES; do for split in $RETRAIN_SPLIT; do for neg in $FBMC_NEGATIVES; do
                echo "$mode $split $neg $ckpt" >> "$TASK_LIST"
            done; done; done
            n=$((n + 1))
        done
        echo "[$n runs] $tpl"
    done
    N=$(wc -l < "$TASK_LIST")
    (( N )) || { echo "No checkpoints matched (CKPT_ROOT=$CKPT_ROOT)"; rm -f "$TASK_LIST"; exit 1; }
    echo "$N tasks (modes: $MODES, splits: $RETRAIN_SPLIT, negatives: $FBMC_NEGATIVES), list: $TASK_LIST"
    awk '{n=split($4,p,"/"); printf "  %3d  %-8s split=%-5s neg=%-5s %s\n", NR-1, $1, $2, $3, p[n-1]}' "$TASK_LIST"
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

# ---------- task mode: one (mode, split, negatives, checkpoint) per array task ----------
read -r mode split neg ckpt < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASK_LIST")
echo "Task $SLURM_ARRAY_TASK_ID: mode=$mode split=$split negatives=$neg ckpt=$ckpt"
python train_fbmc_center.py \
    --dataset fomo300k \
    --data_dir "$DATA_DIR" \
    --csv_path "$CSV_PATH" \
    --pretrained "$ckpt" \
    --adapt "$mode" \
    --max_steps "$MAX_STEPS" \
    --eval_every "$EVAL_EVERY" \
    --patience "$PATIENCE" \
    --fbmc_tau "$FBMC_TAU" \
    --fbmc_tau_relative \
    --fbmc_tau_lr "$FBMC_TAU_LR" \
    $( [[ $FIX_FBMC_TAU == 1 ]] && echo --fix_fbmc_tau ) \
    --fbmc_dist "$FBMC_DIST" \
    --fbmc_negatives "$neg" \
    --retrain_split "$split" \
    --loss l1 \
    --balanced_metric \
    --optimizer sgd \
    --lr "$LR" \
    --batch_size "$BATCH_SIZE" \
    --workers 16 \
    --amp \
    --store_name fbmccenter \
    $EXTRA
