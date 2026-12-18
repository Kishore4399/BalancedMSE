#!/bin/bash
#SBATCH --job-name=AGEDB_AUGMIX_2stage
#SBATCH --partition=gpu-h100,gpu,defq
#SBATCH --time=999:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --output=./log/output/%x_%A_%a.log
#SBATCH --error=./log/error/%x_%A_%a.log

# train_augmix_2stage.py on pretrained checkpoints, one Slurm array task per (checkpoint, mode, split). Same submission logic as
# train.sh. Adapt BN gamma / beta (mode bn) or the whole backbone (mode backbone) with the feature-level BMC loss
# (FBMC) on AugMix-ed images; the pretrained head is kept frozen (no head retraining any more). At most MAX_STEPS
# steps, val evaluation + model selection (bMAE) every EVAL_EVERY steps, early stopping after PATIENCE evaluations
# without improvement. Uniformly random minibatches; FBMC uses the squared L2 (FBMC_DIST=l2) or the L1 (FBMC_DIST=l1)
# distance and its tau is learned as log tau (FBMC_TAU = initial value, FBMC_TAU_LR its lr; FIX_FBMC_TAU=1 keeps it fixed).
#
# Pass one or more glob templates for run-folder names under CKPT_ROOT (quote them!):
#   bash train_augmix_2stage.sh 'agedb_resnet50_adam_l1_0.00025_64_2026*'
# A template may also be an absolute path glob, e.g. '/path/to/checkpoint/agedb_resnet50_adam_*'
#   DRY_RUN=1 bash train_augmix_2stage.sh '...'        # only list matched runs/tasks, submit nothing
#   MAX_PARALLEL=4 bash train_augmix_2stage.sh '...'   # at most 4 tasks running at the same time
#   MODES="bn backbone" bash train_augmix_2stage.sh '...'        # what is adapted
#   RETRAIN_SPLIT="train calib" bash train_augmix_2stage.sh '...'  # one task per split; calib / val: no AugMix, bin-centre targets
#   FBMC_HEAD_LAMBDA="0 1 4" bash train_augmix_2stage.sh '...'  # one task per head weighting lambda of the distance
#   EXTRA="--fbmc_dist l1" bash train_augmix_2stage.sh '...'     # any further train_augmix_2stage.py options
#
# Run directly on GPUs that are already allocated (no sbatch): add LOCAL=1, the tasks then run here one after another.
#   CUDA_VISIBLE_DEVICES=0 LOCAL=1 MODES=bn MAX_STEPS=10000 EVAL_EVERY=50 PATIENCE=10 FBMC_TAU=0.2 FBMC_TAU_LR=1e-5 EXTRA="--aug_severity 2" \
#       bash train_augmix_2stage.sh 'agedb_resnet50_sqrt_inv_reg100.0_il2.0_adam_l1_0.00025_64_2026*' \
#                            'agedb_resnet50_adam_l1_0.00025_64_2026*'
#   (keep it running after logout: prefix with nohup and append > log/augmix_local.log 2>&1 &)
# Do not put such a command (bash train_augmix_2stage.sh ...) uncommented in this file: it would call itself forever.
# Each matched folder must contain ckpt.best.pth.tar; results go into a subfolder of it.

#   CUDA_VISIBLE_DEVICES=0 LOCAL=1 MODES=bn MAX_STEPS=10000 EVAL_EVERY=50 PATIENCE=10 FBMC_TAU=0.2 \
#       bash train_augmix_2stage.sh 'agedb_resnet50_adam_l1_0.00025_64_2026*/agedb_resnet50_bmc_rrt_retrain_fc_train_bal-none_bni_10.0_0.01_balanced_metric_adam_l1_0.0001_256'

# MODES=bn MAX_STEPS=10000 EVAL_EVERY=50 PATIENCE=10 FBMC_TAU=0.2 FBMC_TAU_LR=1e-5 EXTRA="--aug_severity 1" CKPT_ROOT="/isilon/datalake/dma_research/scratch/damalab/Tools/ConR/agedb-dir/checkpoint" \
#       bash train_augmix_2stage.sh 'agedb_resnet50_sqrt_invConR_4.0_w=1.0_adam_l1_0.00025_64_2026*'


CKPT_ROOT="${CKPT_ROOT:-/isilon/datalake/dma_research/scratch/damalab/Tools/ranksim-imbalanced-regression/agedb-dir/checkpoint}"  # a folder, no glob here
DATA_DIR="${DATA_DIR:-/isilon/datalake/dma_research/scratch/damalab/Data/Shihua/82bd6-main}"  # must contain agedb.csv and AgeDB/
MODES="${MODES:-bn}"                 # bn = BN gamma / beta, backbone = whole backbone (the head is always frozen)
RETRAIN_SPLIT="${RETRAIN_SPLIT:-train}"  # training split(s): train (AugMix, teacher targets) / val / calib (no AugMix, train-set bin-centre targets); several = one task each
MAX_STEPS="${MAX_STEPS:-10000}"            # maximum training steps
EVAL_EVERY="${EVAL_EVERY:-50}"             # val evaluation + model selection every N steps
PATIENCE="${PATIENCE:-10}"                 # early stopping: stop after PATIENCE evaluations without val bMAE improvement (0: off)
LR="${LR:-0.001}"                         # lr of the adapted parameters (BN gamma / beta or backbone)
FBMC_TAU="${FBMC_TAU:-0.1}"                # FBMC temperature (initial value), relative to the mean squared teacher distance
FBMC_TAU_LR="${FBMC_TAU_LR:-2e-4}"         # lr of the learnable log tau (tau = exp(log tau))
FIX_FBMC_TAU="${FIX_FBMC_TAU:-0}"          # 1: tau fixed at FBMC_TAU
FBMC_DIST="${FBMC_DIST:-l2}"               # FBMC distance: l2 (squared Euclidean) / l1
FBMC_HEAD_LAMBDA="${FBMC_HEAD_LAMBDA:-0}"  # per-dimension weights 1 + lambda |w_k| / mean|w| of the squared L2 distance; several = one task each
EXTRA="${EXTRA:-}"

# ---------- submit mode: find runs, write task list, submit an array job ----------
if [[ -z $SLURM_ARRAY_TASK_ID ]]; then
    (( $# )) || { echo "usage: bash train_augmix_2stage.sh '<run folder glob>' [...]"; exit 1; }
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
            for mode in $MODES; do for split in $RETRAIN_SPLIT; do for lam in $FBMC_HEAD_LAMBDA; do
                echo "$mode $split $lam $ckpt" >> "$TASK_LIST"
            done; done; done
            n=$((n + 1))
        done
        echo "[$n runs] $tpl"
    done
    N=$(wc -l < "$TASK_LIST")
    (( N )) || { echo "No checkpoints matched (CKPT_ROOT=$CKPT_ROOT)"; rm -f "$TASK_LIST"; exit 1; }
    echo "$N tasks (modes: $MODES, splits: $RETRAIN_SPLIT, head lambda: $FBMC_HEAD_LAMBDA), list: $TASK_LIST"
    awk '{n=split($4,p,"/"); printf "  %3d  %-8s split=%-5s lambda=%-5s %s\n", NR-1, $1, $2, $3, p[n-1]}' "$TASK_LIST"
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

# ---------- task mode: one (mode, split, checkpoint) per array task ----------
read -r mode split lam ckpt < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASK_LIST")
echo "Task $SLURM_ARRAY_TASK_ID: mode=$mode split=$split head_lambda=$lam ckpt=$ckpt"
python train_augmix_2stage.py \
    --dataset agedb \
    --data_dir "$DATA_DIR" \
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
    --fbmc_head_lambda "$lam" \
    --retrain_split "$split" \
    --loss l1 \
    --balanced_metric \
    --optimizer sgd \
    --lr "$LR" \
    --batch_size 256 \
    --workers 8 \
    --store_name fbmc \
    $EXTRA
