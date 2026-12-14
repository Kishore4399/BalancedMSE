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

# train_augmix_2stage.py on pretrained checkpoints, one Slurm array task per (checkpoint, mode). Same submission logic as
# train.sh. Stage 1: adapt BN gamma / beta (mode bn) or the whole backbone (mode backbone) with the feature-level BMC
# loss (FBMC) on AugMix-ed images, ADAPT_STEPS steps, val + model selection every EVAL_EVERY steps; mode none skips
# it. Stage 2: train.py --retrain fc: the re-initialised head alone, Balanced MSE (BMC) on the AugMix-ed images, EPOCH
# epochs, val + model selection per epoch. Uniformly random minibatches; FBMC uses the squared L2 (FBMC_DIST=l2) or
# the L1 (FBMC_DIST=l1) distance and its tau is learned (FBMC_TAU = initial value, FBMC_TAU_LR its lr; FIX_FBMC_TAU=1 keeps it fixed).
#
# Pass one or more glob templates for run-folder names under CKPT_ROOT (quote them!):
#   bash train_augmix_2stage.sh 'agedb_resnet50_adam_l1_0.00025_64_2026*'
# A template may also be an absolute path glob, e.g. '/path/to/checkpoint/agedb_resnet50_adam_*'
#   DRY_RUN=1 bash train_augmix_2stage.sh '...'        # only list matched runs/tasks, submit nothing
#   MAX_PARALLEL=4 bash train_augmix_2stage.sh '...'   # at most 4 tasks running at the same time
#   MODES="none bn backbone" bash train_augmix_2stage.sh '...'   # stage 1 variants (none = plain RRT, the baseline)
#   EXTRA="--fbmc_pca 128" bash train_augmix_2stage.sh '...'     # any further train_augmix_2stage.py options
#
# Run directly on GPUs that are already allocated (no sbatch): add LOCAL=1, the tasks then run here one after another.
#   CUDA_VISIBLE_DEVICES=0 LOCAL=1 MODES=bn ADAPT_STEPS=2000 EVAL_EVERY=50 FBMC_TAU=0.1 EPOCH=30 \
#       bash train_augmix_2stage.sh 'agedb_resnet50_sqrt_inv_reg100.0_il2.0_adam_l1_0.00025_64_2026*' \
#                            'agedb_resnet50_adam_l1_0.00025_64_2026*'
#   (keep it running after logout: prefix with nohup and append > log/augmix_local.log 2>&1 &)
# Do not put such a command (bash train_augmix_2stage.sh ...) uncommented in this file: it would call itself forever.
# Each matched folder must contain ckpt.best.pth.tar; results go into a subfolder of it.

#   CUDA_VISIBLE_DEVICES=0 LOCAL=1 MODES=bn FBMC_TAU=0.2 EPOCH=30 ADAPT_STEPS=1000 \
#       bash train_augmix_2stage.sh 'agedb_resnet50_sqrt_inv_reg100.0_il2.0_adam_l1_0.00025_64_2026*' 'agedb_resnet50_adam_l1_0.00025_64_2026*'

CKPT_ROOT="${CKPT_ROOT:-/isilon/datalake/dma_research/scratch/damalab/Tools/ranksim-imbalanced-regression/agedb-dir/checkpoint}"  # a folder, no glob here
DATA_DIR="${DATA_DIR:-/isilon/datalake/dma_research/scratch/damalab/Data/Shihua/82bd6-main}"  # must contain agedb.csv and AgeDB/
MODES="${MODES:-bn}"                 # stage 1: bn = BN gamma / beta, backbone = whole backbone, none = no adaptation
RETRAIN_SPLIT="${RETRAIN_SPLIT:-train}"  # train / val / calib
ADAPT_STEPS="${ADAPT_STEPS:-2000}"         # stage 1 training steps
EVAL_EVERY="${EVAL_EVERY:-50}"             # stage 1: val evaluation + model selection every N steps
FBMC_TAU="${FBMC_TAU:-0.1}"                # FBMC temperature (initial value), relative to the mean squared teacher distance
FBMC_TAU_LR="${FBMC_TAU_LR:-2e-4}"         # lr of the learnable tau
FIX_FBMC_TAU="${FIX_FBMC_TAU:-0}"          # 1: tau fixed at FBMC_TAU
FBMC_DIST="${FBMC_DIST:-l2}"               # FBMC distance: l2 (squared Euclidean) / l1
FBMC_PCA="${FBMC_PCA:-0}"                  # > 0: FBMC on the top-K principal components (cached per checkpoint)
EPOCH="${EPOCH:-30}"                       # stage 2 epochs (val + model selection per epoch)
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
            for mode in $MODES; do echo "$mode $ckpt" >> "$TASK_LIST"; done
            n=$((n + 1))
        done
        echo "[$n runs] $tpl"
    done
    N=$(wc -l < "$TASK_LIST")
    (( N )) || { echo "No checkpoints matched (CKPT_ROOT=$CKPT_ROOT)"; rm -f "$TASK_LIST"; exit 1; }
    echo "$N tasks (modes: $MODES), list: $TASK_LIST"
    awk '{n=split($2,p,"/"); printf "  %3d  %-8s %s\n", NR-1, $1, p[n-1]}' "$TASK_LIST"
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
python train_augmix_2stage.py \
    --dataset agedb \
    --data_dir "$DATA_DIR" \
    --pretrained "$ckpt" \
    --retrain fc \
    --adapt "$mode" \
    --adapt_steps "$ADAPT_STEPS" \
    --eval_every "$EVAL_EVERY" \
    --fbmc_tau "$FBMC_TAU" \
    --fbmc_tau_relative \
    --fbmc_tau_lr "$FBMC_TAU_LR" \
    $( [[ $FIX_FBMC_TAU == 1 ]] && echo --fix_fbmc_tau ) \
    --fbmc_dist "$FBMC_DIST" \
    --fbmc_pca "$FBMC_PCA" \
    --retrain_split "$RETRAIN_SPLIT" \
    --loss l1 \
    --bmse \
    --imp bmc \
    --balanced_metric \
    --reweight none \
    --optimizer adam \
    --lr 0.0001 \
    --epoch "$EPOCH" \
    --batch_size 256 \
    --workers 8 \
    --store_name augmix_rrt \
    $EXTRA
