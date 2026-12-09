#!/bin/bash
#SBATCH --job-name=AGEDB_AUGMIX_retrain
#SBATCH --partition=gpu-h100,gpu,defq
#SBATCH --time=999:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --output=./log/output/%x_%A_%a.log
#SBATCH --error=./log/error/%x_%A_%a.log

# AugMix retraining (train_augmix.py: reg loss on AugMix-ed images + lambda_rel * relational loss) of pretrained
# checkpoints, one Slurm array task per (checkpoint, mode). Same submission logic as train.sh.
#
# Pass one or more glob templates for run-folder names under CKPT_ROOT (quote them!):
#   bash train_augmix.sh 'agedb_resnet50_adam_l1_0.00025_64_2026*'
# A template may also be an absolute path glob, e.g. '/path/to/checkpoint/agedb_resnet50_adam_*'
#   DRY_RUN=1 bash train_augmix.sh '...'        # only list matched runs/tasks, submit nothing
#   MAX_PARALLEL=4 bash train_augmix.sh '...'   # at most 4 tasks running at the same time
#   LAMBDA_REL=0 bash train_augmix.sh '...'     # reg loss on AugMix-ed images only (baseline)
#   EXTRA="--keep_head" bash train_augmix.sh '...'   # any further train_augmix.py options
#   EXTRA="--rel_loss fbmc --rel_tau_relative" bash train_augmix.sh '...'   # feature-level BMC loss as relational loss
#   FBMC on the SQINV+RankSim checkpoint, BN + head, 30 epochs (one task per matched run and mode):
#   MODES=bnfc LAMBDA_REL=1.0 REL_TAU=0.1 EPOCH=30 EXTRA="--rel_loss fbmc --rel_tau_relative" \
#       bash train_augmix.sh 'agedb_resnet50_sqrt_inv_reg100.0_il2.0_adam_l1_0.00025_64_2026-11-18-18:38:06*'
#
# Run directly on GPUs that are already allocated (no sbatch): add LOCAL=1, the tasks then run here one after another.
#   CUDA_VISIBLE_DEVICES=0 LOCAL=1 MODES=bnfc LAMBDA_REL=1.0 REL_TAU=0.1 EPOCH=30 \
#       EXTRA="--rel_loss fbmc --rel_tau_relative" \
#       bash train_augmix.sh 'agedb_resnet50_sqrt_inv_reg100.0_il2.0_adam_l1_0.00025_64_2026-11-18-18:38:06*'
#   (keep it running after logout: prefix with nohup and append > log/augmix_local.log 2>&1 &)
# Each matched folder must contain ckpt.best.pth.tar; results go into a subfolder of it.

MODES=bnfc LAMBDA_REL=100.0 REL_TAU=0.2 EPOCH=30 \
      EXTRA="--rel_loss fbmc --rel_tau_relative" \
      bash train_augmix.sh 'agedb_resnet50_sqrt_inv_reg100.0_il2.0_adam_l1_0.00025_64_2026*' 'agedb_resnet50_adam_l1_0.00025_64_2026*'

CKPT_ROOT="${CKPT_ROOT:-/isilon/datalake/dma_research/scratch/damalab/Tools/ranksim-imbalanced-regression/agedb-dir/checkpoint}"  # a folder, no glob here
DATA_DIR="${DATA_DIR:-/isilon/datalake/dma_research/scratch/damalab/Data/Shihua/82bd6-main}"  # must contain agedb.csv and AgeDB/
MODES="${MODES:-bnfc}"               # bnfc = BN + head, all = every parameter, fc = two stages: bnfc, then head only with the reg loss (EXTRA="--fc_epoch N")
RETRAIN_SPLIT="${RETRAIN_SPLIT:-train}"  # train / val / calib
LAMBDA_REL="${LAMBDA_REL:-1.0}"            # weight of the relational loss
REL_TAU="${REL_TAU:-0.1}"                  # relational loss temperature
EPOCH="${EPOCH:-10}"
EXTRA="${EXTRA:-}"
BALANCE="${BALANCE:-none}"                 # none / sampler / subset (subset also needs --subset_per_bin)

# ---------- submit mode: find runs, write task list, submit an array job ----------
if [[ -z $SLURM_ARRAY_TASK_ID ]]; then
    (( $# )) || { echo "usage: bash train_augmix.sh '<run folder glob>' [...]"; exit 1; }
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
python train_augmix.py \
    --dataset agedb \
    --data_dir "$DATA_DIR" \
    --pretrained "$ckpt" \
    --retrain "$mode" \
    --retrain_split "$RETRAIN_SPLIT" \
    --balance "$BALANCE" \
    --loss l1 \
    --balanced_metric \
    --reweight none \
    --lambda_rel "$LAMBDA_REL" \
    --rel_tau "$REL_TAU" \
    --optimizer adam \
    --lr 0.0001 \
    --epoch "$EPOCH" \
    --batch_size 256 \
    --workers 8 \
    --store_name augmix_rrt \
    $EXTRA
