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

# train_augmix.py on pretrained checkpoints, one Slurm array task per (checkpoint, mode, tau, pca). Same submission logic as
# train.sh. Stage 1: adapt BN gamma / beta (mode bn) or the whole backbone (mode backbone) with the feature-level BMC
# loss (FBMC) on AugMix-ed images; mode none skips it. Stage 2: train.py --retrain fc (head only, reg loss).
#
# Pass one or more glob templates for run-folder names under CKPT_ROOT (quote them!):
#   bash train_augmix.sh 'agedb_resnet50_adam_l1_0.00025_64_2026*'
# A template may also be an absolute path glob, e.g. '/path/to/checkpoint/agedb_resnet50_adam_*'
#   DRY_RUN=1 bash train_augmix.sh '...'        # only list matched runs/tasks, submit nothing
#   MAX_PARALLEL=4 bash train_augmix.sh '...'   # at most 4 tasks running at the same time
#   MODES="none bn backbone" bash train_augmix.sh '...'   # stage 1 variants (none = plain RRT, the baseline)
#   FBMC_TAU="0.05 0.1 0.2" FBMC_PCA="0 128" bash train_augmix.sh '...'   # lists: one task per combination
#   EXTRA="--keep_head" bash train_augmix.sh '...'        # any further train_augmix.py options
#
# Run directly on GPUs that are already allocated (no sbatch): add LOCAL=1, the tasks then run here one after another.
#   CUDA_VISIBLE_DEVICES=0 LOCAL=1 MODES=bn ADAPT_EPOCH=10 FBMC_TAU=0.1 EPOCH=10 \
#       bash train_augmix.sh 'agedb_resnet50_sqrt_inv_reg100.0_il2.0_adam_l1_0.00025_64_2026*' \
#                            'agedb_resnet50_adam_l1_0.00025_64_2026*'
#   (keep it running after logout: prefix with nohup and append > log/augmix_local.log 2>&1 &)
# Do not put such a command (bash train_augmix.sh ...) uncommented in this file: it would call itself forever.
# Each matched folder must contain ckpt.best.pth.tar; results go into a subfolder of it.

#   CUDA_VISIBLE_DEVICES=0 LOCAL=1 MODES=bn ADAPT_EPOCH=10 FBMC_TAU=0.2 EPOCH=30 \
#       bash train_augmix.sh 'agedb_resnet50_sqrt_inv_reg100.0_il2.0_adam_l1_0.00025_64_2026*' 'agedb_resnet50_adam_l1_0.00025_64_2026*'

CKPT_ROOT="${CKPT_ROOT:-/isilon/datalake/dma_research/scratch/damalab/Tools/ranksim-imbalanced-regression/agedb-dir/checkpoint}"  # a folder, no glob here
DATA_DIR="${DATA_DIR:-/isilon/datalake/dma_research/scratch/damalab/Data/Shihua/82bd6-main}"  # must contain agedb.csv and AgeDB/
MODES="${MODES:-bn}"                 # stage 1: bn = BN gamma / beta, backbone = whole backbone, none = no adaptation
RETRAIN_SPLIT="${RETRAIN_SPLIT:-train}"  # train / val / calib
ADAPT_EPOCH="${ADAPT_EPOCH:-10}"           # stage 1 epochs
FBMC_TAU="${FBMC_TAU:-0.1}"                # FBMC temperature(s), relative to the mean teacher distance; several = one task each, e.g. "0.05 0.1 0.2"
FBMC_DIST="${FBMC_DIST:-l2}"               # FBMC distance: l2 (squared Euclidean) / l1
FBMC_PCA="${FBMC_PCA:-0}"                  # > 0: FBMC on the top-K principal components (cached per checkpoint); several = one task each, e.g. "0 64 128"
FC_INPUT="${FC_INPUT:-augmix}"             # stage 2 trains the head on augmix / clean training images
EPOCH="${EPOCH:-10}"                       # stage 2 epochs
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
            for mode in $MODES; do
                taus=$FBMC_TAU; lams=-; pcas=$FBMC_PCA
                if [[ $mode == none ]]; then   # no FBMC in mode none: tau / lambda / pca unused, one task
                    taus=${taus%% *}; lams=${lams%% *}; pcas=${pcas%% *}
                fi
                for tau in $taus; do for lam in $lams; do for pca in $pcas; do
                    echo "$mode $tau $lam $pca $ckpt" >> "$TASK_LIST"
                done; done; done
            done
            n=$((n + 1))
        done
        echo "[$n runs] $tpl"
    done
    N=$(wc -l < "$TASK_LIST")
    (( N )) || { echo "No checkpoints matched (CKPT_ROOT=$CKPT_ROOT)"; rm -f "$TASK_LIST"; exit 1; }
    echo "$N tasks (modes: $MODES, taus: $FBMC_TAU, pca: $FBMC_PCA), list: $TASK_LIST"
    awk '{n=split($5,p,"/"); printf "  %3d  %-8s tau=%-6s pca=%-4s %s\n", NR-1, $1, $2, $4, p[n-1]}' "$TASK_LIST"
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

# ---------- task mode: one (mode, tau, pca, checkpoint) per array task ----------
read -r mode tau lam pca ckpt < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASK_LIST")
echo "Task $SLURM_ARRAY_TASK_ID: mode=$mode tau=$tau pca=$pca ckpt=$ckpt"
python train_augmix.py \
    --dataset agedb \
    --data_dir "$DATA_DIR" \
    --pretrained "$ckpt" \
    --retrain fc \
    --adapt "$mode" \
    --adapt_epoch "$ADAPT_EPOCH" \
    --fbmc_tau "$tau" \
    --fbmc_tau_relative \
    --fbmc_dist "$FBMC_DIST" \
    --fbmc_pca "$pca" \
    --fc_input "$FC_INPUT" \
    --retrain_split "$RETRAIN_SPLIT" \
    --balance "$BALANCE" \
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
