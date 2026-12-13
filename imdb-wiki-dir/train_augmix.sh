#!/bin/bash
#SBATCH --job-name=IMDB_AUGMIX_retrain
#SBATCH --partition=gpu-h100,gpu,defq
#SBATCH --time=999:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --output=./log/output/%x_%A_%a.log
#SBATCH --error=./log/error/%x_%A_%a.log

# train_augmix.py (one stage: head + BN / backbone, reg loss + LAMBDA_FBMC * FBMC on AugMix-ed images) on pretrained
# checkpoints, one Slurm array task per (checkpoint, mode, tau, lambda, pca). Same submission logic as train.sh.
# MODES: bn = head + BN gamma / beta, backbone = head + whole backbone, none = head only (no FBMC, baseline).
# REG: bmc (Balanced MSE, default), sqrt_inv (sqrt-inverse weighted L1) or l1 (plain L1).
#
# Pass one or more glob templates for run-folder names under CKPT_ROOT (quote them!):
#   DRY_RUN=1 bash train_augmix.sh '...'        # only list matched runs/tasks, submit nothing
#   MAX_PARALLEL=4 bash train_augmix.sh '...'   # at most 4 tasks running at the same time
#   MODES="none bn" REG=sqrt_inv bash train_augmix.sh '...'
#   FBMC_TAU="0.05 0.1 0.2" LAMBDA_FBMC="1 100" FBMC_PCA="0 128" bash train_augmix.sh '...'   # lists: one task per combination
#   (FBMC_TAU, LAMBDA_FBMC, FBMC_PCA may all be lists; MODES=none runs once per checkpoint)
#   REINIT=0 EXTRA="--keep_head" bash train_augmix.sh '...'   # start from pretrained, keep its head (--keep_head needs REINIT=0)
#   REINIT=1 (default): head + BN gamma / beta (bn) or whole backbone (backbone) re-initialised before training
#
# Run directly on GPUs that are already allocated (no sbatch): add LOCAL=1, the tasks then run here one after another.
#   CUDA_VISIBLE_DEVICES=0 LOCAL=1 MODES=bn REG=bmc LAMBDA_FBMC=1.0 FBMC_TAU=0.2 FBMC_TAU_LEARN=1 FBMC_TAU_LR=2e-4 EPOCH=10 \
#       bash train_augmix.sh '<run folder glob>'
#   (keep it running after logout: prefix with nohup and append > log/augmix_local.log 2>&1 &)
# Do not put such a command (bash train_augmix.sh ...) uncommented in this file: it would call itself forever.
# Each matched folder must contain ckpt.best.pth.tar; results go into a subfolder of it.

CKPT_ROOT="${CKPT_ROOT:-/isilon/datalake/dma_research/scratch/damalab/Tools/ranksim-imbalanced-regression/imdb-wiki-dir/checkpoint}"  # a folder, no glob here
DATA_DIR="${DATA_DIR:-/isilon/datalake/dma_research/scratch/damalab/Tools/ranksim-imbalanced-regression/imdb-wiki-dir/data}"  # must contain imdb_wiki.csv and the images
MODES="${MODES:-bn}"                 # bn = head + BN gamma / beta, backbone = head + backbone, none = head only
RETRAIN_SPLIT="${RETRAIN_SPLIT:-train}"  # train / val / calib
FBMC_TAU="${FBMC_TAU:-0.1}"                # FBMC temperature(s), relative to the mean teacher distance; several = one task each, e.g. "0.05 0.1 0.2"
REINIT="${REINIT:-1}"                       # 1: re-initialise all trainable params (head + BN gamma / beta or backbone), 0: start from pretrained
FBMC_TAU_LEARN="${FBMC_TAU_LEARN:-1}"       # 1: tau is learned (initialised to FBMC_TAU), 0: fixed
FBMC_TAU_LR="${FBMC_TAU_LR:-2e-4}"         # lr of the learnable tau
FBMC_DIST="${FBMC_DIST:-l2}"               # FBMC distance: l2 (squared Euclidean) / l1
FBMC_PCA="${FBMC_PCA:-0}"                  # > 0: FBMC on the top-K principal components (cached per checkpoint); several = one task each, e.g. "0 64 128"
REG_INPUT="${REG_INPUT:-augmix}"           # reg loss on augmix / clean training images
REG="${REG:-bmc}"                          # bmc / sqrt_inv / l1
LAMBDA_FBMC="${LAMBDA_FBMC:-1.0}"          # weight(s) of the FBMC loss; several = one task each, e.g. "1 10 100"
EPOCH="${EPOCH:-10}"                       # epochs (one stage)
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
                taus=$FBMC_TAU; lams=$LAMBDA_FBMC; pcas=$FBMC_PCA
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
    echo "$N tasks (modes: $MODES, taus: $FBMC_TAU, lambdas: $LAMBDA_FBMC, pca: $FBMC_PCA), list: $TASK_LIST"
    awk '{n=split($5,p,"/"); printf "  %3d  %-8s tau=%-6s lambda=%-6s pca=%-4s %s\n", NR-1, $1, $2, $3, $4, p[n-1]}' "$TASK_LIST"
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

# ---------- task mode: one (mode, tau, lambda, pca, checkpoint) per array task ----------
read -r mode tau lam pca ckpt < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASK_LIST")
echo "Task $SLURM_ARRAY_TASK_ID: mode=$mode tau=$tau lambda=$lam pca=$pca ckpt=$ckpt"
case "$REG" in
    bmc)      REG_ARGS="--bmse --imp bmc --reweight none" ;;
    sqrt_inv) REG_ARGS="--reweight sqrt_inv" ;;
    l1)       REG_ARGS="--reweight none" ;;
    *) echo "unknown REG=$REG (bmc / sqrt_inv / l1)"; exit 1 ;;
esac
python train_augmix.py \
    --dataset imdb_wiki \
    --data_dir "$DATA_DIR" \
    --pretrained "$ckpt" \
    --retrain fc \
    --adapt "$mode" \
    --lambda_fbmc "$lam" \
    --fbmc_tau "$tau" \
    --fbmc_tau_relative \
    $( [[ $REINIT == 1 ]] && echo "--reinit_trainable" ) \
    $( [[ $FBMC_TAU_LEARN == 1 ]] && echo "--fbmc_tau_learnable --fbmc_tau_lr $FBMC_TAU_LR" ) \
    --fbmc_dist "$FBMC_DIST" \
    --fbmc_pca "$pca" \
    --reg_input "$REG_INPUT" \
    --retrain_split "$RETRAIN_SPLIT" \
    --balance "$BALANCE" \
    --loss l1 \
    $REG_ARGS \
    --balanced_metric \
    --optimizer adam \
    --lr 0.0001 \
    --epoch "$EPOCH" \
    --batch_size 256 \
    --workers 8 \
    --store_name augmix2 \
    $EXTRA
