#!/bin/bash
#SBATCH --job-name=FOMO_head_retrain
#SBATCH --partition=gpu-h100,gpu,defq
#SBATCH --time=999:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --output=./log/output/%x_%A_%a.log
#SBATCH --error=./log/error/%x_%A_%a.log

# Head retraining (RRT family / Balanced MSE) of pretrained FOMO300K-DIR checkpoints (RankSim fomo300k-dir runs or
# FBMC runs inside them), one Slurm array task per (checkpoint, mode, method). The regressor is re-initialised and
# retrained with BN running statistics frozen; model selection by val bMAE every epoch.
# METHODS (several = one task each):
#   bmse   Balanced MSE, BNI (init noise sigma INIT_SIGMA, sigma lr SIGMA_LR)
#   none   RRT: plain L1, no re-weighting
#   sqinv  RRT + SqrtInv: L1 weighted by 1 / sqrt(n_y)
#   lds    RRT + LDS: L1 weighted by 1 / LDS-smoothed sqrt(n_y) (Gaussian, ks 5, sigma 2)
#
# Pass one or more glob templates for run-folder names under CKPT_ROOT (quote them!):
#   bash train.sh 'fomo300k_resnet18_3d_adam_l1_0.00025_64_2026*'
# A template may also be an absolute path glob, e.g. '/path/to/checkpoint/fomo300k_resnet18_3d_*'
#   DRY_RUN=1 bash train.sh '...'                 # only list matched runs/tasks, submit nothing
#   MAX_PARALLEL=4 bash train.sh '...'            # at most 4 tasks running at the same time
#   METHODS="none sqinv lds bmse" bash train.sh '...'   # the whole head-retraining table
#   AUGMIX=1 bash train.sh '<FBMC run folder glob>'     # Balanced MSE head on top of FBMC, AugMix-ed inputs
#   RETRAIN_SPLIT=val bash train.sh '...'         # val halved per age: one half retrains, the other selects
#   EXTRA="--aug_severity 2" bash train.sh '...'  # any further train.py options
# Run directly on GPUs that are already allocated (no sbatch): add LOCAL=1, the tasks then run here one after another.
# Each matched folder must contain ckpt.best.pth.tar; results go into a subfolder of it.

CKPT_ROOT="${CKPT_ROOT:-/isilon/datalake/dma_research/scratch/damalab/Tools/ranksim-imbalanced-regression/fomo300k-dir/checkpoint}"  # a folder, no glob here
DATA_DIR="${DATA_DIR:-/isilon/datalake/dma_research/scratch/damalab/Data/Shihua/FOMO300K/npy_96x96x96}"  # preprocessed .npy cache
CSV_PATH="${CSV_PATH:-./data/fomo300k.csv}"   # split CSV (the data_split.csv of a --calib_frac pretraining run wins)
MODES="${MODES:-fc}"                       # fc = last layer only, bnfc = BN + last layer
METHODS="${METHODS:-bmse}"                 # bmse / none / sqinv / lds (see above); several = one task each
RETRAIN_SPLIT="${RETRAIN_SPLIT:-train}"    # train / val / calib
BALANCE="${BALANCE:-none}"                 # none / sampler / subset (subset also needs --subset_per_bin)
AUGMIX="${AUGMIX:-0}"                      # 1: train on AugMix-ed volumes A(x) (e.g. head retraining on an FBMC checkpoint)
EPOCH="${EPOCH:-90}"
LR="${LR:-0.0001}"
BATCH_SIZE="${BATCH_SIZE:-64}"
INIT_SIGMA="${INIT_SIGMA:-10.0}"           # Balanced MSE: initial noise sigma
SIGMA_LR="${SIGMA_LR:-0.01}"               # Balanced MSE: lr of the noise sigma
EXTRA="${EXTRA:-}"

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
            for mode in $MODES; do for method in $METHODS; do echo "$mode $method $ckpt" >> "$TASK_LIST"; done; done
            n=$((n + 1))
        done
        echo "[$n runs] $tpl"
    done
    N=$(wc -l < "$TASK_LIST")
    (( N )) || { echo "No checkpoints matched (CKPT_ROOT=$CKPT_ROOT)"; rm -f "$TASK_LIST"; exit 1; }
    echo "$N tasks (modes: $MODES, methods: $METHODS, split: $RETRAIN_SPLIT), list: $TASK_LIST"
    awk '{n=split($3,p,"/"); printf "  %3d  %-5s %-6s %s\n", NR-1, $1, $2, p[n-1]}' "$TASK_LIST"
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

# ---------- task mode: one (mode, method, checkpoint) per array task ----------
read -r mode method ckpt < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASK_LIST")
echo "Task $SLURM_ARRAY_TASK_ID: mode=$mode method=$method ckpt=$ckpt"
case $method in
    bmse)  LOSS_ARGS="--bmse --imp bni --init_noise_sigma $INIT_SIGMA --sigma_lr $SIGMA_LR" ;;
    none)  LOSS_ARGS="" ;;
    sqinv) LOSS_ARGS="--reweight sqrt_inv" ;;
    lds)   LOSS_ARGS="--reweight sqrt_inv --lds --lds_kernel gaussian --lds_ks 5 --lds_sigma 2" ;;
    *)     echo "unknown method: $method"; exit 1 ;;
esac
python train.py \
    --dataset fomo300k \
    --data_dir "$DATA_DIR" \
    --csv_path "$CSV_PATH" \
    --pretrained "$ckpt" \
    --retrain "$mode" \
    --retrain_split "$RETRAIN_SPLIT" \
    --balance "$BALANCE" \
    $( [[ $AUGMIX == 1 ]] && echo --augmix ) \
    $LOSS_ARGS \
    --loss l1 \
    --optimizer adam \
    --lr "$LR" \
    --epoch "$EPOCH" \
    --batch_size "$BATCH_SIZE" \
    --balanced_metric \
    --workers 16 \
    --amp \
    --store_name "rrt-$method" \
    $EXTRA
