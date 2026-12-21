# FOMO300K-DIR (3D brain MRI age): head retraining and FBMC

Same scripts as `../agedb-dir` for the 3D T1w MRI brain-age benchmark of the RankSim repo
(`RankSim/fomo300k-dir`, branch `calib-split`), where the source models are pretrained (L1, SQINV+LDS+FDS,
SQINV+RankSim, ...). Everything here starts from those checkpoints.

| | |
|---|---|
| data | preprocessed `.npy` cache, 96³, z-scored brain, background 0 (`data/preprocess_fomo300k.py`), `--data_dir` |
| split | `data/fomo300k.csv` (`--csv_path`); a pretraining run made with `--calib_frac` saved its own split as `data_split.csv` in its run folder, which is then used automatically (also for FBMC runs inside it) |
| model | 3D ResNet-18 (`resnet.py`, from RankSim), 512-d feature, linear head |
| source augmentation | flip, shift ≤ 8 voxels, foreground intensity scale / offset (as the pretraining) |
| AugMix | 3D, acquisition-only ops (`augmix3d_ops.py`; `--aug_ops mri` default, `mri_safe` without blur / anisotropy; `--aug_rotate`) |
| shots | Many > 100, Medium 20–100, Few < 20 training scans per integer age |
| speed | `--amp` (bf16 on A100/H100), persistent workers, batch 64 |

## Scripts

| script | what | launcher |
|---|---|---|
| `train.py` | head retraining: RRT, RRT + SqrtInv, RRT + LDS, Balanced MSE (BNI); `--augmix` for a head on an FBMC backbone | `train.sh` (`METHODS="none sqinv lds bmse"`) |
| `train_augmix_2stage.py` | FBMC: BN γ/β adapted on AugMix-ed volumes towards the frozen teacher feature of the same volume, head frozen | `train_augmix_2stage.sh` |
| `train_fbmc_center.py` | FBMC with label-centre targets (mean teacher feature per training age), `FBMC_NEGATIVES` batch / all | `train_fbmc_center.sh` |
| `eval_head_swap.py` | FBMC backbone + Balanced MSE head, no training | — |

All launchers take glob templates of pretraining run folders under `CKPT_ROOT`
(`.../ranksim-imbalanced-regression/fomo300k-dir/checkpoint` by default), one Slurm array task per checkpoint
and option, `DRY_RUN=1` to only list the tasks, `LOCAL=1` to run on an allocated GPU without `sbatch`,
`EXTRA="..."` for further options. Results go into a subfolder of each pretraining run, with the same outputs as
AgeDB (`test_metrics_before/after.csv`, `test_metrics_compare.csv`, `{split}_before/after.csv`, ...).

```bash
DRY_RUN=1 bash train.sh 'fomo300k_resnet18_3d_*_2026*'                       # check what matches
METHODS="none sqinv lds bmse" bash train.sh 'fomo300k_resnet18_3d_*_2026*'    # head-retraining baselines
FBMC_TAU=0.1 FBMC_TAU_LR=1e-5 bash train_augmix_2stage.sh 'fomo300k_resnet18_3d_*_2026*'
FBMC_NEGATIVES="batch all" bash train_fbmc_center.sh 'fomo300k_resnet18_3d_*_2026*'
```

Before training, `train_augmix_2stage.py` saves `augmix_check.png` (pretrained model on clean vs AugMix-ed
volumes per age): check that the AugMix setting does not shift the predictions of some ages (blur / anisotropy can
make a brain look older; use `EXTRA="--aug_ops mri_safe"` then).

## Checks

```bash
python test_augmix3d.py                    # 3D AugMix on a synthetic phantom (numpy only)
python -m pytest test_fbmc.py -q           # FBMC losses (torch)
python visualize_augmix3d.py --csv ./data/fomo300k.csv --data_dir ${DATA_DIR} --n 2 --out augmix3d.png
```
