# Density-corrected FBMC for deep imbalanced regression

Adaptation of a pretrained age regressor: the head stays frozen, the backbone is trained on AugMix-ed training images with

```
L_i = ||z_i^a - z_i^c||^2 + lambda * log sum_y n_y exp(-||z_i^a - mu_y||^2)
```

`z^a`: student feature of the augmented image, `z^c`: feature of the clean image from the frozen pretrained model,
`mu_y` / `n_y`: mean clean feature / number of the training images of age `y`. All features are divided by `sqrt(h)`,
`h` = mean squared distance between two training features. The only hyper-parameter is `lambda` (< 1).

## Layout

| folder | dataset | model |
|---|---|---|
| `agedb-dir` | AgeDB-DIR | ResNet-50 |
| `imdb-wiki-dir` | IMDB-WIKI-DIR | ResNet-50 |
| `fomo300k-dir` | FOMO300K-DIR (3D T1w MRI) | 3D ResNet-18 |
| `nyud2-dir` | NYUD2-DIR, unchanged from Balanced MSE, not used by the method | ResNet-50 |

Files with the same role in the first three folders:

| file | what |
|---|---|
| `train_fbmc_density.py` / `.sh` | **the method**, its ablations and the supervised controls |
| `density_loss.py`, `density_fit.py` | loss; prototypes, bandwidth, smoothing |
| `augmix_ops.py` (`augmix3d_ops.py`) | AugMix operations |
| `train.py` / `.sh`, `balanaced_mse.py`, `loss.py`, `preprocess_gmm.py` | baselines: head retraining (RRT, SqrtInv, LDS, Balanced MSE) |
| `datasets.py`, `resnet.py`, `fds.py`, `utils.py`, `plot_bias.py` | shared code |
| `check_existing_runs.py`, `diagnose_shrinkage.py` (2D only) | tables with paired tests from the run folders; shrinkage diagnosis |
| `test_density_loss.py` | unit tests |

## Run

Launchers take globs of pretraining run folders under `CKPT_ROOT`. `DRY_RUN=1` lists the tasks, `LOCAL=1` runs without
`sbatch`.

```bash
cd agedb-dir     && LAMBDAS=0.2 SMOOTHS=2 AGE_RANGE="3 99" bash train_fbmc_density.sh '<run folder glob>'
cd imdb-wiki-dir && LAMBDAS=0.2 SMOOTHS=2 AGE_RANGE="0 99" bash train_fbmc_density.sh '<run folder glob>'
cd fomo300k-dir  && LAMBDAS=0.2 SMOOTHS=2                  bash train_fbmc_density.sh '<run folder glob>'
```

Experiment plan: [README_density.md](README_density.md). Earlier variants (FBMC with a minibatch density, label-centre
targets, head swap) are in the branch `augmix` and in the history of this branch before the clean-up (commit `7323528`).

## Acknowledgment

Based on [Balanced MSE](https://github.com/jiawei-ren/BalancedMSE) (Ren et al., CVPR 2022) and
[Delving into Deep Imbalanced Regression](https://github.com/YyzHarry/imbalanced-regression); see `LICENSE`.
