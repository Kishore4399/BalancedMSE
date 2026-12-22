# FBMC 密度修正：先跑什么、验证什么

分支 `fbmc-density`（从 `augmix` 分出）。目标是检验叙事 C：**输入不确定性使特征向高密度区收缩，密度修正能抵消它**。

按 0 → 5 的顺序跑，每一步都写了"看什么"和"不成立怎么办"。**步骤 1、2 不需要训练，先跑完再决定要不要提交后面的任务。**

loss（`density_loss.py`）：

```
L_i = ||z_i^a - z_i^c||^2 / h  +  λ · log p(z_i^a)          h = τ × 训练特征的平均平方距离（训练前算一次，固定）
```

| 文件（`agedb-dir/` 和 `imdb-wiki-dir/` 各一份） | 作用 | GPU |
|---|---|---|
| `test_density_loss.py` | loss 的单元测试 | 否 |
| `check_existing_runs.py` | 用已有 run 的 CSV 做重标定基线、配对检验、AugMix 漂移 | 否 |
| `diagnose_shrinkage.py` | 直接测量特征是否向高密度区漂移 | 是，不训练 |
| `train_fbmc_density.py` / `.sh` | 新 loss 和所有消融、有监督对照 | 是 |
| `density_fit.py` | 带宽、GMM、按年龄高斯的拟合 | 被调用 |

以下命令以 AgeDB 为例，在 `agedb-dir/` 里跑；IMDB 在 `imdb-wiki-dir/` 里换成对应的文件夹名。先设好：

```bash
export CKPT_ROOT=/isilon/datalake/dma_research/scratch/damalab/Tools/ranksim-imbalanced-regression/agedb-dir/checkpoint
export DATA_DIR=/isilon/datalake/dma_research/scratch/damalab/Data/Shihua/82bd6-main
L1='agedb_resnet50_adam_l1_0.00025_64_2026*'
RANKSIM='agedb_resnet50_sqrt_inv_reg100.0_il2.0_adam_l1_0.00025_64_2026*'
```

ConR 的 checkpoint 在另一个目录，跑时把 `CKPT_ROOT` 换掉。

## 0. 单元测试

```bash
python -m pytest test_density_loss.py test_fbmc.py -q
```

不通过就不要往下跑。

## 1. 已有结果的检查（几分钟，无 GPU）

```bash
python check_existing_runs.py "$CKPT_ROOT/$L1/*_fbmc_*t0.1rel*sgd*" "$CKPT_ROOT/$RANKSIM/*_fbmc_*t0.1rel*sgd*" \
    --data_dir $DATA_DIR --out checks
```

| 看什么 | 支持的结论 | 不成立怎么办 |
|---|---|---|
| `paired.csv`：FBMC 对 `rescale` 的 bMAE 差值 < 0 | FBMC 不只是把预测线性拉开（`a·ŷ+b`，两个参数） | 如果 rescale 打平或更好，现有方法没有站得住的增益，先停下来讨论 |
| `movement.csv`：`adapted` 的相关性高于 `rescale` | 预测是按样本修正的，不是整体拉伸 | 同上 |
| `drift.csv`：slope < 0 | AugMix 使预测向中间收缩（混有 crop / flip，只作初筛） | 看步骤 2 |

## 2. 收缩现象是否存在（不训练）

```bash
python diagnose_shrinkage.py --pretrained "$CKPT_ROOT/$L1/ckpt.best.pth.tar" "$CKPT_ROOT/$RANKSIM/ckpt.best.pth.tar" \
    --data_dir $DATA_DIR --out diagnose
```

| 看什么 | 支持的结论 |
|---|---|
| `drift.csv`：test 集上 `slope` < 0，且随 severity 增大更负 | 不确定性使预测向中间收缩 |
| `drift.csv`：`dlogp` > 0，`cos` 明显高于 `cos_shuffled` | 特征朝高密度方向漂移 |
| `drift.csv`：`cos` 高于 `cos_mean` | 是局部密度，而不只是向全局均值收缩 |
| `test_shift.csv`：`cos` > 0，Few 的 inward shift > 0 | 没有 AugMix 的未见数据上也有同样的漂移（叙事 C 最直接的证据） |
| `knn.csv`：L1 的 Few 明显大于 RankSim | 解释为什么 L1 上效果弱 |
| `n_eff.csv` | 选 τ：只有个位数时，密度项退化成"推离最近邻" |

**判断**：
- `dlogp` 和 `cos` 都不支持时，叙事 C 不成立，换回"特征空间的 Balanced MSE"，后面的实验仍然有用。
- 只有 `slope` 成立、`cos` 不高于 `cos_mean` 时，只能说"向均值收缩"，不能说"向高密度区坍缩"。
- 注意：任何打乱特征的扰动都会带来一部分正的 `cos`（漂移和密度方向共用起点 z），所以证据是**和对照的差**，不是 `cos` 本身的正负。

## 3. 核心消融（先只跑 AgeDB）

```bash
# 3a 密度项是否必要：λ=0 就是纯 AugMix 一致性
DENSITIES="none batch kde" bash train_fbmc_density.sh "$L1" "$RANKSIM"
# 3b AugMix 是否必要
DENSITIES="kde" EXTRA="--no_augmix" bash train_fbmc_density.sh "$L1" "$RANKSIM"
# 3c 增益是否只来自"调 BN + AugMix"：同样的参数和输入，换成有监督 loss
OBJECTIVES="l1 sqrt_inv bmc" bash train_fbmc_density.sh "$L1" "$RANKSIM"
```

| 对比 | 需要的结果 | 支持的结论 |
|---|---|---|
| kde vs none | kde 更好 | 起作用的是密度修正 |
| kde vs batch | kde 不差于 batch | 全局密度估计合理（batch ≈ 现在的 FBMC，区别是 h 全局且固定） |
| kde vs kde + `--no_augmix` | 有 AugMix 更好 | 不确定性是必要的（叙事 C 的关键；这是第一次单独去掉 AugMix） |
| kde vs l1 / sqrt_inv / bmc | kde 更好或持平 | 不用训练标签也能达到 |

有监督 loss 的梯度尺度和 FBMC 不同，只用一个 lr 不公平：3c 至少再跑 `LR=1e-4` 和 `LR=1e-2`，按 val 选。

## 4. 密度估计方式和超参

```bash
DENSITIES="gmm class" bash train_fbmc_density.sh "$L1" "$RANKSIM"               # 和 3a 的 kde 比；class 用了标签
TAUS="0.02 0.05 0.2 0.5" bash train_fbmc_density.sh "$L1" "$RANKSIM"            # τ=0.1 已在 3a
LAMBDAS="0.5 1.5 2" bash train_fbmc_density.sh "$L1" "$RANKSIM"                 # λ=0、1 已在 3a
for s in 3 5; do EXTRA="--aug_severity $s" bash train_fbmc_density.sh "$L1" "$RANKSIM"; done
```

- **τ=0.1 时三种密度可能差不多**：h/2 加在每一维上，它等于 0.1 × 所有维度方差之和，通常远大于单独一维的方差，GMM 自己的 σ_k 会被盖住。日志里 `median ... var / (h/2)` 打印了这个比值；远小于 1 时，要在更小的 τ 上才比得出差别。
- λ 和 τ 都**只按 val 选**，不看 test。

## 5. 主表和补充

1. 用步骤 3、4 按 val 选出的一套设置，跑 AgeDB / IMDB × L1 / RankSim / ConR，全部 5 个 run。IMDB 显存不够时加 `EXTRA="--bank_size 32000"`。
2. 不用 val 标签的版本：`SELECT=last MAX_STEPS=<固定步数>`。只有这个版本才能写"完全不用标签"；步数在 AgeDB 上定好，直接用到 IMDB。
3. 对新结果再跑一遍步骤 1 的脚本，把 glob 换成 `"$CKPT_ROOT/$L1/*_density_*"`，得到带 std 的表和配对检验。
4. 仍缺的基线：Dist Loss、ConR 的 RRT + SqrtInv。
5. 第三个数据集（FOMO300K）：等 AgeDB 上步骤 3 成立后再移植新 loss。

## 说明

- 特征库缓存在 checkpoint 旁边的 `feature_bank_<dataset>.pt`（float16；IMDB 每个约 0.8 GB）。换了训练 split 或 checkpoint 要删掉重算。
- 每次运行的输出和 `train_augmix_2stage.py` 相同，`assert.ipynb` 可以直接读。
- 日志里的 `cons`、`logp`、`n_eff` 分别是一致性项、密度项、有效样本数。不同密度的 loss 数值差一个常数，不能互相比较。
- `n_runs = 5` 时配对 t 检验的功效有限，同时报告差值和胜场数。
