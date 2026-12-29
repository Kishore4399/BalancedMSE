# FBMC 密度修正：先跑什么、验证什么

分支 `fbmc-density`（从 `augmix` 分出）。目标是检验叙事 C：**输入不确定性使特征向高密度区收缩，密度修正能抵消它**。

按 0 → 5 的顺序跑，每一步都写了"看什么"和"不成立怎么办"。**步骤 1、2 不需要训练，先跑完再决定要不要提交后面的任务。**

loss（`density_loss.py`），所有特征先除以 `sqrt(h)`：

```
L_i = ||z_i^a - z_i^c||^2  +  λ · log Σ_y n_y · exp(-||z_i^a - μ_y||^2)
```

- `μ_y`、`n_y`：年龄 y 的 prototype（训练集 clean 特征的均值）和训练样本数，训练前算一次。
- `h = τ × 训练特征的平均平方距离`，固定 τ=1，**只需要调 λ**（默认 0.1）。
- **λ 必须小于 1**：否则两项的平方项抵消，特征会一直往外漂，结果全靠选中的 epoch。看日志的 `cons`，它应该变平。
- KDE 和 GMM 版本已删除，需要时在 commit `2aea952` 里。当时 `class` 的结果和现在的 `proto` 等价（只差可忽略的类内方差），可以直接沿用。

| 文件（三个数据集各一份；`diagnose_shrinkage.py` 只有 2D 的两个） | 作用 | GPU |
|---|---|---|
| `test_density_loss.py` | loss 的单元测试 | 否 |
| `check_existing_runs.py` | 用已有 run 的 CSV 做重标定基线、配对检验、AugMix 漂移 | 否 |
| `diagnose_shrinkage.py` | 直接测量特征是否向高密度区漂移 | 是，不训练 |
| `train_fbmc_density.py` / `.sh` | 新 loss 和所有消融、有监督对照 | 是 |
| `density_fit.py` | 带宽和年龄 prototype | 被调用 |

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
python -m pytest test_density_loss.py -q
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
# 3a 主方法，以及密度项是否必要（none：λ=0，纯 AugMix 一致性）
DENSITIES="proto none batch" bash train_fbmc_density.sh "$L1" "$RANKSIM"
# 3b AugMix 是否必要
EXTRA="--no_augmix" bash train_fbmc_density.sh "$L1" "$RANKSIM"
# 3b' 提升是否只是因为增强比预训练（裁剪 + 翻转）更丰富：换成普通增强，不用 AugMix（λ=0 和选定的 λ 各跑一次）
for m in chain randaugment trivialaugment colorjitter; do EXTRA="--aug_mode $m" bash train_fbmc_density.sh "$L1" "$RANKSIM"; done
# 3c 增益是否只来自"训练 backbone + AugMix"：同样的参数和输入，换成有监督 loss
OBJECTIVES="l1 sqrt_inv bmc" bash train_fbmc_density.sh "$L1" "$RANKSIM"
```

| 对比 | 需要的结果 | 支持的结论 |
|---|---|---|
| proto vs none | proto 更好 | 起作用的是密度修正 |
| proto vs batch | proto 不差于 batch | 用全局的年龄 prototype 估计密度是合理的 |
| proto vs proto + `--no_augmix` | 有 AugMix 更好 | 不确定性是必要的 |
| proto vs l1 / sqrt_inv / bmc | proto 更好或持平 | loss 里不用每张图的标签也能达到 |

有监督 loss 的梯度尺度不同，3c 要多试几个 `LR`，按 val 选。

## 4. 超参

```bash
LAMBDAS="0.05 0.2 0.3 0.5" bash train_fbmc_density.sh "$L1" "$RANKSIM"          # λ=0.1 已在 3a
SMOOTHS="0 2" bash train_fbmc_density.sh "$L1" "$RANKSIM"                       # n_y、μ_y 的 LDS / FDS 平滑，0 = 关
AGE_RANGE="3 99" SMOOTHS=2 bash train_fbmc_density.sh "$L1" "$RANKSIM"           # 再加首尾年龄合并（IMDB 用 "0 99"）
TAUS="0.1 0.5 2" bash train_fbmc_density.sh "$L1" "$RANKSIM"                    # 只作附录的灵敏度分析
for s in 3 5; do EXTRA="--aug_severity $s" bash train_fbmc_density.sh "$L1" "$RANKSIM"; done
```

λ **只按 val bMAE 选**，不看 test。

## 5. 主表和补充

1. 用按 val 选出的 λ，跑 AgeDB / IMDB × L1 / RankSim / ConR，全部 5 个 run。
2. 不用 val 标签选模型的版本：`SELECT=last`，直接用最后一个 epoch。
3. 对新结果再跑一遍步骤 1 的脚本，把 glob 换成 `"$CKPT_ROOT/$L1/*_density_*"`，得到带 std 的表和配对检验。
4. 仍缺的基线：Dist Loss、ConR 的 RRT + SqrtInv。
5. 第三个数据集（FOMO300K）：在 `fomo300k-dir/` 里跑 `train_fbmc_density.sh`，用法相同，不需要 `AGE_RANGE`。

## 说明

- 每个 checkpoint 第一次跑时遍历一遍训练集，把 prototype 存到旁边的 `prototypes_<dataset>.npz`，之后直接读取；换了权重或训练 split 会自动重算。旧的 `feature_bank_<dataset>.pt` 会被自动利用，生成 npz 后可以删掉。
- 每次运行的输出 CSV 格式和之前相同，`assert.ipynb` 可以直接读。
- 日志里的 `cons`、`logp`、`n_eff` 分别是一致性项、密度项、有效 prototype 数。`logp` 不超过 log N（AgeDB 约 9.4）。
- `n_runs = 5` 时配对 t 检验的功效有限，同时报告差值和胜场数。
