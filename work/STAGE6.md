# 阶段六：训练策略与评价稳健性

## 实验问题与固定范围

本阶段检查阶段五的观察是否依赖 KL 权重日程，并联合分析已完成的训练预算、容量、测量数量及 latent 干预对照。执行范围来自[冻结协议 v1.0](stage4-frozen-v1.0/protocol-v1.0.json)的 `robustness`、`probe` 和 `latent_dependence`，数值停止规则沿用 [E01](stage4d-audit-20261031/stop-rule-erratum.json)。

新增训练只包含因子化、短前缀和全前缀三个宽度 32 的 VAE，各使用 `2026110101` 至 `2026110103` 三个登记种子，共九次。从 epoch 1 开始，KL 权重为 `min(1, epoch/10)`：第一轮 0.1，第十轮及以后为 1。数据、模型结构、初始化与 batch/posterior 随机流、优化器和其他超参数保持登记值；每次在 200 epoch 退出训练进程，再从完整状态恢复至 400。50/100 只作监测，200 为主 checkpoint，400 为预算敏感性对照。

使用既有 N=8 周期边界 NNN-TFIM 的 49 个开发物理点、35/7/7 分组及两套独立 256-shot bank。训练只接收 samples；精确概率和 targets 用于分布评价与独立 probe。warmup 使用与核心实验相同的物理数据和测量随机性，没有新增测量重采样。

| 检查 | 比较方式 | 解释范围 |
| --- | --- | --- |
| KL 日程 | warmup − constant core，按相同模型、epoch 和前三个种子配对 | 优化路径敏感性；不能与五种子 core 均值直接相减 |
| 训练预算 | 原六配置五种子的 400 − 200 | 同一次训练的继续优化，不增加独立种子，不证明充分训练 |
| 上下文与容量 | 核心五种子的同宽度和有效参数近似匹配面板；另列 warmup 的同宽度三种子 | 容量匹配仍改变宽度；full 的同一组结果跨面板复用 |
| 读出测量数 | 同一 bank 的前 128 条 − 全部 256 条，保持已拟合映射固定 | 测量输入敏感性，不是训练样本效率或独立测量重复 |
| latent 干预 | 点内与全池置换的有符号 ΔNLL 和绝对概率变化，并列 KL rate | 不同扰动下的模型依赖，不是物理因果或越大越好的质量分数 |

PCA、直接统计及随机编码器基线从阶段五保存结果复用，未重新拟合。PCA/direct 各只有一份，不复制成多个种子；warmup 的随机编码器参照只引用前三个初始化。逐种子值、配对差值和样本标准差（ddof=1）均保留；若某组缺运行或存在未解积分，该组不计算完整均值/标准差。上下文顺序诊断直接保留三模型原值与非单调情况，不设显著性或等效性判定。

限制感受野、分开报告似然与可读性、检查训练动态的文献依据见[阶段四证据](stage4-literature-20261029/EVIDENCE.md)。十轮 warmup 来自本项目历史试跑，是预先登记的诊断策略，不是文献证明的最优配置。

## 结果与解释

九次 warmup 运行均完成 400 epochs，共 126,000 次 batch 更新、36 个 checkpoint；18 次边缘分布评价均通过登记的经验积分稳定性规则，没有失败运行或未解积分。总耗时 344.13 秒，其中训练进程及保存／恢复约 121.51 秒、评价约 221.28 秒。完整运行凭据见 [completion.json](stage6-main-20261101/run-01/completion.json)。分布分数针对训练物理点的混合测量分布；下述物理读出分数来自开发留出物理点，均不是最终新点结果。

### Warmup 对三个模型的影响

下表为 **warmup − 相同模型、相同种子、相同 epoch 的 constant core**。每格是三个配对差值的均值 ± 样本标准差，不是置信区间。KL 和读出误差越低越好；rate 与置换 ΔNLL 仅描述 latent 依赖，不能视为越高越好的质量分数。标准化平均 RMSE 是 C₁、C₂、m² 三项标准化误差的等权平均，标准化尺度只由训练点拟合。

| 模型／epoch | ΔKL（nats） | Δ标准化平均 RMSE | Δrate（nats） | Δ全池置换 ΔNLL（nats） |
| --- | ---: | ---: | ---: | ---: |
| factorized／200 | −0.008894 ± 0.048042 | −0.003170 ± 0.003166 | +0.059323 ± 0.320984 | +0.434671 ± 2.022425 |
| short／200 | −0.002826 ± 0.002772 | −0.025211 ± 0.002828 | +0.097811 ± 0.086406 | +0.420969 ± 0.346494 |
| full／200 | −0.000566 ± 0.000439 | −0.131831 ± 0.026974 | +0.189436 ± 0.064963 | +0.430657 ± 0.155241 |
| factorized／400 | +0.005440 ± 0.056490 | +0.005966 ± 0.007892 | −0.023972 ± 0.431986 | −0.290013 ± 2.806391 |
| short／400 | −0.002461 ± 0.003009 | +0.011919 ± 0.062624 | +0.060790 ± 0.088313 | +0.313354 ± 0.323520 |
| full／400 | −0.000156 ± 0.000184 | −0.151208 ± 0.131182 | +0.064671 ± 0.007540 | +0.140341 ± 0.021519 |

全前缀 VAE 的标准化平均读出误差在 200 epoch 从 0.361249 降至 0.229418，在 400 epoch 从 0.328915 降至 0.177707；两个预算下均为三个种子全部改善，rate 和全池置换 ΔNLL 也全部增加。其表征表现对训练策略敏感，不能只用解码器上下文解释差异。因子化模型变化方向混合；短前缀在 200 epoch 的平均读出改善，到 400 epoch 则平均变差，因此不支持 warmup 普遍改善全部模型。

![三个配对种子的 warmup 对照；圆点为种子，菱形及误差线为均值与样本标准差](stage6-main-20261101/figures/warmup-comparison.png)

### 保持的现象与反例

warmup 下全前缀相对因子化模型，在 200／400 epoch 均保持更低 KL、更低 rate 和更弱置换敏感性；标准化平均读出误差仍较高，这些方向在三个配对种子中都保持。但不能推广为每个物理目标都更差。各目标的 **full − factorized** 原物理单位 RMSE 差值为：

| epoch | ΔC₁ RMSE | ΔC₂ RMSE | Δm² RMSE | Δ标准化平均 RMSE |
| --- | ---: | ---: | ---: | ---: |
| 200 | +0.018560 ± 0.011661 | +0.000861 ± 0.001997 | +0.015128 ± 0.013370 | +0.065664 ± 0.045085 |
| 400 | +0.008152 ± 0.007454 | −0.000962 ± 0.002599 | −0.000593 ± 0.004539 | +0.014020 ± 0.017877 |

400 epoch 时，C₂ 和 m² 的三种子平均误差已略低于因子化模型。逐种子反例也保留：200 epoch 的 C₂ 在 seed `2026110103` 更好；400 epoch 的 C₂ 在 seed `2026110102`、m² 在 seeds `2026110101/103` 更好。这些微小差值不构成显著性或等效性结论。

三模型也不呈普遍单调排序：factorized、short、full 的标准化平均 RMSE 在 200 epoch 分别为 0.163754、0.244419、0.229418，在 400 epoch 为 0.163687、0.265809、0.177707。不能据此写“上下文越长，表征越差”。

**256-shot 主读出**中，直接统计的 C₁、C₂、m² RMSE 为 0.018175、0.021723、0.015507，优于全部九次 warmup 在两个主要 checkpoint 的对应目标，也保持核心实验中的优势。这些重复目标比较不是额外独立统计样本。该结论不适用于所有测量预算：128-shot 下直接 m² RMSE 为 0.022865，warmup 已有五项更低，例如 short 的 seed `2026110101` 在 400 epoch 为 0.018461。PCA 和随机编码器的优劣也依赖目标与种子，不能称所有基线都优于所有 VAE。

### 其他预定稳健性检查

- **训练预算与容量**：保留核心五种子的全部 200／400 比较及两个容量面板，不与 warmup 的三种子混算。核心实验的 factorized／short 在延长预算后 KL 均降低，full／AR 则均升高；物理读出变化混合。容量匹配对照不能消除宽度改变的影响，已有目标级反例见[阶段五](STAGE5.md)。这些检查不证明充分训练。
- **128／256 shots**：保持同一编码器与拟合映射，减少读出快照后的变化并非全部同向；warmup full 的标准化平均误差在两个预算、三个种子中均增加，而其他配置有反向个例。该对照只有嵌套样本子集，不能推导独立测量方差或一般样本效率规律。
- **置换定义**：warmup full 相对 factorized 的较弱依赖同时出现在全池／点内的有符号 ΔNLL 与绝对概率变化中，并与较低 rate 一致。不同指标互相补充，仍不等同于物理理解或因果关系。

本阶段支持的结论是：预定 warmup 明显改变了全前缀 VAE 的物理读出和 latent 依赖，部分跨模型现象保持，部分单目标比较反转。三个种子、同一套开发测量数据、固定自旋顺序与 N=8 体系限制了适用范围；不声称最佳训练策略、充分收敛或跨体系普遍规律。

## 验证与保存

本轮最终实际通过 **244 项当前测试和 5 项历史试跑回归**。初轮 242 项通过后，独立审查发现验证器未直接核对共享基线摘要；补齐该检查与两个反例测试后重新通过 244 项。此问题涉及核查覆盖，没有改变训练、评价源码或实验结果。环境中 12 个固定依赖兼容性检查通过，未安装或升级训练依赖。

[独立制品验证](stage6-validation-20261101/artifact-verification.json)逐个读取 36 个新 checkpoint，重算编码器特征并应用保存的读出映射；核对九个完整续训状态、18 个新分布结果，并联合核心结果检查 78 组保存分布、1,184 组汇总、977 组配对差值、992 组上下文顺序诊断和 7,611 个 CSV 数值。最大重算绝对差为 6.91×10⁻¹⁶ 以内。它没有重新训练、重跑高阶积分或完整重新采样 MC；积分准确性仍以冻结的经验稳定性规则为限。图表已实际查看。

证据入口：[最终检查索引](stage6-validation-20261101/verification.json)、[审查记录](stage6-validation-20261101/review.json)、[当前测试日志](stage6-validation-20261101/unit-tests-final.log)、[历史回归日志](stage6-validation-20261101/pilot-tests.log)。紧凑结果包含 [summary.json](stage6-main-20261101/summary/summary.json)、[逐种子指标](stage6-main-20261101/summary/metrics.csv)与[配对差值](stage6-main-20261101/summary/contrasts.csv)。完整 `results.json`、数据、权重和拟合映射留在本地忽略范围；未宣称全新环境或跨平台复现。

## 复现

依赖沿用[固定训练环境及独立绘图环境](../ENVIRONMENT.md)。阶段六依赖阶段五的完整本地结果；仅下载 Git 中的紧凑摘要不足以执行。若从源码重新开始，先按[阶段五复现命令](STAGE5.md#复现)重建开发数据并完成 30 次核心训练，再运行以下命令。输出目录必须是新的；原始结果、权重和拟合映射保持本地保存。

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s work/topic-a-pilot-20261025 -p test_pilot.py -v
.venv/bin/python tools/run_stage6.py \
  --freeze work/stage4-frozen-v1.0 \
  --erratum work/stage4d-audit-20261031/stop-rule-erratum.json \
  --data data/development-stage5-reproduction \
  --core work/stage5-reproduction/run-01 \
  --output work/stage6-reproduction/run-01
.venv/bin/python tools/summarize_stage6.py \
  --input work/stage6-reproduction/run-01 \
  --core work/stage5-reproduction/run-01 \
  --output work/stage6-reproduction/summary
.venv/bin/python tools/verify_stage6.py \
  --input work/stage6-reproduction/run-01 \
  --core work/stage5-reproduction/run-01 \
  --summary work/stage6-reproduction/summary \
  --output work/stage6-reproduction/verification.json
work/.stage5-plot-venv/bin/python tools/plot_stage6.py \
  --summary work/stage6-reproduction/summary \
  --output work/stage6-reproduction/figures
```

最终评价名单保持冻结协议：六个核心配置、全部五个种子、200 和 400 两个 checkpoint。warmup 仅作开发诊断，不用于替换更好模型，也不进入最终测试。阶段七再固定对应权重、probe 和分析程序，生成并评价预先登记的最终新点。
