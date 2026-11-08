# 阶段 8C：方法与实验设计

沿用 [8A 的报告结构](STAGE8A.md)，每轮完成一个方法小节。英文正文保存在本地 `report/sections/`，来源与复核入口记录在本文件；审阅进度见[项目计划](PROJECT_PLAN.md)。

## 第 3.1 节：物理系统与数据

[英文正文](../report/sections/03-1-physical-system-and-data.md)包括 Hamiltonian、Pauli 与能量约定、Z 基整链采样、C1／C2／m² 定义，以及开发和最终数据的用途。

| 内容 | 实际依据 |
| --- | --- |
| N=8、周期边界、J1=-1、横场项为正号；精确求解与能隙／残差／归一化政策 | [physics.py](../quantum_latent/physics.py) 的 `hamiltonian`、`solve_point` 与 `diagonal_observables` |
| 整链联合采样，bit 0 对应 Z=+1，site 0 为最低有效位；独立测量流 | [data.py](../quantum_latent/data.py) 的 `sample_point` |
| 7×7 开发网格、四角固定训练、其余点分为 31／7／7；两份 256-shot bank 共用点级划分 | [冻结协议](stage4-frozen-v1.0/protocol-v1.0.json) 的 `data.development`；[protocol.py](../quantum_latent/protocol.py) 的 `development_spec`、`build_development_banks` |
| 生成训练只用 35 个训练点的 samples；物理读出使用独立 bank | [training.py](../quantum_latent/training.py) 的 `training_snapshots`；[阶段五入口](../tools/run_stage5.py) 的 `compute_baselines`、`worker` |
| 最终 36 点为网格单元中心，位于包含四角的训练凸包内部；先封存再生成，全部接受 | [阶段七 seal](stage7-frozen-20261101/seal.json)、[最终生成记录](../data/final-stage7-20261101/generation.json)、[最终 manifest](../data/final-stage7-20261101/manifest.json) |

开发 bank 的 measurement seeds 分别为 `2026102901`、`2026102903`，split seed 为 `2026102902`；最终 bank 的 measurement seed 为 `2026110901`。随机流由 bank seed 与 point ID 派生。最终的 128-shot 检查取同一 bank 的前 128 条快照。精确概率用于分布评价，物理 targets 用于读出拟合与评价；生成模型只接收快照。

两路只读审阅分别核对物理／数据来源和英文表述。[来源核查结果](stage8c-section31-20261107/source-check.json)检查了保存数组的完整性、点级划分、网格坐标与数值诊断，并按正文公式重算 85 个点的三个 targets，最大绝对差为零。该检查读取既有数组，没有重新求基态、采样、训练或执行模型评价。

从仓库根目录执行以下命令，输出到新文件：

```sh
.venv/bin/python work/stage8c-section31-20261107/check_sources.py \
  --output work/stage8c-section31-20261107/source-check-repeat.json
```

本节与已通过图文的文件核验见 [verification.json](stage8c-section31-20261107/verification.json)。正文未新增外部文献论断；模型方法的原始文献引用在对应小节核对。

## 第 3.2 节与表 1：模型和上下文对照

- [英文正文](../report/sections/03-2-models-and-context-controls.md)：高斯编码器、前缀条件分解、训练目标，以及真实前缀训练与逐位生成。
- [表 1](../report/tables/table1/run-01/table1.md)、[六配置来源 CSV](../report/tables/table1/run-01/source-configurations.csv)、[导出清单](../report/tables/table1/run-01/manifest.json)。
- [模型与表格交叉核查](stage8c-section32-20261107/model-review.json)、[本单元文件核验](stage8c-section32-20261107/verification.json)。

正文与[模型实现](../quantum_latent/models.py)、[训练实现](../quantum_latent/experiment.py)和冻结协议逐项对应。编码器为 `8 → 32 → 32 → 4`，两层 tanh，最后输出二维均值与二维对数方差；仅对数方差截断到 `[-8,6]`。网络内部的 `2x−1` 是二值输入变换，物理自旋约定仍为第 3.1 节的 `s=1−2x`。各位置的解码器独立，前缀不环绕。

表 1 同时报告分配参数量和结构有效参数量，完整计数保存在 CSV。所有 VAE 的编码器有 1476 个参数；AR 无编码器。记 `d` 为 latent 维数、`w` 为解码器宽度，前缀有效输入数为 `S(k)=Σᵢ min(i,k)`，`i=0,…,7`。解码器分配参数量为 `8(8+d+2)w+8`，有效参数量为 `[S(k)+8(d+2)]w+8`；加上编码器得到全模型计数。表注说明同宽度与近似匹配面板、full 运行复用，以及宽度和连接方式的差异。

从仓库根目录导出到新目录：

```sh
.venv/bin/python tools/build_report_table1.py \
  --output report/tables/table1/reproduction
```

独立核查比较了六配置的冻结计数、解析计数及实际模型实例化计数，全部一致；临时目录重建的 Markdown 与 CSV 和 `run-01` 逐字节一致。当前模型／训练源码与冻结 v1.0 相同。英文审读将前缀集合记为 `𝒫ₖ(i)`，避免与第 3.1 节的物理关联函数 `Cₖ` 混淆。

### 方法引文核读

本轮限于以下两篇，沿用已有文献记录中的选文。核对官方 arXiv 元数据并阅读所列章节；这些阅读范围分别记录，不计作全文精读。

| 来源 | 本轮核读位置 | 对应正文内容 |
| --- | --- | --- |
| Diederik P. Kingma、Max Welling，*Auto-Encoding Variational Bayes*；2013 年首次预印本，ICLR 2014，本轮使用 [arXiv v11](https://arxiv.org/abs/1312.6114v11)；会议信息由 [UvA 作者单位记录](https://dare.uva.nl/id/cf65ba0f-d88f-4a49-8ebd-3a7fce86edd7)核对 | [PDF](https://arxiv.org/pdf/1312.6114v11) §2.1 末段、§§2.2–2.4、§3；Eqs. (3)、(4)、(9)、(10) | ELBO、重参数化、标准高斯先验、对角高斯后验和 Bernoulli 观测分布 |
| Mingtian Zhang、Tim Z. Xiao、Brooks Paige、David Barber，*Improving VAE-based Representation Learning*，2022；按 [arXiv v1](https://arxiv.org/abs/2205.14539v1)预印本著录 | [原文](https://arxiv.org/html/2205.14539v1) §2 Eq. (1)、§4 开头、§§4.1–4.3、§5.1 与 Table 1 | 因子化／局部／完整前缀及无 latent AR 的上下文对照；保持编码器结构和 latent 维数一致 |

Zhang 等人的局部窗口用于二维图像，模型含 PixelCNN、masked convolution 和 residual block。本项目借鉴上下文对照思路，逐位置 tanh MLP、一维前缀和参数量匹配由本项目的实现与协议支持。此前较广的章节阅读记录保留在[阶段四文献依据](stage4-literature-20261029/EVIDENCE.md)。

## 第 3.3 节：训练协议

[英文正文](../report/sections/03-3-training-protocol.md)说明 30 次核心训练、优化设置、随机流、固定预算，以及九次配对 warmup 的用途。来源为[冻结协议](stage4-frozen-v1.0/protocol-v1.0.json)的 `training`、`robustness`、`execution_counts` 字段，[训练实现](../quantum_latent/experiment.py)和阶段五／六保存的合同、历史及执行回执。

训练 seed 为 `2026110101–2026110105`。初始化、batch 顺序、后验采样和随机验证分别使用该 seed 及其 `+1000`、`+2000`、`+3000` 随机流；数据与测量 bank 固定。因而跨 seed 变化包含初始化和后续训练随机性。warmup 使用前三个 seed，与对应核心模型配对，除 KL 权重日程外保持登记条件。

[训练记录核查](stage8c-section33-20261107/training-review.json)逐项核对 39 份合同和训练历史、200→400 的执行记录、九组 warmup/core 配对及最终封存清单。每次训练每 epoch 处理 8960 条快照、35 个 batch，共完成 400 epochs。50／100 epoch 用于监测；最终评价包括所有核心模型的 200／400 epoch 共 60 个 checkpoint，warmup 保持开发诊断用途。

训练复现命令沿用[阶段五](STAGE5.md#复现)和[阶段六](STAGE6.md#复现)。本轮只核对既有记录，没有执行训练或模型评价。正文审读明确了最终 checkpoint 的两个预算；[文件核验](stage8c-section33-20261107/verification.json)记录本节及既有报告制品的散列。

Adam 的方法归属引用 Diederik P. Kingma 与 Jimmy Ba 的 *Adam: A Method for Stochastic Optimization*（ICLR 2015）。本轮核对 [arXiv v9 的元数据和摘要](https://arxiv.org/abs/1412.6980v9)；学习率、batch 大小和裁剪阈值来自本项目冻结协议。

## 第 3.4 节：评价方法

[英文正文](../report/sections/03-4-evaluation-methods.md)定义分布拟合、物理读出和 latent 依赖，说明基线、探针选择及配对统计。各项方法对应[冻结协议](stage4-frozen-v1.0/protocol-v1.0.json)中的 `distribution_evaluation`、`probe`、`latent_dependence` 和 `statistics`。

| 内容 | 实现与保存记录 |
| --- | --- |
| 35 个训练点的精确等权混合分布；256 状态枚举、先验积分、KL／TV 和三个观测量的混合均值误差 | [evaluation.py](../quantum_latent/evaluation.py) 的 `marginal_distribution`、`distribution_metrics` 和 `converged_marginal` |
| posterior mean 的五个矩；训练点标准化、验证集选 ridge 系数、逐物理点 RMSE | [probes.py](../quantum_latent/probes.py) 的 `posterior_moment_features`、`fit_ridge_probe`、`probe_metrics`；[check_stage4c.py](../tools/check_stage4c.py) 的 `readout_check` |
| 随机编码器、PCA 和直接测量基线；128-shot 复用原拟合映射 | [run_stage5.py](../tools/run_stage5.py) 的 `compute_baselines`；[run_stage7.py](../tools/run_stage7.py) 的 `frozen_readout`、`evaluate_baseline` |
| 固定受体真实前缀，整条 latent 向量在同一 split 内 pooled 或同一点内置换；20 次 Monte Carlo | [evaluation.py](../quantum_latent/evaluation.py) 的 `derangement_indices`、`latent_dependence` 和 `_mc_summary` |
| 最终点读出与扰动评价，保留原训练混合分布指标 | [run_stage7.py](../tools/run_stage7.py) 的 `evaluate_checkpoint`；阶段五与七的保存结果及封存清单 |

Gauss–Hermite 使用登记的八个阶数，按[文字勘误 E01](stage4d-audit-20261031/stop-rule-erratum.json)读取冻结协议：连续两组相邻阶比较通过后取首个合格高阶。检查的是 `KL(p_train || Q)` 的变化和相邻两个 `Q` 的 TV；归一化单独验收，积分失败或未解时保留记录并停止排名。

读出在物理参数点层面拟合。五个特征来自 posterior mean 在快照上的一、二阶矩；标准化、ridge 拟合和验证集选参分别保留来源。最终评价只应用已封存映射。Pooled 置换允许同一点内的供体，但始终排除快照自身；within-point 对照进一步固定物理点。正文按训练 seed 报告样本 SD 和配对差，MC 重复与 128-shot 子集保留为同一运行内的检查。

[评价来源核查](stage8c-section34-20261107/evaluation-review.json)记录代码、协议与已存评价元数据的对应；[文件核验](stage8c-section34-20261107/verification.json)检查本节、已通过图文与冻结资料。模型评价的复现入口沿用[阶段五](STAGE5.md#复现)、[阶段六](STAGE6.md#复现)和[阶段七](STAGE7.md#复现与文件)。

## 图 1：模型与评价流程

- [PDF](../report/figures/figure1/run-04/figure1.pdf)、[PNG 预览](../report/figures/figure1/run-04/figure1.png)、[可编辑 SVG](../report/figures/figure1/run-04/figure1.svg)、[英文图注](../report/figures/figure1/run-04/caption.md)。
- [绘图脚本](../tools/plot_report_figure1.py)、[设计来源](../report/figures/figure1/run-04/source-design.json)、[导出清单](../report/figures/figure1/run-04/manifest.json)。
- [图文语义核查](stage8c-figure1-20261107/semantic-review.json)、[文件与渲染核验](stage8c-figure1-20261107/verification.json)。

图分三部分：a 为独立 snapshot bank、模型／探针拟合及最终冻结；b 在预测 site 7 时对照四类模型的输入，短前缀只见 site 5／6，全前缀见 site 0–6；c 并列展示分布、物理读出和 latent 依赖。实心／空心圆表示可见／被屏蔽的输入，菱形表示预测位置。它们编码连接关系，未使用或模拟实验样本值。

图中文字区分训练 bank 中用于拟合的 35 点与完整 49 点 bank。三条评价分支分别标明训练混合分布和最终 36 点；图注说明精确 targets 监督探针、VAE 的 posterior／prior 使用，以及 warmup 读出和扰动保持开发评价用途。图宽 170 mm、高 153 mm，沿用 Arial 10pt；PDF 用于报告排版，SVG 保留可编辑文字，PNG 为 300 dpi 预览。

从仓库根目录导出到新目录：

```sh
work/.stage5-plot-venv/bin/python tools/plot_report_figure1.py \
  --output report/figures/figure1/reproduction
```

首版的 Arial 下标缺字已通过常规位点标签修正。SVG 导出移除可选外部 DTD，并用 user-unit 字号属性保留 10pt 文字；原版及检查工具的兼容问题记录在核验凭据中。最终 PDF 的字体、遮挡与面板对齐检查通过；SVG 的 170 mm 宽度提示和 PNG／TIFF 提示按课程 PDF 用途核对。

图 1 审阅后，下一小步为第 2 节已有技术：沿用归档文献，核对与本项目直接相关的段落和引用。
