# 解码器上下文与量子 latent：定向查重

2026-10-26。结论用于课程项目定位，不是完整的新颖性审查。检索范围、失败日志和阅读边界见 [检索记录](PROTOCOL.md)。

## 结论先行

**有实质重叠，需要收窄贡献表述，但目前没有必要换掉课程题目。**

“限制自回归解码器的局部上下文来改变 latent 中的信息”已有明确先例；更直接地，2022 年已有无上下文、局部上下文、完整上下文与表征探针的联合比较。物理领域也已将有限感受野 AR-VAE、可解释 latent 和生成物理统计放在一起研究，且已用于量子实验快照。

因此本项目定位为：**把已有上下文控制方法用于小型量子自旋快照，构建同时评价分布拟合、物理信息可读性和解码器实际依赖的受控可靠性基准。** 方法适配和有价值的原创分析符合 handout 的课程目标；不能提前保证 novelty 分数或论文价值。

在本轮核读的来源中，未找到完全相同的 NNN-TFIM 二值快照、三种前缀、容量控制、简单物理基线和固定前缀 latent 干预组合。这不等于证明无人做过，也不能把“组合尚未找到”直接当成论文创新。

## 最接近的工作

| 工作及本轮阅读范围 | 已有内容与重叠 | 对本项目的影响 |
| --- | --- | --- |
| [Variational Lossy Autoencoder](https://arxiv.org/pdf/1611.02731)，§2.2、§3.1 | 用局部自回归解码器限制可建模依赖，将部分信息留给 latent | 上下文控制的机制已有先例，必须引用 |
| [Improving VAE-based Representation Learning](https://arxiv.org/pdf/2205.14539)，§3–5、Table 2 | VAE h0、局部 h1/h2、完整上下文 FPVAE；比较生成表现与线性/非线性探针等指标 | **最直接的通用设计重叠**。不能声称首次比较上下文与表征；上下文增大也可能改善表征 |
| [PixelVAE](https://arxiv.org/pdf/1611.05013)，§3、§4.1.1、§4.2.1 | AR 解码器深度/感受野、latent 与像素模型分工；无 latent PixelCNN 对照 | 参考上下文、容量和无 latent 对照，不能把这些对照本身当成新方法 |
| [SPIVAE](https://arxiv.org/html/2307.11608v3)，模型、Fig.3、Appendix A | 经典随机过程；有限感受野 WaveNet 与 latent 建模轨迹，报告感受野尺度外部分生成统计失真 | **直接的物理领域先例**；需要同时看表征与生成统计，不能只看重构 |
| [Learning Minimal Representations of Many-Body Physics from Snapshots of a Quantum Simulator](https://arxiv.org/html/2509.13821v1)，模型、Fig.2–4、Appendix A | Bose 气体连续相轨迹；L=35、固定 RF=23；多次初始化、latent 扫描和生成相关函数 | “量子快照＋有限上下文＋物理 latent”也已有先例；我们不同的是二值自旋及具体受控评价，不是首次应用 |
| [cpVAE](https://arxiv.org/html/2506.11982v1)，Methods、NNN/LR-TFIM、Appendix A–E | 概率 AR-VAE、NNN-TFIM、参数区域留出、latent 扫描后生成快照并评价物理量 | 参数留出和改变 latent 观察物理量均非新方法。原文比较还涉及目标/维数差异，我们计划固定概率目标等条件 |
| [QDisc](https://arxiv.org/html/2604.16015v1)，Methods、Appendix A/B | 概率表征加符号回归，支持量子发现用途；解码器有因果注意力和 latent 交叉注意力 | 为可靠性问题提供应用背景。其 context-based attention 不等于本项目观测前缀窗口 |

### 评价方法与基础工作

- [Fixing a Broken ELBO](https://proceedings.mlr.press/v80/alemi18a.html)：核读摘要及 rate–distortion 相关公式。似然/ELBO 与表征质量不能互相替代。平均 posterior-to-prior KL 是 rate，不应直接记为精确互信息：`R = I_q(X;Z) + KL(q(z) || p(z))`。
- [Phase determination with and without deep learning](https://arxiv.org/html/2403.09786)：核读摘要、方法及简单构型比较。经典 Ising 的简单方法可与深度方法有可比表现，支持保留直接物理统计基线；不将其结果直接外推到本量子任务。
- [Variational autoencoder reconstruction of complex many-body physics](https://arxiv.org/abs/1910.03957)：本轮只读官方摘要。已有信息完备测量下的量子概率重构；我们只有 Z 基，不能称为完整量子态层析。

## 值得参考的项目

| 官方项目 | 适合参考什么 | 当前使用状态 |
| --- | --- | --- |
| [ImprovingVAERepresentationLearning](https://github.com/zmtomorrow/ImprovingVAERepresentationLearning) | 局部/完整解码器比较及探针实验组织 | 浏览项目入口；未执行、未复制；若以后复用需另核许可证 |
| [PixelVAE](https://github.com/igul222/PixelVAE) | AR 与 latent 的分工及对照设计 | 旧 TensorFlow/Theano 工程，不作为本机直接依赖 |
| [SPIVAE](https://github.com/GabrielFernandezFernandez/SPIVAE) | WaveNet、轨迹生成和物理量分析 | Apache-2.0；本轮只读，不直接迁入 |
| [cpVAE](https://github.com/PaulinDS/Representation-learning-of-quantum-data-with-probabilistic-VAE) | 快照、物理量、掩码与论文实现对应关系 | 延续此前源码审阅；未执行作者训练代码 |
| [QDisc](https://github.com/qic-ibk/qdisc) | VAE/SR 接口及诊断 | README 说明具体量子应用数据不提供，不能当作现成数据来源 |

本轮没有安装这些作者工程，也没有下载其训练权重或数据。新的物理/数据模块是本项目实现，不是 cpVAE 或 QDisc 的完整复现。

## 对既定计划的调整

1. **不增加新体系或大模型。** 保持 N=8、Z 基快照、四组模型与三类评价；课程交付优先。
2. **收窄贡献。** 不写“首次通过上下文控制发现物理 latent”，不预设 posterior collapse；用实际多种子证据回答何时分布拟合、可读性与使用程度一致或分离。
3. **保留已有控制。** 固定训练规则、按物理参数点分组，比较同宽度与有效参数量近似匹配；保留随机编码器、PCA、直接统计量及独立训练的无 latent AR。
4. **明确指标意义。** 固定前缀后的 z 打乱敏感度只说明模型依赖，不说明指定物理概念被使用，也不是对物理系统的因果干预。KL rate 不直接叫互信息。
5. **提前记录物理边界。** NNN Hamiltonian 不保证快照分布是二阶 Markov；短前缀 2 是实验选择。有限阶 AR 也可递归传播长程相关，不能说超出窗口相关必为零。周期链的序列起点可能影响结果，排序检查在阶段 4 预定。

这些变化不推翻阶段 2 的物理数据接口。下一步先讲清并验证模型；待协议冻结和主要结果完成后，再判断是否值得向论文扩展。
