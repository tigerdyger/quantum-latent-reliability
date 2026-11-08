# 阶段 8D：已有技术与报告论证

按 [8A 的章节预算](STAGE8A.md)，逐节整理已有技术、引言与讨论。英文正文保存在本地 `report/sections/`；审阅进度见[项目计划](PROJECT_PLAN.md)。

## 第 2 节：已有技术

[英文正文](../report/sections/02-existing-techniques.md)分四段：解码器上下文与 latent 的信息分工；读出任务对表征评价的影响；量子测量数据上的直接先例；本项目的受控可靠性比较。

本轮沿用[阶段四文献依据](stage4-literature-20261029/EVIDENCE.md)中的六篇论文，重新打开原始来源核对元数据与相关段落。正文中的链接对应所用版本；正式排版时统一参考文献格式。

| 来源与版本 | 本轮实际核读范围 | 正文用途 |
| --- | --- | --- |
| Gulrajani et al., *PixelVAE: A Latent Variable Model for Natural Images*；[arXiv v1，2016](https://arxiv.org/abs/1611.05013v1) | §3、§§4.1.1–4.1.2、Figure 4 图注 | 条件 PixelCNN 与 latent 结合，解码器深度对似然及损失分项的影响 |
| Chen et al., *Variational Lossy Autoencoder*；ICLR 2017，[arXiv v2](https://arxiv.org/abs/1611.02731v2) | §§2.2、3.1 | 有限感受野与信息分工；保留充分优化这一前提 |
| Zhang et al., *Improving VAE-based Representation Learning*；[arXiv v1，2022](https://arxiv.org/abs/2205.14539v1) | §§5.1–5.3、Tables 2–3 | 因子化／局部／完整上下文对照，以及 dataset 和 probe 依赖 |
| Alemi et al., *Fixing a Broken ELBO*；[ICML 2018，PMLR 80:159–168](https://proceedings.mlr.press/v80/alemi18a.html) | 摘要、§§1–2、Eqs. (2)–(6) | ELBO 与表征用途的区别，分布拟合和下游读出的分开评价 |
| de Schoulepnikoff et al., *Interpretable representation learning of quantum data enabled by probabilistic variational autoencoders*；[Phys. Rev. A 112, 062423 (2025)](https://doi.org/10.1103/cwb8-y25k) | 期刊 PDF §II B、§III A1、Figure 2 图注、Appendix C／Figure 8 | 自回归概率 VAE 用于含次近邻作用的横场 Ising 快照 |
| Møller et al., *Learning minimal representations of many-body physics from snapshots of a quantum simulator*；[Phys. Rev. Research 8, 023094 (2026)](https://doi.org/10.1103/r7pj-gl7r) | 期刊 PDF §II A/B、§III A/B、Figure 2 图注、Appendix A1 与 A2 开头 | 连续相位轨迹、有限感受野，以及 latent 与生成关联量的评价 |

阅读范围为表列相关章节与图注。未逐页精读六篇全文，未复现作者实验或独立复算文献中的图表数值。两篇量子工作的正式期刊版本在本轮直接核读，旧预印本阅读记录保留原样。

原始来源和版本信息见 [PixelVAE 凭据](stage8d-section2-20261107/pixelvae-source.json)、[上下文与表征凭据](stage8d-section2-20261107/context-sources.json)、[量子先例凭据](stage8d-section2-20261107/quantum-sources.json)。本项目比较方案的来源为[冻结协议](stage4-frozen-v1.0/protocol-v1.0.json)及已审阅的[方法小节](STAGE8C.md)。本节将贡献具体写为上下文和容量控制下的可靠性分析。

[文件核验](stage8d-section2-20261107/verification.json)记录引文对应、独立审阅与已通过图文的散列检查。

## 第 1 节：引言

[英文正文](../report/sections/01-introduction.md)从量子测量快照和指定物理量切入，提出上下文、分布拟合、物理读出与 latent 依赖的研究问题，再概述受控实验及主要发现。篇幅沿用 8A 的 0.75 页预算，实际页数在整篇排版时检查。

| 段落 | 作用与依据 |
| --- | --- |
| 1：物理问题 | 区分快照与分布上的关联量，以 cpVAE 和连续相位轨迹工作说明量子数据上的已有应用；引文沿用本文件第 2 节的正式期刊版本和核读记录 |
| 2：研究问题 | 前缀提供 latent 之外的预测输入；Alemi 等人的已核章节支持将生成目标与表征用途分开评价。可靠性通过三类测量及其在容量、训练变化下的稳定性考察 |
| 3：实验思路 | 对应已通过的第 3.1–3.4 节：N=8、Z 基、三个 VAE 的容量控制与单独 AR 参照、五矩 ridge、五个核心配对种子、开发集 warmup、最终点冻结 |
| 4：主要发现 | 对应第 4.1–4.3 节：同宽度主预算下 full 的拟合／置换响应与平均读出排序不同；容量匹配保留平均差异；种子和目标有反例；直接统计优于三个目标的 VAE 读出 |

两路独立审阅核对了结果依据与英文主线。末段明确同宽度主比较，将直接统计的比较对象限定为 VAE 读出；三类指标继续保留训练混合分布与最终新参数点的用途区别。文献来源沿用上一单元的相关章节记录，本轮没有新增检索或扩大阅读声明。

依据与文件散列见[本节核验](stage8d-section1-20261108/verification.json)。

## 第 5 节：讨论

[英文正文](../report/sections/05-discussion.md)按五段解释三类评价、五矩 ridge 的可访问性、直接统计基线、容量与训练控制，以及物理和统计范围。篇幅沿用 8A 的一页预算，实际页数在整篇排版时验收。

| 讨论要点 | 依据与解释范围 |
| --- | --- |
| 前缀与 latent 的信息分工 | 第 4.1 节的拟合、读出和置换响应支持这一相容解释；Chen 的充分优化前提就近写明。置换衡量模型对所给 latent 的敏感度，rate 按 Alemi 的定义作为互信息上界 |
| 物理信息的可访问性 | 第 3.4 节定义五矩与 ridge；第 4.2 节的目标差异和 Zhang 的 probe 结果支持检查读出依赖。更丰富的表征汇总与非线性读出仅列为后续可检验问题 |
| 直接统计的实际意义 | 第 4.2 节在相同测量快照上的比较；直接统计使用已知可观测量定义，当前 VAE 读出在这些目标和主预算下没有精度优势 |
| 容量和训练解释 | 第 4.3 节的参数匹配保留平均差异，但宽度和连接不同；第 4.4 节的七点、三种子 warmup 支持训练策略敏感性。不同模型的优化困难尚未独立识别 |
| 结论范围 | N=8、Z 基、固定自旋顺序、域内新点；训练混合拟合与最终点评价分开，跨训练种子的波动以固定测量 bank 为条件 |

Chen、Alemi 和 Zhang 的引文沿用第 2 节记录。本轮另核对归档 L8：Junxian He、Daniel Spokoyny、Graham Neubig、Taylor Berg-Kirkpatrick，*Lagging Inference Networks and Posterior Collapse in Variational Autoencoders*，ICLR 2019，使用 [arXiv v2](https://arxiv.org/abs/1901.05534v2)。实际阅读摘要、引言、§§2.1–2.3、§§3.1–3.2、§§4.1–4.2 与 Algorithm 1、§4.3／§5 开头及 §6.4。该文支持训练动态可影响 latent 使用；本项目 warmup 与该文的推断网络更新算法分别表述。OpenReview 验证页面及 HTTP 429 失败保存在[来源记录](stage8d-section5-20261108/optimization-source.json)，正文依据成功访问的版本化 arXiv 原文。

两路独立审阅核对证据与英文论证，修订了优化差异的确定性措辞，并把 Chen 的条件移至首次引用处。文件和来源核验见[verification.json](stage8d-section5-20261108/verification.json)。

## 第 6 节：结论

[英文正文](../report/sections/06-conclusion.md)用一段收束研究问题、同宽度主比较、容量匹配、种子与目标反例、开发 warmup 和直接统计基线。最后给出在当前有限量子体系中分别评价分布拟合、物理读出与 latent 依赖的结论，沿用 8A 的四分之一页预算。

各句分别对应已审阅的第 3.1／3.4、4.1、4.3、4.4 和 4.2 节。正文保留训练混合分布与域内新点的区别，以及五个 posterior-mean 矩和 ridge 的读出范围。没有新增实验结果或外部文献论断；核验入口为[verification.json](stage8d-section6-20261108/verification.json)。

## AI Use Statement

[英文声明](../report/sections/07-ai-use-statement.md)用三句话概括 AI 工具与用途、输出核验方式及个人决策和贡献，沿用 8A 的四分之一页预算。

详细使用过程保存在[AI 使用记录](AI_USE_LOG.md)中；Antigravity 的工具版本和审查细节见[当时的记录](stage4d-audit-20261031/antigravity-review.json)。三句版在[全文核对记录](stage8e-consistency-20261108/verification.json)中对应 handout 第 2 页的三项声明内容。

核对范围与文件散列见[本节核验](stage8d-ai-statement-20261108/verification.json)。

## 摘要

[英文摘要](../report/sections/00-abstract.md)用一段概括体系、模型比较、五矩 ridge 读出及主结果，沿用 8A 的四分之一页预算。保留容量对照、种子与目标反例和直接统计基线，具体训练敏感性分析见第 4.4 节。

数值 0.281 与 0.189 来自阶段七汇总中 `full_w32` 和 `factorized_w32` 在 200 epochs 的 `readout.final.mean_standardized_rmse`，是五个训练种子的均值，分别由 0.2805168202 与 0.1886963309 四舍五入。摘要明确读出使用每点 256 条快照，区分训练混合分布拟合与 36 个域内新点的读出结果；来源对应和文件检查见[本节核验](stage8d-abstract-20261108/verification.json)。
