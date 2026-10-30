# 阶段 4 实验设计文献依据

2026-10-29。为阶段 4 待审阅草案核读直接相关的原始论文。下列是相关章节、公式、表格和图注的阅读记录，不是全文逐节精读，也没有运行作者代码。文献支持设计原则；本项目的具体网格、训练轮数、种子数、积分阈值和 probe 特征仍须作为适配选择接受审阅。

2026-10-31 状态补充：LI Shaokang 已审阅方案并同意按 v0.1 推进；上述核读范围与限制保持不变。本次只更新审阅状态，没有新增文献阅读或实验验证，协议尚待实现、开发验收和冻结。

## 直接上下文对照与表示评价

**L1 — Zhang, Xiao, Paige and Barber, 2022, [Improving VAE-based Representation Learning](https://arxiv.org/html/2205.14539)。** 核读 §§3–5.3、Tables 1–3 和 Figure 5 的说明。§5.1 使用相同编码器结构及 latent 维数，比较 h=0/1/2/full；§5.2 的线性与非线性 probe 趋势不同；§5.3/Fig.5 展示继续训练后表示变化。借鉴上下文对照、分别报告似然与可读性、检查训练动态。图像语义任务与 C1/C2/m² 不同，不能沿用其“局部信息不重要”的假设；同结构不意味着训练后共享权重。表注的三个随机种子针对 probe 结果，未明确为三次独立 VAE 训练。未见有效参数匹配实验。[L1 原文](https://arxiv.org/html/2205.14539)

**L2 — Chen et al., ICLR 2017／预印本 2016, [Variational Lossy Autoencoder](https://arxiv.org/pdf/1611.02731)。** 核读 §2.2、§3.1、§4 开头及 Appendix A/C/D。有限感受野可改变 latent 与解码器的信息分工，但其 information preference 论述带有充分优化的条件；Appendix D 有无 latent 解码器对照。借鉴机制与参照模型，不引入其 flow prior 或 free bits，也不把它作为某个固定 warmup 长度的依据。[L2 原文](https://arxiv.org/pdf/1611.02731)

**L3 — Gulrajani et al., 2016, [PixelVAE: A Latent Variable Model for Natural Images](https://arxiv.org/pdf/1611.05013)。** 核读 §3、§4.1.1–4.1.2、Figure 4。通过 AR 深度／感受野对照观察似然、重构和 KL，并设 PixelCNN 参照。其深度变化也改变容量，不能当作严格等容量的上下文实验；本项目增加结构有效参数控制属于自己的设计。[L3 原文](https://arxiv.org/pdf/1611.05013)

## 物理快照与参数区域留出

**L4 — de Schoulepnikoff et al., 2025, [Interpretable representation learning of quantum data enabled by probabilistic variational autoencoders](https://arxiv.org/html/2506.11982v1)。** 核读 §II、§III.1.1、Appendix A–D，以及 Figs.2/5/8/9 图注。Appendix C 把 0.4<h<0.75 的全部配置排除出训练，再检查该区域；这是参数域内部的缺带留出。Fig.2/8 用生成统计与 C2 作检查。借鉴按物理条件留出和检查物理统计，不借此声称 N=8 或 256 shots 最优。原文使用 TC 分解，其 β 不能直接换成普通 β-VAE 的 KL 系数。未找到常规三划分比例或独立训练种子数的明确说明。Appendix B.1 报告 10⁴ 配置采样规模，但该句没有明确“每点”，不补推。[L4 原文](https://arxiv.org/html/2506.11982v1)

**L5 — Møller et al., 2025 预印本, [Learning Minimal Representations of Many-Body Physics from Snapshots of a Quantum Simulator](https://arxiv.org/html/2509.13821v1)。** 核读实验实现、架构、Results、Appendix A 和 Figs.2–4 图注。Results 与 Fig.2a 明确使用 20 次不同训练初始化；有限感受野模型还通过生成轨迹的分布、相关函数和更高阶矩检查物理统计，并报告偏差。借鉴独立初始化与多类评价；本项目选五种子是课程预算下的折中，不等同于复刻其二十次设计。其连续相位轨迹、Gaussian increments 和 loss 权重不适用于直接照搬到二值 Z 快照。所读段落未说明按物理参数分组的常规训练／验证比例。[L5 原文](https://arxiv.org/html/2509.13821v1)

**L6 — Fernández-Fernández et al., PRE 2024, [Learning minimal representations of stochastic processes with variational autoencoders](https://arxiv.org/html/2307.11608v3)。** 本次核读 v3 的生成结果、Figs.2–3 图注、Appendix A/B。有限感受野之外的某些生成相关统计会失真；报告的 80/20 划分未明确按参数组合分组。支持同时查看生成统计与表示，不支持“上下文越长 latent 必然越差”，也不为本项目证明某个二阶 Markov 假设。[L6 原文](https://arxiv.org/html/2307.11608v3)

## 指标与不确定性

**L7 — Alemi et al., ICML 2018, [Fixing a Broken ELBO](https://proceedings.mlr.press/v80/alemi18a.html)。** 核读正文摘要、§1–2、Eqs.(2)–(6)。似然／ELBO 与表示性质不能互相替代；rate 是信息量的界，不自动是有用物理信息。支持三类评价分别报告，不能用一项重建分数代替整套研究结论。[L7 正文](https://proceedings.mlr.press/v80/alemi18a/alemi18a.pdf)

**L8 — He, Spokoyny, Neubig and Berg-Kirkpatrick, ICLR 2019, [Lagging Inference Networks and Posterior Collapse in Variational Autoencoders](https://arxiv.org/html/1901.05534v2)。** 核读 §1、§3 相关段落、§4.1–4.2、§6.4。训练动态是 collapse 的可能原因；§4.2 的分解说明 `R = I_q(X;Z) + KL(q(z)||p(z))`。借鉴优化敏感性检查，继续把平均 posterior-to-prior KL 称为 rate；不引入该文的新优化算法，也不把本项目的十轮 warmup 说成文献验证的最优配置。[L8 原文](https://arxiv.org/html/1901.05534v2)

**L9 — Bouthillier et al., MLSys 2021, [Accounting for Variance in Machine Learning Benchmarks](https://proceedings.mlsys.org/paper_files/paper/2021/file/0184b0cd3cfb185989f858a1d9f5c1eb-Paper.pdf)。** 核读摘要、§1、Appendix C.1–C.5。随机初始化以外，数据、训练顺序和调参也影响比较；配对设计应共享可比较的随机因素。支持报告各 seed 与差值，并限定固定数据条件下的结论。论文特定功效分析中的次数不能变成本项目的普适要求。[L9 原文](https://proceedings.mlsys.org/paper_files/paper/2021/file/0184b0cd3cfb185989f858a1d9f5c1eb-Paper.pdf)

## 来源边界和核读失败

- 本轮没有重新开展大规模文献挖掘，没有下载作者数据或权重、安装作者工程或复现论文训练。网页正文及可访问 PDF 的相应段落是本轮依据；不把元数据数量当阅读数量。
- cpVAE 的 PDF 请求受到工具大小限制，部分图像／截图请求超时；相关证据来自成功读取的 HTML 正文和图注，不声称独立核验了图中数值。Appendix C 正文与 Fig.8 对 nearest／next-nearest 的措辞不一致，草案仅采用明确的留出设计，并按图注引用 C2。
- 2022 论文对 KL 与 MI 的近似表述不直接沿用，采用 L8 给出的分解，避免把 rate 误报为精确 MI。
- 固定角点、完整二阶矩特征、同点与全池 latent 置换、40/64/96/128 阶积分及其阈值，是本项目依据上述原则提出的可检验适配，不声称其他论文已验证这套组合。
