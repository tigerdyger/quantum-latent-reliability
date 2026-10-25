# 精选证据清单

核查日期：2026-10-25。下面是影响选题的精选文献，不是全部 249 条记录的纳入名单。网页补充文献不一定出现在 API 的相关性前 20 条中。预印本不等于通过同行评审；仓库存在不等于已复现。本文未评定任何方法达到“最先进”。

阅读层级：**摘要**＝核对原始摘要/出版页面；**部分正文**＝另外查看列出的正文部分，不表示全文逐式审查；**代码入口**＝查看官方仓库 README/结构，未安装或运行。

## 量子任务地图

| 文献 | 状态与读取深度 | 本轮采用的证据 |
| --- | --- | --- |
| [Foundation Neural-Networks Quantum States as a Unified Ansatz for Multiple Hamiltonians](https://arxiv.org/abs/2502.09488) | 2025；[Nature Communications](https://www.nature.com/articles/s41467-025-62098-x)；摘要 | 条件化 NQS 跨多个哈密顿量，不能将参数条件化本身当新贡献 |
| [Learning Quantum Operator Dynamics from Short-Time Data](https://arxiv.org/abs/2603.14699) | 2026 预印本，v2 2026-10-14；摘要 | 短时训练、长时动力学/谱推断是已开展的任务 |
| [Time-Dependent Neural Galerkin Method for Quantum Dynamics](https://journals.aps.org/prl/abstract/10.1103/kqvx-dl54) | PRL 136, 120402，2026；出版摘要 | 全局时间变分路线可用于量子动力学，不只有逐步时间积分 |
| [Adaptive Quantum State Tomography with Active Learning](https://quantum-journal.org/papers/q-2023-10-09-1129/) | Quantum 7, 1129，2023；摘要 | 神经态重建与主动选择测量基底结合 |
| [Reinforcement Learning for Quantum Control under Physical Constraints](https://arxiv.org/abs/2501.14372) | 2025 预印本；摘要 | RL 处理控制约束、噪声及耗散；本轮未复核作者性能比较 |
| [Speak so a physicist can understand you! TetrisCNN for detecting phase transitions and order parameters](https://arxiv.org/abs/2411.02237) | 2024 ML4PS workshop 论文；摘要 | 可解释滤波分支与物理相关量的思路已有工作；不标为 NeurIPS 主会 |
| [TetrisCNN for interpretable detection of phases of matter from experimental quantum simulator data](https://arxiv.org/abs/2609.20693) | 2026-09-17 预印本；摘要、[代码入口](https://github.com/kcybinski/TetrisCNN_for_spin_systems) | 新工作扩展至实验量子模拟器快照。仓库含测试及数据发布说明；MIT 是代码许可，实验数据另有条款 |

## 量子潜在表征与低能空间

| 文献 | 状态与读取深度 | 本轮采用的证据与限制 |
| --- | --- | --- |
| [Interpretable representation learning of quantum data enabled by probabilistic variational autoencoders](https://journals.aps.org/pra/abstract/10.1103/cwb8-y25k) | PRA 112, 062423，2025-12-10；读 [arXiv 正文](https://arxiv.org/html/2506.11982v1)方法、结果、讨论与附录 B/C；代码入口 | cpVAE 与确定性模型比较，已有参数留出与实验数据。不能把这些当未涉足问题；正文结论不能扩大成所有 MSE 模型的数学不可能性 |
| [Learning Minimal Representations of Many-Body Physics from Snapshots of a Quantum Simulator](https://arxiv.org/abs/2509.13821) | 页面列 Phys. Rev. Research 8, 023094 (2026)；摘要 | 从一维 Bose 气体干涉数据学习 latent，展示平衡与非平衡应用。超出本次最低实现范围 |
| [Mechanistic Interpretability and Causal Feature Steering of Neural Quantum States via Sparse Autoencoders](https://arxiv.org/abs/2607.01336) | 2026-07-01 预印本；部分正文：架构、结果、讨论及随机初始化对照 | NQS 内部 SAE、可观测量对齐与干预已有直接先例；未确认可直接运行的作者代码；模型干预与物理因果分开 |
| [Towards Interpretability of Neural Quantum States](https://arxiv.org/abs/2508.14152) | 2025 首发，2026-06-15 修订；摘要 | 相关量表示与基底选择影响解释，不能将 latent 坐标天然视为物理概念 |
| [Foundation Neural Effective Hamiltonian for Strongly Correlated Quantum Materials](https://arxiv.org/abs/2608.14208) | 2026-08-14 预印本；摘要 | 神经态参考子空间与有效哈密顿量的路线已出现，需要与原低能子空间候选仔细区分 |
| [Scaling Theory for Learning Low-Energy Quantum Subspaces](https://arxiv.org/abs/2609.33777) | 2026-09-27 预印本；本轮核对摘要 | 已讨论低能子空间学习、内部简并与误差；本轮未重新逐项核验定理假设，不据此保证任意能隙关闭处都可学习 |

代码补充：[cpVAE 作者仓库](https://github.com/PaulinDS/Representation-learning-of-quantum-data-with-probabilistic-VAE)提供三个 notebook；前两个包含数值数据生成，实验 Rydberg 数据不随代码提供。JAX/Flax/NetKet 版本可查，环境兼容性未测试。另有 [Zenodo 固定代码版本](https://zenodo.org/records/15689253)。未确认明确代码许可前不复制进提交包。论文短链本轮返回 403，以上入口经作者软件存档交叉找到。

## AEGIS 近邻与反例

| 文献 | 状态与读取深度 | 本轮采用的证据与限制 |
| --- | --- | --- |
| [MolCA: Molecular Graph-Language Modeling with Cross-Modal Projector and Uni-Modal Adapter](https://aclanthology.org/2023.emnlp-main.966/) | EMNLP 2023；摘要；亦在旧 AEGIS 文献表 | 分子图到语言模型的 projector 路线已有先例 |
| [3D-MoLM: Towards 3D Molecule-Text Interpretation in Language Models](https://arxiv.org/abs/2401.13923) | ICLR 2024；摘要、[代码入口](https://github.com/lsh0520/3D-MoLM) | 三维分子表示与语言对齐已有实现；不能默认对齐即保留所有物理信息 |
| [GlassMol: Interpretable Molecular Property Prediction with Concept Bottleneck Models](https://arxiv.org/abs/2603.01274) | 2026 预印本；摘要、[代码入口](https://github.com/walleio/GlassMol) | 概念瓶颈用于分子预测。仓库作者称 PAKDD 接收，本轮未独立查到会议正式出版记录，故保留预印本标识 |
| [Exploiting Latent Linearity in LLMs Improves Explainable Molecular Representation Learning](https://arxiv.org/abs/2410.08829) | MoleX；2024 首发、2026-01-31 修订；摘要 | 分子 latent 与可解释预测不是空白；本轮不采用未复核的成本或优越性数字 |
| [Interpreting GFlowNets for Drug Discovery: What probes can and cannot show](https://arxiv.org/abs/2511.19264) | 2025 首发、2026-08-05 v2；摘要 | 同架构随机网络可有相近解码能力，是 AEGIS 必须认真对待的反例；结论仅针对作者系统，不外推为所有 GNN 的事实 |
| [xChemAgents](https://arxiv.org/abs/2505.20574) | 2025 预印本；ICML 多智能体 workshop，非主会；摘要 | 化学解释/描述符选择的 agent 路线已有工作。论文自称可解释不等于本轮验证了忠实度 |
| [AdsMT](https://www.nature.com/articles/s41467-025-58499-7.pdf) | Nature Communications 16, 3232，2025；原始摘要、[作者仓库](https://github.com/schwallergroup/AdsMT) | 与原 AEGIS 吸附主题相关。仓库提供训练和数据链接，但本轮未下载数据或确认可用预训练权重；结构输入不足以自行赋予电子性质真值 |

## 读取到的既有项目资料

- SFM 当前 source revision：`2282927c2479e4d98fe120c0b6dd78997a1c7f4a`。复用 `packages/literature-mining/src/sfmsafelens_literature/` 的检索模块；检索运行时 source git status 为空。
- AEGIS 当前 revision：`9bc2ad2e784ee9045524a027210a7cfaff6ab190`。查看 README、`idea_pool/AEGIS.md`、论文规划及 `literature-mining/results/alignment-lsk/` 的说明和种子记录。
- 既有化学/迁移语料用于定位近邻，旧的自动方法抽取未全部重审。没有据本次有限目录检查断言其他分支或位置不存在模型。
- 本轮未训练模型、复现实验、调用付费 LLM 批量抽取、下载数据集或修改两个原仓库。
