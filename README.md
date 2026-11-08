# Quantum Latent Reliability

研究自回归解码器的上下文范围如何影响量子测量数据的分布拟合、潜在表征中的物理信息，以及解码器对潜变量的依赖。项目起于 SC4001 Group Project，优先完成课程要求，再根据实验结果决定是否继续研究。

采用 N=8 的含次近邻耦合横场 Ising 链，在 Z 基采样，比较因子化 VAE、短前缀 VAE、全前缀 VAE 和无潜变量的自回归模型。项目定位为已有方法上的受控量子可靠性研究，不预设“上下文越长，表征越差”。

## 项目入口

- [项目计划](work/PROJECT_PLAN.md)：阶段、完成标准、进度和课程交付要求。
- [阶段 2](work/STAGE2.md)与[环境说明](ENVIRONMENT.md)：物理约定、数据接口、复现命令与测试边界。
- [阶段 3](work/STAGE3.md)：四组模型、真实前缀训练、逐位生成及开发验证。
- [阶段 4 方案](work/STAGE4_DRAFT.md)：实验设计、文献依据与配置。
- [阶段 4C](work/STAGE4C.md)：数据双 bank、三类评价、可恢复训练及运行清单。
- [阶段 4D](work/STAGE4D.md)：完整预算开发验收、积分修订、资源成本与协议版本。
- [阶段 5](work/STAGE5.md)：五种子核心实验、两组容量比较、训练曲线与三轴评价。
- [阶段 6](work/STAGE6.md)：三个配对种子的 KL warmup、预算及指标稳健性，包含读出改善与排序反例。
- [阶段 7](work/STAGE7.md)：冻结后的 36 个新参数点、60 个 checkpoint 最终评价、逐种子比较与复现证据。
- [阶段 8A](work/STAGE8A.md)：课程报告主线、页数预算、图表方案与主张—证据对应。
- [阶段 8B](work/STAGE8B.md)：图 2／3、表 2、英文结果小节 4.1–4.4，以及数据来源与复现。
- [阶段 8C](work/STAGE8C.md)：方法小节 3.1–3.4、流程图 1、模型配置表 1、来源核查与方法引文。
- [阶段 8D](work/STAGE8D.md)：摘要、第 1 节引言、第 2 节已有技术、第 5 节讨论、第 6 节结论、AI 使用声明，以及论证与文献依据。
- [阶段 8E](work/STAGE8E.md)：全文一致性核对、种子术语与引用修正、图表和来源检查。
- [阶段 8F](work/STAGE8F.md)：正式参考文献、软件引用、出版信息与正文引文对应。
- [阶段 8G](work/STAGE8G.md)：整篇 PDF 初稿、组装脚本、字体／页数与内容完整性检查。
- [阶段 8H](work/STAGE8H.md)：独立交付环境、移位运行、候选 ZIP 清单与[集中复现说明](REPRODUCING.md)。
- [阶段 8I](work/STAGE8I.md)：本地 ZIP、解包测试与[课程主窗口交接说明](work/FINAL_HANDOFF.md)。
- [进入 4D 前审查](work/PRE4D_AUDIT.md)：问题修复、验证证据和复现命令。
- [定向查重](work/targeted-literature-20261026/FINDINGS.md)：直接重叠的工作、可参考项目和收窄后的贡献定位。
- [开题说明](work/PROJECT_BRIEF.md)：已有工作、研究问题、试跑结果与局限。
- [开发试跑](work/topic-a-pilot-20261025/README.md)：代码、测试和历史指标。
- [文献检索入口与 SFM 来源](vendor/sfm-discovery/README.md)：独立检索入口、原始调研结果及离线完整性检查。
- [迁移记录](work/MIGRATION.md)：来源、保存范围和环境边界。
- [AI 使用记录](work/AI_USE_LOG.md)：协助内容与实际检查记录。
- [NTU CCDS 课程仓库](https://github.com/tigerdyger/NTU-CCDS-Courses)：课程学习记录；项目入口位于 `assignments/sc4001/programming-assignments/group-project/`。

## 运行与保存范围

根目录 `.venv` 使用 Python 3.12.13、NumPy 2.5.2、PyTorch 2.13.0 和 SciPy 1.18.0，安装方法见[环境说明](ENVIRONMENT.md)。

在仓库根目录检查新接口与原有试跑：

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s work/topic-a-pilot-20261025 -p test_pilot.py -v
```

开发数据由 `configs/development-small.json` 配置，使用 `tools/build_development_data.py` 生成到新的本地目录；命令与实际数值检查记录见阶段 2。程序拒绝覆盖已有输出，生成的数据不进入 Git。

完整预算开发验收使用 [tools/check_stage4d.py](tools/check_stage4d.py)：六个核心配置与一个 full-prefix warmup 使用独立开发 seed，在 200 epochs 退出训练进程，再由新进程续训至 400。各 checkpoint 的评价、运行成本和失败记录单独保存；这些开发运行不并入正式多 seed 统计。配置与复现命令见[阶段 4D](work/STAGE4D.md)。

文献发现所需的 SFM 模块保存在 `vendor/sfm-discovery/`，三轮原始检索结果保存在原 `work/` 子目录。新入口 `tools/literature_discovery.py` 默认只显示查询，不联网；使用 `--verify-archive` 可离线复核保存的结果。旧脚本保留原样作为历史证据。模型权重审计仍需要未上传的本地 checkpoint。

此仓库是项目的唯一日常开发位置，目前保持私有。Git 采用逐文件白名单，保存计划、代码、依赖说明、小型实验记录，以及用户授权归档的文献元数据和 SFM 模块快照。模型数据、权重、课程原件、环境、报告与提交包默认不上传。改为公开前须重新审查授权、引用、个人信息和文件范围，截止日期经过后不会自动公开。
