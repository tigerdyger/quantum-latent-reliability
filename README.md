# Quantum Latent Reliability

研究自回归解码器的上下文范围如何影响量子测量数据的分布拟合、潜在表征中的物理信息，以及解码器对潜变量的依赖。项目起于 SC4001 Group Project，优先完成课程要求，再根据实验结果决定是否继续研究。

目前采用 N=8 的含次近邻耦合横场 Ising 链，在 Z 基采样，比较因子化 VAE、短前缀 VAE、全前缀 VAE 和无潜变量的自回归模型。已完成小规模可行性试跑、独立开发数据接口，以及四组模型的本地实现与自动验收；用户模型流程复核、正式实验协议、多种子比较和最终测试尚未完成。已有结果不支持“上下文越长，表征必然越差”的结论。查重确认方法上有直接先例，项目定位为已有方法上的受控量子可靠性研究，不声称新架构。

## 项目入口

- [项目计划](work/PROJECT_PLAN.md)：阶段、完成标准和课程交付要求。阶段 3 本地实现与自动验收完成，阶段 4 方案已于 2026-10-31 获用户同意推进，待实现验收后冻结。
- [阶段 2](work/STAGE2.md)与[环境说明](ENVIRONMENT.md)：物理约定、数据接口、复现命令与测试边界。
- [阶段 3](work/STAGE3.md)：四组模型、真实前缀训练与逐位生成、67 项测试及 5 项历史回归和有界开发验收。
- [阶段 4 方案](work/STAGE4_DRAFT.md)：用户已审阅同意推进的 v0.1 设计、文献依据与配置；下一步实现评价和运行支持，再做开发验收及协议冻结。
- [定向查重](work/targeted-literature-20261026/FINDINGS.md)：直接重叠的工作、可参考项目和收窄后的贡献定位。
- [开题说明](work/PROJECT_BRIEF.md)：已有工作、研究问题、试跑结果与局限。
- [开发试跑](work/topic-a-pilot-20261025/README.md)：代码、测试和历史指标。
- [文献检索入口与 SFM 来源](vendor/sfm-discovery/README.md)：独立检索入口、原始调研结果及离线完整性检查。
- [迁移记录](work/MIGRATION.md)：来源、保存范围和环境边界。
- [AI 使用记录](work/AI_USE_LOG.md)：协助内容与实际检查记录。
- [NTU CCDS 课程仓库](https://github.com/tigerdyger/NTU-CCDS-Courses)：课程学习记录；项目入口位于 `assignments/sc4001/programming-assignments/group-project/`。

## 运行与保存范围

2026-10-31 用户已授权同步阶段四方案，以及阶段二、三通过验收的代码、测试、依赖说明和小型验收记录；同时纳入此前授权的文献元数据及保留署名的 SFM 快照。正式评价程序、主实验和最终测试尚未完成，模型数据、权重、环境目录、课程原件和提交包继续留在本地。

当前保留历史 `work/` 布局和试跑源码。根目录 `.venv` 已独立安装并验证 Python 3.12.13、NumPy 2.5.2 和 PyTorch 2.13.0，安装方法见 [环境说明](ENVIRONMENT.md)。

在仓库根目录检查新接口与原有试跑：

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s work/topic-a-pilot-20261025 -p test_pilot.py -v
```

开发数据由 `configs/development-small.json` 配置，使用 `tools/build_development_data.py` 生成到新的本地目录；命令与实际数值检查记录见阶段 2。程序拒绝覆盖已有输出，生成的数据不进入 Git。

文献发现所需的 SFM 模块保存在 `vendor/sfm-discovery/`，三轮原始检索结果保存在原 `work/` 子目录。新入口 `tools/literature_discovery.py` 默认只显示查询，不联网；使用 `--verify-archive` 可离线复核保存的结果。旧脚本保留原样作为历史证据。模型权重审计仍需要未上传的本地 checkpoint。

此仓库是项目的唯一日常开发位置，目前保持私有。Git 采用逐文件白名单，保存计划、代码、依赖说明、小型实验记录，以及用户授权归档的文献元数据和 SFM 模块快照。模型数据、权重、课程原件、环境、报告与提交包默认不上传。改为公开前须重新审查授权、引用、个人信息和文件范围，截止日期经过后不会自动公开。
