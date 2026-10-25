# Quantum Latent Reliability

研究自回归解码器的上下文范围如何影响量子测量数据的分布拟合、潜在表征中的物理信息，以及解码器对潜变量的依赖。项目起于 SC4001 Group Project，优先完成课程要求，再根据实验结果决定是否继续研究。

目前采用 N=8 的含次近邻耦合横场 Ising 链，在 Z 基采样，比较因子化 VAE、短前缀 VAE、全前缀 VAE 和无潜变量的自回归模型。已完成小规模可行性试跑；正式实验协议、多种子比较和最终测试尚未完成。已有结果不支持“上下文越长，表征必然越差”的结论。

## 项目入口

- [项目计划](work/PROJECT_PLAN.md)：阶段、完成标准和课程交付要求。阶段 1 已完成，阶段 2 正在进行。
- [开题说明](work/PROJECT_BRIEF.md)：已有工作、研究问题、试跑结果与局限。
- [开发试跑](work/topic-a-pilot-20261025/README.md)：代码、测试和历史指标。
- [迁移记录](work/MIGRATION.md)：来源、保存范围和环境边界。
- [AI 使用记录](work/AI_USE_LOG.md)：协助内容与实际检查记录。
- [NTU CCDS 课程仓库](https://github.com/tigerdyger/NTU-CCDS-Courses)：课程学习记录；项目入口位于 `assignments/sc4001/programming-assignments/group-project/`。

## 运行与保存范围

当前保留原有 `work/` 布局，避免迁移时改变相邻模块的导入关系。试跑需要 Python 3.12、NumPy 和 PyTorch，直接依赖版本见 [requirements-pilot.txt](work/topic-a-pilot-20261025/requirements-pilot.txt)。独立环境的安装验证属于阶段 2 的后续工作。

在 `work/topic-a-pilot-20261025/` 中执行：

```sh
python -m unittest -v test_pilot.py
```

文献检索脚本另依赖本地 SFM 工具，不是试跑的运行依赖。历史文献审计需要未上传的原始检索导出；权重一致性审计需要本地 checkpoint。详情见迁移记录。

此仓库是项目的唯一日常开发位置，目前保持私有。Git 采用逐文件白名单，仅保存计划、自写代码、依赖说明和小型实验记录；数据、模型权重、课程原件、环境、报告与提交包默认不上传。改为公开前须重新审查授权、引用、个人信息和文件范围，截止日期经过后不会自动公开。
