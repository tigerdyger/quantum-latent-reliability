# 阶段 8E：全文一致性核对

核对范围为 `report/sections/` 的 14 个片段、三张图、两张表，以及冻结协议和保存结果。摘要、引言、方法、结果、讨论和结论的科学内容一致。

## 局部修正

- 表 2 的 `five initializations` 改为 `five seeds`，与第 3.3 节所述初始化及后续训练随机性一致。生成器同步修正，[当前表格](../report/tables/table2/run-02/table2.md)与正文相同；两个数值 CSV 和 24 个数值单元格均保持原样，`run-01` 保留。
- 第 3.1 节的数据划分说明补上图 1 引用。
- 在首次相关使用处展开 KL、MLP、NLL、MSE、RMSE、PCA，统一缩写与全称的对应。

修改前的五个正文片段和表格生成器保存在本地 `report/revisions/stage8e-before-20261108/`；具体改动与散列见[总核验](stage8e-consistency-20261108/verification.json)。

## 核对依据

| 内容 | 核对结果与证据 |
| --- | --- |
| 物理、模型、训练与评价 | 14 项方法检查与协议、E01、seal 和实现一致；核对 30 次核心运行、9 次 warmup、60 个最终 checkpoint 的保存记录。[方法核对](stage8e-consistency-20261108/methods-review.json) |
| 数值与比较范围 | 从保存值复算 94 组汇总、390 个种子值及 34 组配对对比的 134 个差值；展示精度、基线优势与反例一致。[结果核对](stage8e-consistency-20261108/results-review.json) |
| 图表 | 查看三张现有 PNG；图 2 的 11 个数值分组和一个 N/A、图 3 的 18 个配对分组与来源一致；表 2 的 96 条保存值生成 24 个单元格。[图表核对](stage8e-consistency-20261108/artifacts-review.json) |
| 主线与引文 | 14 个片段的结论范围和九项论文引文与既有来源凭据一致；本轮未重新检索或阅读外网全文。[结构核对](stage8e-consistency-20261108/structure-review.json) |

本轮未训练、运行模型评价或重跑模型测试。核查过程曾将 S6 汇总中的 `core_matched` 当作原 CSV 的标签；改为连接 `core` 中对应的三个种子后通过，实验记录未改。

AI 声明按用户后续要求恢复为三句话，覆盖 handout 第 2 页要求的工具用途、核验方式和个人决策贡献；具体事实见 [AI 使用记录](AI_USE_LOG.md)。

## 排版与交付待办

- 统一第 3／4 节总标题和小节层级，装入图 1 与表 1；再检查 A4、Arial 10pt、单栏和正文页数。

正式参考文献与软件引用见[阶段 8F](STAGE8F.md)；最终环境复现、ZIP 与官方提交要求核对按项目计划分别开展。
