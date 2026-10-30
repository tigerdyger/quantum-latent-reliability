# 2026-10-26 定向检索记录

目的：核查既定项目与量子概率 VAE、局部自回归解码器、表征探针和 latent 使用评价的重叠。结论见 [FINDINGS.md](FINDINGS.md)。本轮不下载全文语料、作者数据或模型，不调用付费文献抽取。

## 两条证据路径

**自动元数据检索尝试。** 复用已迁入的 SFM 模块，通过项目入口加载 [queries.json](queries.json)。计划含 10 组 arXiv 查询，首发日期范围 1991-01-01 至 2026-10-26，每组最多导出 20 条、按相关度取前部结果；即使运行成功也不是穷尽检索。

实际执行到第 2 组即停止：第一组请求超时，第二组 HTTP 429。导出 0 条，处理 2/10 组，状态为 `completed_with_source_failures`。**0 条是服务失败，不是不存在相关文献。** 未持续重试；原始 [manifest](metadata-run/manifest.json)及 [失败日志](metadata-run/search_logs/search_log.csv)保留。

**网页发现与引用追踪。** 同时通过公开网页检索、已知论文参考文献和作者项目链接，阅读原始论文的相关方法与实验段。FINDINGS 逐项记录本轮核读的 10 个来源及阅读深度；1910.03957 仅摘要，其余也不笼统称为逐页全文精读。网页搜索的完整排名没有归档，因此本记录是可复核的来源/章节清单，不是可完全重放的系统综述。它与失败的自动导出分开计数。

原有三轮检索记录保持原样。不能把本轮人工核读清单直接加到旧唯一数上，因为来源可能重复，也未重新做跨渠道全量去重。

## 复核命令

仅查看计划，不联网、不写文件：

```sh
.venv/bin/python tools/literature_discovery.py --query-plan work/targeted-literature-20261026/queries.json
```

本轮实际联网命令如下；输出目录已经存在，重跑会拒绝覆盖。今后如需再检索，使用新目录并明确保留两次结果：

```sh
.venv/bin/python tools/literature_discovery.py --query-plan work/targeted-literature-20261026/queries.json --output work/targeted-literature-20261026/metadata-run --allow-network
```

`manifest.json` 保存入口、上游模块、查询计划和产物散列。`--verify-archive` 校验的是迁移前的三轮历史文件，不把它当作新研究结论或网页来源的完整性证明。

## 判断标准

查重同时看任务、测量类型、模型、对照与评价，不只看题目中的关键词。通用方法先例与量子任务先例都计入。尚未找到完全相同的联合实验，只能支持一个有条件的课程定位，不能证明论文首创性。
