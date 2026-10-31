# SFM 文献发现模块快照

本目录保留本项目 2026-10-25 调研使用的 [SFMSafeLens](https://github.com/AI4QC/SFMSafeLens) 元数据发现模块。来源 revision 为 `2282927c2479e4d98fe120c0b6dd78997a1c7f4a`，15 个 Python 文件与上游逐字相同；包含历史清单记录的 `discovery/cli.py`，未复制整个 SFM 项目。

[LICENSE](LICENSE) 保留上游 MIT 许可及 AI4PhysSci Lab @ HKUST 归属。[provenance.json](provenance.json) 列出原路径、代码散列及迁移时已有调研档案的散列。档案散列用于检查迁移完整性，不替代原始检索时间与来源记录，也不证明搜索穷尽了文献。

这部分代码只用 Python 标准库；由于上游 `_runtime.py` 导入 `fcntl`，原样快照支持 macOS/Linux，不保证 Windows 原生运行。没有复制 SFM 的数据、模型、环境或 LLM/付费调用流程。OpenAlex 解析器因上游导入关系保留，本项目的新入口只允许 arXiv。

## 本项目入口

从项目根目录运行；默认只显示旧查询的执行计划，不联网、不写文件：

```bash
.venv/bin/python tools/literature_discovery.py --survey broad
.venv/bin/python tools/literature_discovery.py --survey refined
.venv/bin/python tools/literature_discovery.py --survey focused
.venv/bin/python tools/literature_discovery.py --verify-archive
```

需要重新检索时，单独指定新输出目录并显式允许联网：

```bash
.venv/bin/python tools/literature_discovery.py --survey focused \
  --allow-network --output artifacts/literature/new-focused-run
```

输出目录必须不存在。入口执行命中数预检，记录失败，不将接口错误当成零命中；两次来源失败后停止。它复用历史查询及日期上限，但重新请求 arXiv 可能取得更新后的元数据，不能视为原检索的逐字复现。

原有 `work/` 下的四个调研脚本保持不变，其中旧入口仍记录原 SFM 的本机绝对路径。日后运行使用上面的独立入口；离线检查不会执行或改写历史脚本、审计 JSON 或结果。

`--query-plan` 支持项目自定义查询，不能与 `--survey` 同时指定。默认仍为 dry-run；示例与实际失败日志见[定向检索记录](../../work/targeted-literature-20261026/PROTOCOL.md)。自定义计划限制每组最多 20 条，包含截止日期查询条件。

入口逐条检查返回记录的首发日期：按 UTC 判断 `published` 不晚于截止日；缺失、非法或超期时间均中断导出，保留原始响应、错误与散列，不记为零命中。后续修订日期可以晚于截止日期。离线反例与验证证据见[代码审查](../../work/PRE4D_AUDIT.md)。
