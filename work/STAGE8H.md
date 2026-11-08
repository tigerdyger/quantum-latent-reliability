# 阶段 8H：交付环境与候选文件清单

在新的 Python 3.12.13 环境中，从移位后的源码副本实际通过 306 项测试和 5 项历史回归。12 个依赖按原锁文件及哈希安装，兼容性与导入隔离检查通过；原实验环境保持原样。本轮验证平台仍为 Apple Silicon macOS。

49 点开发数据的 `protocol.json`、`arrays.npz`、`manifest.json` 与原件逐字节相同，并通过阶段五输入校验。四类模型的六个配置各完成一轮短训练和评价。正式训练、warmup 与最终评价沿用原有实验，本轮只核验交付运行链。

## 复现入口

[REPRODUCING.md](../REPRODUCING.md)集中列出安装、测试、数据生成、完整训练、最终评价和图表重建命令。

新增 [check_delivery_environment.py](../tools/check_delivery_environment.py)实际运行两组测试，记录退出码、日志散列和测试前后源码散列。它生成的凭据已通过阶段七接口检查；输出目录已存在、依赖缺失、测试失败或源码漂移时拒绝成功，失败凭据保留。

原阶段七 seal 和测试凭据绑定历史路径、源码与制品。新目录完整复现采用新的测试凭据和 seal，旧记录保持原样。原机 replay 路线仍见 [STAGE7.md](STAGE7.md)。

## 候选 ZIP 内容

[逐文件清单](stage8h-delivery-20261108/package-manifest.json)列出源路径、包内路径、大小和 SHA-256；实际 ZIP 与解包核验见[阶段 8I](STAGE8I.md)。候选内容为：

- 已审阅的报告 PDF，以及可单独编译的 TeX、BibTeX 和三张图。
- 计算、训练、评价、图表代码及其测试；冻结协议、E01 和数据生成配置。
- 依赖锁文件、英文复现说明和 AI 使用声明。
- 已有紧凑结果、必要的测试夹具和带许可证的文献检索源码。

候选包不含环境、权重、快照数组、课程原件、文献全文、Git 历史、缓存和旧报告构建目录。完整实验制品仍保存在原工作区；复现说明给出从头生成它们的命令。

## 本轮证据

- [环境](stage8h-delivery-20261108/environment.json)与[安装命令](stage8h-delivery-20261108/environment-commands.json)。
- [移位源码清单](stage8h-delivery-20261108/source-copy-manifest.json)、[首次测试](stage8h-delivery-20261108/tests.json)与[修订后入口生成的凭据](stage8h-delivery-20261108/portable-pretest-v2/pretest.json)。
- [数据复现](stage8h-delivery-20261108/data-reproduction.json)、[短流程命令](stage8h-delivery-20261108/smoke-commands.json)与[凭据入口检查](stage8h-delivery-20261108/checker-verification.json)。
- [交付核验汇总](stage8h-delivery-20261108/verification.json)。原始日志、生成数据与短运行权重保存在同目录的忽略路径中。

最新提交要求交回课程主窗口复核。当前没有 push 或提交。
