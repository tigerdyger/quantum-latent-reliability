# 本地开发环境

独立环境位于仓库根目录的 `.venv/`，不再使用 PA1 的 Python 环境。2026-10-26 在 Apple Silicon、macOS 26.6.2 上验证：Python 3.12.13、NumPy 2.5.2、PyTorch 2.13.0；11 个依赖包兼容性检查及原有五项单元测试通过。

## 安装

从仓库根目录执行以下命令。已有 `.venv` 时先确认其用途，不覆盖其他项目的环境。

1. `uv venv --python 3.12.13 .venv`
2. `uv pip sync --python .venv/bin/python requirements-macos.lock --require-hashes`
3. `uv pip check --python .venv/bin/python`

`.python-version` 固定 Python 版本；`requirements-macos.in` 列出直接依赖；`requirements-macos.lock` 固定本次解析的完整依赖版本与安装包 SHA-256。无需激活环境，直接调用 `.venv/bin/python` 即可。

## 检查

从仓库根目录运行新物理/数据/保存与文献入口测试（2026-10-26 共 40 项通过）：

`.venv/bin/python -m unittest discover -s tests -v`

从仓库根目录运行原试跑的测试：

`.venv/bin/python -m unittest discover -s work/topic-a-pilot-20261025 -p test_pilot.py -v`

测试包括掩码、概率归一化、短步优化、latent 连接对照和物理数据检查，不执行完整模型训练。环境隔离已检查：没有继承系统 site-packages，NumPy 和 PyTorch 均从本仓库 `.venv` 导入。

2026-10-27 阶段 3 在同一环境重新验证：`tests/` 共 67 项通过，历史试跑 5 项另行通过。新增的有界开发运行命令与来源散列见 [阶段 3](work/STAGE3.md)，不需要安装新依赖。

2026-10-31 授权同步前重新执行上述两组测试，67 项及 5 项分别通过，`uv pip check` 的 11 个依赖包兼容性检查通过；日志及命令见[本次验证索引](work/pre-push-validation-20261031/verification.json)。本次未重建或升级环境。

文献检索入口只需要 Python 标准库，SFM 依赖快照含 `fcntl`，目前支持 macOS/Linux，未处理 Windows 原生兼容。

## 更新边界

需要升级依赖时，先修改直接依赖，再运行 `uv pip compile requirements-macos.in --python .venv/bin/python --generate-hashes --output-file requirements-macos.lock`，安装并重新测试。不要为了追求新版本直接刷新历史实验环境。

当前锁文件用于 macOS 开发；Linux/GPU 环境需另行解析和验证，不能把本机测试视为跨平台保证。不同 BLAS 或硬件的浮点结果可能不同，后续数据检查同时记录散列和数值容差。
