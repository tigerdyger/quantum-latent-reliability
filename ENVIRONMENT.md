# 本地开发环境

独立环境位于仓库根目录的 `.venv/`。开发平台为 Apple Silicon、macOS 26.6.2，版本固定为 Python 3.12.13、NumPy 2.5.2、PyTorch 2.13.0、SciPy 1.18.0。SciPy 用于高阶 Gauss–Hermite 节点与权重计算。

## 安装

从仓库根目录执行以下命令。已有 `.venv` 时先确认其用途，不覆盖其他项目的环境。

1. `uv venv --python 3.12.13 .venv`
2. `uv pip sync --python .venv/bin/python requirements-macos.lock --require-hashes`
3. `uv pip check --python .venv/bin/python`

`.python-version` 固定 Python 版本；`requirements-macos.in` 列出直接依赖；`requirements-macos.lock` 固定本次解析的完整依赖版本与安装包 SHA-256。无需激活环境，直接调用 `.venv/bin/python` 即可。

当前锁文件包含 12 个依赖包；本地 `uv pip check` 对这 12 个包的兼容性检查通过。此前审查记录中的 11 个包对应加入 SciPy 前的环境。

## 检查

从仓库根目录运行物理、数据、模型、训练、评价与文献入口测试：

`.venv/bin/python -m unittest discover -s tests -v`

从仓库根目录运行原试跑的测试：

`.venv/bin/python -m unittest discover -s work/topic-a-pilot-20261025 -p test_pilot.py -v`

测试包括掩码、概率归一化、短步优化、latent 连接对照和物理数据检查，不执行完整模型训练。环境隔离已检查：没有继承系统 site-packages，NumPy 和 PyTorch 均从本仓库 `.venv` 导入。

文献检索入口只需要 Python 标准库，SFM 依赖快照含 `fcntl`，目前支持 macOS/Linux，未处理 Windows 原生兼容。

训练和评价实现限定 CPU，训练为 float32，积分节点、累加及 ridge 为 float64。运行命令见[阶段 3](work/STAGE3.md)、[阶段 4C](work/STAGE4C.md)与[阶段 4D](work/STAGE4D.md)，原有测试和依赖兼容性证据见[审查记录](work/PRE4D_AUDIT.md)。

阶段五图表使用独立的 `work/.stage5-plot-venv/`，Python 3.12.13、Matplotlib 3.11.2，完整版本清单见 [plot-requirements.txt](work/stage5-validation-20261031/plot-requirements.txt)。该环境只读取已保存的结果并绘图；模型计算继续使用根目录固定环境。复建绘图环境可用 `uv venv --python 3.12.13 work/.stage5-plot-venv`，再运行 `uv pip sync --python work/.stage5-plot-venv/bin/python work/stage5-validation-20261031/plot-requirements.txt`。

## 更新边界

需要升级依赖时，先修改直接依赖，再运行 `uv pip compile requirements-macos.in --python .venv/bin/python --generate-hashes --output-file requirements-macos.lock`，安装并重新测试。不要为了追求新版本直接刷新历史实验环境。

当前锁文件用于 macOS 开发；Linux/GPU 环境需另行解析和验证，不能把本机测试视为跨平台保证。不同 BLAS 或硬件的浮点结果可能不同，后续数据检查同时记录散列和数值容差。
