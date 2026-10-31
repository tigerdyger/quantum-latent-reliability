# 阶段 4C 实现与开发验证

本阶段提供双 bank 数据、三类评价、完整 checkpoint 和运行清单的实现及开发验证。设计见[实验协议 v0.1](STAGE4_DRAFT.md)，证据见[验证索引](stage4c-validation-20261031/verification.json)。

## 实现入口

| 文件 | 作用与边界 |
| --- | --- |
| [protocol.py](../quantum_latent/protocol.py) | 校验 49 点开发网格、四角锚定、显式 35/7/7 划分及两个独立测量 bank；仅生成开发点；列出 30 个核心与 9 个 warmup 运行规格，不执行它们 |
| [evaluation.py](../quantum_latent/evaluation.py) | 枚举分布、二维先验 GH 积分与连续两次增阶检查；同 split 全池／同点 latent 置换；保留有符号 NLL 差、概率变化、rate 和 MC 原始记录 |
| [probes.py](../quantum_latent/probes.py) | posterior mean 五矩、train-only 标准化、验证集选 alpha 的 ridge；PCA、未训练编码器及直接物理统计；冻结读出器的 128-shot 检查 |
| [experiment.py](../quantum_latent/experiment.py) | samples-only CPU epoch 训练、独立随机流、Adam 与固定／warmup KL 权重、逐 epoch 记录、固定里程碑及完整续训 checkpoint |
| [build_stage4_data.py](../tools/build_stage4_data.py) | 保存／核验双 bank 开发制品；新目录保护、求解或写入失败留痕 |
| [check_stage4c.py](../tools/check_stage4c.py) | 六配置、一种子、最多两 epoch 的端到端开发检查；拒绝把 200/400 epoch 主预算交给此入口 |

训练函数只接收训练／验证快照，物理参数、精确概率和 targets 不进入优化或 checkpoint 选择。probe 可以独立使用训练 targets；验证 targets 只选 ridge alpha。每个参数点的全部快照和两个 bank 始终共享一个 split。最终数据没有生成接口选项。

续训绑定模型、优化器、完整历史、三个运行 RNG、配置、训练／验证样本散列、数据 ID、源码散列和软件环境。每个 epoch 保存恢复点，固定里程碑另存；配置或输入改变会拒绝续训。原子写保证单个文件，跨文件中断若造成日志不一致则明确拒绝自动修复，不能声称任意中断都能无损恢复。

## 开发验收证据

- 2026-10-31 首次 4C 验收：完整测试 **132 项通过**，原 67 项加本轮 65 项；另跑历史试跑 **5 项回归通过**。[完整日志](stage4c-validation-20261031/unit-tests.log)、[历史回归](stage4c-validation-20261031/pilot-tests.log)。
- 数据在 `data/development-stage4c-20261031/` 生成并复验。两个 bank 各为 `[49,256,8]`，训练／验证／开发留出为 35/7/7；最小能隙 `0.005884973029557372`，最大基态残差 `1.868701973014786e-14`。全部为既有开发范围，无最终点求解或采样。[数据复验摘要](stage4c-validation-20261031/data-verify.json)。
- 六个配置各训练 **2 epochs**，共 420 个 batch 更新；只有 **一个训练 seed**，每组使用 8,960 条训练快照。这里用 epoch 1/2 保存与读出、每 epoch 验证来检验接口，不能替代正式的 200/400 epoch、五 seed 或收敛证据。
- 每个 VAE 的 epoch 1/2 各自拟合一套 probe。PCA、直接统计和配对随机编码器各只记录一份；没有复制成多个独立 seed。128-shot 重新估计特征，复用原 256-shot 读出器。
- 分布与依赖评价只在最后的 epoch 2 执行。五个 VAE 均在 40→64→96 阶的连续两次比较通过预定经验阈值；无 latent AR 走精确枚举。六组最大归一化误差约 `6.84e-8`。这不证明更充分训练后的积分也必然收敛。
- 分布目标为 **35 个训练点的等权精确混合分布**。调用层先取均值，因此原始指标中的 `target_point_count=1` 表示传入一个混合概率向量，并不是只有一个物理训练点。依赖检查只使用 7 个开发留出点的独立读出快照，各 20 次 MC 重复；AR 的打乱敏感度为零。
- 运行总墙钟约 **17.20 秒**，包含六组短训练和评价。首次优化器初始化等开销不均匀，此时间不能直接当作 39 次完整实验的耗时保证。
- 续训测试验证连续两 epoch 与一 epoch 后恢复到两 epoch 的模型、优化器、RNG 和训练历史逐项一致；改变验证频率不影响训练权重。另以独立解析／数值 oracle 检查 GH 高斯矩、AR 概率、ridge 缩放、完整二阶矩、直接物理量和 signed 负干预结果。

开发测试过程中修正过一项测试自身的非法 epoch 预期，并补齐 RNG 描述、checkpoint 清单、原精度二值性和 NLL 溢出的拒绝检查。故障注入测试是对失败处理的验证，不是性能实验。

后续修复与复验见[代码审查记录](PRE4D_AUDIT.md)，包括直接基线的 128-shot 检查和分布指标的 35 点计数。上列测试数量、耗时和 `target_point_count=1` 均对应首次 4C 制品。

完整本地原始指标、逐点特征、冻结 probe/PCA 映射、训练日志及 checkpoint 保存在 `work/stage4c-validation-20261031/run-01/`。其中 `results.json` 和 `runs/` 不加入文件白名单，避免把拟合映射或模型权重随小型证据上传；可共享的验证索引保留其散列、状态与复现命令。配置清单 [planned-runs.json](stage4c-validation-20261031/run-01/planned-runs.json) 只登记 39 次后续运行，本轮没有执行这份正式清单。

## 复现命令

从仓库根目录执行；下面的输出目录须尚不存在，已有原始制品不覆盖：

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s work/topic-a-pilot-20261025 -p test_pilot.py -v
.venv/bin/python tools/build_stage4_data.py --protocol configs/stage4-draft.json --output data/my-stage4c-development
.venv/bin/python tools/build_stage4_data.py --verify data/my-stage4c-development
.venv/bin/python tools/check_stage4c.py --protocol configs/stage4-draft.json --data data/my-stage4c-development --output work/my-stage4c-check --epochs 2
```

数据生成使用 v0.1 配置，完整输入保存在本地制品的 `protocol.json`，历史输入散列保持不变。
