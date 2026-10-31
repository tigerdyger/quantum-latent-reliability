# 阶段 4D：完整预算验收与协议冻结

## 验收范围

沿用 49 个开发参数点、35/7/7 分组及两个独立的 256-shot bank。开发种子 `2026103101` 及其派生随机流与正式五个种子、数据生成和划分随机流分离。

验收覆盖六个核心配置及预先指定的 `full_w32` warmup 对照。每个配置训练至 200 epoch 后退出子进程，在新进程恢复至 400 epoch；检查 200 checkpoint 散列及前 200 epoch 历史保持一致。每次完整验收共 98,000 次 batch 更新。

- 在 50/100/200/400 checkpoint 分别拟合并保存固定规则的读出器；AR 的潜在读出记为不适用。
- 在 200/400 检查分布拟合、物理信息读出、latent 依赖；使用独立读出 bank，并保留固定映射的 128-shot 检查。
- PCA、直接统计量及配对随机编码器基线各计算一次。AR 的实测 rate、两类置换干预的逐点值和逐次原始记录须为零。
- 验收检查完整执行、有限评价、积分稳定性、跨进程恢复及源码／数据一致性，不以分数高低或模型排名作为通过条件。

## 积分精度修订

原 v0.1 的 `40/64/96/128` 阶序在完整预算下有三个 checkpoint 未解：`factorized_w32@400`、`factorized_w60@200`、`factorized_w60@400`。首次验收用时 139.448 秒，其余门槛通过，整体记为 `rejected`；原结果、权重、配置和源码保存在 `stage4d-validation-20261031/run-01/`，没有覆盖。

v0.2 把固定阶序扩为 `40/64/96/128/192/256/384/512`，改用 `scipy.special.roots_hermitenorm`。标准正态节点不再乘 `sqrt(2)`，二维权重除以 `2π`，继续在 float64 log 空间累加。零尾权重保留为 `-inf`，不加入概率 floor，也不重新归一化模型分布。SciPy 对超过 150 阶使用稳定渐近算法；NumPy 原接口文档只声明测试至 100 阶。[SciPy 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.roots_hermitenorm.html)、[NumPy 文档](https://numpy.org/doc/stable/reference/generated/numpy.polynomial.hermite.hermgauss.html)。

相邻两阶 KL 变化和 Q 的 TV 变化阈值仍为 `1e-4`，需连续两次通过；归一化误差阈值仍为 `2e-5`。模型、优化器、训练预算、数据划分、probe、种子和统计规则保持原设计。原始协议及修订理由随冻结版本保存。

独立调查对比了低阶 NumPy 节点、高阶解析高斯矩和极尾权重行为；在原三个 checkpoint 上，首次满足停止规则的阶数分别为 256、192、512。最后一项的 384→512 变化为 ΔKL `1.3231e-6`、TV `4.5072e-6`，归一化误差 `5.6413e-9`。具体证据见[调查摘要](stage4d-validation-20261031/quadrature-investigation-summary.json)。这些是经验数值稳定性检查，不是严格积分误差上界；将来达到 512 阶仍未解的结果继续保留，并限制其精细排名。

## 完整复验与资源成本

修订后的 `run-02` 用时 **320.713 秒**，七配置均完成 400 epoch 和跨进程恢复，28 个 checkpoint 的读出记录及 14 个主要评价点通过检查。所有积分尝试的最大归一化误差为 `2.321e-8`。

| 配置 | 训练含进程与保存（秒） | 评价（秒） | 200 / 400 积分阶数 |
| --- | ---: | ---: | --- |
| factorized_w32 | 13.22 | 25.05 | 96 / 256 |
| short_w32 | 13.22 | 5.25 | 96 / 96 |
| full_w32 | 13.44 | 5.27 | 96 / 96 |
| ar_w32 | 8.86 | 0.23 | 精确枚举 / 精确枚举 |
| factorized_w60 | 15.57 | 180.65 | 192 / 512 |
| short_w43 | 14.35 | 7.07 | 96 / 96 |
| full_w32 warmup | 13.00 | 5.22 | 96 / 96 |

两次完整验收的 28 对 checkpoint，模型、优化器、随机状态、训练历史及除源码散列外的训练契约逐项相同，见[复跑核对](stage4d-validation-20261031/repeated-training-check.json)。两次运行使用同一开发种子，只提供复现证据。

依据此次单线程 CPU 实测，六核心配置各乘五个 seed、代表性 warmup 成本乘九，预计 39 次训练及开发评价约 **28 分钟**，其中训练约 8.5 分钟、评价约 19.4 分钟。可按两倍估算预留约 56 分钟；这只是排期余量，不是置信区间或耗时保证。不同 seed 可能需要不同积分阶数。训练制品估计约 31.3 MiB，另加原始评价记录和日志；最终新点评价、环境安装及报告制作不在估算内。计算依据见[资源估算](stage4d-validation-20261031/resource-estimate.json)。

## 冻结产物与证据

- [协议 v1.0](stage4-frozen-v1.0/protocol-v1.0.json)、[文字勘误 E01](stage4d-audit-20261031/stop-rule-erratum.json)与[正式运行清单](stage4-frozen-v1.0/planned-runs.json)：30 次核心训练、9 次 warmup；主 checkpoint 200，统一预算对照 400。
- [冻结 manifest](stage4-frozen-v1.0/manifest.json)与[校验结果](stage4d-validation-20261031/freeze-check.json)：协议 SHA-256 为 `244ec4e32dd32bcf3194f1ee2370d8cbba5a6d01190cfefb28739c313390f806`，18 个运行／依赖文件有逐文件快照和散列。
- [接受记录](stage4d-validation-20261031/run-02/acceptance.json)与[首次拒绝记录](stage4d-validation-20261031/run-01/acceptance.json)：包含原始结果散列、环境、逐配置成本及积分过程。
- [172 项当前测试](stage4d-validation-20261031/unit-tests-final.log)及[5 项历史回归](stage4d-validation-20261031/pilot-tests-final.log)本次重新通过；[验证索引](stage4d-validation-20261031/verification.json)集中记录命令与文件散列。

冻结确认的是比较规则、实现检查和资源可行性。开发运行仍显示部分指标对 200→400 预算敏感，因此保留两预算报告，不能声称模型已经充分训练或把开发指标当作多 seed 结论。正式清单及最终 36 点在后续阶段执行；原草案的 `static_checks`、`implementation_progress` 保留各自历史检查含义。

E01 将 `stop_rule` 中遗留的“96 or 128”更正为“`quadrature_orders` 中首次满足条件的较高阶数”，仍要求连续两次相邻比较通过。活动草案只改此文字字段，原冻结目录、接受记录和运行源码保持原字节；旧接受记录仍只对应原草案散列。勘误与原冻结包分别校验，见[勘误检查结果](stage4d-audit-20261031/erratum-verification.json)。

## 复现

从仓库根目录使用固定环境执行，所有输出目录均须是新目录：

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s work/topic-a-pilot-20261025 -p test_pilot.py -v
.venv/bin/python tools/build_stage4_data.py --verify data/development-stage4c-20261031
.venv/bin/python tools/check_stage4d.py \
  --protocol work/stage4-frozen-v1.0/draft.json \
  --data data/development-stage4c-20261031 \
  --output work/stage4d-reproduction
.venv/bin/python tools/freeze_protocol.py --verify work/stage4-frozen-v1.0
.venv/bin/python work/stage4d-audit-20261031/verify_erratum.py
```

只保存源码的副本没有开发数据时，用 `tools/build_stage4_data.py --protocol work/stage5-validation-20261031/development-generation-protocol.json --output data/development-reproduction` 重新生成，再将验收命令的 `--data` 指向新目录。此文件保存原数据生成配置的字节；后来冻结草案虽使用相同的数据设计，其文字变更会改变数据 manifest 中的配置散列，因此不能代替原生成文件。阶段五已核验重建的配置、数组和 manifest 均与原件一致，见[重建证据](stage5-validation-20261031/data-reproduction.json)。浮点环境变化可能改变制品散列，必须先验证数据和依赖，不能将不同环境的差异静默当成相同数据。

`freeze_protocol.py` 校验接受记录、协议、真实开发制品及明确列出的 18 个运行／依赖文件，再创建新目录。冻结包包含版本协议、39 次计划清单、接受记录、开发数据 manifest 和源码快照；模型数据、拟合映射与权重保存在本地验收目录。校验散列用于检查一致性，不能自行证明一份伪造记录真实发生过。
