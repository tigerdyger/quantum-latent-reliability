# 进入 4D 前代码审查

审查范围包括 `quantum_latent/`、`tools/`、对应测试、开发配置及阶段四设计。[验证索引](pre4d-audit-20261031/verification.json)记录源码散列、运行命令及原始证据。

## 发现与处理

| 问题 | 触发与影响 | 修复与证据 |
| --- | --- | --- |
| 阶段二求解失败未落盘 | 合法配置含 `J2=0,h=0` 时正确拒绝零能隙，但求解发生在创建目录和异常捕获之前，配置及失败均丢失 | [数据保存入口](../tools/build_development_data.py)先校验配置、登记尝试，再求解；真实能隙拒绝、注入求解异常和中断均留痕。非法配置不建目录，已有目录不覆盖。临时重建九点数据的 identity 与原制品完全一致 |
| 评价误接受非实数输入 | `uniform_probability + 0.01j` 被转成 float64，丢弃虚部后仍返回合法分数；字符串和 object 数组也会被强制转换 | [评价模块](../quantum_latent/evaluation.py)在转换前检查原始类型，对概率和 `log_q` 均拒绝上述输入。当前真实制品为实数，已有分数未受影响 |
| 文献返回日期未逐条校验 | 离线注入首发日期 `2026-10-26`，原入口仍在截止 `2026-10-25` 的计划中报告成功；此限制此前已注明 | [检索入口](../tools/literature_discovery.py)按 UTC 检查首发时间，缺失、非法或超期均中断并保存 raw、错误和散列，不当作零命中。后续修订可晚于截止日。[修复前](pre4d-audit-20261031/literature-before.json)、[修复后](pre4d-audit-20261031/literature-after.json)均为离线模拟 |
| 分布指标的点数不直观 | 调用层先平均 35 点分布，指标记录为一条混合向量；历史记录已经说明，分数正确 | [4C 入口](../tools/check_stage4c.py)直接传入 35 行概率，由评价模块等权平均；`target_point_count` 现为 35，分数逐项不变 |
| 直接统计基线缺少低采样验收 | 原 4C 已保存其他读出方法的 128-shot 检查，但直接统计只有 256-shot 分数 | 补同样的前 128 条读出快照、同样 7 个开发留出点的直接统计误差；不新增拟合或模型选择 |

七项新增回归测试覆盖上述缺口，包括非法输入和中断子案例。

## 验证证据

- [完整测试](pre4d-audit-20261031/unit-tests.log)：139 项通过；[历史回归](pre4d-audit-20261031/pilot-tests.log)：5 项通过。11 个已安装依赖包兼容性检查通过；37 份历史文献文件和 15 个 SFM 源码散列离线核验通过。
- [独立物理检查](pre4d-audit-20261031/physics-crosscheck.json)：用显式位运算重算 49 个开发点的 C1、C2、m²，最大差为零；归一化、全局翻转、平移检查通过。一个已保存开发坐标的小扰动有限差分验证通过，C1/C2 误差小于 `1.1e-10`。这是 float64 数值一致性检查，不是解析证明。
- [独立积分检查](pre4d-audit-20261031/evaluation-oracle.json)：对一个非零、两个 latent 维度均参与的合成解码器，用独立 NumPy 公式和二维稠密积分对照 GH40，最大概率误差约 `3.61e-16`。该检查不保证所有训练后模型的积分收敛。
- [续训检查](pre4d-audit-20261031/resume_crosscheck.json)：合成数据上分别检查 latent=0/2，连续 12 epochs 与 5+7 续训完全一致，覆盖非整除 batch、每三 epoch 验证及 warmup 跨越；比较模型、优化器、RNG、历史以及全部已登记里程碑。临时权重已随临时目录移除。
- [两 epoch 集成复验](pre4d-audit-20261031/integration-comparison.json)：六配置、一个 seed、420 次 batch 更新全部完成。与此前 4C 同 seed 运行相比，模型张量、训练历史、冻结探针结果、latent 干预结果及分布分数逐项相同；变化仅是点数记录纠正和新增直接基线 128-shot 输出。五个 VAE 在 96 阶通过经验稳定性规则，AR 精确枚举。此次仍是开发回归，不增加独立训练 seed 数。
- [源码副本检查](pre4d-audit-20261031/source-export-check.json)：仅把当时白名单允许的 158 个文件复制到临时目录，不包含环境、数据、权重或课程 PDF；使用现有解释器再次通过 139＋5 项测试，随后移除临时副本。这验证了测试不依赖未上传的开发制品，不等于全新系统安装验证。

完整集成原始指标和权重位于 `work/pre4d-audit-20261031/integration-run/`，该目录不在 Git 白名单内。

## 复现

在仓库根目录运行；所有结果文件／输出目录须使用新名字，以保留原始证据：

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s work/topic-a-pilot-20261025 -p test_pilot.py -v
.venv/bin/python tools/literature_discovery.py --verify-archive
uv pip check --python .venv/bin/python
.venv/bin/python work/pre4d-audit-20261031/physics_crosscheck.py --data data/development-stage4c-20261031 --output work/physics-audit-rerun.json
.venv/bin/python work/pre4d-audit-20261031/evaluation-oracle.py --output work/evaluation-audit-rerun.json
.venv/bin/python work/pre4d-audit-20261031/resume_crosscheck.py --output work/resume-audit-rerun.json
.venv/bin/python tools/check_stage4c.py --protocol configs/stage4-draft.json --data data/development-stage4c-20261031 --output work/integration-audit-rerun --epochs 2
```

开发制品缺失时先按[阶段 4C](STAGE4C.md)的数据命令生成既定 49 个开发点。验证环境为现有 macOS CPU 环境。

## 技术限制

续训保存仍是单文件原子写，多个文件之间的中断可能导致一致性检查拒绝恢复，需要保留现场后明确修复；不保证任意断电都自动恢复。历史 pilot 的测量／划分 RNG 耦合、旧 probe 与混合 split 干预等开发做法不作为正式入口，当前实现已分离随机流并限制干预在同一 split。

短程开发检查只验证对应配置下的实现行为；完整 200／400 epoch 训练后的数值积分仍须分别检查收敛。
