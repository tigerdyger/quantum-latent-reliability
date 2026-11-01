# 阶段七：冻结模型后的最终评价

最终评价使用 36 个新物理参数点，每点 256 条 Z 基整链快照。所有点通过能隙政策，没有拒绝点或失败评价。六个核心配置、五个训练种子和 200／400 epoch 的全部 60 个 checkpoint 均进入结果；没有新增训练、重拟合探针或按最终分数挑选模型。

## 评价对象与隔离

原设计及依据见[阶段四方案](STAGE4_DRAFT.md)与[冻结 v1.0](stage4-frozen-v1.0/protocol-v1.0.json)，停止规则沿用[文字勘误 E01](stage4d-audit-20261031/stop-rule-erratum.json)。阶段五训练与阶段六稳健性结果保持原样。

在首次求解最终点之前，[阶段七 seal](stage7-frozen-20261101/seal.json)固定了：

- 30 次核心训练的 60 个权重文件；200 epoch 为主结果，400 epoch 为统一预算对照。
- 50 个训练后 VAE 探针、五个随机编码器探针，以及单份 PCA 变换和探针，共 57 个拟合对象的散列。所有映射来自原开发训练／验证流程。
- 原协议、E01、开发数据、完整核心结果、运行环境、35 份依赖源码与测试文件及其快照、通过的预检查凭据。

模型配置为 factorized_w32、short_w32、full_w32、ar_w32、factorized_w60、short_w43。训练种子为 2026110101–2026110105。阶段六 warmup 是优化敏感性对照，按原登记不进入最终评价。

物理设定保持 N=8、周期边界、J1=−1，Hamiltonian 为 `J1 Σ ZiZi+1 + J2 Σ ZiZi+2 + h Σ Xi`；能量单位为 |J1|，Pauli Z 的 bit 0 为 +1，site 0 为最低有效位。36 个点采用协议中的精确浮点坐标，是开发网格单元中心，位于训练点凸包内；评价范围是域内新点插值。

最终 measurement seed 为 **2026110901**，这是预先登记的整数随机种子，并非执行日期。只生成一份 256-shot bank。128-shot 检查取其前 128 条，复用原 256-shot 训练标准化器、PCA 与 ridge 系数；两种预算不是独立测量重复。

最终接口单独实现于 [final_data.py](../quantum_latent/final_data.py)，没有将开发数据接口改名用于测试。`gap <= 1e-8` 时记录拒绝点而不替换；其他求解或写入错误保留失败收据及已有 partial 数组。加载时核对 point ID、参数、采样流、数组散列、精确概率与物理 targets 的一致性。模型只接收 samples。

## 指标的含义

**物理读出与 latent 依赖使用新的 36 点。** 读出使用 posterior mean 的五个矩，经冻结 ridge 预测 C1、C2、m²；目标 RMSE 保持原物理单位。平均标准化 RMSE 是辅助指标，使用原训练 targets 的尺度。latent 干预保持接收者真实前缀，分别在最终 bank 全池及同一点内置换完整 z；每种方式保留 20 次 MC。MC 次数不算训练种子，KL rate 不称为精确互信息。

**分布拟合仍评价原 35 个训练参数点的等权精确混合分布。** 这里原样引用阶段五已验证的 60 组分布结果，标记为 `distribution.train_mixture.*`，没有重做高阶积分，也没有把新点混合分布改成新的拟合目标。无条件模型没有接收 J2、h，不能把此分数解释为新参数条件生成能力。

PCA 和直接测量统计量各只有一个共享结果。随机编码器保留五个初始化。AR 没有表征探针，其潜变量干预响应严格为零；不以零读出误差填充缺失项。

## 最终结果

下表为主预算 200 epoch 的 256-shot 读出，VAE 与随机编码器报告五种子的均值 ± 样本标准差（ddof=1）。PCA 与直接统计量各列一个确定性结果。标准差反映固定数据上的模型种子变化，不是置信区间。

| 表征／方法 | C1 RMSE | C2 RMSE | m² RMSE |
| --- | ---: | ---: | ---: |
| factorized_w32 | 0.03023 ± 0.00395 | 0.07225 ± 0.00494 | 0.02479 ± 0.00307 |
| short_w32 | 0.05056 ± 0.00362 | 0.06460 ± 0.01241 | 0.04667 ± 0.02884 |
| full_w32 | 0.04835 ± 0.01044 | 0.07882 ± 0.01010 | 0.05107 ± 0.01664 |
| factorized_w60 | 0.02975 ± 0.00325 | 0.06831 ± 0.00900 | 0.02558 ± 0.00158 |
| short_w43 | 0.04600 ± 0.00309 | 0.05824 ± 0.00446 | 0.03744 ± 0.01745 |
| 随机编码器 | 0.04930 ± 0.01313 | 0.08640 ± 0.01992 | 0.06055 ± 0.01205 |
| PCA | 0.03123 | 0.08223 | 0.02726 |
| 直接测量统计量 | 0.01825 | 0.02995 | 0.02022 |

同宽度主比较中，全前缀的训练混合 KL 为 **0.01276 ± 0.00058**，因子化为 **0.22847 ± 0.01355**；最终点 pooled ΔNLL 分别为 **0.13334 ± 0.02448** 和 **3.85531 ± 0.58171 nats/快照**。全前缀拟合原混合分布更好、对 z 的置换更不敏感，但平均标准化读出误差更高：**0.28052 ± 0.05515** 对 **0.18870 ± 0.01586**。这三条轴评价的是不同能力。

配对的 full−factorized 平均标准化 RMSE 在同宽度 200 epoch 为 **+0.09182 ± 0.07017**，四个种子为正；seed 2026110104 为 **−0.00925**，且该种子三个物理量均由全前缀读得更好。有效参数量近似匹配的 200 epoch 比较为 **+0.09587 ± 0.05744**，五个种子均为正。不能将均值差写成每个种子都成立的规律。

400 epoch 时，同宽度因子化与全前缀的平均标准化 RMSE 分别为 **0.19220 ± 0.01674**、**0.33829 ± 0.14436**；容量匹配因子化为 **0.19508 ± 0.01871**。两个面板的平均标准化误差差值均为五个种子全正，但 **C2 在两个面板各有三个种子由全前缀读得更好**，均值受到另外两个高误差种子的影响。完整训练后的结果仍有预算和种子敏感性，不据此宣称充分收敛。

其他预定比较保留在[机器可读摘要](stage7-final-20261101/summary/summary.json)、[逐种子指标](stage7-final-20261101/summary/metrics.csv)和[配对差值](stage7-final-20261101/summary/contrasts.csv)：

- 直接统计量在五个 VAE 配置 × 五个种子 × 两个 checkpoint × 三个 targets 的 150 项 256-shot 比较中均有更低 RMSE。它利用已知物理量的定义，与低阶 latent 矩加线性读出的任务和总训练信息不同。
- PCA 与随机编码器的优势因模型、目标和种子而异；不能概括成“四个模型都不如所有 baseline”。
- 128-shot 的 150 项 VAE 目标 RMSE 均高于对应 256-shot，随机编码器、PCA 和直接统计量的各目标也同向。这是当前固定、嵌套采样 bank 的观察，不是多份测量数据的统计规律。
- 三模型顺序并不稳定单调。例如同宽度 200 epoch 的平均标准化误差有三个种子非单调，C2 有五个种子非单调。阶段六 warmup 还显示优化设置会改变读出排序；其数据仍作为开发稳健性证据，与本次最终测试分开解释。

结果支持这个受控设定下“分布拟合分数不能替代 latent 可读性评价”的结论。它不证明物理信息从完整后验中消失，也不证明增加上下文必然损害表征。范围限于 N=8、Z 基、自然自旋顺序、当前模型和预算；容量匹配仍伴随宽度变化。

## 验证证据

[首次最终评价前的预检查凭据](stage7-validation-20261101/pretest-accepted.json)记录 **294 项当前测试与 5 项历史回归**。合成测试覆盖冻结门槛、能隙拒绝、中断保留、无重拟合、完整种子统计、共享基线、失败／缺失与 CSV 身份核对。[开发集集成检查](stage7-validation-20261101/development-check.json)在最终点求解前，使用原七个开发留出点检查了 12 个实际 checkpoint 与七个基线；其 12 组 latent MC 与阶段五保存结果完全一致。

首次环境命令 `.venv/bin/python -m pip check` 因该 uv 环境未安装 pip 模块而失败，保留于原 [pretest.json](stage7-validation-20261101/pretest.json)。随后使用环境文档规定的 `uv pip check --python .venv/bin/python`，12 个依赖兼容性检查通过。没有安装或更换任何依赖，也没有因此重跑已通过的测试。

[独立制品验证](stage7-validation-20261101/artifact-verification.json)核对全部 60 个权重身份、56 个读出映射、实际编码器／PCA／直接统计前向、256／128-shot 逐点误差、原训练尺度与分布标量、242 组汇总、501 组配对差值、420 组顺序诊断及 3,699 个 CSV 数值。最大重算绝对差小于 **6.91×10⁻¹⁶**；另外复算首个种子的 factorized_w32、full_w32、AR 在两个 checkpoint 上的六组完整 20 次 MC，与原记录完全一致。没有重训、重拟合、重跑高阶积分或使用第二种独立本征求解器。

本次数据生成与最终前向评价总耗时 **39.758 秒**，CPU 单线程。60 个 checkpoint 来自已完成的阶段五训练，这个耗时不包含训练。完整精确数组、快照、逐点输出、权重及拟合参数继续仅保存在本地。

封存后的[修复验收](stage7-fix-20261101/verification.json)补齐了原子保存、MC 原始形状与取值范围、数据和分布来源、摘要语义标签检查。修订后实际通过 306 项测试、5 项历史回归和 11 个损坏副本的拒绝检查；完整真实制品验证通过，原封存、数据和结果散列不变。修订清单单独记录旧／新源码，原预检查仍只对应首次封存版本。

## 复现与文件

从仓库根目录执行。修复后的验证器通过单独的[修订清单](stage7-fix-20261101/revision.json)复核已有结果；原 seal、源码快照及结果保留。`--revision` 只用于只读制品验证，不允许用旧 seal 启动修订后的最终评价：

```sh
.venv/bin/python tools/verify_stage7.py \
  --input work/stage7-final-20261101/run-01 \
  --summary work/stage7-final-20261101/summary \
  --revision work/stage7-fix-20261101/revision.json \
  --output work/stage7-final-repeat/verification.json
```

若需复算原版最终前向，使用封存源码的临时副本。E01 对应的活动配置也需复制，运行时会检查其散列；本地开发数据、权重、最终 bank 和原 seal 路径须仍可用。下面的评价与摘要写入新目录，不增加独立种子或测试集：

```sh
stage7_replay_root=$(mktemp -d /tmp/stage7-replay.XXXXXX)
cp -R work/stage7-frozen-20261101/source/. "$stage7_replay_root/"
mkdir -p "$stage7_replay_root/configs"
cp configs/stage4-draft.json "$stage7_replay_root/configs/stage4-draft.json"
.venv/bin/python "$stage7_replay_root/tools/run_stage7.py" evaluate \
  --seal work/stage7-frozen-20261101/seal.json \
  --data data/final-stage7-20261101 \
  --output work/stage7-final-repeat/run-01
.venv/bin/python "$stage7_replay_root/tools/summarize_stage7.py" \
  --input work/stage7-final-repeat/run-01 \
  --output work/stage7-final-repeat/summary
.venv/bin/python tools/verify_stage7.py \
  --input work/stage7-final-repeat/run-01 \
  --summary work/stage7-final-repeat/summary \
  --revision work/stage7-fix-20261101/revision.json \
  --output work/stage7-final-repeat/repeat-verification.json
```

输出目录和验证文件均拒绝覆盖。临时副本保留原版代码，包括修复前的失败保存逻辑；复算时沿用已存在且通过加载检查的最终 bank。

实际首次封存命令：

```sh
.venv/bin/python tools/run_stage7.py freeze \
  --freeze work/stage4-frozen-v1.0 \
  --erratum work/stage4d-audit-20261031/stop-rule-erratum.json \
  --development data/development-stage4c-20261031 \
  --core work/stage5-main-20261031/run-01 \
  --pretest work/stage7-validation-20261101/pretest-accepted.json \
  --output work/stage7-frozen-20261101
```

首次评价使用原工作区源码的 evaluate、summarize 和 verify 接口，输出为 `work/stage7-final-20261101/`，当时未使用修订清单；首次验收输出位于 `work/stage7-validation-20261101/artifact-verification.json`。所有实际 stdout/stderr 在该 validation 目录保存。封存命令需要阶段五完整本地制品与匹配当前源码的测试凭据；换机器重建须从开发数据和训练步骤开始，不能把 Git 中的紧凑结果当成权重。

| 本地制品 | 位置 |
| --- | --- |
| 阶段七封存与源码快照 | `work/stage7-frozen-20261101/` |
| 最终 bank 与逐点生成记录 | `data/final-stage7-20261101/` |
| 完整最终结果 | `work/stage7-final-20261101/run-01/results.json` |
| 紧凑完成收据 | `work/stage7-final-20261101/run-01/completion.json` |
| 摘要与逐种子 CSV | `work/stage7-final-20261101/summary/` |
| 测试、环境、集成和制品验证 | `work/stage7-validation-20261101/` |

seal SHA-256：`92d28e2f4500957c29a7eb573c6eab19fa9065adfa239dddcf9ff8cf510fa1b3`。完整结果 SHA-256：`1914aded2fd09438c3a1647b3d3466525744bc5ecd661a98ed520cb394a5d86f`。

阶段八还需将这些证据组织成报告，核查引用和 AI 声明，完成可移植复现与提交包检查。具体官方要求最终交回课程主窗口核对。
