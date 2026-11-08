# 阶段 8B：结果图表与英文小节

按已审阅的 [8A 方案](STAGE8A.md)，图表与对应英文结果小节逐项推进。以下保存各单元的来源与复现方法；阶段状态见[项目计划](PROJECT_PLAN.md)。

## 图 2 与第 4.1 节

- [英文结果小节与图注](../report/sections/04-1-three-evaluations.md)。
- 图 2：[PNG 预览](../report/figures/figure2/run-02/figure2.png)、[矢量 PDF](../report/figures/figure2/run-02/figure2.pdf)、[可编辑 SVG](../report/figures/figure2/run-02/figure2.svg)。
- [逐种子绘图数据](../report/figures/figure2/run-02/seed-data.csv)、[均值与标准差](../report/figures/figure2/run-02/group-summary.csv)、[来源与导出清单](../report/figures/figure2/run-02/manifest.json)。

图文说明的核心观察是：全前缀模型的训练混合 KL 和最终点 latent 置换响应更低，而指定物理读出的平均标准化 RMSE 更高。正文保留 seed 2026110104 的反转；物理读出限定为 posterior mean 的五矩特征加冻结 ridge。

## 图 2 的数据约定

| 项目 | 约定 |
| --- | --- |
| 尺寸与文字 | 170 × 92 mm，Arial 10pt；PDF/SVG 为矢量，PNG 为 300 dpi 预览。最终整篇排版时按实际栏宽复查 |
| 面板 a | 原 35 个训练点的等权混合分布 KL；与阶段五保存分数逐值一致 |
| 面板 b | 36 个最终点、每点 256 shots；三个目标各自按训练尺度标准化的 RMSE 算术平均 |
| 面板 c | 同一最终 bank 的全池 latent 置换 ΔNLL，接收者真实前缀固定；每个种子已汇总 20 次 MC |
| 样本与误差棒 | 全部五个登记初始化；55 个数值，11 组均值与样本 SD（ddof=1）。AR 读出为不适用，未填零 |
| 标记 | 颜色与行标签标识模型，形状标识种子末三位；黑菱形和水平线为均值 ± SD。竖直偏移只用于分开标记 |
| 变换与筛选 | 采用 8A 指定的四个同宽配置、200 epoch 和三项指标；无重拟合、重采样、平滑或数值变换 |

## 复现图 2

从仓库根目录使用[已有独立绘图环境](../ENVIRONMENT.md)，输出到新目录。脚本只需要紧凑汇总及绘图依赖，不读取权重或重新评价模型：

```sh
work/.stage5-plot-venv/bin/python tools/plot_report_figure2.py \
  --final-summary work/stage7-final-20261101/summary/summary.json \
  --core-summary work/stage5-main-20261031/summary/summary.json \
  --output report/figures/figure2/reproduction
```

脚本包含本图三个面板的尺寸、边缘及间距检查。实际制作还传入本机 `nature-figure` 的 `audit_panel_alignment.py`，运行额外的面板与标签对齐检查。该可选参数为 `--alignment-auditor`；技能脚本不构成模型或普通绘图的依赖。

导出后执行技能中的源码检查、PDF 字号及碰撞检查，并逐面板查看 PNG 和 PDF 渲染。核验文件位于 `work/stage8b-figure2-20261107/`，总入口为 [verification.json](stage8b-figure2-20261107/verification.json)。

首版 run-01 的 N/A 标记与网格线相交；run-02 调整了标注位置和种子间距。首版图件及碰撞报告保留。源码检查最初未识别循环中的导出扩展名，改成显式保存 PDF、SVG、PNG 后通过；残留的 TIFF、600 dpi 和期刊默认宽度提示分别由矢量 PDF 交付、300 dpi 预览和课程单栏尺寸解释。

报告片段和图件继续保存在本地忽略目录；绘图代码与紧凑核查记录按逐文件白名单管理。AI 分工与检查见 [AI_USE_LOG.md](AI_USE_LOG.md)。

## 表 2 与第 4.2 节

- [英文结果小节、表 2 与表注](../report/sections/04-2-physical-targets-and-baselines.md)。
- [独立表格](../report/tables/table2/run-02/table2.md)、[96 条来源数值](../report/tables/table2/run-02/source-data.csv)、[24 个表格单元格](../report/tables/table2/run-02/group-summary.csv)、[来源清单](../report/tables/table2/run-02/manifest.json)。表注修正与原版比较见[全文核对](STAGE8E.md)。
- [初版独立数据核查](stage8b-table2-20261107/data-review.json)与[初版核验记录](stage8b-table2-20261107/verification.json)。

表 2 保留 C1、C2、m² 各自的原尺度 RMSE，均为 36 个最终点、每点 256 shots。五个 VAE 配置取 200 epoch；随机编码器没有训练 epoch。六类有初始化重复的读出共 18 个目标组，各报五种子均值 ± 样本 SD。PCA 和直接统计各有三个共享单值，未补零 SD 或复制成五次重复。

正文先说明物理目标的排序差异，再解释直接统计的表现及 PCA／随机编码器的混合排序。同宽短前缀的 C2 均值优于因子化模型，逐种子为 3/5；直接统计低于本表全部 75 个 VAE 配置×种子×目标误差。这些比较使用同一测量 bank。随机编码器的权重未经训练，其 ridge 读出经过拟合；PCA 也使用五矩和 ridge。直接统计按已知目标定义计算快照均值。

## 复现表 2

表格导出只需项目 Python 的标准库，按原字段筛选保存结果，并逐项核对阶段七 CSV。输出到新目录：

```sh
.venv/bin/python tools/build_report_table2.py \
  --summary work/stage7-final-20261101/summary/summary.json \
  --metrics work/stage7-final-20261101/summary/metrics.csv \
  --output report/tables/table2/reproduction
```

表格及其表注在英文小节中保持逐字一致。Markdown 用于当前内容审阅，整篇报告排版时再核对表宽与分页。

## 第 4.3 节：参数量、种子与训练预算

[英文小节](../report/sections/04-3-capacity-seeds-and-budget.md)比较 full_w32 与 factorized_w32／factorized_w60。200 epoch 的参数量匹配保留平均标准化 RMSE 差异，五个配对种子均为 full 更高。400 epoch 时，两组比较的平均标准化 RMSE 也均为 full 更高；C2 则各有三个种子由 full 更低，且两个较大正差使均值方向相反。

正文使用同一最终 36 点和 256-shot bank 的保存结果。两个比较共用 full 运行，400 epoch 是同批运行的后续 checkpoint。参数量匹配通过改变解码器宽度实现，两模型的连接方式不同。第 4.1 节已给出的 seed 2026110104 反例通过小节引用衔接。

[证据文件](stage8b-section43-20261107/evidence.json)保留两个比较、两个预算、平均标准化 RMSE 及三项目标的 16 组既有配对差值。核查脚本从保存的逐种子指标重算 80 个差值，再核对均值、样本 SD、符号计数及来源。复现命令从仓库根目录执行，输出到新路径：

```sh
.venv/bin/python work/stage8b-section43-20261107/check_evidence.py \
  --output work/stage8b-section43-20261107/evidence-reproduction.json
```

本单元的文字与文件核验见 [verification.json](stage8b-section43-20261107/verification.json)。

## 图 3 与第 4.4 节：KL warmup

- [英文结果小节与图注](../report/sections/04-4-kl-warmup-sensitivity.md)。
- 图 3：[PNG 预览](../report/figures/figure3/run-01/figure3.png)、[矢量 PDF](../report/figures/figure3/run-01/figure3.pdf)、[可编辑 SVG](../report/figures/figure3/run-01/figure3.svg)。
- [54 个配对差及原值](../report/figures/figure3/run-01/seed-data.csv)、[18 组均值与 SD](../report/figures/figure3/run-01/group-summary.csv)、[来源与导出清单](../report/figures/figure3/run-01/manifest.json)。
- [独立数据核查](stage8b-figure3-20261107/data-review.json)与[本单元核验记录](stage8b-figure3-20261107/verification.json)。

图 3 比较三个宽度 32 的 VAE 在 200／400 epoch 的 warmup−constant 配对变化。warmup 的 KL 权重为 `min(1, epoch/10)`，constant 为 1；只使用相同的前三个登记种子。全前缀读出在两个预算下均改善，置换响应均增加；短前缀在 400 epoch 的平均读出变差，同时保留两个改善的种子。英文小节还保留 warmup 全前缀在 400 epoch 的 C2／m² 均值反转与三模型非单调排序。

| 项目 | 约定 |
| --- | --- |
| 面板 a | 35 个训练参数点等权混合分布的 KL 变化；nats/快照 |
| 面板 b | 七个开发留出点的平均标准化 RMSE 变化；每点 256 shots |
| 面板 c | 同七点的全池 latent 置换 ΔNLL 响应变化，接收者真实前缀固定；nats/快照 |
| 配对与误差 | warmup 减同模型、同预算、同种子的 constant；全部三个配对值及均值 ± 样本 SD，ddof=1 |
| 图形编码 | 颜色标识模型、形状标识种子；行标签注明 epoch，竖直偏移分开标记，零线保留负差值 |
| 尺寸与导出 | 170 × 116 mm，Arial 10pt，矢量 PDF/SVG 和 300 dpi PNG；主文排版时再核对实际缩放 |

第三面板表示置换响应的变化，正值说明响应增大。warmup 属于开发诊断，未进入最终 36 点。两个预算使用同次训练的 checkpoint，三种子 SD 反映固定数据上的初始化变化。

## 复现图 3

脚本复用 [plot_stage6.py](../tools/plot_stage6.py) 的配对取数核查，以及图 2 的几何与输出辅助函数；依赖均保留来源散列。使用已有独立绘图环境，从仓库根目录输出到新目录：

```sh
work/.stage5-plot-venv/bin/python tools/plot_report_figure3.py \
  --summary work/stage6-main-20261101/summary \
  --output report/figures/figure3/reproduction
```

实际制作另传入 `--alignment-auditor` 指向本机 `nature-figure` 的 `audit_panel_alignment.py`，并检查导出 PDF 的字号、遮挡和实际渲染。完整命令与检查凭据见本单元核验记录；期刊默认宽度、TIFF 和 600 dpi 提示按课程单栏、矢量交付和 PNG 预览用途核对。
