# SC4001 Group 183 交接说明

LI Shaokang（单人 Group 183）于 2026-11-10 确认已在 NTULearn 提交成功。本地留档版本为 v5。课程截止时间为 2026-11-16 23:59（新加坡时间）。

## 文件位置

| 内容 | 绝对路径 |
| --- | --- |
| 唯一开发仓库 | `/Users/shaokang/workplace/quantum-latent-reliability` |
| 本地 ZIP | `/Users/shaokang/workplace/quantum-latent-reliability/submission/SC4001_Group183_20261108_v5/SC4001_Group183.zip` |
| 包内报告的解包副本 | `/Users/shaokang/workplace/quantum-latent-reliability/submission/SC4001_Group183_20261108_v5/extracted/SC4001_Group183_Report.pdf` |
| 已审阅报告原件 | `/Users/shaokang/workplace/quantum-latent-reliability/report/SC4001_Group183_Report_Draft.pdf` |
| 完整复现说明 | `/Users/shaokang/workplace/quantum-latent-reliability/REPRODUCING.md` |
| 提交材料逐文件清单 | `/Users/shaokang/workplace/quantum-latent-reliability/work/submission-code-trim-20261108/package-verification.json` |
| 完整 AI 使用记录 | `/Users/shaokang/workplace/quantum-latent-reliability/work/AI_USE_LOG.md` |

ZIP 为 1,167,954 字节，SHA-256 为 `234b9e521ca784570056fe7aad7b0a1ceda48c31551fda4900cec7ce5796484c`。共 97 个文件：报告 PDF；代码、测试、冻结配置、依赖和复现说明；紧凑结果与必要测试夹具。AI 声明位于报告封面。包中没有报告排版源文件、文献挖掘代码与检索记录、环境、权重、快照数组、课程原件、文献全文或 Git 历史。

## Git 记录与保存范围

阶段 8 的代码和打包工具保存在 `main` 的 `e828295` 提交中。后续交付记录包含 v2 至 v5 的精简清单、验证凭据和提交确认。最终报告 PDF、作业 ZIP、训练数据、权重及环境未纳入 Git。

## 复现与验证证据

- 阶段 8G：实际编译及渲染确认正文 9 页、全篇 12 页；A4、单栏、Arial 10pt，封面姓名、组号和 AI 声明齐全。包内 PDF 与该版本逐字节相同。证据：`/Users/shaokang/workplace/quantum-latent-reliability/work/stage8g-pdf-20261108/verification.json`。
- 阶段 8H：在 Apple Silicon macOS 新建 Python 3.12.13 环境，按哈希锁文件安装 12 个依赖；移位源码通过 306 项测试及 5 项历史回归，49 点开发数据的三份文件逐字节复现，六个配置各完成一轮短训练和评价。证据：`/Users/shaokang/workplace/quantum-latent-reliability/work/stage8h-delivery-20261108/verification.json`。
- 阶段 8I 精简包：v5 的 ZIP CRC、97 项文件集合、大小和散列检查通过。相较 v4 移除未使用的开发配置、阶段 5 绘图入口和五份重复历史 CSV，其余文件逐字节相同。v5 解包源码实际通过 288 项实验测试及 5 项历史回归，三张报告图和两张表生成成功。打包证据：`/Users/shaokang/workplace/quantum-latent-reliability/work/submission-code-trim-20261108/verification.json`；测试证据：`/Users/shaokang/workplace/quantum-latent-reliability/work/submission-code-trim-20261108/extracted-pretest/pretest.json`。

在解包后的 `code/` 目录按 `REPRODUCING.md` 安装环境后，运行 `.venv/bin/python tools/check_delivery_environment.py --output work/reproduction/pretest`。该说明也包含开发数据、30 次核心训练、9 次 warmup、重新封存和最终评价的完整命令。阶段 8 的交付检查未重跑完整预算实验，跨平台运行尚未验证。

## AI 声明

报告封面使用已确认的原文：

> I used OpenAI Codex for research, implementation, experiments and writing, and Antigravity for code review. Codex checked outputs using tests and original sources. I conducted background research on the topic, drove the project forward, and reviewed the results and report; I remain responsible for the submitted work.

## 后续事项

课程材料列有 10% 的 peer review，尚未说明单人组的安排。若有后续通知，以课程公告为准。
