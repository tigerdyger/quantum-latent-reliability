# SC4001 Group 183 交接说明

LI Shaokang，单人 Group 183。研究、实验、报告和本地交付包已完成；提交前在课程主窗口复核最新官方要求。按已有公告，截止为 2026-11-16 23:59，新加坡时间；用户自行提交。

## 文件位置

| 内容 | 绝对路径 |
| --- | --- |
| 唯一开发仓库 | `/Users/shaokang/workplace/quantum-latent-reliability` |
| 本地 ZIP | `/Users/shaokang/workplace/quantum-latent-reliability/submission/SC4001_Group183_20261108/SC4001_Group183.zip` |
| 包内报告的解包副本 | `/Users/shaokang/workplace/quantum-latent-reliability/submission/SC4001_Group183_20261108/extracted/SC4001_Group183_Report.pdf` |
| 已审阅报告原件 | `/Users/shaokang/workplace/quantum-latent-reliability/report/SC4001_Group183_Report_Draft.pdf` |
| 完整复现说明 | `/Users/shaokang/workplace/quantum-latent-reliability/REPRODUCING.md` |
| 提交材料逐文件清单 | `/Users/shaokang/workplace/quantum-latent-reliability/work/stage8i-package-20261108/package-verification.json` |
| 完整 AI 使用记录 | `/Users/shaokang/workplace/quantum-latent-reliability/work/AI_USE_LOG.md` |

ZIP 为 2,142,134 字节，SHA-256 为 `c1086314f8ae38c33233447ccbddd05c6b867c563adc8bebdda333049fa8ecfa`。共 167 个文件：报告 PDF；代码、测试、冻结配置、依赖和复现说明；紧凑结果与必要测试夹具；AI 声明；独立 TeX、BibTeX 和三张图。包中没有环境、权重、快照数组、课程原件、文献全文或 Git 历史。

## Git 记录与保存范围

阶段 8 的代码、文档和紧凑核验凭据按用户 2026-11-08 的授权纳入本轮 Git 发布。报告、ZIP、数据、权重、环境和解包副本继续仅保存在本地。

打包时的分支为 `main`，HEAD 为 `f873de239a3e70d3c9d0cee9c6f46e3636a67af7`；当时的工作区快照保存在 `/Users/shaokang/workplace/quantum-latent-reliability/work/stage8i-package-20261108/git-status.json`。最新提交用 `git log -1 --oneline` 查看，远端状态用 `git ls-remote origin refs/heads/main` 核对。

## 复现与验证证据

- 阶段 8G：实际编译及渲染确认正文 9 页、全篇 12 页；A4、单栏、Arial 10pt，封面姓名、组号和 AI 声明齐全。包内 PDF 与该版本逐字节相同。证据：`/Users/shaokang/workplace/quantum-latent-reliability/work/stage8g-pdf-20261108/verification.json`。
- 阶段 8H：在 Apple Silicon macOS 新建 Python 3.12.13 环境，按哈希锁文件安装 12 个依赖；移位源码通过 306 项测试及 5 项历史回归，49 点开发数据的三份文件逐字节复现，六个配置各完成一轮短训练和评价。证据：`/Users/shaokang/workplace/quantum-latent-reliability/work/stage8h-delivery-20261108/verification.json`。
- 阶段 8I：实际 ZIP CRC、167 项文件集合、大小和散列检查通过；从解包源码再次通过 306 项测试及 5 项历史回归。证据：`/Users/shaokang/workplace/quantum-latent-reliability/work/stage8i-package-20261108/extracted-pretest/pretest.json`。

在解包后的 `code/` 目录按 `REPRODUCING.md` 安装环境后，运行 `.venv/bin/python tools/check_delivery_environment.py --output work/reproduction/pretest`。该说明也包含开发数据、30 次核心训练、9 次 warmup、重新封存和最终评价的完整命令。阶段 8 的交付检查未重跑完整预算实验，跨平台运行尚未验证。

## AI 声明

报告封面和包内 `AI_USE_STATEMENT.md` 使用已确认的原文：

> I used OpenAI Codex for research, implementation, experiments and writing, and Antigravity for code review. Codex checked outputs using tests and original sources. I conducted background research on the topic, drove the project forward, and reviewed the results and report; I remain responsible for the submitted work.

## 提交前待核对

1. 用户于 2026-11-08 补充的公告、AI 说明和 FAQ 与已有要求一致，提交界面上限为 500 MB，当前 ZIP 为 2.14 MB。提交前在课程主窗口作最终确认；当前材料没有说明允许提交次数。
2. 单人项目的 peer review 10% 如何实施，已有材料尚未说明。

附带文献归档 README 的两处历史链接指向未随包提供的 `work/targeted-literature-20261026/PROTOCOL.md` 与 `work/PRE4D_AUDIT.md`；相关文件仍在原仓库，不影响主复现入口。没有其他已知的阻断性交付问题。不要从本交接说明推定授权上传、公开仓库或提交作业。
