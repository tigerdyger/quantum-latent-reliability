# 阶段 8F：参考文献与软件引用

整理正文已有的九篇论文，并补上实际使用的 PyTorch、NumPy、SciPy 和 Matplotlib，共 13 条参考文献。

- [参考文献表](../report/sections/08-references.md)：按正文首次出现顺序排列，供审阅。
- [BibTeX](../report/references.bib)：保留完整作者与出版字段，供整篇排版使用。
- [引文映射与来源](stage8f-references-20261108/references.json)：对应正文 20 处引用，记录正式出版信息、所读版本及软件来源。

第 3.3 节末补了一段软件用途说明。原有论文链接继续指向来源，编号引用将在整篇组装时统一。

## 核对要点

- VAE、Adam、PixelVAE 按 ICLR 2014、2015、2017 著录；Møller 等按 2026 年期刊版著录。Zhang 等保留为 2022 年 arXiv 预印本。
- PyTorch 采用当前官方推荐的 Ansel 等（2024）。作者顺序按官方 CFF 与托管论文，正式页码取 Crossref；项目用途为模型实现和训练。
- NumPy、SciPy 和 Matplotlib 使用官方推荐引用。ridge 与 PCA 由 NumPy 实现。

[书目检查](stage8f-references-20261108/bibtex-validation.json)解析 13 条，错误与重复均为零。七项页码提示已核对：两篇 APS 文献使用文章号，五篇 ICLR 文献在核对来源中未列连续页码，按实际出版字段保留。

本轮核验元数据、软件用途和引文映射，相关论文的阅读范围沿用既有记录。[核验记录](stage8f-references-20261108/verification.json)保存访问失败、修正过程和文件检查。下一步为整篇组装与排版。
