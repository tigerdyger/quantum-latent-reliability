# 阶段 8G：整篇报告与 PDF 初稿

[PDF 初稿](../report/SC4001_Group183_Report_Draft.pdf)共 12 页：封面 1 页、目录 1 页、正文 9 页、参考文献 1 页。正文包含摘要、六个章节、三图两表；封面列 LI Shaokang、Group 183 和已确认的 AI Use Statement。

版式为 A4、单栏、20 mm 页边距，正文及图表说明使用 Arial 10pt，公式使用 Latin Modern Math。正文低于课程的 10 页上限。已有英文片段、图表数据和科学结论保持原样；组装补齐方法与结果总标题、图 1、表 1，并将 20 处来源链接排为 13 项编号引文。

## 文件与复建

- [组装脚本](../tools/assemble_report.py)：使用 Python 标准库，读取已审阅片段；缺少章节或输出目录已存在时直接报错。
- [当前 LaTeX 源文件](../report/assembly/run-05/main.tex)及同目录资源：可独立编译。
- [组装清单](../report/assembly/run-05/assembly-manifest.json)：保存来源散列。
- [核验记录](stage8g-pdf-20261108/verification.json)与[编译结果](stage8g-pdf-20261108/compile-results.json)：记录页数、字体、完整性、渲染与修正过程。

安装了 XeLaTeX、Biber、latexmk 和 Arial 的环境中，从仓库根目录执行：

```sh
python3 tools/assemble_report.py --output report/assembly/reproduction
latexmk -xelatex -cd report/assembly/reproduction/main.tex
```

本机使用现有 Codex TeX Live 2026；其工具目录为 `/Users/shaokang/.cache/codex-runtimes/codex-texlive/full/bin/universal-darwin`，运行上述第二条命令前需将该目录加入 `PATH`。报告构建不使用或修改冻结实验环境。

## 检查与后续

独立核查确认 81 段可比文字、两表 14 行、五个显示公式及所有引文完整；三张嵌入图与原图逐字节一致。最终编译没有警告、缺字、越界或未解析引用，12 页均已渲染检查。临时目录重建的 TeX、参考文献和三张图与当前版本相同。

初次编译的数学字体查找失败、表头越界和粗体回退，以及组装器的缺节检查缺口均已修正，原构建记录保留。当前 PDF 供用户审阅；随后再进行交付环境复现、代码与 ZIP 清单核对。
