#!/usr/bin/env python3
"""Assemble the approved report fragments as a standalone XeLaTeX project.

No experiment is run. The small converter supports the Markdown constructs used
by these fragments and fails on unmapped source citations. Compile main.tex with
``latexmk -xelatex -cd PATH/main.tex``. Existing output directories are preserved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
CITATIONS = ROOT / "work/stage8f-references-20261108/references.json"
SECTION_NAMES = (
    "00-abstract.md", "01-introduction.md", "02-existing-techniques.md",
    "03-1-physical-system-and-data.md", "03-2-models-and-context-controls.md",
    "03-3-training-protocol.md", "03-4-evaluation-methods.md",
    "04-1-three-evaluations.md", "04-2-physical-targets-and-baselines.md",
    "04-3-capacity-seeds-and-budget.md", "04-4-kl-warmup-sensitivity.md",
    "05-discussion.md", "06-conclusion.md", "07-ai-use-statement.md",
    "08-references.md",
)
FIGURES = {
    1: REPORT / "figures/figure1/run-04/figure1.pdf",
    2: REPORT / "figures/figure2/run-02/figure2.pdf",
    3: REPORT / "figures/figure3/run-01/figure3.pdf",
}
SPECIAL = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
           "_": r"\_", "{": r"\{", "}": r"\}",
           "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
           "\\": r"\textbackslash{}", "₁": r"\textsubscript{1}",
           "₂": r"\textsubscript{2}", "²": r"\textsuperscript{2}",
           "‖": r"\ensuremath{\Vert}", "−": r"\ensuremath{-}"}
INLINE = re.compile(r"(\\\(.*?\\\)|\[[^\]]+\]\([^)]+\)|\*\*.*?\*\*|`[^`]+`)", re.S)


def inline(text: str, citation_keys: dict[str, str]) -> str:
    """Preserve TeX math, then convert links, emphasis and plain text."""
    parts = INLINE.split(text)
    result = []
    for part in parts:
        if part.startswith(r"\("):
            result.append(part)
        elif part.startswith("**") and part.endswith("**"):
            result.append(r"\textbf{" + inline(part[2:-2], citation_keys) + "}")
        elif part.startswith("`") and part.endswith("`"):
            result.append(r"\texttt{" + inline(part[1:-1], citation_keys) + "}")
        elif match := re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", part):
            label, url = match.groups()
            key = citation_keys[url]
            result.append(inline(label, citation_keys) + r"~\cite{" + key + "}")
        else:
            result.append("".join(SPECIAL.get(c, c) for c in part))
    return "".join(result)


def strip_caption(text: str, kind: str, number: int) -> str:
    prefix = f"**{kind} {number}. "
    if not text.startswith(prefix):
        raise ValueError(f"Missing {kind} {number} caption")
    return "**" + text[len(prefix):]


def figure(number: int, caption: str, keys: dict[str, str]) -> str:
    body = inline(strip_caption(caption, "Figure", number), keys)
    return ("\\begin{figure}[htbp]\n\\centering\n"
            f"\\includegraphics[width=\\linewidth]{{assets/figure{number}.pdf}}\n"
            f"\\caption{{{body}}}\\label{{fig:{number}}}\n\\end{{figure}}\n")


def table(number: int, caption: str, rows: str, notes: str, keys: dict[str, str]) -> str:
    cells = [[c.strip() for c in line.strip().strip("|").split("|")]
             for line in rows.splitlines()]
    header, data = cells[0], cells[2:]
    expected = (6, 7) if number == 1 else (8, 4)
    if (len(data), len(header)) != expected or any(len(r) != expected[1] for r in data):
        raise ValueError(f"Unexpected Table {number} shape")
    widths = [41, 14, 20, 20, 22, 22, 17] if number == 1 else [55, 33, 33, 33]
    spec = "".join((r">{\raggedright\arraybackslash}" if i == 0 else
                    r">{\centering\arraybackslash}") + f"p{{{w}mm}}"
                   for i, w in enumerate(widths))
    result = [r"\begin{table}[htbp]", r"\centering", r"\setlength{\tabcolsep}{2.5pt}",
              r"\renewcommand{\arraystretch}{1.18}",
              r"\caption{" + inline(strip_caption(caption, "Table", number), keys) + "}",
              f"\\label{{tab:{number}}}", f"\\begin{{tabular}}{{{spec}}}", r"\toprule",
              " & ".join(r"\textbf{" + inline(c, keys) + "}" for c in header) + r" \\",
              r"\midrule"]
    result.extend(" & ".join(inline(c, keys) for c in row) + r" \\" for row in data)
    result += [r"\bottomrule", r"\end{tabular}", r"\par\vspace{5pt}",
               r"\begin{minipage}{\linewidth}" + inline(notes, keys) + r"\end{minipage}",
               r"\end{table}"]
    return "\n".join(result)


def convert(text: str, keys: dict[str, str], numbered: bool = True) -> str:
    blocks = re.split(r"\n\s*\n", text.strip())
    result = []
    i = 0
    while i < len(blocks):
        block = blocks[i]
        if block.startswith("#"):
            title = re.sub(r"^#+\s+", "", block)
            match = re.match(r"(\d+(?:\.\d+)?)\s+(.*)", title)
            if match and numbered:
                num, title = match.groups()
                command = "subsection" if "." in num else "section"
                result.append(f"\\{command}{{{inline(title, keys)}}}\\label{{sec:{num}}}")
            else:
                result.append(r"\section*{" + inline(title, keys) + "}")
        elif block.startswith(r"\["):
            if not block.endswith(r"\]"):
                raise ValueError("Unclosed display math")
            result.append(block)
        elif block.startswith("![Figure "):
            number = int(re.match(r"!\[Figure (\d+)", block).group(1))
            result.append(figure(number, blocks[i + 1], keys))
            i += 1
        elif block.startswith("**Table "):
            number = int(re.match(r"\*\*Table (\d+)", block).group(1))
            result.append(table(number, block, blocks[i + 1], blocks[i + 2], keys))
            i += 2
        elif block.startswith("|"):
            raise ValueError("Unattached Markdown table")
        else:
            result.append(inline(block, keys))
        i += 1
    return "\n\n".join(result) + "\n"


PREAMBLE = r"""% !TEX program = xelatex
\documentclass[a4paper,10pt,oneside]{article}
\usepackage[margin=20mm,includefoot,footskip=10mm]{geometry}
\usepackage{fontspec}
\setmainfont{Arial}
\setsansfont{Arial}
\usepackage{amsmath,amssymb}
\usepackage{unicode-math}
\setmathfont{latinmodern-math.otf}
\renewcommand{\boldsymbol}[1]{\symbf{#1}}
\usepackage{graphicx,booktabs,array,caption}
\usepackage[section]{placeins}
\usepackage{titlesec}
\titleformat{\section}{\large\bfseries}{\thesection}{0.65em}{}
\titleformat{\subsection}{\normalsize\bfseries}{\thesubsection}{0.65em}{}
\titlespacing*{\section}{0pt}{12pt}{6pt}
\titlespacing*{\subsection}{0pt}{9pt}{4pt}
\captionsetup{font=normalsize,labelfont=bf,justification=justified,singlelinecheck=false,skip=6pt}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\textfloatsep}{12pt plus 2pt minus 2pt}
\setlength{\intextsep}{12pt plus 2pt minus 2pt}
\setlength{\emergencystretch}{1em}
\raggedbottom
\usepackage[backend=biber,style=numeric,sorting=none,giveninits=true,maxbibnames=6,minbibnames=1,isbn=false,eprint=false]{biblatex}
\AtEveryBibitem{\iffieldundef{doi}{}{\clearfield{url}}}
\addbibresource{references.bib}
\usepackage[hidelinks,unicode]{hyperref}
\urlstyle{same}
\hypersetup{pdftitle={Reliability of Latent Representations from Quantum Measurement Data: The Role of Autoregressive Decoder Context},pdfauthor={LI Shaokang},pdfsubject={SC4001 Group Project, Group 183}}
\begin{document}
\begin{titlepage}
\centering
\vspace*{22mm}
{\Large SC4001 Group Project\par}
\vspace{16mm}
{\fontsize{22}{27}\selectfont\bfseries Reliability of Latent Representations\\from Quantum Measurement Data\par}
\vspace{6mm}
{\Large The Role of Autoregressive Decoder Context\par}
\vspace{24mm}
{\large LI Shaokang\par}
\vspace{3mm}
{\large Group 183\par}
\vspace{10mm}
8 November 2026
\vfill
\begin{minipage}{\textwidth}
\textbf{AI Use Statement}\par\vspace{4pt}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f"Preserve existing build: {out}")
    mapping = json.loads(CITATIONS.read_text())
    keys = {x["url"]: x["key"] for x in mapping["citation_locations"]}
    sources = list(sorted((REPORT / "sections").glob("*.md")))
    if tuple(p.name for p in sources) != SECTION_NAMES:
        raise ValueError("Report section file set differs from the approved 15-section inventory")
    source_text = {p.name: p.read_text() for p in sources}
    ai = source_text["07-ai-use-statement.md"].split("\n\n", 1)[1].strip()
    tex = [PREAMBLE, inline(ai, keys), r"\end{minipage}\end{titlepage}",
           r"\pagenumbering{roman}\tableofcontents\clearpage",
           r"\pagenumbering{arabic}\label{main:start}"]
    figure1_caption = REPORT / "figures/figure1/run-04/caption.md"
    table1 = REPORT / "tables/table1/run-01/table1.md"
    for name, text in source_text.items():
        if name.startswith(("07-", "08-")):
            continue  # AI statement is on cover; bibliography comes from BibTeX.
        if name.startswith("03-1"):
            tex.append(r"\section{Methods}\label{sec:3}")
        if name.startswith("04-1"):
            tex.append(r"\section{Experiments and results}\label{sec:4}")
        if name.startswith("03-2"):
            tex.append(r"\FloatBarrier")
        if name.startswith("05-"):
            tex.append(r"\clearpage")
        tex.append(convert(text, keys))
        if name.startswith("03-1"):
            tex.append(figure(1, figure1_caption.read_text().strip(), keys))
        if name.startswith("03-2"):
            tex.append(convert(table1.read_text(), keys))
    tex += [r"\FloatBarrier\label{main:end}\clearpage",
            r"\printbibliography[heading=bibintoc,title={References}]",
            r"\end{document}"]
    joined = "\n\n".join(tex) + "\n"
    if re.findall(r"\\cite\{([^}]+)\}", joined) != [x["key"] for x in mapping["citation_locations"]]:
        raise ValueError("Citation order/count changed during assembly")
    figure_count = joined.count(r"\begin{figure}")
    table_count = joined.count(r"\begin{table}")
    if (figure_count, table_count) != (3, 2):
        raise ValueError("Expected three figures and two tables")
    out.mkdir(parents=True)
    (out / "assets").mkdir()
    (out / "main.tex").write_text(joined)
    shutil.copy2(REPORT / "references.bib", out / "references.bib")
    for number, src in FIGURES.items():
        shutil.copy2(src, out / "assets" / f"figure{number}.pdf")
    tracked_sources = sources + [REPORT / "references.bib", CITATIONS, figure1_caption,
                                table1, *FIGURES.values(), Path(__file__).resolve()]
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {"scope": "Assemble approved source fragments; no scientific prose changes",
                "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in tracked_sources},
                "generated_tex_sha256": digest(out / "main.tex"),
                "citation_count": 20, "bibliography_count": 13,
                "figure_count": figure_count, "table_count": table_count,
                "ai_statement_location": "cover",
                "compile_command": f"latexmk -xelatex -cd {out / 'main.tex'}"}
    (out / "assembly-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(out / "main.tex")


if __name__ == "__main__":
    main()
