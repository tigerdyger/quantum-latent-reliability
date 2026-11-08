"""Draw the report's data, decoder-context and evaluation schematic.

Reads the frozen protocol and seal; generates no data or model predictions.
The input-mask diagram shows permitted inputs, not measured bit values.
Use a fresh output directory to preserve earlier renders and QA records.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle


ROOT = Path(__file__).resolve().parents[1]
MODEL_IDS = ("factorized_w32", "short_w32", "full_w32", "ar_w32")
LABELS = ("Factorized VAE", "Short-prefix VAE", "Full-prefix VAE", "No-latent AR")
INK, BORDER, BLUE = "#1B242C", "#687886", "#0072B2"
PALE, GREEN, GOLD = "#EFF6FA", "#EDF5F1", "#A95A00"
WIDTH_MM, HEIGHT_MM = 170, 153
CAPTION = """**Figure 1. Data flow, decoder-context controls and evaluation.**
**(a)** Z-basis snapshots come from the eight-site periodic Ising chain. The 49 development parameter points are split into 35 training, seven validation and seven holdout points. Each independent bank contains 256 snapshots per point; generative fitting uses only the training-bank snapshots at training points. The readout bank supplies probe fitting, validation-based selection and development assessment. Exact physical targets supervise and score the probes; they are excluded from generative training. Model weights, readout maps and analysis are frozen before generating the 36-point final bank.
**(b)** Permitted decoder inputs when predicting site 7. Filled circles are inputs, open circles are masked sites, and diamonds mark the predicted site. Contexts contain zero, two or all seven preceding bits. Each VAE has a separately trained encoder producing a two-dimensional Gaussian posterior; AR has no encoder or latent vector. For VAEs, training uses observed prefixes and posterior latent draws; unconditional generation uses generated prefixes and a prior latent draw. Prefixes do not wrap around.
**(c)** Three separate evaluation branches. Distribution fit retains the 35-point training-mixture target. Final physical readout uses five posterior-mean moments and frozen ridge maps; latent perturbation retains each recipient's observed prefix. AR has no representation readout and zero shuffle response. Warmup readout and dependence comparisons use the seven development holdout points instead of the final bank.
"""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")


def load_contract(protocol_path, seal_path):
    protocol = json.loads(protocol_path.read_text())
    seal = json.loads(seal_path.read_text())
    dev, final = protocol["data"]["development"], protocol["data"]["final"]
    splits = {k: len(v) for k, v in dev["splits"].items()}
    if (protocol["physics"]["n"] != 8
            or protocol["physics"]["boundary"] != "periodic"
            or protocol["physics"]["basis"] != "Z"
            or splits != {"train": 35, "validation": 7, "development_holdout": 7}):
        raise ValueError("Figure 1 requires the registered eight-site, 35/7/7 design")
    if len(dev["points"]) != 49 or len(final["points"]) != 36:
        raise ValueError("Figure 1 requires 49 development and 36 final points")
    bank_a, bank_b = dev["vae_training_bank"], dev["independent_readout_bank"]
    if any(b["shots_per_point"] != 256 for b in (bank_a, bank_b, final)):
        raise ValueError("Figure 1 requires 256-shot banks")
    if len({dev["split_seed"], bank_a["measurement_seed"],
            bank_b["measurement_seed"], final["measurement_seed"]}) != 4:
        raise ValueError("Split and measurement streams must be distinct")
    if (seal["protocol_sha256"] != digest(protocol_path)
            or seal["final_test_used"] or seal["final_data_generated_by_seal"]
            or not seal["no_training_or_refitting"] or seal["warmup_final_test_eligible"]):
        raise ValueError("Seal does not match the frozen final-evaluation design")
    models = {row["id"]: row for row in protocol["models"]}
    masks = []
    for name, label, context, latent in zip(MODEL_IDS, LABELS, (0, 2, 7, 7), (2, 2, 2, 0)):
        model = models[name]
        if (model["context"], model["latent_dim"]) != (context, latent):
            raise ValueError(f"Unexpected context or latent dimension: {name}")
        masks.append({"model_id": name, "label": label, "context": context,
                      "latent_dim": latent, "predicted_site": 7,
                      "visible_sites": list(range(max(0, 7-context), 7))})
    return {"purpose": "method_schematic_not_experimental_data", "n_sites": 8,
            "development_points": 49, "split_point_counts": splits,
            "training_points": 35, "final_points": 36, "shots_per_point": 256,
            "decoder_inputs": masks,
            "distribution_target": "equal-weight exact mixture of 35 training points",
            "final_readout": "five moments of posterior means and frozen ridge; AR N/A",
            "final_dependence": "whole latent vectors shuffled; recipient observed prefix fixed; AR zero",
            "geometry_note": "Marker fill encodes permitted inputs, not bit values or probabilities."}


def draw(contract, output, alignment_auditor=None):
    font_path = font_manager.findfont("Arial", fallback_to_default=False)
    style = {"font.family": "Arial", "font.size": 10, "text.color": INK,
             "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "sc4001-figure1",
             "figure.facecolor": "white", "savefig.facecolor": "white"}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(WIDTH_MM/25.4, HEIGHT_MM/25.4))
        # Coordinates inside each band are physical millimetres, top to bottom.
        bands = ((3, 49), (57, 49), (111, 39))
        axes = []
        for name, (top, height) in zip("abc", bands):
            ax = fig.add_axes((5/WIDTH_MM, (HEIGHT_MM-top-height)/HEIGHT_MM,
                               160/WIDTH_MM, height/HEIGHT_MM), label=name)
            ax.set(xlim=(0, 160), ylim=(height, 0))
            ax.set_axis_off()
            axes.append(ax)
        text_boxes = []

        def text(ax, x, y, value, *, bold=False, ha="left", gid=None):
            artist = ax.text(x, y, value, ha=ha, va="center", fontsize=10,
                             fontweight="bold" if bold else "normal", gid=gid)
            return artist

        def box(ax, x, y, w, h, lines, *, fill=PALE, gid):
            rect = Rectangle((x, y), w, h, facecolor=fill, edgecolor=BORDER,
                             linewidth=0.7, gid=f"{gid}-box")
            ax.add_patch(rect)
            artists = [text(ax, x+w/2, y+h/2+(i-(len(lines)-1)/2)*4.5,
                            line, ha="center", gid=f"{gid}-text-{i}")
                       for i, line in enumerate(lines)]
            text_boxes.append((rect, artists))

        def arrow(ax, start, end, gid):
            ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>",
                         mutation_scale=9, linewidth=0.8, color=BORDER,
                         shrinkA=0, shrinkB=0, gid=gid))

        def line(ax, points, gid):
            ax.plot(*zip(*points), color=BORDER, linewidth=0.8, gid=gid)

        a, b, c = axes
        text(a, 0, 2, "a  Data, fitting and freeze", bold=True, gid="panel-a")
        box(a, 0, 17, 33, 23, ["Ising chain, N = 8", "Periodic boundary", "Z-basis snapshots"],
            fill="white", gid="physical-system")
        box(a, 43, 10, 62, 16, ["Model fitting: 35 × 256", "Training-bank samples only"], gid="training")
        box(a, 43, 30, 62, 18, ["Independent readout bank", "35 train / 7 val. / 7 holdout",
                              "Fit / select / assess probe"], gid="readout-bank")
        box(a, 118, 10, 42, 17, ["Freeze weights,", "maps and analysis"], fill=GREEN, gid="freeze")
        box(a, 118, 34, 42, 14, ["New final bank", "36 points × 256"], fill=GREEN, gid="final-bank")
        line(a, [(33, 28.5), (38, 28.5)], "samples-trunk")
        line(a, [(38, 18), (38, 39)], "samples-branch")
        for yy, name in ((18, "training"), (39, "readout")):
            arrow(a, (38, yy), (43, yy), f"samples-to-{name}")
        a.add_patch(Circle((38, 28.5), 0.45, color=BORDER))
        line(a, [(105, 18), (112, 18)], "weights-to-freeze-junction")
        line(a, [(105, 39), (112, 39), (112, 18)], "maps-to-freeze-junction")
        a.add_patch(Circle((112, 18), 0.45, color=BORDER))
        arrow(a, (112, 18), (118, 18), "freeze-inputs")
        arrow(a, (139, 27), (139, 34), "freeze-before-final-data")

        text(b, 0, 2, "b  Decoder inputs when predicting site 7", bold=True, gid="panel-b")
        text(b, 55, 10, "z (2D)", ha="center")
        for j in range(8):
            text(b, 75+11*j, 10, f"x{j}", ha="center")

        def input_circle(x, y, allowed, name):
            b.add_patch(Circle((x, y), 1.25, facecolor=BLUE if allowed else "white",
                               edgecolor=BLUE if allowed else BORDER, linewidth=0.8, gid=name))

        def target_diamond(x, y, name):
            b.add_patch(Polygon([(x, y-1.55), (x+1.55, y), (x, y+1.55), (x-1.55, y)],
                                closed=True, facecolor="white", edgecolor=GOLD, linewidth=1, gid=name))

        for row, spec in enumerate(contract["decoder_inputs"]):
            yy = 17+7*row
            text(b, 0, yy, spec["label"])
            if spec["latent_dim"]:
                input_circle(55, yy, True, f"{spec['model_id']}-latent")
            else:
                text(b, 55, yy, "—", ha="center")
            for j in range(8):
                if j == 7:
                    target_diamond(75+11*j, yy, f"{spec['model_id']}-target")
                else:
                    input_circle(75+11*j, yy, j in spec["visible_sites"], f"{spec['model_id']}-site-{j}")
        input_circle(2, 46, True, "legend-input")
        text(b, 6, 46, "Input")
        input_circle(32, 46, False, "legend-masked")
        text(b, 36, 46, "Masked site")
        target_diamond(71, 46, "legend-target")
        text(b, 75, 46, "Predicted site")

        text(c, 0, 2, "c  Three separate evaluation branches", bold=True, gid="panel-c")
        cards = [
            ("Distribution fit", "Q(x) vs exact mixture", "35 training points", "KL; total variation", "All four model classes"),
            ("Physical readout", "Posterior-mean moments", "Frozen ridge → C1, C2, m²", "RMSE on 36 final points", "AR: not applicable"),
            ("Latent dependence", "Observed prefix fixed", "Permute latent vectors", "ΔNLL on 36 final points", "AR: zero response"),
        ]
        card_width = (160-12)/3
        for i, lines in enumerate(cards):
            xx = i*(card_width+6)
            box(c, xx, 9, card_width, 29, lines, fill="white", gid=f"evaluation-{i}")

        for weight in ("normal", "bold"):
            font = font_manager.get_font(font_manager.findfont(
                font_manager.FontProperties(family="Arial", weight=weight), fallback_to_default=False))
            charmap = font.get_charmap()
            missing = {char for ax in axes for item in ax.texts
                       if item.get_fontweight() == weight for char in item.get_text()
                       if not char.isspace() and ord(char) not in charmap}
            if missing:
                raise ValueError(f"Arial {weight} lacks glyphs: {sorted(missing)}")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for rect, artists in text_boxes:
            bounds = rect.get_window_extent(renderer)
            for artist in artists:
                bb = artist.get_window_extent(renderer)
                if not (bounds.x0+2 <= bb.x0 and bb.x1 <= bounds.x1-2
                        and bounds.y0+2 <= bb.y0 and bb.y1 <= bounds.y1-2):
                    raise ValueError(f"Text does not fit its box: {artist.get_text()}")
        # Bands share horizontal edges; repeated evaluation cards share all dimensions.
        geometry = {"bands_mm": bands, "width_mm": 160,
                    "evaluation_card_width_mm": card_width, "evaluation_gutter_mm": 6,
                    "text_box_fit": "passed"}
        write_json(output / "geometry.json", geometry)
        if alignment_auditor:
            spec = importlib.util.spec_from_file_location("figure_alignment", alignment_auditor)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.require_matplotlib_panel_alignment(fig, json_out=output / "alignment.json",
                column_groups=[["a", "b", "c"]], panel_ids=["a", "b", "c"], strict=True)
        fig.savefig(output / "figure1.pdf")
        fig.savefig(output / "figure1.svg")
        fig.savefig(output / "figure1.png", dpi=300)
        # Matplotlib adds an optional SVG 1.1 external DTD declaration. Remove
        # that declaration only; all live text and vector geometry are retained.
        svg_path = output / "figure1.svg"
        svg = svg_path.read_text(encoding="utf-8")
        svg = re.sub(r'<!DOCTYPE svg PUBLIC[^>]+>\s*', '', svg, count=1)
        # State the font size in SVG user units: the viewBox uses PDF points.
        # This is equivalent to Matplotlib's CSS px within this viewport and
        # avoids readers that mistakenly interpret it as an external 96-dpi px.
        def user_unit_font(match):
            style = match.group(1)
            size = re.search(r'font-size: ([0-9.]+)px;', style)
            if size is None:
                raise ValueError("Unexpected SVG text font declaration")
            style = style.replace(size.group(0), '').strip()
            return f'<text font-size="{size.group(1)}" style="{style}"'
        svg = re.sub(r'<text style="([^"]*)"', user_unit_font, svg)
        svg_path.write_text(svg, encoding="utf-8")
        plt.close(fig)
    return font_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / "work/stage4-frozen-v1.0/protocol-v1.0.json")
    parser.add_argument("--seal", type=Path, default=ROOT / "work/stage7-frozen-20261101/seal.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alignment-auditor", type=Path)
    args = parser.parse_args()
    contract = load_contract(args.protocol, args.seal)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "source-design.json", contract)
    (args.output / "caption.md").write_text(CAPTION, encoding="utf-8")
    font_path = draw(contract, args.output, args.alignment_auditor)
    write_json(args.output / "manifest.json", {
        "purpose": "stage8c_figure1_method_schematic", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "physical_size_mm": [WIDTH_MM, HEIGHT_MM], "font": "Arial", "font_size_pt": 10,
        "png_dpi": 300, "font_file_sha256": digest(font_path),
        "source_sha256": {str(p): digest(p) for p in (args.protocol, args.seal)},
        "script_sha256": digest(__file__), "python": platform.python_version(),
        "matplotlib": matplotlib.__version__, "statistical_data": False,
        "artifacts_sha256": {p.name: digest(p) for p in sorted(args.output.iterdir()) if p.is_file()},
        "review": "Awaiting rendered QA and scientific review."})
    print(args.output)


if __name__ == "__main__":
    main()
