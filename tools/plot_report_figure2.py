"""Plot the approved width-32, 200-epoch report comparison from saved summaries.

Adapts the seed/mean/SD display from plot_stage5.py to the final-data schema.
No training, probe fitting, integration, or model selection is performed.
The optional local alignment auditor adds the paper-tools geometry check;
the portable plot also checks its own equal-row geometry before every export.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np


MODELS = ("factorized_w32", "short_w32", "full_w32", "ar_w32")
LABELS = ("Factorized", "Short prefix", "Full prefix", "No-latent AR")
COLORS = ("#0072B2", "#A95A00", "#137C72", "#666666")
SEEDS = tuple(range(2026110101, 2026110106))
MARKERS = ("o", "s", "^", "v", "P")
EPOCH = 200
PANELS = (
    ("distribution.train_mixture.kl_p_q", "Distribution fit", "35 training points",
     "KL(P || Q)\n(nats / snapshot)", "train_mixture", "nats/snapshot"),
    ("readout.final.mean_standardized_rmse", "Physical readout", "36 final points",
     "Mean standardized\nRMSE", "final_36_points", "dimensionless"),
    ("latent_dependence.pooled.delta_nll", "Latent dependence", "36 final points",
     "Pooled ΔNLL\n(nats / snapshot)", "final_36_points", "nats/snapshot"),
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")


def finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"expected finite numeric value, got {value!r}")
    return float(value)


def unique_group(summary, entity, metric):
    matches = [row for row in summary["aggregates"]
               if (row["entity"], row["epoch"], row["metric"]) == (entity, EPOCH, metric)]
    if len(matches) != 1:
        raise ValueError(f"expected one complete group: {entity}, {metric}")
    group = matches[0]
    seed_rows = group["seed_values"]
    if (group["status"] != "complete" or group["n_valid"] != 5
            or group["n_expected"] != 5 or group["missing_seeds"]
            or len(seed_rows) != 5 or {r["seed"] for r in seed_rows} != set(SEEDS)):
        raise ValueError(f"invalid seed inventory: {entity}, {metric}")
    values = {r["seed"]: finite(r["value"]) for r in seed_rows}
    for key, expected in (("mean", statistics.mean(values.values())),
                          ("sample_sd_ddof1", statistics.stdev(values.values()))):
        if not math.isclose(finite(group[key]), expected, rel_tol=1e-12, abs_tol=1e-14):
            raise ValueError(f"{entity}, {metric}: {key} disagrees with seeds")
    return group, values


def load_data(final_path, core_path):
    final = json.loads(Path(final_path).read_text(encoding="utf-8"))
    core = json.loads(Path(core_path).read_text(encoding="utf-8"))
    for doc, purpose, used in ((final, "stage7_final_summary", True),
                               (core, "stage5_core_summary", False)):
        if (doc["purpose"] != purpose or doc["status"] != "complete"
                or doc["final_test_used"] is not used
                or doc["independent_training_seeds"] != list(SEEDS)
                or doc["checkpoint_roles"][str(EPOCH)] != "primary"):
            raise ValueError("requires complete core/final summaries with registered primary budget")
    if final["physical_point_count"] != 36 or final["warmup_included"]:
        raise ValueError("expected 36 final points and no warmup models")
    if final["provenance"]["core_results_sha256"] != core["provenance"]["results_sha256"]:
        raise ValueError("final/core summaries refer to different core experiments")
    groups = {}
    for metric, *_ in PANELS:
        for model in MODELS:
            if model == "ar_w32" and metric.startswith("readout."):
                if any(r["entity"] == model and r["epoch"] == EPOCH and r["metric"] == metric
                       for r in final["aggregates"]):
                    raise ValueError("AR readout must be absent, not encoded as a score")
                continue
            group, values = unique_group(final, model, metric)
            if metric.startswith("distribution."):
                original, original_values = unique_group(core, model, "distribution.kl_p_q")
                if (values != original_values or group["mean"] != original["mean"]
                        or group["sample_sd_ddof1"] != original["sample_sd_ddof1"]):
                    raise ValueError("final distribution score differs from original training-mixture score")
            if model == "ar_w32" and metric.startswith("latent_") and any(values.values()):
                raise ValueError("no-latent AR must have zero latent response")
            if not metric.startswith("latent_") and any(v < 0 for v in values.values()):
                raise ValueError("KL and RMSE must be nonnegative")
            groups[(model, metric)] = (group, values)
    return groups


def save_source_data(groups, output):
    seed_rows, summary_rows = [], []
    for panel, (metric, _, _, _, scope, unit) in zip("abc", PANELS):
        for model in MODELS:
            identity = dict(panel=panel, entity=model, epoch=EPOCH, metric=metric,
                            evaluation_scope=scope, unit=unit)
            if (model, metric) not in groups:
                summary_rows.append({**identity, "status": "not_applicable", "n_seeds": 0,
                                     "mean": "", "sample_sd_ddof1": ""})
                continue
            group, values = groups[(model, metric)]
            for seed in SEEDS:
                seed_rows.append({**identity, "seed": seed, "value": values[seed]})
            summary_rows.append({**identity, "status": "complete", "n_seeds": 5,
                                 "mean": group["mean"], "sample_sd_ddof1": group["sample_sd_ddof1"]})
    for name, rows in (("seed-data.csv", seed_rows), ("group-summary.csv", summary_rows)):
        with (output / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def check_geometry(fig, axes, output):
    """Portable check for this three-column, single-row quantitative figure."""
    fig.canvas.draw()
    width, height = fig.get_size_inches() * 72
    boxes = [tuple(float(v) for v in (a.get_position().x0 * width,
                                     a.get_position().y0 * height,
                                     a.get_position().x1 * width,
                                     a.get_position().y1 * height)) for a in axes]
    quantities = {"bottom": [b[1] for b in boxes], "top": [b[3] for b in boxes],
                  "width": [b[2] - b[0] for b in boxes],
                  "height": [b[3] - b[1] for b in boxes],
                  "gutter": [boxes[i + 1][0] - boxes[i][2] for i in range(2)]}
    deviation = {key: max(v) - min(v) for key, v in quantities.items()}
    if any(v > 1.5 for v in deviation.values()) or min(quantities["gutter"]) <= 0:
        raise ValueError(f"panel alignment failed: {deviation}")
    write_json(output / "plot-geometry.json", {
        "status": "passed", "figure_width_pt": width, "figure_height_pt": height,
        "panel_rectangles_pt": dict(zip("abc", boxes)), "tolerance_pt": 1.5,
        "maximum_deviations_pt": deviation})


def draw(groups, output, alignment_auditor=None):
    font_path = font_manager.findfont("Arial", fallback_to_default=False)
    style = {"font.family": "Arial", "font.size": 10, "axes.labelsize": 10,
             "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
             "axes.spines.top": False, "axes.spines.right": False,
             "axes.linewidth": 0.65, "pdf.fonttype": 42, "svg.fonttype": "none",
             "savefig.facecolor": "white", "figure.facecolor": "white"}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(170 / 25.4, 92 / 25.4), sharey=True)
        offsets = np.linspace(-0.18, 0.38, 5)
        limits = ((-0.012, 0.275), (-0.018, 0.42), (-0.23, 5.1))
        ticks = ((0, 0.1, 0.2), (0, 0.2, 0.4), (0, 2, 4))
        for panel, ax, spec, xlim, xticks in zip("abc", axes, PANELS, limits, ticks):
            metric, title, scope, xlabel, *_ = spec
            for y, model, color in zip(range(4), MODELS, COLORS):
                if (model, metric) not in groups:
                    ax.text(0.70, y, "N/A", transform=ax.get_yaxis_transform(),
                            ha="center", va="center", color="#555555", fontsize=10)
                    continue
                group, values = groups[(model, metric)]
                for seed, marker, offset in zip(SEEDS, MARKERS, offsets):
                    ax.plot(values[seed], y + offset, marker=marker, linestyle="none",
                            color=color, markersize=3.5, markeredgewidth=0.35, zorder=3)
                ax.errorbar(group["mean"], y - 0.38, xerr=group["sample_sd_ddof1"],
                            fmt="D", color="#202020", markersize=3.8,
                            markeredgewidth=0.5, elinewidth=0.8, capsize=2.5, zorder=4)
                low = min(min(values.values()), group["mean"] - group["sample_sd_ddof1"])
                high = max(max(values.values()), group["mean"] + group["sample_sd_ddof1"])
                if not xlim[0] < low <= high < xlim[1]:
                    raise ValueError(f"limits clip data or uncertainty: {model}, {metric}")
            ax.set_xlim(*xlim)
            ax.set_xticks(xticks)
            ax.set_xlabel(xlabel, labelpad=5)
            ax.set_ylim(3.55, -0.6)
            ax.set_yticks(range(4))
            ax.tick_params(axis="y", length=0)
            ax.tick_params(axis="x", length=3, width=0.65)
            ax.spines["left"].set_visible(False)
            ax.grid(axis="x", color="#D5D5D5", linewidth=0.5, linestyle=":")
            ax.set_axisbelow(True)
            ax.annotate(panel, xy=(0, 1), xycoords="axes fraction", xytext=(-7, 24),
                        textcoords="offset points", fontsize=10, fontweight="bold")
            ax.text(0.5, 1.16, title, transform=ax.transAxes, ha="center", fontsize=10)
            ax.text(0.5, 1.055, scope, transform=ax.transAxes, ha="center",
                    fontsize=10, color="#555555")
        axes[0].set_yticklabels(LABELS)
        handles = [Line2D([], [], marker=m, color="#555555", linestyle="none", markersize=3.5,
                          label=str(seed)[-3:]) for m, seed in zip(MARKERS, SEEDS)]
        handles.append(Line2D([], [], marker="D", color="#202020", linestyle="none",
                              markersize=3.8, label="Mean ± SD"))
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015),
                   ncol=6, frameon=False, handletextpad=0.3, columnspacing=0.9,
                   title="Training seed (last 3 digits)", title_fontsize=10)
        fig.subplots_adjust(left=0.20, right=0.985, bottom=0.31, top=0.76, wspace=0.25)
        check_geometry(fig, axes, output)
        if alignment_auditor is not None:
            module_spec = importlib.util.spec_from_file_location("figure_alignment", alignment_auditor)
            module = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(module)
            module.require_matplotlib_panel_alignment(
                fig, json_out=output / "alignment.json", tolerance_pt=1.5,
                gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True)
        fig.savefig(output / "figure2.pdf", facecolor="white")
        fig.savefig(output / "figure2.svg", facecolor="white")
        fig.savefig(output / "figure2.png", dpi=300, facecolor="white")
        plt.close(fig)
    return font_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-summary", type=Path,
                        default=Path("work/stage7-final-20261101/summary/summary.json"))
    parser.add_argument("--core-summary", type=Path,
                        default=Path("work/stage5-main-20261031/summary/summary.json"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--alignment-auditor", type=Path,
                        help="Optional trusted local audit_panel_alignment.py")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite: {args.output}")
    groups = load_data(args.final_summary, args.core_summary)
    args.output.mkdir(parents=True, exist_ok=False)
    save_source_data(groups, args.output)
    font_path = draw(groups, args.output, args.alignment_auditor)
    artifacts = {path.name: digest(path) for path in sorted(args.output.iterdir()) if path.is_file()}
    write_json(args.output / "manifest.json", {
        "purpose": "stage8b_report_figure2", "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection": {"models": MODELS, "epoch": EPOCH, "seeds": SEEDS,
                      "metrics": [p[0] for p in PANELS], "numeric_seed_values": 55,
                      "numeric_groups": 11, "not_applicable": "ar_w32 physical readout"},
        "transforms": "No metric transformations; fixed vertical offsets separate markers.",
        "uncertainty": "Sample SD across five training seeds (ddof=1); not a confidence interval.",
        "physical_size_mm": [170, 92], "png_dpi": 300,
        "inputs_sha256": {str(args.final_summary): digest(args.final_summary),
                          str(args.core_summary): digest(args.core_summary)},
        "plot_script_sha256": digest(__file__), "artifacts_sha256": artifacts,
        "alignment_auditor_sha256": digest(args.alignment_auditor) if args.alignment_auditor else None,
        "environment": {"python": platform.python_version(), "matplotlib": matplotlib.__version__,
                        "numpy": np.__version__, "font": "Arial", "font_sha256": digest(font_path)},
        "rendered_visual_review": "pending; recorded separately after export"})
    print(f"Exported Figure 2 and 55 source observations to {args.output}")


if __name__ == "__main__":
    main()
