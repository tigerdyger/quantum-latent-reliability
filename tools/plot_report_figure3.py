"""Plot registered warmup-minus-constant contrasts for report Figure 3.

Reuses Stage 6's paired-data loader and Figure 2's geometry/export helpers.
Reads saved summaries only; no model execution or probe fitting.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np

from plot_stage6 import load_inputs, MODELS, SEEDS
from plot_report_figure2 import check_geometry, digest, write_json


LABELS = ("Factorized", "Short prefix", "Full prefix")
COLORS = ("#0072B2", "#A95A00", "#137C72")
MARKERS = ("o", "s", "^")
EPOCHS = (200, 400)
PANELS = (
    ("distribution.kl_p_q", "Distribution fit", "35 training points",
     "KL difference\n(nats / snapshot)", "training_mixture", "nats/snapshot"),
    ("readout.development_holdout.mean_standardized_rmse", "Physical readout", "7 dev. holdout points",
     "Mean standardized\nRMSE difference", "development_holdout", "dimensionless"),
    ("latent_dependence.pooled.delta_nll", "Latent dependence", "7 dev. holdout points",
     "Pooled ΔNLL difference\n(nats / snapshot)", "development_holdout", "nats/snapshot"),
)


def paired_data(summary_dir):
    summary, groups, path, sha = load_inputs(summary_dir)
    if summary["status"] != "complete" or any(g["n_valid"] != 3 for g in groups.values()):
        raise ValueError("report figure requires all 18 registered paired groups complete")
    rows, stats = [], []
    for panel, (metric, _, _, _, scope, unit) in zip("abc", PANELS):
        for model in MODELS:
            for epoch in EPOCHS:
                group = groups[(model, epoch, metric)]
                originals = {}
                for schedule in ("warmup", "core_matched"):
                    matches = [r for r in summary["aggregates"]
                               if (r["schedule"], r["entity"], r["epoch"], r["metric"])
                               == (schedule, model, epoch, metric)]
                    if len(matches) != 1:
                        raise ValueError("expected one original three-seed group")
                    record = matches[0]
                    if (record["status"] != "complete" or record["n_valid"] != 3
                            or record["n_expected"] != 3 or record["missing_seeds"]
                            or len(record["seed_values"]) != 3
                            or {r["seed"] for r in record["seed_values"]} != set(SEEDS)):
                        raise ValueError("expected complete paired warmup and constant groups")
                    originals[schedule] = {r["seed"]: r["value"] for r in record["seed_values"]}
                identity = dict(panel=panel, model=model, epoch=epoch, metric=metric,
                                evaluation_scope=scope, unit=unit)
                for record in sorted(group["seed_values"], key=lambda r: r["seed"]):
                    seed, value = record["seed"], record["value"]
                    warmup, constant = originals["warmup"][seed], originals["core_matched"][seed]
                    if not np.isfinite([warmup, constant]).all() or warmup - constant != value:
                        raise ValueError("saved contrast disagrees with paired source values")
                    rows.append({**identity, "seed": seed, "warmup": warmup,
                                 "constant": constant, "difference": value})
                stats.append({**identity, "n_pairs": 3, "mean": group["mean"],
                              "sample_sd_ddof1": group["sample_sd_ddof1"]})
    return groups, rows, stats, path, sha


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def draw(groups, output, alignment_auditor=None):
    font_path = font_manager.findfont("Arial", fallback_to_default=False)
    style = {"font.family": "Arial", "font.size": 10, "axes.labelsize": 10,
             "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
             "axes.spines.top": False, "axes.spines.right": False,
             "axes.linewidth": 0.65, "pdf.fonttype": 42, "svg.fonttype": "none",
             "savefig.facecolor": "white", "figure.facecolor": "white"}
    limits = []
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(170 / 25.4, 116 / 25.4), sharey=True)
        row_labels = [f"{label} · {epoch}" for label in LABELS for epoch in EPOCHS]
        for panel, ax, (metric, title, scope, xlabel, *_) in zip("abc", axes, PANELS):
            extents = [0.0]
            for y, (model, epoch) in enumerate((m, e) for m in MODELS for e in EPOCHS):
                group = groups[(model, epoch, metric)]
                values = {r["seed"]: r["value"] for r in group["seed_values"]}
                color = COLORS[MODELS.index(model)]
                for seed, marker, offset in zip(SEEDS, MARKERS, (-0.13, 0.11, 0.35)):
                    ax.plot(values[seed], y + offset, marker=marker, linestyle="none",
                            color=color, markersize=3.5, markeredgewidth=0.35, zorder=3)
                ax.errorbar(group["mean"], y - 0.36, xerr=group["sample_sd_ddof1"],
                            fmt="D", color="#202020", markersize=3.8,
                            markeredgewidth=0.5, elinewidth=0.8, capsize=2.5, zorder=4)
                extents.extend(values.values())
                extents.extend((group["mean"] - group["sample_sd_ddof1"],
                                group["mean"] + group["sample_sd_ddof1"]))
            low, high = min(extents), max(extents)
            margin = 0.12 * (high - low)
            if margin <= 0:
                raise ValueError("unexpected zero metric range")
            ax.set_xlim(low - margin, high + margin)
            limits.append([low - margin, high + margin])
            ax.locator_params(axis="x", nbins=3)
            ax.axvline(0, color="#909090", linewidth=0.7, linestyle="--", zorder=1)
            ax.set_xlabel(xlabel, labelpad=5)
            ax.set_ylim(5.6, -0.65)
            ax.set_yticks(range(6))
            ax.tick_params(axis="y", length=0)
            ax.tick_params(axis="x", length=3, width=0.65)
            ax.spines["left"].set_visible(False)
            ax.grid(axis="x", color="#DDDDDD", linewidth=0.5, linestyle=":")
            ax.set_axisbelow(True)
            ax.annotate(panel, xy=(0, 1), xycoords="axes fraction", xytext=(-7, 24),
                        textcoords="offset points", fontsize=10, fontweight="bold")
            ax.text(0.5, 1.14, title, transform=ax.transAxes, ha="center", fontsize=10)
            ax.text(0.5, 1.055, scope, transform=ax.transAxes, ha="center",
                    fontsize=10, color="#555555")
        axes[0].set_yticklabels(row_labels)
        fig.text(0.5, 0.96, "Warmup − constant", ha="center", fontsize=10, fontweight="bold")
        handles = [Line2D([], [], marker=m, color="#555555", linestyle="none", markersize=3.5,
                          label=str(seed)[-3:]) for m, seed in zip(MARKERS, SEEDS)]
        handles.append(Line2D([], [], marker="D", color="#202020", linestyle="none",
                              markersize=3.8, label="Paired mean ± SD"))
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015),
                   ncol=4, frameon=False, handletextpad=0.3, columnspacing=1.2,
                   title="Training seed (last 3 digits)", title_fontsize=10)
        fig.subplots_adjust(left=0.23, right=0.985, bottom=0.28, top=0.80, wspace=0.25)
        check_geometry(fig, axes, output)
        if alignment_auditor is not None:
            spec = importlib.util.spec_from_file_location("figure_alignment", alignment_auditor)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.require_matplotlib_panel_alignment(
                fig, json_out=output / "alignment.json", tolerance_pt=1.5,
                gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True)
        fig.savefig(output / "figure3.pdf", facecolor="white")
        fig.savefig(output / "figure3.svg", facecolor="white")
        fig.savefig(output / "figure3.png", dpi=300, facecolor="white")
        plt.close(fig)
    return font_path, limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("work/stage6-main-20261101/summary"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alignment-auditor", type=Path, help="Optional trusted local audit_panel_alignment.py")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite: {args.output}")
    groups, rows, stats, source, source_sha = paired_data(args.summary)
    args.output.mkdir(parents=True, exist_ok=False)
    save_csv(args.output / "seed-data.csv", rows)
    save_csv(args.output / "group-summary.csv", stats)
    font_path, limits = draw(groups, args.output, args.alignment_auditor)
    dependencies = [Path(__file__), Path(__file__).with_name("plot_stage6.py"),
                    Path(__file__).with_name("plot_report_figure2.py")]
    if digest(source) != source_sha:
        raise ValueError("summary changed while exporting")
    write_json(args.output / "manifest.json", {
        "purpose": "stage8b_report_figure3", "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection": {"models": MODELS, "epochs": EPOCHS, "paired_seeds": SEEDS,
                      "metrics": [p[0] for p in PANELS], "paired_values": len(rows), "groups": len(stats)},
        "difference": "Warmup minus constant, each matched by model, epoch and training seed.",
        "third_panel": "Difference of pooled latent-permutation delta-NLL responses, not raw NLL.",
        "scope": "Training mixture for KL; seven development holdout points for readout and latent response; 256 shots per point.",
        "uncertainty": "Mean and sample SD (ddof=1) of three paired differences; fixed measurement banks.",
        "transforms": "Paired subtraction only; vertical offsets separate markers; linear axes, no clipping.",
        "physical_size_mm": [170, 116], "png_dpi": 300, "xlimits": limits,
        "inputs_sha256": {str(source): source_sha},
        "script_dependencies_sha256": {str(p): digest(p) for p in dependencies},
        "artifacts_sha256": {p.name: digest(p) for p in sorted(args.output.iterdir()) if p.is_file()},
        "alignment_auditor_sha256": digest(args.alignment_auditor) if args.alignment_auditor else None,
        "environment": {"python": platform.python_version(), "matplotlib": matplotlib.__version__,
                        "numpy": np.__version__, "font": "Arial", "font_sha256": digest(font_path)},
        "rendered_visual_review": "pending; recorded separately after export"})
    print(f"Exported Figure 3: {len(rows)} paired values in {len(stats)} groups to {args.output}")


if __name__ == "__main__":
    main()
