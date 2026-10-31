"""Plot paired warmup-minus-core contrasts on fixed development data.

Show all three registered seeds and their mean +/- sample SD, never a confidence
interval. Incomplete groups retain available points and show no subset mean.
Existing output directories are refused; no raw data or training is accessed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


MODELS = ("factorized_w32", "short_w32", "full_w32")
LABELS = ("Factorized\nw32", "Short prefix\nw32", "Full prefix\nw32")
SEEDS = (2026110101, 2026110102, 2026110103)
EPOCHS = (200, 400)
SPECS = (
    ("distribution.kl_p_q", "Distribution fit", "Change in KL(P || Q)\n(nats / snapshot)",
     "lower_discrepancy_is_better"),
    ("readout.development_holdout.mean_standardized_rmse", "Physical-information readout",
     "Change in mean\nstandardized RMSE", "lower_error_is_better"),
    ("latent_dependence.pooled.delta_nll", "Decoder dependence on latent",
     "Change in pooled-shuffle delta NLL\n(nats / snapshot)", "perturbation_sensitivity_no_quality_ordering"),
)
SEED_COLORS = ("#236fa1", "#25826c", "#956aa6")
TERMINAL = {"complete", "complete_with_unresolved", "complete_with_failures"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def load_inputs(summary_dir):
    """Validate the selected 18 paired groups against their individual values."""
    path = Path(summary_dir).resolve() / "summary.json"
    raw = path.read_bytes()
    summary = json.loads(raw)
    if (summary.get("schema_version") != 1 or summary.get("purpose") != "stage6_robustness_summary"
            or summary.get("status") not in TERMINAL
            or summary.get("main_experiments_started") is not True
            or summary.get("final_test_used") is not False
            or summary.get("warmup_final_test_eligible") is not False):
        raise ValueError("plots require terminal Stage-6 development results with final test unused")
    if (summary.get("warmup_and_matched_core_training_seeds") != list(SEEDS)
            or summary.get("core_training_seeds", [])[:3] != list(SEEDS)
            or summary.get("registered_warmup_run_count") != 9):
        raise ValueError("expected all nine registered runs and exactly the first three paired seeds")
    needed = {(model, epoch, metric) for model in MODELS for epoch in EPOCHS
              for metric, _, _, _ in SPECS}
    directions = {metric: direction for metric, _, _, direction in SPECS}
    groups = {}
    for entry in summary["contrasts"]:
        if entry.get("family") != "warmup_minus_core":
            continue
        lhs, rhs = entry["lhs"], entry["rhs"]
        key = (lhs.get("entity"), lhs.get("epoch"), lhs.get("metric"))
        if key not in needed:
            continue
        model, epoch, metric = key
        if (key in groups or entry.get("panel") != "same_width_matched_three_seeds"
                or lhs != {"schedule": "warmup", "entity": model, "epoch": epoch, "metric": metric}
                or rhs != {"schedule": "core_matched", "entity": model, "epoch": epoch, "metric": metric}
                or entry.get("shared_baseline") is not False
                or entry.get("direction") != directions[metric]):
            raise ValueError(f"duplicate or invalid paired contrast: {key}")
        values = entry["seed_values"]
        if (entry.get("n_expected") != 3 or len(values) != 3
                or {item["seed"] for item in values} != set(SEEDS)):
            raise ValueError(f"contrast must retain all three registered seed identities: {key}")
        available = [finite(item["value"], str(key)) for item in values if item["value"] is not None]
        missing = [seed for seed in SEEDS if next(item["value"] for item in values if item["seed"] == seed) is None]
        if entry.get("n_valid") != len(available) or entry.get("missing_seeds") != missing:
            raise ValueError(f"contrast missing/valid counts disagree with seed values: {key}")
        if len(available) == 3:
            if entry.get("status") != "complete":
                raise ValueError(f"complete contrast has incorrect status: {key}")
            for name, expected in (("mean", statistics.mean(available)),
                                   ("sample_sd_ddof1", statistics.stdev(available))):
                if not math.isclose(finite(entry[name], name), expected, rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError(f"contrast {name} disagrees with its paired seeds: {key}")
        elif (entry.get("status") != "incomplete" or entry.get("mean") is not None
              or entry.get("sample_sd_ddof1") is not None):
            raise ValueError(f"incomplete contrast must not contain a subset mean or SD: {key}")
        groups[key] = entry
    if set(groups) != needed:
        raise ValueError(f"missing required contrasts: {sorted(needed - set(groups))}")
    return summary, groups, path, hashlib.sha256(raw).hexdigest()


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 12, "axes.labelsize": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.2, "grid.linewidth": 0.6,
                         "svg.fonttype": "none", "savefig.facecolor": "white"})


def draw_group(ax, x, entry):
    values = {item["seed"]: item["value"] for item in entry["seed_values"]}
    for offset, seed, color in zip(np.linspace(-0.11, 0.11, 3), SEEDS, SEED_COLORS):
        if values[seed] is not None:
            ax.scatter(x + offset, values[seed], s=30, color=color, alpha=0.85,
                       linewidths=0, zorder=3)
    if entry["n_valid"] == 3:
        ax.errorbar(x, entry["mean"], yerr=entry["sample_sd_ddof1"], fmt="D",
                    color="#313d46", markersize=5, markeredgecolor="white", markeredgewidth=0.6,
                    elinewidth=1.2, capsize=3, zorder=4)
    else:
        ax.text(x, 0.98, f"{entry['n_valid']}/3 valid\nno mean", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8, color="#7c3f2d",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1})


def draw_figure(groups, output):
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 8.5), sharey="col")
    for row, epoch in enumerate(EPOCHS):
        for column, (metric, title, ylabel, _) in enumerate(SPECS):
            ax = axes[row, column]
            ax.axhline(0, color="#68737c", linewidth=0.9, linestyle="--", zorder=1)
            for x, model in enumerate(MODELS):
                draw_group(ax, x, groups[(model, epoch, metric)])
            ax.set_xticks(range(3), LABELS)
            ax.set_xlim(-0.5, 2.5)
            ax.set_ylabel(ylabel)
            ax.margins(y=0.2)
            role = "primary" if epoch == 200 else "budget sensitivity"
            ax.set_title(f"{title}\n{epoch} epochs ({role})", loc="left", pad=10)
    handles = [Line2D([0], [0], marker="o", linestyle="", color=color, markersize=6,
                      label=f"Seed {seed}") for seed, color in zip(SEEDS, SEED_COLORS)]
    handles.append(Line2D([0], [0], marker="D", linestyle="-", color="#313d46", markersize=5,
                          label="Paired mean +/- sample SD (not CI)"))
    fig.suptitle("KL warmup sensitivity: warmup minus constant-beta core", y=0.975, fontsize=16)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=4,
               frameon=False, fontsize=9)
    fig.text(0.5, 0.10, "Negative changes indicate lower KL / readout error. Latent-dependence changes "
             "have no better/worse ordering.", ha="center", fontsize=9)
    fig.text(0.5, 0.067, "All differences are paired within the same three training seeds. "
             "Incomplete groups retain valid points and show no mean or SD.", ha="center", fontsize=9)
    fig.text(0.5, 0.034, "Fixed development data | Natural site order | Warmup controls excluded from final evaluation "
             "| Final test unused", ha="center", fontsize=9, color="#45515c")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.825, bottom=0.20, hspace=0.54, wspace=0.33)
    try:
        for suffix in ("png", "svg"):
            path = output / f"warmup-comparison.{suffix}"
            if path.exists():
                raise FileExistsError(path)
            fig.savefig(path, dpi=180)
    finally:
        plt.close(fig)


def create_plots(summary_dir, output_dir):
    summary, groups, source, source_sha256 = load_inputs(summary_dir)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": 1, "purpose": "stage6_development_figures", "status": "started",
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "final_test_used": False,
        "inputs": {"summary.json": {"path": str(source), "sha256": source_sha256}},
        "plot_script": {"path": str(Path(__file__).resolve()), "sha256": digest(__file__)},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "matplotlib": matplotlib.__version__, "platform": platform.platform(),
                        "python_executable": sys.executable},
        "reproduction_command": [sys.executable, str(Path(__file__).resolve()), "--summary", str(source.parent),
                                 "--output", "<new-output-directory>"],
        "paired_training_seeds": list(SEEDS), "epochs": list(EPOCHS), "required_contrast_groups": 18,
        "complete_contrast_groups": sum(entry["n_valid"] == 3 for entry in groups.values()),
        "missing_seed_values": sum(3 - entry["n_valid"] for entry in groups.values()),
        "summary_status": summary["status"],
        "interpretation": {
            "difference": "warmup minus core, paired within the exact same three registered training seeds",
            "seed_variability": "mean +/- sample SD (ddof=1) of paired differences; not a confidence interval",
            "incomplete": "available individual values only; no subset mean or SD",
            "quality_direction": "lower KL or RMSE is better; latent delta-NLL measures dependence with no quality ordering",
            "scope": "fixed development data, natural site order, no final-point evaluation or model selection",
        },
    }
    try:
        style()
        draw_figure(groups, output)
        if digest(source) != source_sha256 or digest(__file__) != manifest["plot_script"]["sha256"]:
            raise ValueError("summary or plot source changed during figure generation")
        manifest.update(status="complete", outputs_sha256={
            path.name: digest(path) for path in sorted(output.iterdir()) if path.suffix in (".png", ".svg")})
    except BaseException as error:
        manifest.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False,
                                                        allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = create_plots(args.summary, args.output)
    print(json.dumps({"status": manifest["status"], "output_files": list(manifest["outputs_sha256"]),
                      "missing_seed_values": manifest["missing_seed_values"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
