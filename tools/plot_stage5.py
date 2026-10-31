"""Plot completed stage-5 evidence without training, selection, or new data.

Each figure is saved as PNG and SVG. Means and sample SDs are shown only when
all five registered seeds are valid; unresolved distribution estimates are
never plotted as valid scores. Existing output directories are refused.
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


MODELS = ("factorized_w32", "short_w32", "full_w32", "ar_w32",
          "factorized_w60", "short_w43")
VAE_MODELS = tuple(model for model in MODELS if model != "ar_w32")
LABELS = {"factorized_w32": "Factorized\nw32", "short_w32": "Short prefix\nw32",
          "full_w32": "Full prefix\nw32", "ar_w32": "No-latent AR\nw32",
          "factorized_w60": "Factorized\nw60", "short_w43": "Short prefix\nw43",
          "random_encoder": "Random\nencoder", "pca": "PCA", "direct": "Direct\nstatistics"}
COLORS = {200: "#236fa1", 400: "#c16a1d"}
FOOTER = "Fixed development data | 5 training seeds | Final test unused"
CAPACITY_NOTE = ("Same width: factorized/short/full w32 (AR is a separate reference). "
                 "Matched capacity: factorized w60 / short w43 / shared full w32.")
TERMINAL = {"complete", "complete_with_unresolved", "complete_with_failures"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return float(value)


def load_inputs(run_dir, summary_dir):
    raw_path = Path(run_dir).resolve() / "results.json"
    summary_path = Path(summary_dir).resolve() / "summary.json"
    report, summary = read_json(raw_path), read_json(summary_path)
    if (report.get("purpose") != "stage5_core_experiments"
            or summary.get("purpose") != "stage5_core_summary"
            or report.get("status") not in TERMINAL
            or summary.get("status") != report["status"]
            or report.get("final_test_used") is not False
            or summary.get("final_test_used") is not False):
        raise ValueError("plots require terminal stage-5 results with final test unused")
    if summary["provenance"]["results_sha256"] != digest(raw_path):
        raise ValueError("summary does not match the supplied raw results")
    seeds = summary["independent_training_seeds"]
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("five distinct registered seeds are required")
    records = list(report["runs"].values())
    identities = {(r["model_id"], r["seed"]) for r in records}
    if len(records) != 30 or identities != {(model, seed) for model in MODELS for seed in seeds}:
        raise ValueError("raw results must retain all 30 registered model/seed identities")
    groups = {}
    for entry in summary["aggregates"]:
        key = (entry["entity"], entry["epoch"], entry["metric"])
        if key in groups:
            raise ValueError(f"duplicate aggregate: {key}")
        values = entry["seed_values"]
        if (entry["n_expected"] != 5 or len(values) != 5
                or {v["seed"] for v in values} != set(seeds)):
            raise ValueError(f"aggregate has an invalid seed inventory: {key}")
        valid = [finite(v["value"], str(key)) for v in values if v["value"] is not None]
        if entry["n_valid"] != len(valid):
            raise ValueError(f"aggregate valid count is inconsistent: {key}")
        if len(valid) == 5:
            for name, expected in (("mean", statistics.mean(valid)),
                                   ("sample_sd_ddof1", statistics.stdev(valid))):
                if not math.isclose(finite(entry[name], name), expected, rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError(f"aggregate {name} disagrees with its seeds: {key}")
        elif entry["mean"] is not None or entry["sample_sd_ddof1"] is not None:
            raise ValueError(f"incomplete aggregate must not have a subset mean or SD: {key}")
        groups[key] = entry
    shared = {}
    for entry in summary["shared_baselines"]:
        key = (entry["entity"], entry["metric"])
        if key in shared or entry["seed"] is not None or entry["epoch"] is not None:
            raise ValueError("shared baselines must be single results without seed replication")
        shared[key] = finite(entry["value"], str(key))
    return report, summary, groups, shared, (raw_path, summary_path)


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 12, "axes.labelsize": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.2,
                         "grid.linewidth": 0.6, "svg.fonttype": "none",
                         "savefig.facecolor": "white"})


def save_figure(fig, output, stem):
    for suffix in ("png", "svg"):
        path = output / f"{stem}.{suffix}"
        if path.exists():
            raise FileExistsError(path)
        fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_training(report, summary, output):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.6), sharex=True, sharey=True)
    epochs = list(range(1, 401))
    colors = ["#236fa1", "#25826c", "#956aa6", "#596b7a", "#b76140", "#7c8634"]
    counts = {}
    for ax, model, color in zip(axes.flat, MODELS, colors):
        histories = []
        for record in report["runs"].values():
            if record["model_id"] != model or record["status"] != "complete":
                continue
            history = record["history"]
            if [row["epoch"] for row in history] != epochs or any(row["beta"] != 1 for row in history):
                raise ValueError("training plots require complete 400-epoch constant-beta core histories")
            loss = [finite(row["loss_nats_per_snapshot"], "training loss") for row in history]
            histories.append(loss)
            ax.plot(epochs, loss, color=color, linewidth=0.65, alpha=0.32)
        counts[model] = len(histories)
        if len(histories) == 5:
            ax.plot(epochs, np.mean(histories, axis=0), color=color, linewidth=2.1)
        else:
            ax.text(0.97, 0.92, f"{len(histories)}/5 complete; no mean", transform=ax.transAxes,
                    ha="right", va="top", fontsize=9)
        for epoch in (50, 100, 200, 400):
            ax.axvline(epoch, color="#5a6570", linewidth=0.8 if epoch >= 200 else 0.6,
                       linestyle="--" if epoch >= 200 else ":", alpha=0.65)
        ax.set_title(LABELS[model].replace("\n", " "))
        ax.set_xlim(0, 412)
        ax.set_xticks([0, 50, 100, 200, 300, 400])
    for ax in axes[-1]:
        ax.set_xlabel("Training epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("Training loss (nats / snapshot)")
    fig.suptitle("Core training curves — all registered seeds", y=0.97, fontsize=16)
    handles = [Line2D([0], [0], color="#526475", alpha=0.35, linewidth=0.8, label="Individual seed"),
               Line2D([0], [0], color="#526475", linewidth=2.1, label="Mean of all 5 seeds")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=2, frameon=False)
    fig.text(0.5, 0.060, "Constant beta = 1: VAE loss is negative ELBO; AR loss is NLL. "
             "200 epochs = primary; 400 = budget sensitivity; 50/100 = monitoring.", ha="center", fontsize=9)
    fig.text(0.5, 0.028, FOOTER, ha="center", fontsize=9, color="#45515c")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.85, bottom=0.15, hspace=0.27, wspace=0.18)
    save_figure(fig, output, "training-curves")
    return counts


def draw_seed_group(ax, x, entry, *, color, seed_order, missing_y=0.97):
    values = {item["seed"]: item["value"] for item in entry["seed_values"]}
    for offset, seed in zip(np.linspace(-0.055, 0.055, 5), seed_order):
        if values[seed] is not None:
            ax.scatter(x + offset, values[seed], s=17, color=color, alpha=0.55, linewidths=0, zorder=3)
    if entry["n_valid"] == 5:
        ax.errorbar(x, entry["mean"], yerr=entry["sample_sd_ddof1"], fmt="o", color=color,
                    markersize=6, markeredgecolor="white", markeredgewidth=0.7,
                    elinewidth=1.3, capsize=3, zorder=4)
    else:
        ax.text(x, missing_y, f"{entry['n_valid']}/5", transform=ax.get_xaxis_transform(),
                ha="center", va="top", color=color, fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1})


def budget_legend(fig, y):
    handles = [Line2D([0], [0], marker="o", linestyle="", color=COLORS[epoch], markersize=6,
                      label=f"{epoch} epochs ({'primary' if epoch == 200 else 'budget sensitivity'})")
               for epoch in (200, 400)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y), ncol=2, frameon=False)


def plot_axes(summary, groups, output):
    specs = [("distribution.kl_p_q", "Distribution fit", "KL(P || Q), nats / snapshot"),
             ("readout.development_holdout.mean_standardized_rmse", "Physical-information readout", "Mean standardized RMSE"),
             ("latent_dependence.pooled.delta_nll", "Decoder dependence on latent", "Pooled-shuffle delta NLL, nats / snapshot")]
    fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
    seeds = summary["independent_training_seeds"]
    for ax, (metric, title, ylabel) in zip(axes, specs):
        for x, model in enumerate(MODELS):
            if model == "ar_w32" and metric.startswith("readout."):
                ax.text(x, 0.5, "N/A\nno latent", transform=ax.get_xaxis_transform(),
                        ha="center", va="center", fontsize=9, color="#66717a")
                continue
            for epoch, shift in ((200, -0.14), (400, 0.14)):
                draw_seed_group(ax, x + shift, groups[(model, epoch, metric)],
                                color=COLORS[epoch], seed_order=seeds,
                                missing_y=0.97 if epoch == 200 else 0.86)
        ax.set_title(title, loc="left", pad=8)
        ax.set_ylabel(ylabel)
        ax.set_xlim(-0.5, len(MODELS) - 0.5)
        ax.margins(y=0.15)
        if metric.startswith("latent"):
            ax.axhline(0, color="#68737c", linewidth=0.8)
    axes[-1].set_xticks(range(len(MODELS)), [LABELS[m] for m in MODELS])
    fig.suptitle("Core results at the two registered budgets", y=0.98, fontsize=16)
    budget_legend(fig, 0.95)
    fig.text(0.5, 0.078, "Small points: individual seeds; large points: mean +/- sample SD (not a confidence interval). "
             "Incomplete groups show n/5 and no mean.", ha="center", fontsize=8.5)
    fig.text(0.5, 0.055, CAPACITY_NOTE, ha="center", fontsize=8.3)
    fig.text(0.5, 0.029, FOOTER + " | Unresolved integrals omitted from valid distribution scores", ha="center", fontsize=9)
    fig.subplots_adjust(left=0.105, right=0.98, top=0.88, bottom=0.16, hspace=0.38)
    save_figure(fig, output, "three-axes")


def plot_readout(summary, groups, shared, output):
    entities = (*VAE_MODELS, "random_encoder", "pca", "direct")
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
    seeds = summary["independent_training_seeds"]
    for ax, target, label in zip(axes, ("C1", "C2", "m2"), ("C1", "C2", "m²")):
        metric = f"readout.development_holdout.rmse.{target}"
        for x, entity in enumerate(entities):
            if entity in VAE_MODELS:
                for epoch, shift in ((200, -0.14), (400, 0.14)):
                    draw_seed_group(ax, x + shift, groups[(entity, epoch, metric)],
                                    color=COLORS[epoch], seed_order=seeds,
                                    missing_y=0.97 if epoch == 200 else 0.86)
            elif entity == "random_encoder":
                draw_seed_group(ax, x, groups[(entity, None, metric)], color="#6b687f", seed_order=seeds)
            else:
                ax.scatter(x, shared[(entity, metric)], marker="D", color="#3d4650", s=35, zorder=4)
        ax.axvline(4.5, linestyle=":", color="#68737c", linewidth=0.9)
        ax.set_ylabel(f"{label} RMSE")
        ax.set_title(f"Development holdout: {label}", loc="left", pad=8)
        ax.set_xlim(-0.5, len(entities) - 0.5)
        ax.set_ylim(bottom=0)
        ax.margins(y=0.15)
    axes[-1].set_xticks(range(len(entities)), [LABELS[entity] for entity in entities])
    fig.suptitle("Physical targets: frozen probes and measurement baselines", y=0.98, fontsize=16)
    budget_legend(fig, 0.95)
    fig.text(0.5, 0.077, "VAE and random-encoder points: five seeds and mean +/- sample SD (not CI). "
             "PCA and direct statistics: one shared result each, without artificial SD.", ha="center", fontsize=8.5)
    fig.text(0.5, 0.054, "All use the same 256-shot readout bank per point. Direct statistics estimate targets directly; "
             "PCA and encoder readouts use frozen ridge probes.", ha="center", fontsize=8.5)
    fig.text(0.5, 0.028, FOOTER + " | No-latent AR has no encoder probe", ha="center", fontsize=9)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.88, bottom=0.16, hspace=0.37)
    save_figure(fig, output, "physical-targets")


def create_plots(run_dir, summary_dir, output_dir):
    report, summary, groups, shared, inputs = load_inputs(run_dir, summary_dir)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "purpose": "stage5_development_figures", "status": "started",
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "final_test_used": False,
                "inputs": {path.name: {"path": str(path), "sha256": digest(path)} for path in inputs},
                "plot_script": {"path": str(Path(__file__).resolve()), "sha256": digest(__file__)},
                "environment": {"python": platform.python_version(), "matplotlib": matplotlib.__version__,
                                "numpy": np.__version__, "platform": platform.platform(),
                                "python_executable": sys.executable},
                "reproduction_command": [sys.executable, str(Path(__file__).resolve()), "--run", str(inputs[0].parent),
                                         "--summary", str(inputs[1].parent), "--output", "<new-output-directory>"],
                "interpretation": {"seed_variability": "sample SD, ddof=1; not a confidence interval",
                                   "incomplete": "valid individual points only; no subset mean or SD",
                                   "baselines": "PCA/direct each appear once without training-seed SD",
                                   "scope": FOOTER},
                "unresolved_distribution_count": summary["unresolved_distribution_count"]}
    try:
        style()
        manifest["complete_training_histories"] = plot_training(report, summary, output)
        plot_axes(summary, groups, output)
        plot_readout(summary, groups, shared, output)
        if any(digest(path) != manifest["inputs"][path.name]["sha256"] for path in inputs):
            raise ValueError("input changed while figures were being generated")
        if digest(__file__) != manifest["plot_script"]["sha256"]:
            raise ValueError("plot script changed while figures were being generated")
        manifest.update(status="complete", outputs_sha256={path.name: digest(path)
                        for path in sorted(output.iterdir()) if path.suffix in (".png", ".svg")})
    except BaseException as error:
        manifest.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False,
                                                        allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = create_plots(args.run, args.summary, args.output)
    print(json.dumps({"status": manifest["status"], "output_files": list(manifest["outputs_sha256"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
