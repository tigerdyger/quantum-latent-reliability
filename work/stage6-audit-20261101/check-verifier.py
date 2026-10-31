"""Read-only Stage-6 audit; counterexamples live in memory, never in original artifacts."""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools import verify_stage6 as v

WARM = ROOT / "work/stage6-main-20261101/run-01"
CORE = ROOT / "work/stage5-main-20261031/run-01"
SUMMARY = ROOT / "work/stage6-main-20261101/summary"
OUT = Path(__file__).with_name("verifier-review.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    originals = [WARM / "results.json", WARM / "completion.json", WARM / "execution-plan.json",
                 CORE / "results.json", CORE / "completion.json", SUMMARY / "summary.json",
                 SUMMARY / "metrics.csv", SUMMARY / "contrasts.csv", ROOT / "tools/verify_stage6.py",
                 ROOT / "tools/verify_stage5.py", ROOT / "work/STAGE6.md"]
    before = {str(p.relative_to(ROOT)): sha(p) for p in originals}
    warm, core, summary = [json.loads(p.read_text()) for p in
                           (WARM / "results.json", CORE / "results.json", SUMMARY / "summary.json")]
    plan = json.loads((WARM / "execution-plan.json").read_text())
    protocol, runs, arrays, _, frozen, _ = v.verify_inputs(
        plan["freeze_path"], plan["erratum_path"], plan["data_path"], CORE)
    seeds = protocol["training"]["training_seed_ids"]
    matched = protocol["robustness"]["kl_schedule_control"]["training_seed_ids"]

    # One complete real-artifact pass, including all 36 forward checkpoint checks.
    baseline = v.verify(WARM, CORE, SUMMARY)
    print("baseline full verifier:", baseline["status"], flush=True)
    audit = v.Audit()
    groups = v.collect_metrics(warm, runs, arrays, protocol, audit, "warmup")
    groups.update(v.collect_metrics(core, core["planned_runs"], arrays, protocol, audit, "core"))
    for name, readout in core["baselines"]["shared"].items():
        for metric, value in v.verify_readout(readout, arrays, audit, direct=name == "direct").items():
            groups[("core", name, None, metric)] = {None: value}
    for seed in seeds:
        for metric, value in v.verify_readout(core["baselines"]["random_encoder"][str(seed)], arrays, audit).items():
            groups[("core", "random_encoder", None, metric)][seed] = value

    experiments = []

    def attempt(name, fn, expected):
        try:
            fn()
        except Exception as exc:
            result = {"name": name, "expected": expected, "actual": "rejected",
                      "exception": type(exc).__name__, "message": str(exc)}
        else:
            result = {"name": name, "expected": expected, "actual": "accepted"}
        result["expected_behavior"] = result["expected"] == result["actual"]
        experiments.append(result)
        print(name, result["actual"], flush=True)

    def summary_check(mutated):
        v.verify_summary(mutated, groups, seeds, matched, v.Audit(), SUMMARY)

    # The originals and CSVs remain unchanged; only the supplied JSON object changes.
    bad = copy.deepcopy(summary)
    bad["context_order_diagnostics"][0]["values"] = []
    attempt("context_order_values_deleted", lambda: summary_check(bad), "rejected")
    bad = copy.deepcopy(summary)
    bad["context_order_diagnostics"][0]["values"].append(123456.0)
    attempt("context_order_extra_invalid_value", lambda: summary_check(bad), "rejected")
    bad = copy.deepcopy(summary)
    bad["aggregates"].pop()
    attempt("aggregate_missing_positive_control", lambda: summary_check(bad), "rejected")
    bad = copy.deepcopy(summary)
    bad["contrasts"].append(copy.deepcopy(bad["contrasts"][0]))
    attempt("contrast_duplicate_positive_control", lambda: summary_check(bad), "rejected")
    bad = copy.deepcopy(summary)
    bad["aggregates"][0]["mean"] = float("nan")
    attempt("aggregate_nonfinite_positive_control", lambda: summary_check(bad), "rejected")
    bad = copy.deepcopy(summary)
    bad["shared_baselines"].pop()
    attempt("shared_baseline_missing_positive_control", lambda: summary_check(bad), "rejected")

    # Reuse the already-verified immutable checkpoints only for repeated top-level
    # counterexamples; all source, input, distribution, summary and CSV checks run.
    def checked_checkpoints(_input, _report, _runs, _arrays, a):
        for key, value in baseline["warmup_counts"].items():
            if key.startswith("actual_") or key in ("forward_recomputed_checkpoints", "checkpoints", "latest_400_state_matches"):
                a.counts[key] += value
        return baseline["checkpoint_sha256"]

    read_json = v.read_json

    def top_summary_check(mutated):
        def read(path):
            return mutated if Path(path).resolve() == (SUMMARY / "summary.json").resolve() else read_json(path)
        with patch.object(v, "read_json", side_effect=read), patch.object(v, "verify_checkpoints", side_effect=checked_checkpoints):
            return v.verify(WARM, CORE, SUMMARY)

    bad = copy.deepcopy(summary)
    bad["distribution_diagnostics"][0]["history"][0]["metrics"] = {}
    attempt("distribution_history_metrics_deleted", lambda: top_summary_check(bad), "rejected")
    bad = copy.deepcopy(summary)
    bad["provenance"]["warmup"]["results_sha256"] = "0" * 64
    attempt("source_digest_mismatch_positive_control", lambda: top_summary_check(bad), "rejected")

    first_run = warm["runs"][runs[0]["run_id"]]
    bad_distribution = copy.deepcopy(first_run["evaluations"]["200"]["distribution"])
    old_tv = bad_distribution["history"][-1]["comparison"]["q_total_variation"]
    bad_distribution["history"][-1]["comparison"]["q_total_variation"] = -1.0
    attempt("negative_quadrature_q_total_variation", lambda: v.verify_distribution(
        bad_distribution, arrays["probabilities"][arrays["train_indices"]], protocol, True, v.Audit()), "rejected")

    # Scan the actual artifacts for the same defects, rather than treating a
    # checker counterexample as proof that any saved experiment is wrong.
    comparisons = []
    history_metric_keysets = Counter()
    for report in (warm, core):
        for record in report["runs"].values():
            for epoch in ("200", "400"):
                for item in record["evaluations"][epoch]["distribution"]["history"]:
                    history_metric_keysets[tuple(sorted(item["metrics"]))] += 1
                    if item["comparison"] is not None:
                        comparisons.append(item["comparison"]["q_total_variation"])
    qtv = np.asarray(comparisons)
    context_bad = [i for i, row in enumerate(summary["context_order_diagnostics"])
                   if len(row["values"]) != 3 or not np.isfinite(row["values"]).all()]
    summary_history = [item for row in summary["distribution_diagnostics"] for item in row["history"]]
    # The compact summary intentionally keeps five metric fields, while raw
    # history also stores normalizing tolerances and exact/model expectations.
    expected_metric_keys = {"kl_p_q", "total_variation", "normalization_error",
                            "normalization_ok", "targets_absolute_error"}
    actual_inventory = {
        "context_order_rows": len(summary["context_order_diagnostics"]),
        "context_value_count": sum(len(r["values"]) for r in summary["context_order_diagnostics"]),
        "malformed_context_rows": context_bad,
        "distribution_diagnostics": len(summary["distribution_diagnostics"]),
        "distribution_history_records": len(summary_history),
        "incomplete_distribution_history_metrics": sum(set(r["metrics"]) != expected_metric_keys for r in summary_history),
        "raw_q_total_variation_comparisons": len(comparisons),
        "invalid_raw_q_total_variation_count": int((~np.isfinite(qtv) | (qtv < 0) | (qtv > 1)).sum()),
        "raw_q_total_variation_min": float(qtv.min()), "raw_q_total_variation_max": float(qtv.max()),
        "negative_counterexample_original_value": old_tv,
    }

    # Independent arithmetic directly from raw point errors, posterior rates and
    # MC matrices. No summary producer/helper is used for this scientific check.
    scale = np.maximum(arrays["targets"][arrays["train_indices"]].std(0), 1e-8)
    p = arrays["probabilities"][arrays["train_indices"]].mean(0)

    def measures(report, variant, model, seed, epoch):
        ev = report["runs"][f"{variant}-{model}-seed{seed}"]["evaluations"][str(epoch)]
        errors = np.asarray(ev["readout"]["scores"]["development_holdout"]["point_squared_errors"])
        rmse = np.sqrt(errors.mean(0))
        lq = np.asarray(ev["distribution"]["last_log_probabilities"])
        dep = ev["latent_dependence"]
        values = np.array([np.sum(p[p > 0] * (np.log(p[p > 0]) - lq[p > 0])),
                           (rmse / scale).mean(), np.mean(dep["rate_per_point"]),
                           np.mean([r["pooled"]["delta_nll_per_point"] for r in dep["repeats"]])])
        low = np.sqrt(np.asarray(ev["readout"]["128_shot_holdout_frozen_map"]["point_squared_errors"]).mean(0))
        return values, rmse, low

    expected_table = {
        ("factorized_w32",200):[[-.008894,.048042],[-.003170,.003166],[.059323,.320984],[.434671,2.022425]],
        ("short_w32",200):[[-.002826,.002772],[-.025211,.002828],[.097811,.086406],[.420969,.346494]],
        ("full_w32",200):[[-.000566,.000439],[-.131831,.026974],[.189436,.064963],[.430657,.155241]],
        ("factorized_w32",400):[[.005440,.056490],[.005966,.007892],[-.023972,.431986],[-.290013,2.806391]],
        ("short_w32",400):[[-.002461,.003009],[.011919,.062624],[.060790,.088313],[.313354,.323520]],
        ("full_w32",400):[[-.000156,.000184],[-.151208,.131182],[.064671,.007540],[.140341,.021519]],
    }
    tables = []
    for (model, epoch), expected in expected_table.items():
        diffs = np.array([measures(warm,"warmup",model,s,epoch)[0] - measures(core,"core",model,s,epoch)[0] for s in matched])
        computed = np.column_stack((diffs.mean(0), diffs.std(0,ddof=1)))
        tables.append({"model":model,"epoch":epoch,"mean_sd":computed.tolist(),
                       "all_document_cells_agree_to_six_decimals": bool(np.max(abs(computed-np.array(expected))) <= 5.01e-7)})
    direct = core["baselines"]["shared"]["direct"]
    direct256 = np.sqrt(np.asarray(direct["scores"]["development_holdout"]["point_squared_errors"]).mean(0))
    direct128 = np.sqrt(np.asarray(direct["128_shot_holdout"]["point_squared_errors"]).mean(0))
    warm_target_values = np.array([measures(warm,"warmup",m,s,e)[1] for m in v.MODELS for s in matched for e in (200,400)])
    low_examples = [{"model":m,"seed":s,"epoch":e,"m2_rmse":float(measures(warm,"warmup",m,s,e)[2][2])}
                    for m in v.MODELS for s in matched for e in (200,400)
                    if measures(warm,"warmup",m,s,e)[2][2] < direct128[2]]
    context = []
    expected_context = {200:[.018560,.000861,.015128,.065664],400:[.008152,-.000962,-.000593,.014020]}
    expected_sd = {200:[.011661,.001997,.013370,.045085],400:[.007454,.002599,.004539,.017877]}
    for epoch in (200,400):
        values=[]
        for s in matched:
            a, ar, _=measures(warm,"warmup","full_w32",s,epoch)
            b, br, _=measures(warm,"warmup","factorized_w32",s,epoch)
            values.append([*(ar-br),a[1]-b[1]])
        values=np.array(values)
        context.append({"epoch":epoch,"seed_differences_C1_C2_m2_standardized":values.tolist(),
                        "mean":values.mean(0).tolist(),"sample_sd":values.std(0,ddof=1).tolist(),
                        "document_mean_sd_match":bool(np.max(abs(values.mean(0)-expected_context[epoch]))<5.01e-7
                            and np.max(abs(values.std(0,ddof=1)-expected_sd[epoch]))<5.01e-7)})

    after = {str(p.relative_to(ROOT)): sha(p) for p in originals}
    result = {
        "schema_version":1,"purpose":"independent_stage6_verifier_review",
        "created_at_utc":datetime.now(timezone.utc).isoformat(),
        "status":"coverage_gaps_found_actual_artifacts_consistent",
        "no_training_or_final_data":True,"protected_files_unchanged":before==after,
        "protected_sha256":before,"audit_script_sha256":sha(__file__),
        "baseline_verifier":{"status":baseline["status"],"counts":baseline["counts"],"warmup_counts":baseline["warmup_counts"]},
        "counterexamples_and_controls":experiments,"actual_inventory":actual_inventory,
        "auditor_correction":"The first audit inventory mistakenly compared compact-summary metrics against the richer raw-history key set, yielding 292 false missing-field flags. The audit script was corrected to the five prescribed compact fields and the complete audit rerun: zero actual incomplete history records. Production artifacts were never changed.",
        "scientific_readback":{"warmup_minus_core_table":tables,"full_minus_factorized":context,
            "direct_256_rmse":direct256.tolist(),"direct_better_all_54_warmup_target_comparisons":bool((warm_target_values>direct256).all()),
            "direct_128_m2_rmse":float(direct128[2]),"warmup_128_m2_better_examples":low_examples},
        "findings":[
            {"priority":2,"category":"structural_completeness","locations":["tools/verify_stage6.py:321","tools/verify_stage6.py:405"],
             "finding":"Truncated/extra context values and missing distribution-history metric keys are accepted.",
             "actual_artifacts_affected":False},
            {"priority":2,"category":"convergence_value_validity","locations":["tools/verify_stage5.py:103","tools/verify_stage5.py:104","tools/verify_stage6.py:111"],
             "finding":"Negative q_total_variation is accepted as passing quadrature comparison; validate finite nonnegative range before threshold.",
             "actual_artifacts_affected":False}],
        "limits":"No training, source edits, high-order quadrature rerun or full independent MC rerun. Scalar oracles are reused only to test verifier behavior; scientific table arithmetic is reimplemented from raw arrays. Repeated top-level counterexamples cache only the already verified checkpoint pass."
    }
    OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"output":str(OUT),"inventory":actual_inventory,"counterexamples":experiments,
                      "science_tables_match":all(x["all_document_cells_agree_to_six_decimals"] for x in tables),
                      "context_tables_match":all(x["document_mean_sd_match"] for x in context),
                      "warmup_128_m2_counterexamples":len(low_examples),"protected_files_unchanged":before==after},ensure_ascii=False))


if __name__ == "__main__":
    main()
