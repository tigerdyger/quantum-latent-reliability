"""Stage-6 inventory, reuse and failure contracts; no formal training/integration."""
import contextlib
import copy
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from tools import run_stage6 as stage6
from tests.test_stage5_runner import synthetic_arrays, synthetic_worker, synthetic_evaluation


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "work/stage4-frozen-v1.0"
ERRATUM = ROOT / "work/stage4d-audit-20261031/stop-rule-erratum.json"


class Stage6RunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.freeze = self.root / "freeze"
        shutil.copytree(FROZEN, self.freeze)
        self.erratum = self.root / "erratum.json"
        self.erratum.write_bytes(ERRATUM.read_bytes())
        self.data = self.root / "data"
        self.data.mkdir()
        (self.data / "manifest.json").write_bytes((FROZEN / "development-data-manifest.json").read_bytes())
        self.protocol = stage6.read_json(self.freeze / "protocol-v1.0.json")
        self.runs = stage6.warmup_runs(self.protocol)
        self.arrays = synthetic_arrays()
        self.checked = {"dataset_id": self.protocol["freeze"]["dataset_id"]}
        self.verified = {"status": "verified", **self.checked}
        self.core = self.root / "core"
        self.core.mkdir()
        (self.core / "run_stage5.source.py").write_bytes(Path(stage6.stage5.__file__).read_bytes())
        self.core_pins = stage6.stage5.provenance(self.freeze, self.erratum, self.data)
        core_runs = stage6.stage5.core_runs(self.protocol)
        self.core_report = {
            "schema_version": 1, "purpose": stage6.stage5.PURPOSE, "status": "complete",
            "main_experiments_started": True, "final_test_used": False,
            "source_and_data_unchanged": True, "failures": [], "unresolved_integrals": [],
            **self.core_pins, **self.checked, "planned_runs": core_runs,
            "environment": stage6.current_environment(),
            "baselines": {"shared": {"pca": {"fixture": "saved_pca"},
                                      "direct": {"fixture": "saved_direct"}},
                          "random_encoder": {str(s): {"fixture_seed": s}
                                             for s in self.protocol["training"]["training_seed_ids"]}},
            "runs": {r["run_id"]: {
                "status": "complete", "model_id": r["model_id"], "variant": "core",
                "seed": r["seeds"]["initialization"], "completed_epoch": 400,
                "history": [{"epoch": i} for i in range(1, 401)],
                "resume_boundary_verified": True, "unresolved_epochs": [],
                "evaluations": {str(e): {"epoch": e, **({"distribution": {"converged": True}}
                                                        if e in (200, 400) else {})}
                                for e in stage6.CHECKPOINTS}}
                     for r in core_runs}}
        self.save_core()

    def save_core(self):
        stage6.write_json(self.core / "results.json", self.core_report)
        compact = {k: v for k, v in self.core_report.items()
                   if k not in ("runs", "baselines", "planned_runs")}
        compact["results_sha256"] = stage6.digest(self.core / "results.json")
        compact["runs"] = {k: {f: v for f, v in r.items() if f not in ("history", "evaluations")}
                           for k, r in self.core_report["runs"].items()}
        stage6.write_json(self.core / "completion.json", compact)

    def verification(self):
        return self.protocol, self.runs, self.arrays, self.checked, self.verified, self.core_report

    def worker_request(self, run=None):
        request = {"purpose": stage6.PURPOSE, "freeze_path": str(self.freeze),
                   "erratum_path": str(self.erratum), "data_path": str(self.data),
                   "core_path": str(self.core), "dataset_id": self.checked["dataset_id"],
                   "run": copy.deepcopy(self.runs[0] if run is None else run),
                   "run_output": str(self.root / "trained"),
                   "provenance": stage6.provenance(self.freeze, self.erratum, self.data, self.core)}
        spec = self.root / "worker.json"
        stage6.write_json(spec, request)
        return request, spec

    def test_inventory_is_all_nine_exact_frozen_warmup_controls(self):
        before = copy.deepcopy(self.protocol)
        runs = stage6.warmup_runs(self.protocol)
        self.assertEqual(before, self.protocol)
        self.assertEqual(len(runs), 9)
        self.assertEqual({r["variant"] for r in runs}, {"warmup"})
        self.assertEqual({r["model_id"] for r in runs}, set(stage6.WARMUP_MODELS))
        self.assertEqual({r["seeds"]["initialization"] for r in runs}, set(stage6.WARMUP_SEEDS))
        for run in runs:
            self.assertEqual((run["primary_epoch"], run["until_epoch"]), (200, 400))
            self.assertEqual(run["checkpoint_epochs"], [50, 100, 200, 400])
            self.assertEqual(run["training_config"]["beta_schedule"], "warmup10")
            self.assertIs(run["final_test_eligible"], False)
        self.protocol["data"]["final"] = None
        self.assertEqual(stage6.warmup_runs(self.protocol), runs)

    def test_inventory_rejects_seed_substitution_and_schedule_changes(self):
        for field, value in (("training_seed_ids", [2026110101, 2026110102, 2026110104]),
                             ("models", ["factorized_w60", "short_w32", "full_w32"]),
                             ("beta", "min(1, epoch / 20)"), ("final_test_evaluation", True)):
            changed = copy.deepcopy(self.protocol)
            changed["robustness"]["kl_schedule_control"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                stage6.warmup_runs(changed)

    def test_core_verification_accepts_complete_matching_read_only_record(self):
        before = {p: p.read_bytes() for p in self.core.iterdir()}
        result = stage6.verify_core(self.core, self.protocol, self.core_pins)
        self.assertEqual(result, self.core_report)
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        with patch.object(stage6.stage5, "load_development", return_value=(self.arrays, self.checked)):
            result = stage6.verify_inputs(self.freeze, self.erratum, self.data, self.core)
        self.assertEqual(result[1], self.runs)
        self.assertEqual(result[-1], self.core_report)

    def test_core_verification_rejects_stale_result_hash_and_receipt_metadata(self):
        for field, value in (("results_sha256", "0" * 64), ("dataset_id", "incorrect")):
            self.save_core()
            receipt = stage6.read_json(self.core / "completion.json")
            receipt[field] = value
            stage6.write_json(self.core / "completion.json", receipt)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "receipt"):
                stage6.verify_core(self.core, self.protocol, self.core_pins)

    def test_core_verification_rejects_changed_helper_source(self):
        with (self.core / "run_stage5.source.py").open("a") as handle:
            handle.write("\n# changed fixture\n")
        with self.assertRaisesRegex(ValueError, "saved source"):
            stage6.verify_core(self.core, self.protocol, self.core_pins)

    def test_core_verification_rejects_runtime_version_and_device_drift(self):
        for field in ("python", "numpy", "scipy", "torch", "device"):
            environment = stage6.current_environment()
            environment[field] = "changed"
            with self.subTest(field=field), patch.object(stage6, "current_environment", return_value=environment), \
                    self.assertRaisesRegex(ValueError, "environment mismatch"):
                stage6.verify_core(self.core, self.protocol, self.core_pins)
        environment = stage6.current_environment()
        environment["platform"] = "different OS patch metadata"
        with patch.object(stage6, "current_environment", return_value=environment):
            self.assertEqual(stage6.verify_core(self.core, self.protocol, self.core_pins), self.core_report)

    def test_core_verification_rejects_missing_runs_and_changed_identities(self):
        original = copy.deepcopy(self.core_report)
        cases = [("status", "failed"), ("variant", "warmup"), ("seed", 2026110104),
                 ("completed_epoch", 200), ("history", []), ("evaluations", {}),
                 ("resume_boundary_verified", False), ("unresolved_epochs", [400])]
        for field, value in cases:
            self.core_report = copy.deepcopy(original)
            next(iter(self.core_report["runs"].values()))[field] = value
            self.save_core()
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "core run"):
                stage6.verify_core(self.core, self.protocol, self.core_pins)
        self.core_report = copy.deepcopy(original)
        self.core_report["runs"].pop(next(iter(self.core_report["runs"])))
        self.save_core()
        with self.assertRaisesRegex(ValueError, "inventory"):
            stage6.verify_core(self.core, self.protocol, self.core_pins)

    def test_core_verification_rejects_changed_protocol_data_and_runtime(self):
        original = copy.deepcopy(self.core_report)
        for field in ("protocol_sha256", "erratum_sha256", "data_manifest_sha256",
                      "dataset_id", "source_sha256", "orchestration_sha256"):
            self.core_report = copy.deepcopy(original)
            self.core_report[field] = "changed"
            self.save_core()
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "identity"):
                stage6.verify_core(self.core, self.protocol, self.core_pins)

    def test_baselines_reuse_exact_saved_objects_and_only_paired_three_seeds(self):
        before = copy.deepcopy(self.core_report)
        with patch.object(stage6.stage5, "compute_baselines") as compute:
            baselines = stage6.reuse_baselines(self.core_report)
        compute.assert_not_called()
        self.assertIs(baselines["shared"], self.core_report["baselines"]["shared"])
        self.assertEqual(set(baselines["random_encoder"]), {str(s) for s in stage6.WARMUP_SEEDS})
        for seed, saved in baselines["random_encoder"].items():
            self.assertIs(saved, self.core_report["baselines"]["random_encoder"][seed])
        self.assertEqual(self.core_report, before)

    def test_worker_rejects_wrong_budget_and_nonwarmup_inventory(self):
        request, spec = self.worker_request()
        for epoch, resume in ((100, False), (200, True), (400, False), (401, True)):
            with self.subTest(epoch=epoch, resume=resume), patch.object(stage6, "train_epochs") as train, \
                    self.assertRaisesRegex(ValueError, "initial 200"):
                stage6.worker(spec, epoch, resume)
            train.assert_not_called()
        request["run"]["variant"] = "core"
        stage6.write_json(spec, request)
        with patch.object(stage6, "require_unchanged"), patch.object(stage6, "verify_inputs",
                return_value=self.verification()), patch.object(stage6, "train_epochs") as train, \
                self.assertRaisesRegex(ValueError, "inventory"):
            stage6.worker(spec, 200, False)
        train.assert_not_called()

    def test_worker_uses_only_snapshot_tensors_and_frozen_warmup_configuration(self):
        request, spec = self.worker_request()
        with patch.object(stage6, "require_unchanged"), patch.object(stage6, "verify_inputs",
                return_value=self.verification()), patch.object(stage6, "train_epochs",
                return_value={"completed_epoch": 200, "wall_seconds": 0.}) as train, \
                contextlib.redirect_stdout(io.StringIO()):
            stage6.worker(spec, 200, False)
        x, xv = train.call_args.args
        np.testing.assert_array_equal(x, self.arrays["samples"][:3].reshape(-1, 8))
        np.testing.assert_array_equal(xv, self.arrays["samples"][3:5].reshape(-1, 8))
        self.assertEqual(train.call_args.kwargs["training_config"], self.runs[0]["training_config"])
        self.assertEqual(train.call_args.kwargs["source_hashes"],
                         {**request["provenance"]["source_sha256"],
                          **request["provenance"]["orchestration_sha256"]})
        self.assertFalse(set(train.call_args.kwargs) & {"targets", "parameters", "probabilities", "readout_samples"})

    def execute_fixture(self, worker=synthetic_worker):
        request, spec = self.worker_request()
        record = {"evaluations": {}}
        save = Mock()
        with patch.object(stage6, "launch_worker", side_effect=worker) as launch, \
                patch.object(stage6, "require_unchanged"), \
                patch.object(stage6, "evaluate_checkpoint", side_effect=synthetic_evaluation) as evaluate, \
                contextlib.redirect_stdout(io.StringIO()):
            stage6.execute_run(self.runs[0], request, spec, self.root, self.arrays,
                               self.protocol, record, save)
        return record, launch, evaluate

    def test_execute_preserves_resume_boundary_and_unresolved_results(self):
        record, launch, evaluate = self.execute_fixture()
        self.assertEqual(record["status"], "complete")
        self.assertEqual(record["unresolved_epochs"], [200, 400])
        self.assertTrue(record["resume_boundary_verified"])
        self.assertEqual(len(record["history"]), 400)
        self.assertEqual([(c.args[1], c.args[2]) for c in launch.call_args_list], [(200, False), (400, True)])
        self.assertEqual([c.args[4] for c in evaluate.call_args_list], [50, 100, 200, 400])
        self.assertIsNone(record["evaluations"]["400"]["distribution"]["log_probabilities"])

    def test_execute_rejects_changed_primary_checkpoint(self):
        def corrupt(spec, epoch, resume, log):
            elapsed = synthetic_worker(spec, epoch, resume, log)
            if resume:
                (self.root / "trained/epoch-000200.pt").write_bytes(b"overwritten")
            return elapsed
        with self.assertRaisesRegex(ValueError, "200-epoch boundary"):
            self.execute_fixture(corrupt)

    def test_provenance_pins_both_orchestrators_and_core_artifacts(self):
        request, _ = self.worker_request()
        pins = request["provenance"]
        self.assertEqual(set(pins["orchestration_sha256"]), {stage6.SCRIPT_NAME, stage6.stage5.SCRIPT_NAME})
        self.assertEqual(pins["core_provenance"], stage6.core_provenance(self.core))
        with (self.core / "completion.json").open("a") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            stage6.require_unchanged(request)

    def test_suite_retains_failed_runs_and_never_refits_baselines_or_overwrites(self):
        output = self.root / "suite"
        before = {p: p.read_bytes() for p in self.core.iterdir()}
        def execute(run, request, spec, output, arrays, protocol, record, save):
            if run["run_id"] == self.runs[0]["run_id"]:
                raise RuntimeError("synthetic retained failure")
            record.update(status="complete", unresolved_epochs=[400], completed_epoch=400,
                          history=[{"fixture": True}])
        with patch.object(stage6, "verify_inputs", return_value=self.verification()), \
                patch.object(stage6, "execute_run", side_effect=execute) as execute_mock, \
                patch.object(stage6.stage5, "compute_baselines") as fit, \
                contextlib.redirect_stdout(io.StringIO()):
            report = stage6.run_main(self.freeze, self.erratum, self.data, self.core, output)
        fit.assert_not_called()
        self.assertEqual(execute_mock.call_count, 9)
        self.assertEqual(report["status"], "complete_with_failures")
        self.assertEqual(report["failures"], [self.runs[0]["run_id"]])
        self.assertEqual(len(report["unresolved_integrals"]), 8)
        self.assertTrue(report["main_experiments_started"])
        self.assertTrue(report["warmup_runs_started"])
        self.assertFalse(report["final_test_used"])
        self.assertFalse(report["final_test_eligible"])
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        receipt = stage6.read_json(output / "completion.json")
        self.assertEqual(receipt["results_sha256"], stage6.digest(output / "results.json"))
        self.assertNotIn("history", receipt["runs"][self.runs[-1]["run_id"]])
        self.assertEqual((output / "run_stage6.source.py").read_bytes(), Path(stage6.__file__).read_bytes())
        old_results = (output / "results.json").read_bytes()
        with self.assertRaises(FileExistsError):
            stage6.run_main(self.freeze, self.erratum, self.data, self.core, output)
        self.assertEqual(old_results, (output / "results.json").read_bytes())

    def test_core_change_stops_suite_before_next_run_and_retains_failure(self):
        output = self.root / "drift"
        def execute(run, request, spec, output, arrays, protocol, record, save):
            record.update(status="complete", unresolved_epochs=[])
            with (self.core / "completion.json").open("a") as handle:
                handle.write("\n")
        with patch.object(stage6, "verify_inputs", return_value=self.verification()), \
                patch.object(stage6, "execute_run", side_effect=execute) as execute_mock, \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "changed"):
            stage6.run_main(self.freeze, self.erratum, self.data, self.core, output)
        self.assertEqual(execute_mock.call_count, 1)
        report = stage6.read_json(output / "results.json")
        self.assertEqual(report["status"], "failed")
        self.assertEqual(sum(r["status"] == "pending" for r in report["runs"].values()), 8)
        self.assertTrue((output / "failure.json").exists())
        self.assertFalse((output / "completion.json").exists())


if __name__ == "__main__":
    unittest.main()
