"""Stage-5 orchestration contracts, without formal optimization or quadrature.

Frozen source/config copies are read-only fixtures. Workers use synthetic
checkpoint histories and evaluations; generated snapshots are random test data.
"""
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

from tools import run_stage5 as stage5


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "work/stage4-frozen-v1.0"
ERRATUM = ROOT / "work/stage4d-audit-20261031/stop-rule-erratum.json"


def synthetic_arrays():
    rng = np.random.default_rng(271)
    return {
        "samples": rng.integers(0, 2, (7, 256, 8), dtype=np.uint8),
        "readout_samples": rng.integers(0, 2, (7, 256, 8), dtype=np.uint8),
        "targets": rng.uniform(-.5, .5, (7, 3)),
        "point_ids": np.array([f"synthetic-{i}" for i in range(7)]),
        "train_indices": np.array([0, 1, 2]),
        "validation_indices": np.array([3, 4]),
        "development_holdout_indices": np.array([5, 6]),
    }


def synthetic_worker(spec_path, epoch, resume, log_path):
    request = stage5.read_json(spec_path)
    output = Path(request["run_output"])
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    history = [{"epoch": i, "fixture": "not training"} for i in range(1, epoch + 1)]
    for milestone in stage5.CHECKPOINTS:
        path = output / f"epoch-{milestone:06d}.pt"
        if milestone <= epoch and not path.exists():
            torch.save({"epoch": milestone, "history": history[:milestone]}, path)
    torch.save({"epoch": epoch, "history": history}, output / "latest.pt")
    Path(log_path).write_text("synthetic worker; no optimization performed\n")
    return .01


def synthetic_evaluation(run, checkpoint, arrays, protocol, epoch):
    result = {"epoch": epoch, "readout": {"fixture": True}}
    if epoch in (200, 400):
        result["distribution"] = {
            "converged": False, "status": "unresolved_integral",
            "log_probabilities": None, "last_log_probabilities": [-1.],
            "history": [{"order": 512, "fixture": True}],
        }
    return result


class Stage5RunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.freeze = self.root / "freeze"
        shutil.copytree(FROZEN, self.freeze)
        self.erratum = self.root / "erratum.json"
        self.erratum.write_bytes(ERRATUM.read_bytes())
        self.active = self.root / "configs/stage4-draft.json"
        self.active.parent.mkdir()
        self.active.write_bytes((ROOT / "configs/stage4-draft.json").read_bytes())
        self.data = self.root / "data"
        self.data.mkdir()
        (self.data / "manifest.json").write_bytes(
            (FROZEN / "development-data-manifest.json").read_bytes())
        self.protocol = stage5.read_json(self.freeze / "protocol-v1.0.json")
        self.runs = stage5.core_runs(self.protocol)
        self.arrays = synthetic_arrays()
        self.checked = {"dataset_id": self.protocol["freeze"]["dataset_id"]}
        self.verified = {"status": "verified", **self.checked}

    def verification(self):
        return (self.protocol, self.runs, self.arrays, self.checked, self.verified)

    def test_core_inventory_preserves_frozen_protocol_and_ignores_final_data(self):
        before = copy.deepcopy(self.protocol)
        runs = stage5.core_runs(self.protocol)
        self.assertEqual(self.protocol, before)
        self.assertEqual(len(runs), 30)
        self.assertEqual({r["variant"] for r in runs}, {"core"})
        self.assertEqual(len({r["run_id"] for r in runs}), 30)
        self.assertEqual({r["model_id"] for r in runs}, set(stage5.CORE_MODELS))
        for run in runs:
            self.assertEqual((run["primary_epoch"], run["until_epoch"]), (200, 400))
            self.assertEqual(run["checkpoint_epochs"], [50, 100, 200, 400])
        self.protocol["data"]["final"] = None
        self.assertEqual(stage5.core_runs(self.protocol), runs)

    def test_core_inventory_rejects_nonfrozen_state_and_budget_changes(self):
        for key, value in (("protocol_frozen", False), ("protocol_frozen", 1),
                           ("main_experiments_started", True)):
            protocol = copy.deepcopy(self.protocol)
            protocol["approval_and_gates"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                stage5.core_runs(protocol)
        changed = copy.deepcopy(self.protocol)
        changed["training"]["primary_checkpoint_epoch"] = 100
        with self.assertRaisesRegex(ValueError, "200/400"):
            stage5.core_runs(changed)

    def test_verify_inputs_accepts_exact_E01_without_mutating_parents(self):
        before = {p: p.read_bytes() for p in self.freeze.rglob("*") if p.is_file()}
        with patch.object(stage5, "ROOT", self.root), patch.object(stage5, "load_development",
                return_value=(self.arrays, self.checked)) as load:
            result = stage5.verify_inputs(self.freeze, self.erratum, self.data)
        self.assertEqual(result[1], self.runs)
        load.assert_called_once_with(self.protocol, self.data)
        self.assertEqual(before, {p: p.read_bytes() for p in before})

    def test_verify_inputs_rejects_erratum_identity_parent_and_text_changes(self):
        original = stage5.read_json(self.erratum)
        cases = []
        for key, value in (("id", "wrong"), ("scope", "runtime_change"),
                           ("json_pointer", "/training/learning_rate"),
                           ("old", "incorrect old text"), ("new", original["old"])):
            changed = copy.deepcopy(original)
            changed[key] = value
            cases.append(changed)
        for key in ("applies_to", "original_draft", "original_manifest"):
            changed = copy.deepcopy(original)
            changed[key]["sha256"] = "0" * 64
            cases.append(changed)
        for index, changed in enumerate(cases):
            self.erratum.write_text(json.dumps(changed))
            with self.subTest(index=index), patch.object(stage5, "ROOT", self.root), \
                    patch.object(stage5, "load_development") as load, self.assertRaises(ValueError):
                stage5.verify_inputs(self.freeze, self.erratum, self.data)
            load.assert_not_called()

    def test_verify_inputs_rejects_nonprose_active_draft_and_wrong_dataset(self):
        changed = stage5.read_json(self.active)
        changed["training"]["learning_rate"] *= 2
        self.active.write_text(json.dumps(changed))
        correction = stage5.read_json(self.erratum)
        correction["corrected_active_draft"]["sha256"] = stage5.digest(self.active)
        self.erratum.write_text(json.dumps(correction))
        with patch.object(stage5, "ROOT", self.root), self.assertRaisesRegex(ValueError, "beyond"):
            stage5.verify_inputs(self.freeze, self.erratum, self.data)
        self.active.write_bytes((ROOT / "configs/stage4-draft.json").read_bytes())
        self.erratum.write_bytes(ERRATUM.read_bytes())
        with patch.object(stage5, "ROOT", self.root), patch.object(stage5, "load_development",
                return_value=(self.arrays, {"dataset_id": "wrong"})), \
                self.assertRaisesRegex(ValueError, "identity"):
            stage5.verify_inputs(self.freeze, self.erratum, self.data)

    def worker_request(self, run=None):
        request = {"purpose": stage5.PURPOSE, "freeze_path": str(self.freeze),
                   "erratum_path": str(self.erratum), "data_path": str(self.data),
                   "dataset_id": self.checked["dataset_id"],
                   "run": copy.deepcopy(self.runs[0] if run is None else run),
                   "run_output": str(self.root / "trained"),
                   "provenance": {"source_sha256": {"frozen.py": "a"},
                                  "orchestration_sha256": {stage5.SCRIPT_NAME: "b"}}}
        spec = self.root / "worker.json"
        spec.write_text(json.dumps(request))
        return request, spec

    def test_worker_rejects_wrong_phase_and_noncore_inventory(self):
        request, spec = self.worker_request()
        for epoch, resume in ((100, False), (200, True), (400, False), (401, True)):
            with self.subTest(epoch=epoch, resume=resume), patch.object(stage5, "train_epochs") as train, \
                    self.assertRaisesRegex(ValueError, "initial 200"):
                stage5.worker(spec, epoch, resume)
            train.assert_not_called()
        request["run"]["variant"] = "warmup"
        spec.write_text(json.dumps(request))
        with patch.object(stage5, "require_unchanged"), patch.object(stage5, "verify_inputs",
                return_value=self.verification()), patch.object(stage5, "train_epochs") as train, \
                self.assertRaisesRegex(ValueError, "inventory"):
            stage5.worker(spec, 200, False)
        train.assert_not_called()

    def test_worker_passes_only_snapshot_tensors_and_both_source_hash_sets(self):
        request, spec = self.worker_request()
        with patch.object(stage5, "require_unchanged"), patch.object(stage5, "verify_inputs",
                return_value=self.verification()), patch.object(stage5, "train_epochs",
                return_value={"completed_epoch": 200, "wall_seconds": 0.}) as train, \
                contextlib.redirect_stdout(io.StringIO()):
            stage5.worker(spec, 200, False)
        x, xv = train.call_args.args
        np.testing.assert_array_equal(x, self.arrays["samples"][:3].reshape(-1, 8))
        np.testing.assert_array_equal(xv, self.arrays["samples"][3:5].reshape(-1, 8))
        self.assertEqual(train.call_args.kwargs["source_hashes"],
                         {"frozen.py": "a", stage5.SCRIPT_NAME: "b"})
        self.assertFalse(set(train.call_args.kwargs) & {"targets", "parameters", "probabilities", "readout_samples"})

    def test_baselines_are_one_deterministic_pair_and_five_paired_initializations(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        with patch.object(stage5, "initialize_model", wraps=stage5.initialize_model) as initialize, \
                patch.object(stage5, "fit_pca", wraps=stage5.fit_pca) as pca:
            result = stage5.compute_baselines(self.arrays, self.protocol, self.runs)
        self.assertEqual(set(result["shared"]), {"pca", "direct"})
        self.assertEqual(set(result["random_encoder"]),
                         {str(seed) for seed in self.protocol["training"]["training_seed_ids"]})
        self.assertEqual(initialize.call_count, 5)
        self.assertEqual(pca.call_count, 1)
        np.testing.assert_array_equal(pca.call_args.args[0], self.arrays["samples"][:3].reshape(-1, 8))
        self.assertEqual([call.args[1] for call in initialize.call_args_list],
                         self.protocol["training"]["training_seed_ids"])
        for baseline in [result["shared"]["pca"], *result["random_encoder"].values()]:
            self.assertEqual(baseline["frozen_probe"]["n_train_points"], 3)
            self.assertEqual(baseline["frozen_probe"]["n_validation_points"], 2)
            self.assertIn("128_shot_holdout_frozen_map", baseline)

    def execute_fixture(self, worker=synthetic_worker):
        request, spec = self.worker_request()
        record = {"evaluations": {}}
        save = Mock()
        with patch.object(stage5, "launch_worker", side_effect=worker) as launch, \
                patch.object(stage5, "require_unchanged"), \
                patch.object(stage5, "evaluate_checkpoint", side_effect=synthetic_evaluation) as evaluate, \
                contextlib.redirect_stdout(io.StringIO()):
            stage5.execute_run(self.runs[0], request, spec, self.root, self.arrays,
                               self.protocol, record, save)
        return record, launch, evaluate, save

    def test_execute_run_preserves_boundary_and_retains_unresolved_metrics(self):
        record, launch, evaluate, save = self.execute_fixture()
        self.assertEqual(record["status"], "complete")
        self.assertEqual(record["unresolved_epochs"], [200, 400])
        self.assertTrue(record["resume_boundary_verified"])
        self.assertEqual(record["boundary_200_sha256"],
                         stage5.digest(self.root / "trained/epoch-000200.pt"))
        self.assertEqual(len(record["history"]), 400)
        self.assertEqual([(c.args[1], c.args[2]) for c in launch.call_args_list],
                         [(200, False), (400, True)])
        self.assertEqual([c.args[4] for c in evaluate.call_args_list], [50, 100, 200, 400])
        self.assertIsNone(record["evaluations"]["400"]["distribution"]["log_probabilities"])
        self.assertTrue(record["evaluations"]["400"]["distribution"]["history"])
        self.assertGreaterEqual(save.call_count, 7)

    def test_execute_run_rejects_overwritten_primary_checkpoint(self):
        def corrupt_boundary(spec, epoch, resume, log):
            elapsed = synthetic_worker(spec, epoch, resume, log)
            if resume:
                (self.root / "trained/epoch-000200.pt").write_bytes(b"overwritten")
            return elapsed
        with self.assertRaisesRegex(ValueError, "200-epoch boundary"):
            self.execute_fixture(corrupt_boundary)

    def test_execute_run_rejects_rewritten_training_history(self):
        def corrupt_history(spec, epoch, resume, log):
            elapsed = synthetic_worker(spec, epoch, resume, log)
            if resume:
                path = self.root / "trained/latest.pt"
                state = torch.load(path, weights_only=True)
                state["history"][0]["epoch"] = 999
                torch.save(state, path)
            return elapsed
        with self.assertRaisesRegex(ValueError, "200-epoch boundary"):
            self.execute_fixture(corrupt_history)

    def test_changed_provenance_is_rejected(self):
        request, _ = self.worker_request()
        for field in ("source_sha256", "orchestration_sha256"):
            changed = copy.deepcopy(request["provenance"])
            changed[field]["changed"] = "c"
            with self.subTest(field=field), patch.object(stage5, "provenance", return_value=changed), \
                    self.assertRaisesRegex(ValueError, "changed"):
                stage5.require_unchanged(request)

    def test_suite_records_failure_continues_other_runs_and_refuses_overwrite(self):
        output = self.root / "suite"
        input_paths = [self.freeze / "protocol-v1.0.json", self.erratum, self.data / "manifest.json"]
        before = {p: p.read_bytes() for p in input_paths}
        def execute(run, request, spec, output, arrays, protocol, record, save):
            if run["run_id"] == self.runs[0]["run_id"]:
                raise RuntimeError("synthetic retained failure")
            record.update(status="complete", unresolved_epochs=[400], completed_epoch=400,
                          history=[{"fixture": True}])
        with patch.object(stage5, "verify_inputs", return_value=self.verification()), \
                patch.object(stage5, "provenance", return_value={}), \
                patch.object(stage5, "compute_baselines", return_value={}), \
                patch.object(stage5, "execute_run", side_effect=execute) as execute_mock, \
                contextlib.redirect_stdout(io.StringIO()):
            report = stage5.run_main(self.freeze, self.erratum, self.data, output)
        self.assertEqual(execute_mock.call_count, 30)
        self.assertEqual(report["status"], "complete_with_failures")
        self.assertEqual(report["failures"], [self.runs[0]["run_id"]])
        self.assertEqual(len(report["unresolved_integrals"]), 29)
        self.assertTrue(report["main_experiments_started"])
        self.assertFalse(report["final_test_used"])
        self.assertEqual(before, {p: p.read_bytes() for p in input_paths})
        self.assertTrue((output / f"{self.runs[0]['run_id']}-failure.json").is_file())
        receipt = stage5.read_json(output / "completion.json")
        self.assertEqual(receipt["results_sha256"], stage5.digest(output / "results.json"))
        self.assertNotIn("history", receipt["runs"][self.runs[-1]["run_id"]])
        old_results = (output / "results.json").read_bytes()
        with self.assertRaises(FileExistsError):
            stage5.run_main(self.freeze, self.erratum, self.data, output)
        self.assertEqual(old_results, (output / "results.json").read_bytes())

    def test_source_drift_stops_suite_before_next_run_and_retains_failure(self):
        output = self.root / "drift"
        pins = {"source_sha256": {"model.py": "original"}}
        changed = {"source_sha256": {"model.py": "changed"}}
        def execute(run, request, spec, output, arrays, protocol, record, save):
            record.update(status="complete", unresolved_epochs=[])
        with patch.object(stage5, "verify_inputs", return_value=self.verification()), \
                patch.object(stage5, "provenance", side_effect=[pins, pins, changed]), \
                patch.object(stage5, "compute_baselines", return_value={}), \
                patch.object(stage5, "execute_run", side_effect=execute) as execute_mock, \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "changed"):
            stage5.run_main(self.freeze, self.erratum, self.data, output)
        self.assertEqual(execute_mock.call_count, 1)
        report = stage5.read_json(output / "results.json")
        self.assertEqual(report["status"], "failed")
        self.assertEqual(sum(r["status"] == "pending" for r in report["runs"].values()), 29)
        self.assertTrue((output / "failure.json").exists())
        self.assertFalse((output / "completion.json").exists())


if __name__ == "__main__":
    unittest.main()
