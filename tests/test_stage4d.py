"""Full-budget acceptance boundaries, without full-budget optimization.

Data fixtures use the real artifact builder and validator with an analytic
uniform-probability solver stub. Worker processes and expensive diagnostics
are replaced only in orchestration tests; those tests make no training claim.
"""
import contextlib
import copy
import io
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from quantum_latent.evaluation import latent_dependence
from quantum_latent.experiment import initialize_model, training_seeds
from quantum_latent.freeze import source_hashes
from quantum_latent.physics import diagonal_observables
from quantum_latent.protocol import save_development_banks
from tools.check_stage4d import (CHECKPOINTS, DEVELOPMENT_SEED,
                                _launch_worker, acceptance_checks, acceptance_runs,
                                digest, evaluate_checkpoint, load_development,
                                no_latent_control_valid, run_check, run_worker)

ROOT = Path(__file__).resolve().parents[1]


def uniform_solution(n, j1, j2, h, **kwargs):
    probabilities = np.full(2 ** n, 1 / 2 ** n)
    targets = dict(zip(("C1", "C2", "m2"), probabilities @ diagonal_observables(n)))
    return SimpleNamespace(j2=j2, h=h, probabilities=probabilities, targets=targets,
                           energy=-1., gap=1., residual=0., norm_error=0.)


def diagnostic(run, checkpoint, arrays, protocol, epoch):
    """Finite, intentionally poor metrics must not fail execution acceptance."""
    has_latent = bool(run["model_config"]["latent_dim"])
    result = {"epoch": epoch, "checkpoint_sha256": digest(checkpoint),
              "readout": {"rmse": [1e6, 1e6, 1e6]} if has_latent else
                         {"status": "not_applicable_no_latent"}}
    if epoch in (200, 400):
        result["distribution"] = {"status": "empirically_converged" if has_latent else "exact",
                                  "converged": True, "selected_order": 96 if has_latent else None,
                                  "history": [], "metrics": {"kl_p_q": 1e6}}
        zero = {"mean": 0., "per_point_mean": [0.] * 7,
                "mc_std": 0., "per_point_mc_std": [0.] * 7}
        result["latent_dependence"] = {
            "has_latent": has_latent, "rate": 0., "rate_per_point": [0.] * 7,
            "pooled": {"delta_nll": copy.deepcopy(zero),
                       "absolute_probability_change": copy.deepcopy(zero)},
            "within_point": {"delta_nll": copy.deepcopy(zero),
                             "absolute_probability_change": copy.deepcopy(zero)},
            "repeats": [{"repeat": repeat, "original_nll_per_point": [10.] * 7,
                         **{kind: {"delta_nll_per_point": [0.] * 7,
                                   "absolute_probability_change_per_point": [0.] * 7,
                                   "delta_nll": 0., "absolute_probability_change": 0.}
                            for kind in ("pooled", "within_point")}}
                        for repeat in range(2)]}
        if not has_latent:
            result["no_latent_control"] = True
    return result


def fake_worker(spec_path, epoch, resume, log_path):
    """Create only boundary artifacts needed by the controller, no optimizer."""
    request = json.loads(Path(spec_path).read_text())
    run_output = Path(request["run_output"])
    if not resume:
        run_output.mkdir(parents=True, exist_ok=False)
    history = [{"epoch": e, "loss_nats_per_snapshot": 999.}
               for e in range(1, epoch + 1)]
    for milestone in CHECKPOINTS:
        path = run_output / f"epoch-{milestone:06d}.pt"
        if milestone <= epoch and not path.exists():
            torch.save({"epoch": milestone, "history": history[:milestone]}, path)
    torch.save({"epoch": epoch, "history": history}, run_output / "latest.pt")
    Path(log_path).write_text("synthetic orchestration fixture; no training executed\n")
    return .01


class Stage4DTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.protocol = json.loads((ROOT / "configs/stage4-draft.json").read_text())
        cls.protocol_path = cls.root / "protocol.json"
        cls.protocol_path.write_text(json.dumps(cls.protocol))
        cls.data = cls.root / "development"
        with patch("quantum_latent.protocol.solve_point", side_effect=uniform_solution):
            save_development_banks(cls.protocol_path, cls.data)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_plan_is_seven_predeclared_runs_and_one_separate_seed(self):
        before = copy.deepcopy(self.protocol)
        runs = acceptance_runs(self.protocol)
        self.assertEqual(self.protocol, before)
        self.assertEqual([(r["variant"], r["model_id"]) for r in runs],
                         [("core", "factorized_w32"), ("core", "short_w32"),
                          ("core", "full_w32"), ("core", "ar_w32"),
                          ("core", "factorized_w60"), ("core", "short_w43"),
                          ("warmup", "full_w32")])
        self.assertEqual(len({run["run_id"] for run in runs}), 7)
        formal_streams = {value for seed in self.protocol["training"]["training_seed_ids"]
                          for value in training_seeds(seed).values()}
        self.assertFalse(formal_streams & set(training_seeds(DEVELOPMENT_SEED).values()))
        for run in runs:
            self.assertEqual(run["seeds"], training_seeds(DEVELOPMENT_SEED))
            self.assertEqual(run["checkpoint_epochs"], [50, 100, 200, 400])
            self.assertEqual((run["primary_epoch"], run["until_epoch"]), (200, 400))
            self.assertFalse(run["final_test_eligible"])
        no_final = copy.deepcopy(self.protocol)
        no_final["data"]["final"] = None
        self.assertEqual(acceptance_runs(no_final), runs)

    def test_acceptance_requires_explicit_approved_pre_experiment_draft(self):
        changes = [("design_approved", False), ("design_approved", 1),
                   ("protocol_frozen", True), ("protocol_frozen", 0),
                   ("main_experiments_started", True), ("main_experiments_started", 0)]
        for name, value in changes:
            changed = copy.deepcopy(self.protocol)
            changed["approval_and_gates"][name] = value
            with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, "pre-experiment"):
                acceptance_runs(changed)
        for name in ("design_approved", "protocol_frozen", "main_experiments_started"):
            changed = copy.deepcopy(self.protocol)
            del changed["approval_and_gates"][name]
            with self.subTest(missing=name), self.assertRaisesRegex(ValueError, "pre-experiment"):
                acceptance_runs(changed)

    def test_seed_collision_checks_all_derived_streams(self):
        formal_seed = self.protocol["training"]["training_seed_ids"][0]
        measurement = self.protocol["data"]["development"]["vae_training_bank"]["measurement_seed"]
        # These seeds themselves differ from formal initialization: a derived
        # stream nevertheless collides with a formal or measurement stream.
        for seed in (formal_seed, formal_seed - 1000, formal_seed + 3000, measurement - 2000):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "overlap"):
                acceptance_runs(self.protocol, seed)

    def test_real_data_validation_rejects_wrong_protocol_and_final_coordinates(self):
        no_final = copy.deepcopy(self.protocol)
        no_final["data"]["final"] = None
        arrays, verified = load_development(no_final, self.data)
        self.assertEqual(arrays["samples"].shape, (49, 256, 8))
        self.assertEqual(verified["splits"], {"train": 35, "validation": 7,
                                              "development_holdout": 7})
        self.assertFalse(verified["final_test_created"])
        changed = copy.deepcopy(self.protocol)
        changed["data"]["development"]["independent_readout_bank"]["measurement_seed"] += 17
        with self.assertRaisesRegex(ValueError, "match"):
            load_development(changed, self.data)
        changed = copy.deepcopy(self.protocol)
        changed["data"]["development"]["points"][0] = changed["data"]["final"]["points"][0]
        with self.assertRaises(ValueError):
            load_development(changed, self.data)
        with tempfile.TemporaryDirectory() as tmp:
            tampered = Path(tmp) / "data"
            shutil.copytree(self.data, tampered)
            with (tampered / "arrays.npz").open("ab") as handle:
                handle.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_development(self.protocol, tampered)

    def test_worker_passes_only_training_and_validation_snapshots(self):
        arrays, verified = load_development(self.protocol, self.data)
        run = acceptance_runs(self.protocol)[0]
        with tempfile.TemporaryDirectory() as tmp:
            request = {"purpose": "stage4d_development_acceptance", "run": run,
                       "protocol_path": str(self.protocol_path),
                       "protocol_sha256": digest(self.protocol_path),
                       "source_sha256": source_hashes(), "data_path": str(self.data),
                       "dataset_id": verified["dataset_id"], "run_output": str(Path(tmp) / "run")}
            spec = Path(tmp) / "request.json"
            spec.write_text(json.dumps(request))
            with patch("tools.check_stage4d.train_epochs", return_value={"completed_epoch": 200,
                       "wall_seconds": 0.}) as train, contextlib.redirect_stdout(io.StringIO()):
                run_worker(spec, 200, False)
            train_samples, validation_samples = train.call_args.args
            np.testing.assert_array_equal(train_samples.numpy(),
                arrays["samples"][arrays["train_indices"]].reshape(-1, 8))
            np.testing.assert_array_equal(validation_samples.numpy(),
                arrays["samples"][arrays["validation_indices"]].reshape(-1, 8))
            self.assertEqual(tuple(train_samples.shape), (8960, 8))
            self.assertEqual(tuple(validation_samples.shape), (1792, 8))
            self.assertEqual(train_samples.dtype, torch.float32)
            self.assertFalse(any(name in train.call_args.kwargs
                                 for name in ("targets", "parameters", "probabilities", "readout_samples")))
            request["run"]["training_config"]["learning_rate"] *= 2
            spec.write_text(json.dumps(request))
            with patch("tools.check_stage4d.train_epochs") as train:
                with self.assertRaisesRegex(ValueError, "predeclared"):
                    run_worker(spec, 200, False)
                train.assert_not_called()

    def test_worker_launch_is_new_process_and_resume_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec = Path(tmp) / "request.json"
            with patch("tools.check_stage4d.subprocess.run", return_value=SimpleNamespace(returncode=0)) as launch:
                _launch_worker(spec, 200, False, Path(tmp) / "first.log")
                _launch_worker(spec, 400, True, Path(tmp) / "second.log")
            first, second = [call.args[0] for call in launch.call_args_list]
            self.assertEqual(first[first.index("--worker-until") + 1], "200")
            self.assertEqual(second[second.index("--worker-until") + 1], "400")
            self.assertNotIn("--worker-resume", first)
            self.assertIn("--worker-resume", second)
            with patch("tools.check_stage4d.subprocess.run", return_value=SimpleNamespace(returncode=7)):
                with self.assertRaisesRegex(RuntimeError, "exit code 7"):
                    _launch_worker(spec, 400, True, Path(tmp) / "failed.log")
            self.assertTrue((Path(tmp) / "failed.log").exists())

    def test_all_runs_resume_and_each_checkpoint_is_evaluated_without_quality_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "acceptance"
            with patch("tools.check_stage4d._launch_worker", side_effect=fake_worker) as worker, \
                    patch("tools.check_stage4d._baselines", return_value={}), \
                    patch("tools.check_stage4d.evaluate_checkpoint", side_effect=diagnostic) as evaluate, \
                    contextlib.redirect_stdout(io.StringIO()):
                report = run_check(self.protocol_path, self.data, output)
            self.assertEqual(report["status"], "accepted")
            self.assertTrue(all(report["checks"].values()))
            self.assertEqual(worker.call_count, 14)
            self.assertEqual([(c.args[1], c.args[2]) for c in worker.call_args_list],
                             [(200, False), (400, True)] * 7)
            self.assertEqual(evaluate.call_count, 28)
            self.assertEqual([c.args[4] for c in evaluate.call_args_list], [50, 100, 200, 400] * 7)
            self.assertFalse(report["final_test_used"])
            self.assertFalse(report["main_experiments_started"])
            receipt = json.loads((output / "acceptance.json").read_text())
            self.assertEqual(receipt["results_sha256"], digest(output / "results.json"))
            self.assertNotIn("baselines", receipt)
            before = (output / "results.json").read_bytes()
            with self.assertRaises(FileExistsError):
                run_check(self.protocol_path, self.data, output)
            self.assertEqual(before, (output / "results.json").read_bytes())

    def test_failed_second_run_retains_completed_first_and_partial_artifacts(self):
        calls = 0

        def fail_on_second_resume(spec, epoch, resume, log):
            nonlocal calls
            calls += 1
            if calls == 4:
                Path(log).write_text("injected process failure\n")
                raise RuntimeError("injected process failure")
            return fake_worker(spec, epoch, resume, log)

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "failed"
            with patch("tools.check_stage4d._launch_worker", side_effect=fail_on_second_resume), \
                    patch("tools.check_stage4d._baselines", return_value={}), \
                    patch("tools.check_stage4d.evaluate_checkpoint", side_effect=diagnostic), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaisesRegex(RuntimeError, "injected process failure"):
                run_check(self.protocol_path, self.data, output)
            report = json.loads((output / "results.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertEqual(len(report["runs"]), 2)
            completed, failed = list(report["runs"].values())
            self.assertEqual(completed["status"], "complete")
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(failed["failure"]["error"], "injected process failure")
            self.assertEqual(len(list((output / "runs").glob("*/epoch-000200.pt"))), 2)
            self.assertTrue((output / "failure.json").exists())
            self.assertFalse((output / "acceptance.json").exists())

    def test_changed_resumed_prefix_is_rejected_before_evaluation(self):
        def corrupt_resume(spec, epoch, resume, log):
            duration = fake_worker(spec, epoch, resume, log)
            if resume:
                output = Path(json.loads(Path(spec).read_text())["run_output"])
                state = torch.load(output / "latest.pt", weights_only=True)
                state["history"][0]["loss_nats_per_snapshot"] += 1
                torch.save(state, output / "latest.pt")
            return duration

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "changed"
            with patch("tools.check_stage4d._launch_worker", side_effect=corrupt_resume), \
                    patch("tools.check_stage4d._baselines", return_value={}), \
                    patch("tools.check_stage4d.evaluate_checkpoint") as evaluate, \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "history|epoch 200"):
                    run_check(self.protocol_path, self.data, output)
            evaluate.assert_not_called()
            self.assertEqual(json.loads((output / "results.json").read_text())["status"], "failed")

    def test_acceptance_requires_valid_evidence_but_never_better_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "checkpoint"
            checkpoint.write_bytes(b"synthetic diagnostic fixture")
            records = {}
            for run in acceptance_runs(self.protocol):
                records[run["run_id"]] = {"status": "complete", "completed_epoch": 400,
                    "model_id": run["model_id"], "variant": run["variant"],
                    "resume_boundary_verified": True,
                    "evaluations": {str(e): diagnostic(run, checkpoint, None, None, e)
                                    for e in CHECKPOINTS}}
        report = {"runs": records}
        original = acceptance_checks(report, True)
        self.assertTrue(all(original.values()))
        changed = copy.deepcopy(report)
        for record in changed["runs"].values():
            for epoch in ("200", "400"):
                record["evaluations"][epoch]["distribution"]["metrics"]["kl_p_q"] = 0.
        self.assertEqual(acceptance_checks(changed, True), original)
        for defect in ("nonfinite", "quadrature", "checkpoint", "readout", "budget", "resume",
                       "source", "ar_repeat"):
            changed = copy.deepcopy(report)
            record = next(iter(changed["runs"].values()))
            if defect == "nonfinite":
                record["evaluations"]["200"]["distribution"]["metrics"]["kl_p_q"] = float("nan")
            elif defect == "quadrature":
                record["evaluations"]["400"]["distribution"]["converged"] = False
            elif defect == "checkpoint":
                del record["evaluations"]["50"]
            elif defect == "readout":
                del record["evaluations"]["100"]["readout"]
            elif defect == "budget":
                record["completed_epoch"] = 200
            elif defect == "resume":
                record["resume_boundary_verified"] = False
            elif defect == "ar_repeat":
                record = next(r for r in changed["runs"].values() if r["model_id"] == "ar_w32")
                dependence = record["evaluations"]["200"]["latent_dependence"]
                # Summary means remain zero; checking only the summaries
                # would miss a nonzero individual raw diagnostic.
                dependence["repeats"][1]["within_point"]["delta_nll_per_point"][0] = 1e-30
            with self.subTest(defect=defect):
                self.assertFalse(all(acceptance_checks(changed, defect != "source").values()))

    def test_no_latent_control_checks_real_measurement_and_each_record_level(self):
        arrays, _ = load_development(self.protocol, self.data)
        run = next(r for r in acceptance_runs(self.protocol) if r["model_id"] == "ar_w32")
        model = initialize_model(run["model_config"], DEVELOPMENT_SEED)
        old_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            measured = latent_dependence(model, arrays["readout_samples"][:2, :4], seed=19, mc_repeats=2)
        finally:
            torch.set_num_threads(old_threads)
        self.assertTrue(no_latent_control_valid(measured))
        # Ordinary NLL can be nonzero; this control concerns latent effects.
        self.assertGreater(measured["original_nll"]["mean"], 0.)
        paths = [("has_latent",), ("rate",), ("rate_per_point", 0),
                 ("pooled", "delta_nll", "mean"),
                 ("pooled", "delta_nll", "per_point_mean", 0),
                 ("within_point", "absolute_probability_change", "mc_std"),
                 ("within_point", "absolute_probability_change", "per_point_mc_std", 0),
                 ("repeats", 0, "pooled", "delta_nll"),
                 ("repeats", 1, "pooled", "delta_nll_per_point", 0),
                 ("repeats", 0, "within_point", "absolute_probability_change"),
                 ("repeats", 1, "within_point", "absolute_probability_change_per_point", 0)]
        for path in paths:
            changed = copy.deepcopy(measured)
            target = changed
            for part in path[:-1]:
                target = target[part]
            target[path[-1]] = True if path == ("has_latent",) else 1e-30
            with self.subTest(path=path):
                self.assertFalse(no_latent_control_valid(changed))

    def test_ar_checkpoint_refuses_nonzero_raw_effect_even_when_summary_is_zero(self):
        arrays, _ = load_development(self.protocol, self.data)
        run = next(r for r in acceptance_runs(self.protocol) if r["model_id"] == "ar_w32")
        model = initialize_model(run["model_config"], DEVELOPMENT_SEED)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "checkpoint"
            checkpoint.write_bytes(b"fixture")
            mocked = diagnostic(run, checkpoint, None, None, 200)
            mocked["latent_dependence"]["repeats"][1]["pooled"]["delta_nll_per_point"][0] = 1e-30
            with patch("tools.check_stage4d._restored_model", return_value=model), \
                    patch("tools.check_stage4d.converged_marginal", return_value=mocked["distribution"]), \
                    patch("tools.check_stage4d.latent_dependence", return_value=mocked["latent_dependence"]), \
                    self.assertRaisesRegex(ValueError, "no-latent control"):
                evaluate_checkpoint(run, checkpoint, arrays, self.protocol, 200)

    def test_checkpoint_evaluation_uses_train_mixture_and_one_holdout_pool(self):
        arrays, _ = load_development(self.protocol, self.data)
        run = next(r for r in acceptance_runs(self.protocol) if r["model_id"] == "ar_w32")
        model = initialize_model(run["model_config"], DEVELOPMENT_SEED)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "checkpoint"
            checkpoint.write_bytes(b"fixture")
            mocked = diagnostic(run, checkpoint, None, None, 200)
            with patch("tools.check_stage4d._restored_model", return_value=model), \
                    patch("tools.check_stage4d.converged_marginal", return_value=mocked["distribution"]) as marginal, \
                    patch("tools.check_stage4d.latent_dependence", return_value=mocked["latent_dependence"]) as dependence:
                early = evaluate_checkpoint(run, checkpoint, arrays, self.protocol, 50)
                marginal.assert_not_called()
                dependence.assert_not_called()
                late = evaluate_checkpoint(run, checkpoint, arrays, self.protocol, 200)
            self.assertEqual(early["readout"]["status"], "not_applicable_no_latent")
            self.assertTrue(late["no_latent_control"])
            np.testing.assert_array_equal(marginal.call_args.args[1],
                                          arrays["probabilities"][arrays["train_indices"]])
            np.testing.assert_array_equal(dependence.call_args.args[1],
                                          arrays["readout_samples"][arrays["development_holdout_indices"]])
            self.assertEqual(dependence.call_args.args[1].shape, (7, 256, 8))
            self.assertEqual(dependence.call_args.kwargs["mc_repeats"], 20)


if __name__ == "__main__":
    unittest.main()
