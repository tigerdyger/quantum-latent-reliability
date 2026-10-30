"""Samples-only integration and short development run artifacts, not benchmarks."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from quantum_latent.models import SnapshotModel
from quantum_latent.training import optimization_steps, training_snapshots
from tools.build_development_data import save_dataset
from tools.check_stage3 import load_training_data, run_check


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.old_threads)
        self.samples = np.zeros((3, 7, 4), dtype=np.uint8)
        self.samples[1, :, 0] = 1
        self.samples[2, :, 1] = 1
        self.arrays = {"samples": self.samples, "train_indices": np.array([2, 0])}

    def make_artifact(self):
        config = self.folder / "input.json"
        config.write_text(json.dumps({
            "schema_version": 1, "purpose": "development_only", "n": 4, "j1": -1.0,
            "points": [{"j2": 0.0, "h": 0.7}, {"j2": 0.3, "h": 1.1},
                       {"j2": 0.6, "h": 1.3}],
            "shots_per_point": 7, "measurement_seed": 11, "split_seed": 19,
            "split_counts": {"train": 1, "validation": 1, "development_holdout": 1},
            "gap_tolerance": 1e-8}), encoding="utf-8")
        output = self.folder / "data"
        save_dataset(config, output)
        return output

    def test_selects_whole_points_and_accesses_only_training_fields(self):
        class Guard(dict):
            def __getitem__(self, key):
                if key not in ("samples", "train_indices"):
                    raise AssertionError(f"evaluation field accessed: {key}")
                return super().__getitem__(key)
        arrays = Guard(self.arrays, parameters=object(), targets=object(), probabilities=object())
        x = training_snapshots(arrays)
        self.assertEqual(tuple(x.shape), (14, 4))
        self.assertEqual(x.dtype, torch.float32)
        np.testing.assert_array_equal(x[:7].numpy(), self.samples[2])
        np.testing.assert_array_equal(x[7:].numpy(), self.samples[0])
        x.zero_()
        self.assertEqual(int(self.samples[2, :, 1].sum()), 7)

    def test_rejects_malformed_snapshots_and_point_indices(self):
        for value in (self.samples.reshape(21, 4), np.zeros((0, 7, 4), dtype=np.uint8),
                      self.samples.astype(float), np.full_like(self.samples, 2)):
            with self.subTest(samples_shape=value.shape), self.assertRaises(ValueError):
                training_snapshots({**self.arrays, "samples": value})
        for value in ([], [1.0], [True], [0, 0], [-1], [3], [[1]]):
            with self.subTest(indices=value), self.assertRaises(ValueError):
                training_snapshots({**self.arrays, "train_indices": np.asarray(value)})

    def test_evaluation_label_changes_cannot_change_optimizer(self):
        torch.manual_seed(71)
        original = SnapshotModel(n=4, context=2)
        first, second = copy.deepcopy(original), copy.deepcopy(original)
        a = {**self.arrays, "targets": np.ones((3, 3)), "parameters": np.zeros((3, 3))}
        b = {**self.arrays, "targets": np.full((3, 3), np.nan), "parameters": "unreadable",
             "probabilities": object(), "development_holdout_indices": object()}
        h1 = optimization_steps(first, training_snapshots(a), steps=3, batch_size=10, seed=7)
        h2 = optimization_steps(second, training_snapshots(b), steps=3, batch_size=10, seed=7)
        self.assertEqual(h1, h2)
        self.assertEqual([item["batch_samples"] for item in h1], [10, 4, 10])
        for key in first.state_dict():
            torch.testing.assert_close(first.state_dict()[key], second.state_dict()[key], atol=0, rtol=0)

    def test_optimizer_local_streams_and_callback_keep_completed_steps(self):
        model = SnapshotModel(n=4, context=2)
        before = torch.random.get_rng_state().clone()
        saved = []

        def persist(record):
            saved.append(record)
            if len(saved) == 2:
                raise RuntimeError("injected persistence failure")

        with self.assertRaisesRegex(RuntimeError, "injected"):
            optimization_steps(model, training_snapshots(self.arrays), steps=4, on_step=persist)
        self.assertEqual([record["step"] for record in saved], [1, 2])
        torch.testing.assert_close(before, torch.random.get_rng_state(), atol=0, rtol=0)

    def test_optimizer_rejects_invalid_configuration_and_inputs(self):
        model = SnapshotModel(n=4)
        x = training_snapshots(self.arrays)
        for kwargs in ({"steps": 0}, {"steps": True}, {"batch_size": 0}, {"seed": -1},
                       {"learning_rate": float("nan")}, {"learning_rate": False}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                optimization_steps(model, x, **kwargs)
        for bad in (x[:0], x[:, :3], x.double(), x + 0.5, {"samples": x}):
            with self.assertRaises(ValueError):
                optimization_steps(model, bad)

    def test_saved_dataset_loader_and_hash_protection(self):
        data = self.make_artifact()
        x, info = load_training_data(data)
        self.assertEqual(tuple(x.shape), (7, 4))
        self.assertEqual(info["model_input_fields"], ["samples"])
        self.assertNotIn("training_runs", info)
        (data / "config.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_training_data(data)

    def test_four_models_roundtrip_repeat_and_no_dataset_mutation(self):
        data = self.make_artifact()
        manifest_before = (data / "manifest.json").read_bytes()
        rng_before = torch.random.get_rng_state().clone()
        deterministic_before = torch.are_deterministic_algorithms_enabled()
        first = run_check(data, self.folder / "first", steps=2, seed=77)
        second = run_check(data, self.folder / "second", steps=2, seed=77)
        self.assertEqual(first["status"], "complete")
        self.assertEqual(first["completed_development_model_runs"], 4)
        self.assertFalse(first["final_test_used"])
        self.assertEqual(first["models"], second["models"])
        self.assertEqual((data / "manifest.json").read_bytes(), manifest_before)
        torch.testing.assert_close(rng_before, torch.random.get_rng_state(), atol=0, rtol=0)
        self.assertEqual(deterministic_before, torch.are_deterministic_algorithms_enabled())
        for record in first["models"].values():
            self.assertEqual(len(record["history"]), 2)
            self.assertTrue(record["checkpoint_roundtrip_equal"])
            self.assertLess(max(record["checks"]["conditional_normalization_absolute_errors"]), 2e-6)
        with self.assertRaisesRegex(ValueError, "already exists"):
            run_check(data, self.folder / "first", steps=2, seed=77)

    def test_failure_records_preserve_partial_history_and_refuse_overwrite(self):
        data = self.make_artifact()
        output = self.folder / "failed"
        with patch("tools.check_stage3.model_checks", side_effect=ValueError("injected check failure")):
            with self.assertRaisesRegex(ValueError, "injected"):
                run_check(data, output, steps=2)
        failure = json.loads((output / "failure.json").read_text())
        report = json.loads((output / "results.json").read_text())
        self.assertEqual(failure["error_type"], "ValueError")
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["models"]["factorized"]["status"], "failed")
        self.assertEqual(len(report["models"]["factorized"]["history"]), 2)
        with self.assertRaisesRegex(ValueError, "already exists"):
            run_check(data, output, steps=2)

    def test_failed_data_verification_is_recorded(self):
        output = self.folder / "failed-input"
        with self.assertRaises(FileNotFoundError):
            run_check(self.folder / "missing", output)
        self.assertEqual(json.loads((output / "results.json").read_text())["status"], "failed")
        self.assertTrue((output / "failure.json").is_file())

    def test_optimizer_detects_nonfinite_parameter_after_last_step(self):
        model = SnapshotModel(n=4)

        def corrupt_step(*args, **kwargs):
            with torch.no_grad():
                model.b2.fill_(float("inf"))

        with patch("torch.optim.Adam.step", side_effect=corrupt_step):
            with self.assertRaisesRegex(ValueError, "nonfinite parameter after step 1"):
                optimization_steps(model, training_snapshots(self.arrays), steps=1)


if __name__ == "__main__":
    unittest.main()
