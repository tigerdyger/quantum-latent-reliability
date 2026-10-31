"""Small local data artifact checks; no neural network training."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from quantum_latent.physics import DegenerateGroundStateError
from tools.build_development_data import array_record, save_dataset, verify_dataset


class DataArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.config = self.folder / "input.json"
        self.config.write_text(json.dumps({
            "schema_version": 1, "purpose": "development_only", "n": 4, "j1": -1.0,
            "points": [{"j2": 0.0, "h": 0.7}, {"j2": 0.3, "h": 1.1},
                       {"j2": 0.6, "h": 1.3}],
            "shots_per_point": 32, "measurement_seed": 11, "split_seed": 19,
            "split_counts": {"train": 1, "validation": 1, "development_holdout": 1},
            "gap_tolerance": 1e-8}), encoding="utf-8")

    def test_saved_roundtrip_and_repeat_identity(self):
        first = save_dataset(self.config, self.folder / "first")
        second = save_dataset(self.config, self.folder / "second")
        self.assertEqual(first, second)
        self.assertEqual(first["samples_shape"], [3, 32, 4])
        self.assertFalse(first["final_test_created"])
        self.assertEqual(first["training_runs"], 0)

    def test_refuse_overwrite(self):
        output = self.folder / "data"
        save_dataset(self.config, output)
        before = (output / "manifest.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "already exists"):
            save_dataset(self.config, output)
        self.assertEqual(before, (output / "manifest.json").read_bytes())

    def test_tampering_detected(self):
        output = self.folder / "data"
        save_dataset(self.config, output)
        (output / "config.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify_dataset(output)

    def test_post_save_verification_failure_is_recorded(self):
        output = self.folder / "failed"
        with patch("tools.build_development_data.verify_dataset",
                   side_effect=ValueError("injected verification failure")):
            with self.assertRaisesRegex(ValueError, "injected"):
                save_dataset(self.config, output)
        manifest = json.loads((output / "manifest.json").read_text())
        failure = json.loads((output / "failure.json").read_text())
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(failure["error_type"], "ValueError")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            verify_dataset(output)

    def test_real_gap_rejection_retains_configuration_and_failure(self):
        config = json.loads(self.config.read_text())
        config["points"][0] = {"j2": 0.0, "h": 0.0}
        self.config.write_text(json.dumps(config))
        output = self.folder / "gap-rejected"
        with self.assertRaises(DegenerateGroundStateError):
            save_dataset(self.config, output)
        self.assertEqual((output / "config.json").read_bytes(), self.config.read_bytes())
        manifest = json.loads((output / "manifest.json").read_text())
        failure = json.loads((output / "failure.json").read_text())
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(failure["error_type"], "DegenerateGroundStateError")
        self.assertIn("j2=0.0, h=0.0", failure["error"])
        self.assertNotIn("dataset_id", manifest)
        self.assertFalse((output / "arrays.npz").exists())
        with self.assertRaisesRegex(ValueError, "incomplete"):
            verify_dataset(output)

    def test_solver_error_and_interruption_preserve_preexisting_attempt_record(self):
        for error in (np.linalg.LinAlgError("injected eigensolver failure"),
                      KeyboardInterrupt("injected interruption")):
            with self.subTest(error=type(error).__name__):
                output = self.folder / type(error).__name__

                def fail_after_checking_attempt(*args, **kwargs):
                    manifest = json.loads((output / "manifest.json").read_text())
                    self.assertEqual(manifest["status"], "running")
                    self.assertEqual((output / "config.json").read_bytes(),
                                     self.config.read_bytes())
                    self.assertIn("canonical_config", manifest["metadata"])
                    raise error

                with patch("quantum_latent.data.solve_point", side_effect=fail_after_checking_attempt) as solve:
                    with self.assertRaises(type(error)):
                        save_dataset(self.config, output)
                self.assertEqual(solve.call_count, 1)
                manifest = json.loads((output / "manifest.json").read_text())
                failure = json.loads((output / "failure.json").read_text())
                self.assertEqual(manifest["status"], "failed")
                self.assertEqual(manifest["error_type"], type(error).__name__)
                self.assertEqual(failure["error"], str(error))
                self.assertFalse((output / "arrays.npz").exists())

    def test_hash_includes_shape_dtype_and_ignores_endianness(self):
        a = np.arange(8, dtype="<i4")
        self.assertEqual(array_record(a), array_record(a.astype(">i4")))
        self.assertNotEqual(array_record(a)["sha256"], array_record(a.reshape(2, 4))["sha256"])
        self.assertNotEqual(array_record(a)["sha256"], array_record(a.astype("<i8"))["sha256"])
        with self.assertRaisesRegex(ValueError, "object"):
            array_record(np.array([{}], dtype=object))

    def test_invalid_config_does_not_create_output(self):
        config = json.loads(self.config.read_text(encoding="utf-8"))
        config["training_seed"] = 4
        self.config.write_text(json.dumps(config), encoding="utf-8")
        output = self.folder / "data"
        with self.assertRaises(ValueError):
            save_dataset(self.config, output)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
