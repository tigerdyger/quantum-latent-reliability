"""Integration boundaries not covered by individual numerical unit tests."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from quantum_latent.models import SnapshotModel
from tools.check_stage4c import readout_check, run_check

ROOT = Path(__file__).resolve().parents[1]


class Stage4CCheckTests(unittest.TestCase):
    def test_holdout_targets_cannot_change_fitted_readout(self):
        rng = np.random.default_rng(7)
        features = rng.normal(size=(12, 5))
        arrays = {"targets": rng.normal(size=(12, 3)), "point_ids": np.array([str(i) for i in range(12)]),
                  "train_indices": np.arange(7), "validation_indices": np.arange(7, 9),
                  "development_holdout_indices": np.arange(9, 12)}
        first = readout_check(features, features / 2, arrays, [.01, .1, 1.])
        changed = copy.deepcopy(arrays)
        changed["targets"][9:] += 1000
        second = readout_check(features, features / 2, changed, [.01, .1, 1.])
        self.assertEqual(first["frozen_probe"], second["frozen_probe"])
        self.assertNotEqual(first["scores"]["development_holdout"], second["scores"]["development_holdout"])
        # Diagnostic output is portable JSON, including the frozen map.
        self.assertEqual(first, json.loads(json.dumps(first, allow_nan=False)))

    def test_main_budget_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "blocked"
            with self.assertRaisesRegex(ValueError, "one or two"):
                run_check(None, None, output, epochs=200)
            self.assertFalse(output.exists())

    def test_synthetic_integration_keeps_point_count_and_direct_low_shot_score(self):
        # Exercise the actual orchestration without solving physical points or
        # optimizing a model. The two shot halves have different observables.
        readout = np.zeros((49, 256, 8), dtype=np.uint8)
        readout[:, 128:, 1::2] = 1
        arrays = {"samples": readout.copy(), "readout_samples": readout,
                  "point_ids": np.array([str(i) for i in range(49)]),
                  "probabilities": np.full((49, 256), 1 / 256),
                  "targets": np.zeros((49, 3)), "train_indices": np.arange(35),
                  "validation_indices": np.arange(35, 42),
                  "development_holdout_indices": np.arange(42, 49)}
        spec = {"banks": {name: {"shots_per_point": 256} for name in ("vae", "readout")}}
        protocol = {"training": {"training_seed_ids": [123]},
                    "probe": {"alpha_candidates": [.1]},
                    "distribution_evaluation": {
                        "quadrature_orders": [2, 3, 4],
                        "acceptance_requires_both": {"KL_successive_absolute_change": 1e-4,
                                                      "successive_Q_total_variation": 1e-4},
                        "normalization_abs_tolerance": 2e-5},
                    "latent_dependence": {"mc_repeats": 1}}
        config = dict(n=8, latent_dim=2, encoder_width=3, decoder_width=3, context=0)
        run = {"model_id": "synthetic", "variant": "core", "model_config": config,
               "training_config": {}, "seeds": {"initialization": 123, "evaluation": 456}}
        with torch.random.fork_rng():
            model = SnapshotModel(**config)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "protocol.json").write_text(json.dumps(protocol))
            data = root / "data"
            data.mkdir()
            (data / "manifest.json").write_text(json.dumps({"development_spec": spec}))
            np.savez_compressed(data / "arrays.npz", **arrays)
            with patch("tools.check_stage4c.development_spec", return_value=spec), \
                    patch("tools.check_stage4c.verify_development_banks", return_value={"dataset_id": "synthetic"}), \
                    patch("tools.check_stage4c.planned_runs", return_value=[run]), \
                    patch("tools.check_stage4c.train_epochs", return_value={}) as train, \
                    patch("tools.check_stage4c._restored_model", return_value=model):
                result = run_check(root / "protocol.json", data, root / "output", epochs=1)
            self.assertEqual(train.call_count, 1)  # Stub only; no optimization.
            distribution = result["models"]["synthetic"]["distribution"]
            self.assertEqual(distribution["metrics"]["target_point_count"], 35)
            self.assertTrue(all(row["metrics"]["target_point_count"] == 35
                                for row in distribution["history"]))
            direct = result["baselines"]["direct"]
            self.assertEqual(direct["scores"]["development_holdout"]["rmse"],
                             {"C1": 0., "C2": 1., "m2": .5})
            self.assertEqual(direct["128_shot_holdout"]["rmse"],
                             {"C1": 1., "C2": 1., "m2": 1.})
            self.assertEqual(direct["128_shot_holdout"]["n_points"], 7)
            self.assertFalse(result["final_test_used"])

    def test_failed_artifact_load_is_retained_and_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "failed"
            protocol = ROOT / "configs/stage4-draft.json"
            with self.assertRaises(FileNotFoundError):
                run_check(protocol, Path(tmp) / "absent-data", output)
            result = json.loads((output / "results.json").read_text())
            self.assertEqual(result["status"], "failed")
            self.assertFalse(result["final_test_used"])
            self.assertTrue((output / "failure.json").exists())
            before = (output / "results.json").read_bytes()
            with self.assertRaises(FileExistsError):
                run_check(protocol, Path(tmp) / "absent-data", output)
            self.assertEqual(before, (output / "results.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
