"""Independent final-evaluation boundary checks using synthetic physics only.

Every generation test patches solve_point. No registered final Hamiltonian is
solved and no real final labels, weights or evaluation scores are loaded.
"""
import json
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from quantum_latent import final_data
from quantum_latent.physics import (DegenerateGroundStateError, PointSolution,
                                    TARGET_NAMES, diagonal_observables)
from quantum_latent.probes import fit_ridge_probe, predict_probe
from tools import run_stage7


ROOT = Path(__file__).resolve().parents[1]
SEAL = "a" * 64


def synthetic_solution(n, j1, j2, h, *, gap_tolerance):
    """Uniform synthetic fixture, deliberately not a physical solver."""
    probabilities = np.full(2**n, 1. / 2**n)
    return PointSolution(n, j1, j2, h, probabilities, -1., 1., 0., 0.,
                         dict(zip(TARGET_NAMES, probabilities @ diagonal_observables(n))))


class Stage7DataBoundaryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="stage7-synthetic-boundaries-")
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name) / "synthetic-bank"
        self.protocol = json.loads((ROOT / "work/stage4-frozen-v1.0/protocol-v1.0.json").read_text())

    def receipt(self):
        return json.loads((self.output / "generation.json").read_text())

    def test_gap_rejections_are_preserved_without_replacements(self):
        spec = final_data.final_spec(self.protocol)
        rejected = {0, 11, 35}
        calls = []

        def solve(n, j1, j2, h, *, gap_tolerance):
            position = len(calls)
            calls.append((j2, h, gap_tolerance))
            if position in rejected:
                raise DegenerateGroundStateError("synthetic gap <= registered threshold")
            return synthetic_solution(n, j1, j2, h, gap_tolerance=gap_tolerance)

        with patch.object(final_data, "solve_point", side_effect=solve):
            arrays, manifest = final_data.save_final_bank(self.protocol, self.output, SEAL)
        self.assertEqual(calls, [(p["j2"], p["h"], 1e-8) for p in spec["points"]])
        self.assertEqual(manifest["accepted_points"], 33)
        self.assertEqual(manifest["rejected_count"], 3)
        self.assertEqual(arrays["point_ids"].tolist(),
                         [p for i, p in enumerate(spec["point_ids"]) if i not in rejected])
        self.assertEqual([p["point_id"] for p in manifest["rejected_points"]],
                         [spec["point_ids"][i] for i in sorted(rejected)])
        receipt = self.receipt()
        self.assertEqual(receipt["status"], "complete")
        self.assertEqual(len(receipt["points"]), 36)
        self.assertTrue(all(p["reason"] for p in manifest["rejected_points"]))

    def test_all_gap_rejections_fail_and_keep_every_attempt(self):
        with patch.object(final_data, "solve_point", side_effect=DegenerateGroundStateError(
                "synthetic gap rejection")) as solver:
            with self.assertRaisesRegex(ValueError, "all registered final points"):
                final_data.save_final_bank(self.protocol, self.output, SEAL)
        self.assertEqual(solver.call_count, 36)
        receipt = self.receipt()
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(len(receipt["points"]), 36)
        self.assertTrue(all(p["status"] == "rejected_gap" for p in receipt["points"]))
        self.assertFalse((self.output / "manifest.json").exists())
        self.assertFalse((self.output / "arrays.npz").exists())

    def test_unexpected_solver_failures_stop_and_preserve_partial_evidence(self):
        for error in (RuntimeError("synthetic eigensolver failure"), KeyboardInterrupt("synthetic interrupt")):
            with self.subTest(error=type(error).__name__):
                output = self.output.with_name(type(error).__name__)
                calls = []

                def solve(n, j1, j2, h, *, gap_tolerance):
                    calls.append((j2, h))
                    if len(calls) == 2:
                        raise DegenerateGroundStateError("synthetic gap rejection")
                    if len(calls) == 3:
                        raise error
                    return synthetic_solution(n, j1, j2, h, gap_tolerance=gap_tolerance)

                with patch.object(final_data, "solve_point", side_effect=solve):
                    with self.assertRaises(type(error)):
                        final_data.save_final_bank(self.protocol, output, SEAL)
                self.assertEqual(len(calls), 3)
                receipt = json.loads((output / "generation.json").read_text())
                self.assertEqual(receipt["status"], "failed")
                self.assertEqual([p["status"] for p in receipt["points"]],
                                 ["accepted", "rejected_gap", "failed"])
                self.assertIn(type(error).__name__, receipt["failure"])
                with np.load(output / "partial.npz", allow_pickle=False) as partial:
                    self.assertEqual(partial["samples"].shape, (1, 256, 8))
                    self.assertEqual(partial["point_ids"].tolist(), [receipt["points"][0]["point_id"]])
                self.assertFalse((output / "manifest.json").exists())
                self.assertFalse((output / "arrays.npz").exists())

    def test_invalid_seal_is_blocked_before_solver_or_output_creation(self):
        with patch.object(final_data, "solve_point") as solver:
            for seal in (None, "", "not-a-seal", "a" * 63, "A" * 64):
                with self.subTest(seal=seal), self.assertRaises(ValueError):
                    final_data.save_final_bank(self.protocol, self.output, seal)
        solver.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_existing_output_cannot_be_reused_or_overwritten(self):
        self.output.mkdir()
        marker = self.output / "failed-attempt.txt"
        marker.write_text("keep the old attempt")
        with patch.object(final_data, "solve_point") as solver:
            with self.assertRaises(FileExistsError):
                final_data.save_final_bank(self.protocol, self.output, SEAL)
        solver.assert_not_called()
        self.assertEqual(marker.read_text(), "keep the old attempt")

    def test_source_drift_is_rejected_before_any_final_bank_access(self):
        seal_path = self.output.with_name("synthetic-seal.json")
        seal_path.write_text(json.dumps({
            "schema": run_stage7.SEAL_SCHEMA, "status": "sealed_before_final_evaluation",
            "final_test_used": False, "final_data_generated_by_seal": False,
            "no_training_or_refitting": True, "warmup_final_test_eligible": False,
            "source_sha256": {"source.py": "old"}}))
        report_dir = self.output.with_name("source-drift-failure")
        with patch.object(run_stage7, "source_hashes", return_value={"source.py": "changed"}), \
                patch.object(final_data, "save_final_bank") as save_bank, \
                patch.object(final_data, "load_final_bank") as load_bank, \
                patch.object(final_data, "solve_point") as solver:
            with self.assertRaisesRegex(ValueError, "sealed source changed"):
                run_stage7.evaluate_final(seal_path, self.output, report_dir)
        save_bank.assert_not_called()
        load_bank.assert_not_called()
        solver.assert_not_called()
        report = json.loads((report_dir / "results.json").read_text())
        self.assertEqual(report["status"], "failed")
        self.assertIs(report["final_test_used"], False)
        self.assertIs(report["maps_refitted"], False)
        self.assertFalse(self.output.exists())

    def test_frozen_map_predictions_ignore_evaluation_targets_at_both_budgets(self):
        rng = np.random.default_rng(725)
        training_x, training_y = rng.normal(size=(9, 5)), rng.normal(size=(9, 3))
        probe = fit_ridge_probe(training_x, training_y, rng.normal(size=(3, 5)), rng.normal(size=(3, 3)))
        original_probe = copy.deepcopy(probe)
        full_features, low_features = rng.normal(size=(4, 5)), rng.normal(size=(4, 5))
        arrays = {"point_ids": np.array([f"synthetic-{i}" for i in range(4)]),
                  "targets": np.zeros((4, 3))}
        first = run_stage7.frozen_readout(probe, full_features, low_features, arrays)
        arrays["targets"] = np.full((4, 3), 20.)
        second = run_stage7.frozen_readout(probe, full_features, low_features, arrays)
        self.assertEqual(probe, original_probe)
        self.assertEqual(first["probe_sha256"], second["probe_sha256"])
        self.assertEqual(first["predictions_by_point"], second["predictions_by_point"])
        self.assertEqual(first["128_shot_final_frozen_map"]["predictions_by_point"],
                         second["128_shot_final_frozen_map"]["predictions_by_point"])
        np.testing.assert_array_equal(first["predictions_by_point"], predict_probe(probe, full_features))
        np.testing.assert_array_equal(first["128_shot_final_frozen_map"]["predictions_by_point"],
                                      predict_probe(probe, low_features))
        self.assertNotEqual(first["scores"]["final"]["rmse"], second["scores"]["final"]["rmse"])


if __name__ == "__main__":
    unittest.main()
