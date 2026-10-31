"""Point isolation, independent measurement banks and publication-safe run plans."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from quantum_latent.physics import DegenerateGroundStateError, diagonal_observables
from quantum_latent.protocol import (build_development_banks, development_spec,
                                     planned_runs, save_development_banks,
                                     verify_development_banks)
from quantum_latent.training import training_snapshots

ROOT = Path(__file__).resolve().parents[1]


def uniform_solution(n, j1, j2, h, **kwargs):
    probabilities = np.full(2**n, 1 / 2**n)
    targets = dict(zip(("C1", "C2", "m2"), probabilities @ diagonal_observables(n)))
    return SimpleNamespace(j2=j2, h=h, probabilities=probabilities, targets=targets,
                           energy=-1., gap=1., residual=0., norm_error=0.)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads((ROOT / "configs/stage4-draft.json").read_text())
        self.small = copy.deepcopy(self.protocol)
        for key in ("vae_training_bank", "independent_readout_bank"):
            self.small["data"]["development"][key]["shots_per_point"] = 8

    def test_registered_partition_is_grouped_corners_and_exhaustive(self):
        spec = development_spec(self.protocol)
        self.assertEqual([len(spec["splits"][name]) for name in
                          ("train", "validation", "development_holdout")], [35, 7, 7])
        groups = [set(values) for values in spec["splits"].values()]
        self.assertEqual(set.union(*groups), set(spec["point_ids"]))
        self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))
        self.assertTrue(set(self.protocol["data"]["development"]["fixed_training_anchor_ids"])
                        <= groups[0])

    def test_reordering_coordinates_leaves_canonical_spec_identical(self):
        changed = copy.deepcopy(self.protocol)
        changed["data"]["development"]["points"].reverse()
        changed["data"]["development"]["point_ids"].reverse()
        self.assertEqual(development_spec(changed), development_spec(self.protocol))

    def test_final_block_is_not_accessed_and_never_solved(self):
        self.small["data"]["final"] = None  # No final coordinates are required.
        with patch("quantum_latent.protocol.solve_point", side_effect=uniform_solution) as solve:
            arrays, _ = build_development_banks(self.small)
        self.assertEqual(solve.call_count, 49)
        called = {(call.args[2], call.args[3]) for call in solve.call_args_list}
        expected = {(p["j2"], p["h"]) for p in self.small["data"]["development"]["points"]}
        self.assertEqual(called, expected)
        self.assertEqual(arrays["samples"].shape, (49, 8, 8))

    def test_independent_readout_stream_and_training_inputs(self):
        changed = copy.deepcopy(self.small)
        changed["data"]["development"]["independent_readout_bank"]["measurement_seed"] += 100
        with patch("quantum_latent.protocol.solve_point", side_effect=uniform_solution):
            original, _ = build_development_banks(self.small)
            modified, _ = build_development_banks(changed)
        for key in original:
            if key != "readout_samples":
                np.testing.assert_array_equal(original[key], modified[key])
        self.assertFalse(np.array_equal(original["readout_samples"], modified["readout_samples"]))
        self.assertFalse(np.array_equal(original["samples"], original["readout_samples"]))
        expected = training_snapshots(original).numpy()
        modified["targets"][:] = 999
        modified["parameters"][:] = 999
        modified["probabilities"][:] = np.nan
        np.testing.assert_array_equal(expected, training_snapshots(modified).numpy())

    def test_extra_shots_do_not_change_point_split_or_existing_measurements(self):
        changed = copy.deepcopy(self.small)
        changed["data"]["development"]["vae_training_bank"]["shots_per_point"] = 9
        with patch("quantum_latent.protocol.solve_point", side_effect=uniform_solution):
            a, _ = build_development_banks(self.small)
            b, _ = build_development_banks(changed)
        np.testing.assert_array_equal(a["samples"], b["samples"][:, :8])
        for split in ("train", "validation", "development_holdout"):
            np.testing.assert_array_equal(a[split + "_indices"], b[split + "_indices"])

    def test_rejects_split_drift_final_coordinate_and_shared_seeds(self):
        for change in ("split", "final", "seed", "approval"):
            p = copy.deepcopy(self.protocol)
            if change == "split":
                p["data"]["development"]["splits"]["train"][0] = p["data"]["development"]["splits"]["validation"][0]
            elif change == "final":
                p["data"]["development"]["points"][0] = p["data"]["final"]["points"][0]
            elif change == "seed":
                p["data"]["development"]["independent_readout_bank"]["measurement_seed"] = p["data"]["development"]["vae_training_bank"]["measurement_seed"]
            else:
                p["approval_and_gates"]["design_approved"] = False
            with self.subTest(change=change), self.assertRaises(ValueError):
                development_spec(p)

    def test_save_verify_tampering_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "dataset"
            config = Path(tmp) / "design.json"
            config.write_text(json.dumps(self.small))
            with patch("quantum_latent.protocol.solve_point", side_effect=uniform_solution):
                saved = save_development_banks(config, folder)
            self.assertEqual(saved["status"], "verified")
            self.assertFalse(saved["final_test_created"])
            self.assertEqual(verify_development_banks(folder), saved)
            before = (folder / "manifest.json").read_bytes()
            with self.assertRaises(FileExistsError):
                save_development_banks(config, folder)
            self.assertEqual(before, (folder / "manifest.json").read_bytes())
            with (folder / "arrays.npz").open("ab") as file:
                file.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_development_banks(folder)

    def test_gap_failure_retains_attempt_and_no_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "failed"
            config = Path(tmp) / "design.json"; config.write_text(json.dumps(self.small))
            with patch("quantum_latent.protocol.solve_point", side_effect=DegenerateGroundStateError("gap rejected")) as solve:
                with self.assertRaises(DegenerateGroundStateError):
                    save_development_banks(config, folder)
            manifest = json.loads((folder / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "failed")
            self.assertEqual(solve.call_count, 1)
            self.assertEqual(len(manifest["progress"]), 1)
            self.assertTrue((folder / "failure.json").exists())

    def test_post_save_validation_failure_not_marked_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "design.json"; config.write_text(json.dumps(self.small))
            folder = Path(tmp) / "failed"
            with patch("quantum_latent.protocol.solve_point", side_effect=uniform_solution), patch(
                    "quantum_latent.protocol.verify_development_banks", side_effect=ValueError("injected")):
                with self.assertRaisesRegex(ValueError, "injected"):
                    save_development_banks(config, folder)
            self.assertEqual(json.loads((folder / "manifest.json").read_text())["status"], "failed")
            self.assertTrue((folder / "arrays.npz").exists())

    def test_run_inventory_pairing_and_shared_full_prefix(self):
        runs = planned_runs(self.protocol)
        self.assertEqual(len(runs), 39)
        core = [r for r in runs if r["variant"] == "core"]
        self.assertEqual(len(core), 30)
        self.assertEqual(len([r for r in core if r["model_id"] == "full_w32"]), 5)
        for seed in self.protocol["training"]["training_seed_ids"]:
            paired = [r for r in core if r["seeds"]["initialization"] == seed]
            self.assertEqual(len(paired), 6)
            self.assertTrue(all(r["seeds"] == paired[0]["seeds"] for r in paired))
        self.assertTrue(all(not r["final_test_eligible"] for r in runs if r["variant"] == "warmup"))

    def test_run_inventory_rejects_unimplemented_rng_and_missing_checkpoint(self):
        changes = [lambda t: t["rng"].update(posterior_noise="training_seed_id + 9000"),
                   lambda t: t.update(monitor_checkpoints=[50, 100, 400]),
                   lambda t: t.update(monitor_checkpoints=[400, 200, 100, 50]),
                   lambda t: t.update(primary_checkpoint_epoch=500),
                   lambda t: t.update(learning_rate=float("nan"))]
        for change in changes:
            protocol = copy.deepcopy(self.protocol)
            change(protocol["training"])
            with self.subTest(change=change), self.assertRaises(ValueError):
                planned_runs(protocol)


if __name__ == "__main__":
    unittest.main()
