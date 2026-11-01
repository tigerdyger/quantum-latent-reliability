"""Synthetic final-bank contracts; the registered Hamiltonians are never solved."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from quantum_latent import final_data as data
from quantum_latent.physics import PointSolution, TARGET_NAMES, diagonal_observables
from quantum_latent.protocol import array_record, sha256_bytes, write_json

ROOT = Path(__file__).resolve().parents[1]
SEAL = "a" * 64


def synthetic_solution(n, j1, j2, h, *, gap_tolerance):
    probabilities = np.full(2 ** n, 1 / 2 ** n)
    return PointSolution(n, j1, j2, h, probabilities, -1., 1., 0., 0.,
                         dict(zip(TARGET_NAMES, probabilities @ diagonal_observables(n))))


class FinalDataTests(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads((ROOT / "work/stage4-frozen-v1.0/protocol-v1.0.json").read_text())
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / "final"

    def build(self):
        with patch.object(data, "solve_point", side_effect=synthetic_solution) as solver:
            arrays, manifest = data.save_final_bank(self.protocol, self.output, SEAL)
        self.assertEqual(solver.call_count, 36)
        return arrays, manifest

    def rewrite_arrays(self, arrays, manifest):
        np.savez_compressed(self.output / "arrays.npz", **arrays)
        manifest["arrays"] = {k: array_record(v) for k, v in sorted(arrays.items())}
        manifest["arrays_sha256"] = sha256_bytes((self.output / "arrays.npz").read_bytes())
        write_json(self.output / "manifest.json", manifest)

    def test_roundtrip_joint_sampling_and_exact_coordinate_identity(self):
        arrays, manifest = self.build()
        again, repeated = data.load_final_bank(self.protocol, self.output, SEAL)
        self.assertEqual(repeated, manifest)
        self.assertEqual(arrays["samples"].shape, (36, 256, 8))
        self.assertEqual(manifest["accepted_points"], 36)
        self.assertEqual(manifest["rejected_points"], [])
        self.assertEqual(arrays["point_ids"].tolist(), sorted(arrays["point_ids"].tolist()))
        for key in arrays:
            np.testing.assert_array_equal(again[key], arrays[key])
        spec = data.final_spec(self.protocol)
        for i, p in enumerate(spec["points"]):
            self.assertEqual(arrays["parameters"][i].tolist(), [-1., p["j2"], p["h"]])
            drawn = data.sample_point(arrays["probabilities"][i], 256, 2026110901, spec["point_ids"][i])
            np.testing.assert_array_equal(arrays["samples"][i], drawn)

    def test_different_seal_and_overwrite_are_rejected(self):
        self.build()
        with self.assertRaisesRegex(ValueError, "registration/seal"):
            data.load_final_bank(self.protocol, self.output, "b" * 64)
        with self.assertRaises(FileExistsError):
            data.save_final_bank(self.protocol, self.output, SEAL)

    def test_zip_write_failure_preserves_previous_partial_archive(self):
        original_save = np.savez_compressed
        saved_rows, previous = [], {}
        partial = self.output / "partial.npz"

        def save_with_fault(stream, **arrays):
            saved_rows.append(len(arrays["point_ids"]))
            if len(saved_rows) == 2:
                previous["bytes"] = partial.read_bytes()
                with np.load(partial, allow_pickle=False) as bank:
                    previous["arrays"] = {name: bank[name].copy() for name in bank.files}
                # Fail inside NumPy's actual ZIP writer after the first point was saved.
                with patch.object(zipfile._ZipWriteFile, "write",
                                  side_effect=OSError("injected ZIP write failure")):
                    return original_save(stream, **arrays)
            return original_save(stream, **arrays)

        with patch.object(data, "solve_point", side_effect=synthetic_solution) as solver, \
                patch.object(data.np, "savez_compressed", side_effect=save_with_fault), \
                self.assertRaisesRegex(OSError, "injected ZIP write failure"):
            data.save_final_bank(self.protocol, self.output, SEAL)

        self.assertEqual(saved_rows, [1, 2])
        self.assertEqual(solver.call_count, 2)
        self.assertEqual(previous["arrays"]["samples"].shape, (1, 256, 8))
        self.assertEqual(partial.read_bytes(), previous["bytes"])
        with np.load(partial, allow_pickle=False) as bank:
            self.assertEqual(set(bank.files), set(previous["arrays"]))
            for name, array in previous["arrays"].items():
                np.testing.assert_array_equal(bank[name], array)
        receipt = json.loads((self.output / "generation.json").read_text())
        self.assertEqual(receipt["status"], "failed")
        self.assertIn("injected ZIP write failure", receipt["failure"])
        self.assertFalse((self.output / "manifest.json").exists())
        self.assertFalse((self.output / "arrays.npz").exists())

    def test_wrong_measurement_stream_rejected_even_with_updated_hashes(self):
        arrays, manifest = self.build()
        arrays["samples"][0, 0, 0] ^= 1
        self.rewrite_arrays(arrays, manifest)
        with self.assertRaisesRegex(ValueError, "measurement stream"):
            data.load_final_bank(self.protocol, self.output, SEAL)

    def test_target_and_identity_mismatch_rejected_after_hash_refresh(self):
        arrays, manifest = self.build()
        original = arrays["targets"].copy()
        arrays["targets"][0, 1] += .1
        self.rewrite_arrays(arrays, manifest)
        with self.assertRaisesRegex(ValueError, "observable"):
            data.load_final_bank(self.protocol, self.output, SEAL)
        arrays["targets"] = original
        arrays["parameters"][0, 2] += .1
        self.rewrite_arrays(arrays, manifest)
        with self.assertRaisesRegex(ValueError, "parameter rows"):
            data.load_final_bank(self.protocol, self.output, SEAL)

    def test_corrupt_file_and_duplicate_registration_are_rejected(self):
        self.build()
        with (self.output / "arrays.npz").open("ab") as stream:
            stream.write(b"corruption")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            data.load_final_bank(self.protocol, self.output, SEAL)
        duplicate = copy.deepcopy(self.protocol)
        duplicate["data"]["final"]["points"][1] = duplicate["data"]["final"]["points"][0]
        with self.assertRaisesRegex(ValueError, "distinct"):
            data.final_spec(duplicate)

    def test_development_overlap_and_unfrozen_protocol_rejected_before_solving(self):
        for change in ("overlap", "unfrozen", "seed"):
            protocol = copy.deepcopy(self.protocol)
            if change == "overlap":
                protocol["data"]["final"]["points"][0] = protocol["data"]["development"]["points"][0]
            elif change == "unfrozen":
                protocol["approval_and_gates"]["protocol_frozen"] = False
            else:
                protocol["data"]["final"]["measurement_seed"] += 1
            with self.subTest(change=change), patch.object(data, "solve_point") as solver:
                with self.assertRaises(ValueError):
                    data.save_final_bank(protocol, self.output, SEAL)
                solver.assert_not_called()


if __name__ == "__main__":
    unittest.main()
