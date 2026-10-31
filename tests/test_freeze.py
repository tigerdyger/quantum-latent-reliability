"""Freeze gates, content provenance, failure retention and source drift checks."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from quantum_latent.freeze import (REQUIRED_CHECKS, SOURCE_FILES, create_freeze,
                                   source_hashes, verify_freeze)
from quantum_latent.physics import diagonal_observables
from quantum_latent.protocol import (planned_runs, save_development_banks, sha256_bytes,
                                     verify_development_banks)

ROOT = Path(__file__).resolve().parents[1]


def uniform_solution(n, j1, j2, h, **kwargs):
    probabilities = np.full(2**n, 1 / 2**n)
    targets = dict(zip(("C1", "C2", "m2"), probabilities @ diagonal_observables(n)))
    return SimpleNamespace(j2=j2, h=h, probabilities=probabilities, targets=targets,
                           energy=-1., gap=1., residual=0., norm_error=0.)


class FreezeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source-tree"
        # Isolated source fixture permits mutation tests without editing the repo.
        for name in SOURCE_FILES:
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"# isolated source fixture: {name}\n")
        patcher = patch("quantum_latent.freeze.SOURCE_ROOT", self.source)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.protocol = self.root / "draft.json"
        self.protocol.write_bytes((ROOT / "configs/stage4-draft.json").read_bytes())
        self.data = self.root / "data"
        with patch("quantum_latent.protocol.solve_point", side_effect=uniform_solution):
            verified = save_development_banks(self.protocol, self.data)
        self.acceptance = self.root / "acceptance.json"
        self.receipt = {
            "schema_version": 1, "purpose": "stage4d_development_acceptance",
            "status": "accepted", "final_test_used": False,
            "main_experiments_started": False,
            "checks": {name: True for name in REQUIRED_CHECKS},
            "protocol_sha256": sha256_bytes(self.protocol.read_bytes()),
            "dataset_id": verified["dataset_id"],
            "data_manifest_sha256": sha256_bytes((self.data / "manifest.json").read_bytes()),
            "source_sha256": source_hashes(),
        }
        self._write_receipt(self.receipt)

    def _write_receipt(self, receipt):
        self.acceptance.write_text(json.dumps(receipt))

    def _create(self, name="freeze"):
        return create_freeze(self.protocol, self.data, self.acceptance, self.root / name)

    def _assert_failed_retained(self, name):
        output = self.root / name
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "failed")
        self.assertTrue((output / "failure.json").exists())
        self.assertTrue((output / "draft.json").exists())

    def test_success_preserves_draft_history_and_snapshots_only_sources(self):
        before = self.protocol.read_bytes()
        report = self._create()
        self.assertEqual(report["status"], "verified")
        self.assertEqual(report["planned_runs"], 39)
        self.assertTrue(report["current_source_matches"])
        self.assertFalse(report["final_test_used"])
        self.assertFalse(report["main_experiments_started"])
        self.assertEqual(self.protocol.read_bytes(), before)
        self.assertEqual((self.root / "freeze/draft.json").read_bytes(), before)
        frozen = json.loads((self.root / "freeze/protocol-v1.0.json").read_text())
        draft = json.loads(before)
        self.assertEqual(frozen["version"], "1.0")
        self.assertEqual(frozen["implementation_progress"], draft["implementation_progress"])
        self.assertEqual(planned_runs(frozen), planned_runs(draft))
        self.assertEqual(verify_freeze(self.root / "freeze"), report)
        for name in SOURCE_FILES:
            self.assertEqual((self.root / "freeze/source" / name).read_bytes(),
                             (self.source / name).read_bytes())
        self.assertFalse(list((self.root / "freeze").rglob("*.npz")))
        self.assertFalse(list((self.root / "freeze").rglob("*.pt")))

    def test_existing_output_cannot_be_overwritten(self):
        self._create()
        before = (self.root / "freeze/manifest.json").read_bytes()
        with self.assertRaises(FileExistsError):
            self._create()
        self.assertEqual((self.root / "freeze/manifest.json").read_bytes(), before)

    def test_unaccepted_or_final_used_receipt_is_rejected_and_retained(self):
        for key, value in (("status", "failed"), ("final_test_used", True),
                           ("main_experiments_started", True), ("schema_version", 2)):
            changed = {**self.receipt, key: value}
            self._write_receipt(changed)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "receipt"):
                self._create(key)
            self._assert_failed_retained(key)

    def test_missing_failed_and_non_boolean_checks_block_freeze(self):
        cases = [{}, {**self.receipt["checks"], "quadrature_accepted": False},
                 {**self.receipt["checks"], "quadrature_accepted": 1},
                 {**self.receipt["checks"], "additional_check": False}]
        for index, checks in enumerate(cases):
            self._write_receipt({**self.receipt, "checks": checks})
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "checks"):
                self._create(f"checks-{index}")
            self._assert_failed_retained(f"checks-{index}")

    def test_acceptance_hash_contract_is_checked_field_by_field(self):
        for key in ("protocol_sha256", "dataset_id", "data_manifest_sha256", "source_sha256"):
            changed = copy.deepcopy(self.receipt)
            changed[key] = {} if key == "source_sha256" else "0" * 64
            self._write_receipt(changed)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self._create(key)
            self._assert_failed_retained(key)

    def test_draft_change_after_acceptance_is_rejected(self):
        draft = json.loads(self.protocol.read_text())
        draft["statistics"]["report"].append("unaccepted change")
        self.protocol.write_text(json.dumps(draft))
        with self.assertRaisesRegex(ValueError, "protocol_sha256"):
            self._create()
        self._assert_failed_retained("freeze")

    def test_data_bytes_changed_after_acceptance_are_rejected(self):
        with (self.data / "arrays.npz").open("ab") as file:
            file.write(b"changed after acceptance")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self._create()
        self._assert_failed_retained("freeze")

    def test_data_manifest_change_during_verification_is_rejected(self):
        def verify_and_change(path):
            result = verify_development_banks(path)
            manifest_path = Path(path) / "manifest.json"
            changed = json.loads(manifest_path.read_text())
            changed["extra_annotation"] = "concurrent change"
            manifest_path.write_text(json.dumps(changed))
            return result

        with patch("quantum_latent.freeze.verify_development_banks", side_effect=verify_and_change):
            with self.assertRaisesRegex(ValueError, "changed during validation"):
                self._create()
        self._assert_failed_retained("freeze")

    def test_source_changed_after_acceptance_is_rejected(self):
        (self.source / "quantum_latent/models.py").write_text("changed source")
        with self.assertRaisesRegex(ValueError, "source_sha256"):
            self._create()
        self._assert_failed_retained("freeze")

    def test_current_source_drift_invalidates_verification(self):
        self._create()
        (self.source / "quantum_latent/probes.py").write_text("changed source")
        with self.assertRaisesRegex(ValueError, "current source"):
            verify_freeze(self.root / "freeze")

    def test_missing_source_file_is_not_silently_omitted(self):
        (self.source / "tools/check_stage4d.py").unlink()
        with self.assertRaises(FileNotFoundError):
            self._create()
        self._assert_failed_retained("freeze")

    def test_postfreeze_protocol_tamper_rejected_even_if_file_digest_updated(self):
        self._create()
        path = self.root / "freeze/protocol-v1.0.json"
        frozen = json.loads(path.read_text())
        frozen["training"]["learning_rate"] = .123
        path.write_text(json.dumps(frozen))
        manifest_path = self.root / "freeze/manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files_sha256"]["protocol-v1.0.json"] = sha256_bytes(path.read_bytes())
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "accepted draft"):
            verify_freeze(self.root / "freeze")

    def test_postfreeze_inventory_tamper_rejected(self):
        self._create()
        path = self.root / "freeze/planned-runs.json"
        inventory = json.loads(path.read_text())
        inventory["runs"].pop()
        path.write_text(json.dumps(inventory))
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify_freeze(self.root / "freeze")

    def test_postwrite_verification_failure_retains_failed_bundle(self):
        with patch("quantum_latent.freeze.verify_freeze", side_effect=ValueError("injected")):
            with self.assertRaisesRegex(ValueError, "injected"):
                self._create()
        self._assert_failed_retained("freeze")
        self.assertTrue((self.root / "freeze/protocol-v1.0.json").exists())


if __name__ == "__main__":
    unittest.main()
