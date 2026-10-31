"""Offline tests for the bounded SFM snapshot and archived-query entrypoint."""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import literature_discovery as discovery
from sfmsafelens_literature.sources import RawCandidate, SourceParseResult


class FakeAdapter:
    source = platform = "arxiv"

    def __init__(self, *, fail_export=False, no_hits=False,
                 published="2026-10-25T23:59:59Z", updated="2026-10-31T00:00:00Z"):
        self.fail_export = fail_export
        self.no_hits = no_hits
        self.published = published
        self.updated = updated

    def search(self, query, *, limit, hit_count_only):
        if self.fail_export and not hit_count_only:
            raise RuntimeError("simulated export failure")
        candidates = ()
        if not hit_count_only and not self.no_hits:
            candidates = (RawCandidate(
                source="arxiv", source_id=f"arxiv:{query.query_id}", source_type="preprint",
                title=f"Test paper {query.query_id}", source_url="https://arxiv.org/abs/2601.00001",
                topic_track=query.topic_track, query_id=query.query_id,
                query_variant=query.query_variant, query_purpose=query.query_purpose,
                platform=query.platform, expected_entities=query.expected_entities,
                safety_level=query.safety_level, arxiv_id=query.query_id,
                raw={"published": self.published, "updated": self.updated},
            ),)
        return SourceParseResult(source="arxiv", query=query,
                                 hit_count=0 if self.no_hits else 1, candidates=candidates)


class LiteratureDiscoveryTests(unittest.TestCase):
    def write_custom_plan(self, path):
        _, queries = discovery.load_queries("focused")
        plan = {"schema_version": 1, "cutoff_date": "2026-10-25", "limit_per_query": 20,
                "scope": "Offline test plan", "queries": [asdict(query) for query in queries]}
        path.write_text(json.dumps(plan), encoding="utf-8")
        return plan

    def test_custom_plan_is_dry_run_without_network_or_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            self.write_custom_plan(path)
            output = Path(directory) / "new"
            captured = io.StringIO()
            with patch.object(discovery, "build_live_adapter_factory") as factory:
                with contextlib.redirect_stdout(captured):
                    result = discovery.main(["--query-plan", str(path), "--output", str(output)])
                factory.assert_not_called()
            self.assertEqual(result, 0)
            self.assertEqual(json.loads(captured.getvalue())["query_plan"], str(path))
            self.assertFalse(output.exists())

    def test_custom_plan_run_records_source_plan_and_artifact_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            self.write_custom_plan(path)
            output = Path(directory) / "new"
            result = discovery.run_new_survey(None, output, query_plan=path,
                adapter_factory=lambda query: FakeAdapter(), sleep=lambda seconds: None)
            self.assertEqual(result["exported_records"], 3)
            self.assertEqual(result["query_plan_sha256"], discovery.sha256(path))
            self.assertEqual(discovery.read_json(output / "queries.json"), discovery.read_json(path))
            for name, expected in result["artifact_sha256"].items():
                self.assertEqual(discovery.sha256(output / name), expected)
            self.assertIn("deduplicated.jsonl", result["artifact_sha256"])

    def test_custom_plan_rejects_invalid_schema_before_network(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            valid = self.write_custom_plan(path)
            changes = [
                {"schema_version": 2}, {"schema_version": True}, {"cutoff_date": "2026-13-01"},
                {"cutoff_date": "2026-10-26"}, {"limit_per_query": 21}, {"limit_per_query": True},
                {"queries": []}, {"queries": [valid["queries"][0], valid["queries"][0]]},
                {"queries": [{**valid["queries"][0], "platform": "openalex"}]},
                {"queries": [{**valid["queries"][0], "query_id": "../unsafe"}]},
                {"queries": [{**valid["queries"][0], "expected_entities": "paper"}]},
                {"unexpected": "field"},
            ]
            for change in changes:
                with self.subTest(change=change):
                    path.write_text(json.dumps({**valid, **change}), encoding="utf-8")
                    with patch.object(discovery, "build_live_adapter_factory") as factory:
                        with self.assertRaises((ValueError, TypeError)):
                            discovery.run_new_survey(None, Path(directory) / "new", query_plan=path,
                                                     allow_network=True)
                        factory.assert_not_called()
                    self.assertFalse((Path(directory) / "new").exists())

    def test_custom_plan_cannot_override_limit_above_twenty(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            self.write_custom_plan(path)
            with self.assertRaisesRegex(ValueError, "cannot exceed 20"):
                discovery.run_new_survey(None, Path(directory) / "new", query_plan=path,
                    limit=21, adapter_factory=lambda query: FakeAdapter())

    def test_custom_and_archived_plans_are_mutually_exclusive(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            discovery.main(["--survey", "focused", "--query-plan", "anything.json"])

    def test_custom_plan_cannot_change_archive_verification(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            discovery.main(["--verify-archive", "--query-plan", "anything.json"])

    def test_default_is_dry_run_without_factory_or_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new"
            captured = io.StringIO()
            with patch.object(discovery, "build_live_adapter_factory") as factory:
                with contextlib.redirect_stdout(captured):
                    result = discovery.main(["--survey", "focused", "--output", str(output)])
                factory.assert_not_called()
            self.assertEqual(result, 0)
            self.assertEqual(json.loads(captured.getvalue())["status"], "dry_run")
            self.assertFalse(output.exists())

    def test_all_sfm_modules_resolve_inside_snapshot(self):
        paths = [Path(module.__file__).resolve() for name, module in sys.modules.items()
                 if name.startswith("sfmsafelens_literature")]
        self.assertTrue(paths)
        self.assertTrue(all(path.is_relative_to(discovery.VENDOR / "src") for path in paths))

    def test_live_run_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(discovery, "build_live_adapter_factory") as factory:
                with self.assertRaisesRegex(ValueError, "requires --allow-network"):
                    discovery.run_new_survey("focused", Path(directory) / "new")
                factory.assert_not_called()

    def test_existing_output_is_rejected_before_factory(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(discovery, "build_live_adapter_factory") as factory:
                with self.assertRaisesRegex(ValueError, "output already exists"):
                    discovery.run_new_survey("focused", Path(directory), allow_network=True)
                factory.assert_not_called()

    def test_mock_adapter_writes_pilot_and_export_records(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new"
            result = discovery.run_new_survey("focused", output,
                adapter_factory=lambda query: FakeAdapter(), sleep=lambda seconds: None)
            self.assertEqual(result["status"], "complete")
            self.assertTrue(result["offline_adapter_test"])
            self.assertEqual(result["exported_records"], 3)
            self.assertEqual(result["unique_records"], 3)
            self.assertEqual(len(list((output / "raw").rglob("*.jsonl"))), 3)
            self.assertTrue((output / "search_logs/hit_count_pilot.csv").is_file())

    def test_new_output_cannot_be_nested_in_historical_archive(self):
        output = ROOT / discovery.SURVEYS["focused"] / "must-not-create"
        with patch.object(discovery, "build_live_adapter_factory") as factory:
            with self.assertRaisesRegex(ValueError, "outside historical archives"):
                discovery.run_new_survey("focused", output, allow_network=True)
            factory.assert_not_called()
        self.assertFalse(output.exists())

    def test_export_failures_are_recorded_and_stop_at_two(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new"
            result = discovery.run_new_survey("focused", output,
                adapter_factory=lambda query: FakeAdapter(fail_export=True),
                sleep=lambda seconds: None)
            self.assertEqual(result["source_failures"], 2)
            self.assertEqual(result["processed_queries"], 2)
            self.assertTrue(result["stopped_after_two_source_failures"])
            self.assertEqual(result["status"], "completed_with_source_failures")
            self.assertTrue(all(failure["mode"] == "discover" for failure in result["failures"]))

    def test_zero_hits_are_not_source_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            result = discovery.run_new_survey("focused", Path(directory) / "new",
                adapter_factory=lambda query: FakeAdapter(no_hits=True), sleep=lambda seconds: None)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["source_failures"], 0)
            self.assertEqual(result["exported_records"], 0)

    def test_returned_publication_dates_fail_closed_and_retain_raw_evidence(self):
        for published in ("2026-10-26T00:00:00Z", None, "not-a-date",
                          "2026-02-30T12:00:00Z", "2026-10-25",
                          "2026-10-25T23:00:00-02:00"):
            with self.subTest(published=published), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "new"
                with self.assertRaisesRegex(ValueError, "publication|published"):
                    discovery.run_new_survey("focused", output,
                        adapter_factory=lambda query: FakeAdapter(published=published),
                        sleep=lambda seconds: None)
                manifest = discovery.read_json(output / "manifest.json")
                self.assertEqual(manifest["status"], "interrupted")
                self.assertEqual(manifest["error_type"], "ValueError")
                self.assertTrue(manifest["error"])
                self.assertEqual(manifest["accepted_records_before_interruption"], 0)
                self.assertNotIn("exported_records", manifest)
                self.assertFalse((output / "deduplicated.jsonl").exists())
                self.assertEqual(len(list((output / "raw").rglob("*.jsonl"))), 1)
                for name, digest in manifest["artifact_sha256"].items():
                    self.assertEqual(discovery.sha256(output / name), digest)

    def test_cutoff_uses_first_publication_in_utc_not_revision_date(self):
        with tempfile.TemporaryDirectory() as directory:
            result = discovery.run_new_survey("focused", Path(directory) / "new",
                adapter_factory=lambda query: FakeAdapter(published="2026-10-26T01:00:00+02:00"),
                sleep=lambda seconds: None)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["exported_records"], 3)

    def test_archive_verification_is_read_only(self):
        provenance = discovery.read_json(discovery.VENDOR / "provenance.json")
        before = {name: discovery.sha256(ROOT / name) for name in provenance["archive_sha256"]}
        with patch.object(discovery, "build_live_adapter_factory") as factory:
            result = discovery.verify_archive()
            factory.assert_not_called()
        after = {name: discovery.sha256(ROOT / name) for name in provenance["archive_sha256"]}
        self.assertEqual(before, after)
        self.assertEqual(result["combined_broad_refined_unique"], 249)
        self.assertEqual([run["raw"] for run in result["runs"]], [180, 80, 17])

    def test_archive_hash_detects_changed_bytes(self):
        provenance = discovery.read_json(discovery.VENDOR / "provenance.json")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(discovery.VENDOR, root / "vendor/sfm-discovery",
                            ignore=shutil.ignore_patterns("__pycache__"))
            for name in provenance["archive_sha256"]:
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / name, target)
            changed = root / "work/topic-a-feasibility-20261025/arxiv-focused/deduplicated.jsonl"
            changed.write_bytes(changed.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "archive hash mismatch"):
                discovery.verify_archive(root)


if __name__ == "__main__":
    unittest.main()
