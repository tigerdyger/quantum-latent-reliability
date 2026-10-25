"""Audit saved metadata; does not query the network or change source repos."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CUTOFF = "2026-10-25"


def main() -> None:
    papers: dict[str, dict] = {}
    runs = []
    later_versions = []
    for folder in sorted(ROOT.glob("arxiv-run-*")):
        manifest = json.loads((folder / "manifest.json").read_text())
        records = [json.loads(line) for line in (folder / "deduplicated.jsonl").read_text().splitlines()]
        raw_files = sorted((folder / "raw").rglob("*.jsonl"))
        raw_count = sum(len(path.read_text().splitlines()) for path in raw_files)
        assert len(records) == manifest["unique_records"]
        assert raw_count == manifest["exported_records"]
        assert manifest["source_failures"] == 0
        for entry in records:
            record = entry["record"]
            assert record["raw"]["published"][:10] <= CUTOFF
            if record["raw"]["updated"][:10] > CUTOFF:
                later_versions.append(record["source_url"])
            # arXiv IDs join versions even when DOI metadata differs between queries.
            key = record["arxiv_id"] or record["doi"] or record["title"].casefold()
            if key not in papers:
                papers[key] = {"record": record, "provenance": []}
            papers[key]["provenance"].append({"run": folder.name, "queries": entry["query_ids"]})
        runs.append({"run": folder.name, "queries": len(manifest["queries"]),
                     "exported": raw_count, "within_run_unique": len(records),
                     "source_revision": manifest["source_revision"]})
    combined = ROOT / "combined_metadata.jsonl"
    combined.write_text("".join(json.dumps(papers[key], ensure_ascii=False) + "\n" for key in sorted(papers)))
    audit = {"cutoff": CUTOFF, "runs": runs, "cross_run_unique_arxiv_records": len(papers),
             "latest_versions_after_cutoff": sorted(set(later_versions)),
             "interpretation": "Metadata discovery counts, not counts of eligible or fully read papers.",
             "script_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in sorted(ROOT.glob("*.py"))},
             "combined_metadata_sha256": hashlib.sha256(combined.read_bytes()).hexdigest()}
    (ROOT / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    for entry in [json.loads(line) for line in (ROOT / "arxiv-run-02/deduplicated.jsonl").read_text().splitlines()]:
        record = entry["record"]
        print(record["arxiv_id"], record["title"])


if __name__ == "__main__":
    main()
