"""Run explicit arXiv query plans or verify archived evidence offline."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from dataclasses import asdict, fields
from datetime import date, datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor/sfm-discovery"
sys.path.insert(0, str(VENDOR / "src"))

from sfmsafelens_literature.discovery.io import DiscoveryOutputStore
from sfmsafelens_literature.discovery.models import PilotThresholds
from sfmsafelens_literature.discovery.network import build_live_adapter_factory
from sfmsafelens_literature.discovery.runner import run_discovery_queries
from sfmsafelens_literature.sources import RawCandidate, SourceQuery

SURVEYS = {
    "broad": "work/topic-survey-20261025/arxiv-run-01",
    "refined": "work/topic-survey-20261025/arxiv-run-02",
    "focused": "work/topic-a-feasibility-20261025/arxiv-focused",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_snapshot(root: Path = ROOT) -> dict:
    vendor = root / "vendor/sfm-discovery"
    provenance = read_json(vendor / "provenance.json")
    for name, entry in provenance["files"].items():
        require(sha256(vendor / name) == entry["sha256"], f"vendor hash mismatch: {name}")
    return provenance


def load_queries(survey: str, root: Path = ROOT) -> tuple[dict, list[SourceQuery]]:
    manifest = read_json(root / SURVEYS[survey] / "manifest.json")
    return manifest, parse_queries(manifest["queries"])


def parse_queries(items: list[dict]) -> list[SourceQuery]:
    require(isinstance(items, list) and bool(items), "queries must be a non-empty list")
    queries = []
    query_fields = {field.name for field in fields(SourceQuery)}
    for item in items:
        require(isinstance(item, dict) and set(item) == query_fields,
                "each query must contain exactly the SourceQuery fields")
        require(isinstance(item["expected_entities"], list)
                and all(isinstance(value, str) for value in item["expected_entities"]),
                "expected_entities must be a list of strings")
        require(all(isinstance(value, str) for key, value in item.items()
                    if key != "expected_entities"), "query fields must be strings")
        require(re.fullmatch(r"[a-z0-9_]{1,80}", item["query_id"]) is not None,
                "query_id must use lowercase letters, digits or underscores")
        values = dict(item)
        values["expected_entities"] = tuple(values["expected_entities"])
        query = SourceQuery(**values)
        require(query.platform == "arxiv", "this entrypoint only permits arXiv queries")
        queries.append(query)
    require(len({q.query_id for q in queries}) == len(queries), "duplicate query IDs")
    return queries


def load_query_plan(path: Path) -> tuple[dict, list[SourceQuery]]:
    """Schema v1: cutoff_date, limit_per_query and full SourceQuery records."""
    plan = read_json(path)
    required = {"schema_version", "cutoff_date", "limit_per_query", "queries", "scope"}
    require(isinstance(plan, dict) and set(plan) == required,
            "query plan must contain exactly schema_version, cutoff_date, limit_per_query, queries, scope")
    require(type(plan["schema_version"]) is int and plan["schema_version"] == 1,
            "unsupported query-plan schema_version")
    cutoff = plan["cutoff_date"]
    require(isinstance(cutoff, str) and date.fromisoformat(cutoff).isoformat() == cutoff,
            "cutoff_date must be YYYY-MM-DD")
    require(type(plan["limit_per_query"]) is int and 1 <= plan["limit_per_query"] <= 20,
            "custom query-plan limit_per_query must be between 1 and 20")
    require(isinstance(plan["scope"], str) and bool(plan["scope"].strip()), "scope must be non-empty")
    queries = parse_queries(plan["queries"])
    date_filter = re.compile(r"submittedDate:\[\d{12} TO " + cutoff.replace("-", "") + r"2359\]")
    require(all(date_filter.search(query.query_string) for query in queries),
            "each custom query must include a submittedDate range ending at cutoff_date 23:59")
    return plan, queries


def deduplicate(records: list[dict]) -> list[dict]:
    unique = {}
    for record in records:
        key = record["doi"] or record["arxiv_id"] or record["title"].casefold()
        if key not in unique:
            unique[key] = {"record": record, "query_ids": []}
        unique[key]["query_ids"].append(record["query_id"])
    return list(unique.values())


def validate_publication_dates(records: list[dict], cutoff: str) -> None:
    """Check returned first-publication timestamps, not just the query filter.

    Reject the export on missing/malformed/late dates; retain its raw response
    through the caller's interrupted-run manifest instead of claiming zero hits.
    A later revision date is permitted when first publication meets the cutoff.
    """
    last_date = date.fromisoformat(cutoff)
    for record in records:
        label = f"{record['query_id']}/{record['source_id']}"
        raw = record.get("raw")
        published = raw.get("published") if isinstance(raw, dict) else None
        require(isinstance(published, str), f"missing first-publication date: {label}")
        try:
            timestamp = datetime.fromisoformat(published)
        except ValueError as exc:
            raise ValueError(f"invalid first-publication timestamp: {label}") from exc
        require(timestamp.tzinfo is not None,
                f"first-publication timestamp needs a timezone: {label}")
        require(timestamp.astimezone(timezone.utc).date() <= last_date,
                f"record first published after cutoff {cutoff}: {label}")


def verify_archive(root: Path = ROOT) -> dict:
    """Read-only integrity and count checks; never invoke the old audit writer."""
    provenance = verify_snapshot(root)
    for name, expected in provenance["archive_sha256"].items():
        require(sha256(root / name) == expected, f"archive hash mismatch: {name}")

    candidate_fields = {field.name for field in fields(RawCandidate)}
    combined = {}
    summaries = []
    for survey, relative in SURVEYS.items():
        folder = root / relative
        manifest, queries = load_queries(survey, root)
        require(manifest["source_revision"] == provenance["source_revision"],
                f"source revision mismatch: {survey}")
        for name, expected in manifest["source_sha256"].items():
            copied = root / "vendor/sfm-discovery" / name.removeprefix("packages/literature-mining/")
            require(sha256(copied) == expected, f"historical source hash mismatch: {name}")

        raw_records = []
        raw_files = list((folder / "raw").rglob("*.jsonl"))
        for query in queries:
            matches = [p for p in raw_files if p.name == f"survey-discovery__{query.query_id}.jsonl"]
            require(len(matches) <= 1, f"duplicate raw file: {query.query_id}")
            for path in matches:
                for record in read_jsonl(path):
                    require(record["query_id"] == query.query_id, "raw query ID mismatch")
                    require(record["raw"]["published"][:10] <= manifest["cutoff_date"],
                            "record was first published after the historical cutoff")
                    raw_records.append({key: record[key] for key in candidate_fields})
        require(sum(len(read_jsonl(p)) for p in raw_files) == len(raw_records),
                f"unrecognised raw records: {survey}")
        saved = read_jsonl(folder / "deduplicated.jsonl")
        require(deduplicate(raw_records) == saved, f"deduplicated content mismatch: {survey}")
        require(len(raw_records) == manifest["exported_records"], f"raw count mismatch: {survey}")
        require(len(saved) == manifest["unique_records"], f"deduplicated count mismatch: {survey}")
        with (folder / "search_logs/search_log.csv").open(newline="", encoding="utf-8") as handle:
            logs = list(csv.DictReader(handle))
        require(all(row["status"] == "ok" for row in logs) and manifest["source_failures"] == 0,
                f"historical source failures need separate review: {survey}")
        require(sum(int(row["export_count"]) for row in logs) == len(raw_records),
                f"search-log export count mismatch: {survey}")
        summaries.append({"survey": survey, "queries": len(queries), "raw": len(raw_records),
                          "unique": len(saved), "source_failures": 0})
        if survey != "focused":
            for item in saved:
                record = item["record"]
                key = record["arxiv_id"] or record["doi"] or record["title"].casefold()
                combined.setdefault(key, {"record": record, "provenance": []})
                combined[key]["provenance"].append({"run": folder.name, "queries": item["query_ids"]})

    survey_root = root / "work/topic-survey-20261025"
    audit = read_json(survey_root / "audit.json")
    combined_path = survey_root / "combined_metadata.jsonl"
    require([combined[key] for key in sorted(combined)] == read_jsonl(combined_path),
            "combined metadata differs from reconstructed cross-run deduplication")
    require(len(combined) == audit["cross_run_unique_arxiv_records"], "combined count mismatch")
    require(sha256(combined_path) == audit["combined_metadata_sha256"], "combined historical hash mismatch")
    for name, expected in audit["script_sha256"].items():
        require(sha256(survey_root / name) == expected, f"historical script hash mismatch: {name}")
    return {"status": "verified", "source_revision": provenance["source_revision"],
            "runs": summaries, "combined_broad_refined_unique": len(combined),
            "archive_files_checked": len(provenance["archive_sha256"]),
            "scope": "Saved metadata integrity only; no network, exhaustive-search or paper-quality claim."}


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_new_survey(survey: str | None, output: Path, *, limit: int | None = None,
                   query_plan: Path | None = None,
                   allow_network: bool = False, adapter_factory=None,
                   sleep=time.sleep, root: Path = ROOT) -> dict:
    """Adapters may be injected for offline tests; real HTTP requires opt-in."""
    require(allow_network or adapter_factory is not None, "live discovery requires --allow-network")
    output = Path(output)
    require(not output.exists() and not output.is_symlink(), "output already exists; choose a new directory")
    protected = [root / relative for relative in SURVEYS.values()]
    protected.append(root / "vendor/sfm-discovery")
    require(not any(output.resolve().is_relative_to(path.resolve()) for path in protected),
            "output must be outside historical archives and the source snapshot")
    provenance = verify_snapshot(root)
    require(query_plan is None or survey is None, "choose either survey or query_plan")
    old_manifest, queries = (load_query_plan(query_plan) if query_plan is not None
                             else load_queries(survey or "focused", root))
    limit = old_manifest["limit_per_query"] if limit is None else limit
    require(isinstance(limit, int) and not isinstance(limit, bool) and limit > 0, "limit must be positive")
    require(query_plan is None or limit <= 20, "custom query-plan limit cannot exceed 20")
    factory = adapter_factory or build_live_adapter_factory(
        user_agent="QuantumLatentLiteratureSurvey/0.1 (metadata-only)", timeout=15)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "cutoff_date": old_manifest["cutoff_date"], "limit_per_query": limit,
        "source_repo": provenance["source_repo"], "source_revision": provenance["source_revision"],
        "vendor_provenance_sha256": sha256(root / "vendor/sfm-discovery/provenance.json"),
        "source_sha256": {name: entry["sha256"] for name, entry in provenance["files"].items()},
        "entrypoint_sha256": sha256(Path(__file__)), "queries": [asdict(q) for q in queries],
        "scope": "New arXiv metadata run; top relevance results, not exhaustive. No full texts or model data.",
        "offline_adapter_test": adapter_factory is not None,
    }
    if query_plan is not None:
        manifest.update(query_plan=str(query_plan), query_plan_sha256=sha256(query_plan),
                        query_plan_scope=old_manifest["scope"])
        write_json(output / "queries.json", old_manifest)
    else:
        archive = root / SURVEYS[survey or "focused"] / "manifest.json"
        manifest.update(query_archive=SURVEYS[survey or "focused"], query_archive_sha256=sha256(archive))
    write_json(output / "manifest.json", manifest)
    candidates = []
    failures = []
    processed = 0
    try:
        for index, query in enumerate(queries):
            if index:
                sleep(3)
            pilot = run_discovery_queries([query], adapter_factory=factory, results_dir=output,
                run_id="survey-pilot", mode="hit_count", limit=1,
                thresholds=PilotThresholds(too_narrow_max=0, too_broad_min=10000))[0]
            processed += 1
            if pilot.outcome.status != "ok":
                failures.append({"query_id": query.query_id, "mode": "hit_count"})
            elif pilot.pilot_decision == "ok_for_import":
                sleep(3)
                DiscoveryOutputStore(output).require_importable_pilot([query])
                result = run_discovery_queries([query], adapter_factory=factory, results_dir=output,
                    run_id="survey-discovery", mode="discover", limit=limit)[0]
                if result.outcome.status != "ok":
                    failures.append({"query_id": query.query_id, "mode": "discover"})
                else:
                    returned = [asdict(record) for record in result.outcome.candidates]
                    validate_publication_dates(returned, old_manifest["cutoff_date"])
                    candidates.extend(returned)
            if len(failures) >= 2:
                break
        unique = deduplicate(candidates)
        (output / "deduplicated.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in unique), encoding="utf-8")
        manifest.update(status="complete" if not failures else "completed_with_source_failures",
                        completed_at_utc=datetime.now(timezone.utc).isoformat(),
                        exported_records=len(candidates), unique_records=len(unique),
                        source_failures=len(failures), failures=failures,
                        processed_queries=processed, stopped_after_two_source_failures=len(failures) >= 2)
        manifest["artifact_sha256"] = {str(path.relative_to(output)): sha256(path)
            for path in sorted(output.rglob("*")) if path.is_file() and path.name != "manifest.json"}
    except BaseException as exc:
        manifest.update(status="interrupted", error_type=type(exc).__name__, error=str(exc),
                        accepted_records_before_interruption=len(candidates),
                        processed_queries=processed, source_failures=len(failures), failures=failures)
        manifest["artifact_sha256"] = {str(path.relative_to(output)): sha256(path)
            for path in sorted(output.rglob("*")) if path.is_file() and path.name != "manifest.json"}
        write_json(output / "manifest.json", manifest)
        raise
    write_json(output / "manifest.json", manifest)
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    plans = parser.add_mutually_exclusive_group()
    plans.add_argument("--survey", choices=tuple(SURVEYS))
    plans.add_argument("--query-plan", type=Path, help="schema-v1 JSON with full SourceQuery records")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--verify-archive", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.verify_archive:
            require(not args.allow_network and args.output is None and args.limit is None,
                    "archive verification cannot be combined with execution options")
            require(args.query_plan is None, "archive verification cannot use a custom query plan")
            result = verify_archive()
        elif args.allow_network:
            require(args.output is not None, "--allow-network requires a new --output directory")
            result = run_new_survey(args.survey, args.output, limit=args.limit,
                                    query_plan=args.query_plan, allow_network=True)
        else:
            provenance = verify_snapshot()
            manifest, queries = (load_query_plan(args.query_plan) if args.query_plan is not None
                                 else load_queries(args.survey or "focused"))
            if args.output is not None:
                require(not args.output.exists() and not args.output.is_symlink(), "output already exists")
            limit = manifest["limit_per_query"] if args.limit is None else args.limit
            require(limit > 0, "limit must be positive")
            require(args.query_plan is None or limit <= 20, "custom query-plan limit cannot exceed 20")
            result = {"status": "dry_run", "network": False, "writes": False,
                      "survey": None if args.query_plan else (args.survey or "focused"),
                      "query_plan": str(args.query_plan) if args.query_plan else None,
                      "source_revision": provenance["source_revision"],
                      "limit_per_query": limit, "output": str(args.output) if args.output else None,
                      "queries": [asdict(query) for query in queries]}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if result.get("source_failures", 0) else 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
