from __future__ import annotations

import csv
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .._runtime import write_csv_atomic
from ..sources import RawCandidate, SourceQuery
from .models import DiscoveryMode, DiscoveryOutcome, PilotDecision, PilotThresholds

# NAME_MAX on ext4, APFS, XFS and every filesystem this pipeline targets.
MAX_PATH_COMPONENT_BYTES = 255

QUERY_PROVENANCE_FIELDS = (
    "query_id",
    "topic_track",
    "concept_group",
    "query_family",
    "query_variant",
    "query_purpose",
    "platform",
    "query_semantics",
    "expected_entities",
    "safety_level",
    "query_string",
)
SEARCH_LOG_FIELDS = (
    "run_id",
    "mode",
    "observed_at_utc",
    "requested_limit",
    "preceding_delay_seconds",
    *QUERY_PROVENANCE_FIELDS,
    "source",
    "hit_count",
    "export_count",
    "raw_path",
    "status",
    "error_code",
    "error_message",
)
HIT_COUNT_PILOT_FIELDS = (
    *SEARCH_LOG_FIELDS,
    "pilot_decision",
    "decision_reason",
    "too_narrow_max",
    "too_broad_min",
)
QUERY_REVISION_FIELDS = (
    "run_id",
    *QUERY_PROVENANCE_FIELDS,
    "pilot_decision",
    "recommended_action",
    "revised_query_string",
    "revision_status",
    "revision_notes",
)


@dataclass(frozen=True)
class DiscoveryWriteResult:
    raw_path: str
    search_log_path: str
    search_log_row: Mapping[str, str]


class DiscoveryOutputStore:
    """Single-process writer for raw metadata and append-only audit CSVs."""

    def __init__(self, results_dir: Path) -> None:
        self.results_dir = results_dir

    def preflight(
        self,
        *,
        run_id: str,
        mode: DiscoveryMode,
        queries: Sequence[SourceQuery],
    ) -> None:
        existing = _read_csv_rows(self.search_log_path, SEARCH_LOG_FIELDS)
        keys = {(row["run_id"], row["mode"], row["query_id"]) for row in existing}
        duplicates = [
            query.query_id
            for query in queries
            if (run_id, mode, query.query_id) in keys
        ]
        if duplicates:
            raise ValueError(
                "search log already contains this run/mode/query identity: "
                f"{sorted(duplicates)!r}"
            )
        # Checked in every mode, before any network call. write_outcome only
        # looks at whether an outcome carries candidates, so an adapter that
        # ignores hit_count_only would otherwise reach raw_candidates_path and
        # fail there with ENAMETOOLONG -- after the requests were spent. The
        # check is pure string arithmetic, so running it in hit_count mode costs
        # nothing.
        for query in queries:
            _validate_path_component(
                f"{_slug(run_id)}__{_slug(query.query_id)}.jsonl",
                query.query_id,
                "run_id/query_id",
            )
            # The source directory segment is bounded by SOURCE_NAME_PATTERN
            # rather than checked here, because it comes from the adapter rather
            # than the query and is not known until the outcome exists.
            _validate_path_component(
                _slug(query.topic_track), query.query_id, "topic_track"
            )

        if mode == "discover":
            collisions = []
            for query in queries:
                filename = f"{_slug(run_id)}__{_slug(query.query_id)}.jsonl"
                source_root = self.results_dir / "raw" / _slug(query.topic_track)
                if any(source_root.glob(f"*/{filename}")):
                    collisions.append(query.query_id)
            if collisions:
                raise ValueError(
                    "raw candidate output already exists without a matching "
                    f"search-log identity: {sorted(collisions)!r}"
                )

    def initialize_pilot_logs(self) -> None:
        _ensure_csv(self.hit_count_pilot_path, HIT_COUNT_PILOT_FIELDS)
        _ensure_csv(self.query_revision_log_path, QUERY_REVISION_FIELDS)

    def require_importable_pilot(self, queries: Sequence[SourceQuery]) -> None:
        rows = _read_csv_rows(self.hit_count_pilot_path, HIT_COUNT_PILOT_FIELDS)
        approved = {
            tuple(row[field] for field in QUERY_PROVENANCE_FIELDS)
            for row in rows
            if row["status"] == "ok" and row["pilot_decision"] == "ok_for_import"
        }
        missing = [
            query.query_id
            for query in queries
            if tuple(
                _query_provenance(query)[field] for field in QUERY_PROVENANCE_FIELDS
            )
            not in approved
        ]
        if missing:
            raise ValueError(
                "discover-only requires an exact ok_for_import pilot record; "
                f"missing queries: {sorted(missing)!r}"
            )

    def write_outcome(
        self,
        outcome: DiscoveryOutcome,
        *,
        run_id: str,
        observed_at_utc: str,
        requested_limit: int,
        preceding_delay_seconds: float,
    ) -> DiscoveryWriteResult:
        raw_path = ""
        if outcome.candidates:
            path = self.raw_candidates_path(outcome, run_id=run_id)
            _write_raw_candidates(
                outcome.candidates,
                path,
                run_id=run_id,
                observed_at_utc=observed_at_utc,
            )
            raw_path = path.relative_to(self.results_dir).as_posix()

        row = _search_log_row(
            outcome,
            run_id=run_id,
            observed_at_utc=observed_at_utc,
            requested_limit=requested_limit,
            preceding_delay_seconds=preceding_delay_seconds,
            raw_path=raw_path,
        )
        _append_csv(row, self.search_log_path, SEARCH_LOG_FIELDS)
        return DiscoveryWriteResult(
            raw_path=raw_path,
            search_log_path=self.search_log_path.relative_to(
                self.results_dir
            ).as_posix(),
            search_log_row=row,
        )

    def write_pilot_decision(
        self,
        *,
        search_log_row: Mapping[str, str],
        query: SourceQuery,
        decision: PilotDecision,
        reason: str,
        thresholds: PilotThresholds,
    ) -> None:
        row = {field: search_log_row.get(field, "") for field in SEARCH_LOG_FIELDS}
        row.update(
            {
                "pilot_decision": decision,
                "decision_reason": reason,
                "too_narrow_max": str(thresholds.too_narrow_max),
                "too_broad_min": str(thresholds.too_broad_min),
            }
        )
        _append_csv(row, self.hit_count_pilot_path, HIT_COUNT_PILOT_FIELDS)
        if decision in {"no_hit", "too_narrow", "too_broad"}:
            _append_csv(
                _query_revision_row(
                    query,
                    run_id=search_log_row["run_id"],
                    decision=decision,
                ),
                self.query_revision_log_path,
                QUERY_REVISION_FIELDS,
            )

    def raw_candidates_path(
        self,
        outcome: DiscoveryOutcome,
        *,
        run_id: str,
    ) -> Path:
        filename = f"{_slug(run_id)}__{_slug(outcome.query.query_id)}.jsonl"
        return (
            self.results_dir
            / "raw"
            / _slug(outcome.query.topic_track)
            / _slug(outcome.source)
            / filename
        )

    @property
    def search_log_path(self) -> Path:
        return self.results_dir / "search_logs" / "search_log.csv"

    @property
    def hit_count_pilot_path(self) -> Path:
        return self.results_dir / "search_logs" / "hit_count_pilot.csv"

    @property
    def query_revision_log_path(self) -> Path:
        return self.results_dir / "search_logs" / "query_revision_log.csv"


def _search_log_row(
    outcome: DiscoveryOutcome,
    *,
    run_id: str,
    observed_at_utc: str,
    requested_limit: int,
    preceding_delay_seconds: float,
    raw_path: str,
) -> dict[str, str]:
    return {
        "run_id": run_id,
        "mode": outcome.mode,
        "observed_at_utc": observed_at_utc,
        "requested_limit": str(requested_limit),
        "preceding_delay_seconds": str(preceding_delay_seconds),
        **_query_provenance(outcome.query),
        "source": outcome.source,
        "hit_count": "" if outcome.hit_count is None else str(outcome.hit_count),
        "export_count": str(outcome.exported_count),
        "raw_path": raw_path,
        "status": outcome.status,
        "error_code": outcome.error_code,
        "error_message": outcome.error_message,
    }


def _query_revision_row(
    query: SourceQuery,
    *,
    run_id: str,
    decision: PilotDecision,
) -> dict[str, str]:
    return {
        "run_id": run_id,
        **_query_provenance(query),
        "pilot_decision": decision,
        "recommended_action": _recommended_action(decision),
        "revised_query_string": "",
        "revision_status": "pending",
        "revision_notes": "",
    }


def _query_provenance(query: SourceQuery) -> dict[str, str]:
    return {
        "query_id": query.query_id,
        "topic_track": query.topic_track,
        "concept_group": query.concept_group,
        "query_family": query.query_family,
        "query_variant": query.query_variant,
        "query_purpose": query.query_purpose,
        "platform": query.platform,
        "query_semantics": query.query_semantics,
        "expected_entities": ";".join(query.expected_entities),
        "safety_level": query.safety_level,
        "query_string": query.query_string,
    }


def _write_raw_candidates(
    candidates: tuple[RawCandidate, ...],
    path: Path,
    *,
    run_id: str,
    observed_at_utc: str,
) -> None:
    lines = []
    for index, candidate in enumerate(candidates, start=1):
        record = _candidate_record(
            candidate,
            run_id=run_id,
            observed_at_utc=observed_at_utc,
            index=index,
        )
        lines.append(json.dumps(record, ensure_ascii=False, sort_keys=True))
    _atomic_write_text(path, "\n".join(lines) + "\n", require_absent=True)


def _candidate_record(
    candidate: RawCandidate,
    *,
    run_id: str,
    observed_at_utc: str,
    index: int,
) -> dict[str, Any]:
    record = asdict(candidate)
    record["run_id"] = run_id
    record["observed_at_utc"] = observed_at_utc
    record["candidate_index"] = index
    record["authors"] = list(candidate.authors)
    record["expected_entities"] = list(candidate.expected_entities)
    record["keywords"] = list(candidate.keywords)
    return record


def _read_csv_rows(path: Path, fields: Sequence[str]) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != tuple(fields):
            raise ValueError(f"unexpected CSV schema in {path}")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"malformed CSV row in {path}")
    return rows


def _append_csv(row: Mapping[str, str], path: Path, fields: Sequence[str]) -> None:
    rows = _read_csv_rows(path, fields)
    rows.append({field: row.get(field, "") for field in fields})
    _write_csv_rows(path, fields, rows)


def _ensure_csv(path: Path, fields: Sequence[str]) -> None:
    if path.exists() and path.stat().st_size > 0:
        _read_csv_rows(path, fields)
        return
    _write_csv_rows(path, fields, ())


def _write_csv_rows(
    path: Path,
    fields: Sequence[str],
    rows: Sequence[Mapping[str, str]],
) -> None:
    write_csv_atomic(path, fields, rows, lineterminator="\n")


def _atomic_write_text(path: Path, text: str, *, require_absent: bool) -> None:
    if require_absent and path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if require_absent and path.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {path}")
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def _recommended_action(decision: PilotDecision) -> str:
    actions = {
        "no_hit": "broaden_or_replace_terms",
        "too_narrow": "broaden_terms_or_add_synonyms",
        "too_broad": "add_constraints_or_split_query",
    }
    return actions.get(decision, "manual_review")


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return slug.strip("._") or "unknown"


def _validate_path_component(component: str, query_id: str, label: str) -> None:
    """Reject names the filesystem cannot hold.

    Truncating instead would be worse than failing: two distinct query_ids
    sharing a prefix would collapse onto one output file and silently merge
    their candidates.
    """
    byte_count = len(component.encode("utf-8"))
    if byte_count > MAX_PATH_COMPONENT_BYTES:
        raise ValueError(
            f"discovery output {label} for query {query_id!r} needs "
            f"{byte_count} bytes, exceeding the {MAX_PATH_COMPONENT_BYTES}-byte "
            "filename limit; shorten the run_id or the query identifier"
        )
