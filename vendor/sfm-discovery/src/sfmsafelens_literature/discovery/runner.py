from __future__ import annotations

import csv
import math
import time
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from .._runtime import require_int, validate_run_id
from ..sources import SourceParseResult, SourceQuery
from ..sources.common import GENERATED_QUERY_FIELDS
from .io import DiscoveryOutputStore
from .models import (
    DiscoveryMode,
    DiscoveryOutcome,
    DiscoveryRunRecord,
    PilotDecision,
    PilotThresholds,
)


class DiscoveryAdapter(Protocol):
    source: str
    platform: str

    def search(
        self,
        query: SourceQuery,
        *,
        limit: int,
        hit_count_only: bool,
    ) -> SourceParseResult:
        """Run one source query and return validated source records."""


AdapterFactory = Callable[[SourceQuery], DiscoveryAdapter]
Sleep = Callable[[float], None]
ARXIV_MIN_DELAY_SECONDS = 3.0


def load_source_queries(
    path: Path,
    *,
    query_ids: Sequence[str] | None = None,
    platforms: Sequence[str] | None = None,
    topic_tracks: Sequence[str] | None = None,
    max_queries: int | None = None,
) -> list[SourceQuery]:
    if max_queries is not None:
        if isinstance(max_queries, bool) or not isinstance(max_queries, int):
            raise TypeError("max_queries must be an integer or None")
        if max_queries <= 0:
            raise ValueError("max_queries must be positive")
    allowed_ids = {value.strip() for value in query_ids or () if value.strip()}
    allowed_platforms = {
        value.strip().lower() for value in platforms or () if value.strip()
    }
    allowed_tracks = {value.strip() for value in topic_tracks or () if value.strip()}
    available_queries: list[SourceQuery] = []
    seen_ids: set[str] = set()
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = set(GENERATED_QUERY_FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"generated query CSV is missing columns: {sorted(missing)!r}"
            )
        for row_number, row in enumerate(reader, start=2):
            try:
                query = SourceQuery.from_generated_query_row(row)
            except (KeyError, ValueError) as exc:
                raise ValueError(
                    f"invalid generated query row {row_number}: {exc}"
                ) from exc
            if query.query_id in seen_ids:
                raise ValueError(
                    f"duplicate query_id in generated CSV: {query.query_id}"
                )
            seen_ids.add(query.query_id)
            available_queries.append(query)

    available_ids = {query.query_id for query in available_queries}
    missing_ids = sorted(allowed_ids - available_ids)
    if missing_ids:
        raise ValueError(f"requested query IDs were not found: {missing_ids!r}")
    available_tracks = {query.topic_track for query in available_queries}
    missing_tracks = sorted(allowed_tracks - available_tracks)
    if missing_tracks:
        raise ValueError(f"requested topic tracks were not found: {missing_tracks!r}")
    selected = [
        query
        for query in available_queries
        if (not allowed_ids or query.query_id in allowed_ids)
        and (not allowed_platforms or query.platform in allowed_platforms)
        and (not allowed_tracks or query.topic_track in allowed_tracks)
    ]
    return selected if max_queries is None else selected[:max_queries]


def run_discovery_queries(
    queries: Iterable[SourceQuery],
    *,
    adapter_factory: AdapterFactory,
    results_dir: Path,
    run_id: str,
    mode: DiscoveryMode,
    limit: int = 25,
    thresholds: PilotThresholds | None = None,
    request_delay_seconds: float = 0.0,
    sleep: Sleep = time.sleep,
) -> list[DiscoveryRunRecord]:
    selected = tuple(queries)
    _validate_run_inputs(
        selected,
        run_id=run_id,
        mode=mode,
        limit=limit,
        request_delay_seconds=request_delay_seconds,
    )
    store = DiscoveryOutputStore(results_dir)
    store.preflight(run_id=run_id, mode=mode, queries=selected)
    if mode == "hit_count":
        store.initialize_pilot_logs()

    active_thresholds = thresholds or PilotThresholds()
    records: list[DiscoveryRunRecord] = []
    previous_query: SourceQuery | None = None
    for index, query in enumerate(selected):
        preceding_delay = 0.0
        if index:
            source_minimum = (
                ARXIV_MIN_DELAY_SECONDS
                if previous_query and previous_query.platform == "arxiv"
                else 0.0
            )
            preceding_delay = max(request_delay_seconds, source_minimum)
            if preceding_delay:
                sleep(preceding_delay)
        outcome = _run_query(
            query,
            adapter_factory=adapter_factory,
            mode=mode,
            limit=limit,
        )
        write_result = store.write_outcome(
            outcome,
            run_id=run_id,
            observed_at_utc=datetime.now(timezone.utc).isoformat(),
            requested_limit=limit,
            preceding_delay_seconds=preceding_delay,
        )
        decision: PilotDecision | None = None
        if mode == "hit_count":
            decision, reason = classify_hit_count(outcome, active_thresholds)
            store.write_pilot_decision(
                search_log_row=write_result.search_log_row,
                query=query,
                decision=decision,
                reason=reason,
                thresholds=active_thresholds,
            )
        records.append(
            DiscoveryRunRecord(
                outcome=outcome,
                raw_path=write_result.raw_path,
                search_log_path=write_result.search_log_path,
                pilot_decision=decision,
            )
        )
        previous_query = query
    return records


def classify_hit_count(
    outcome: DiscoveryOutcome,
    thresholds: PilotThresholds,
) -> tuple[PilotDecision, str]:
    if outcome.status != "ok":
        return "error", f"query failed with {outcome.error_code}"
    if outcome.hit_count is None:
        return "error", "hit count is missing"
    if outcome.hit_count == 0:
        return "no_hit", "hit count is zero"
    if outcome.hit_count <= thresholds.too_narrow_max:
        return "too_narrow", f"hit count <= {thresholds.too_narrow_max}"
    if outcome.hit_count >= thresholds.too_broad_min:
        return "too_broad", f"hit count >= {thresholds.too_broad_min}"
    return "ok_for_import", "hit count is within the configured pilot thresholds"


def _run_query(
    query: SourceQuery,
    *,
    adapter_factory: AdapterFactory,
    mode: DiscoveryMode,
    limit: int,
) -> DiscoveryOutcome:
    source = query.platform
    try:
        adapter = adapter_factory(query)
        source = adapter.source
        if adapter.platform != query.platform:
            raise ValueError(
                f"adapter platform {adapter.platform!r} does not match query "
                f"platform {query.platform!r}"
            )
        result = adapter.search(
            query,
            limit=limit,
            hit_count_only=mode == "hit_count",
        )
        if result.query != query:
            raise ValueError("adapter returned a result for a different query")
        if result.source != adapter.source:
            raise ValueError("adapter source does not match parse-result source")
        return DiscoveryOutcome.success(result, mode=mode)
    except Exception as exc:  # noqa: BLE001 - each source failure must be logged.
        return DiscoveryOutcome.failure(
            query,
            source=source,
            mode=mode,
            error=exc,
        )


def _validate_run_inputs(
    queries: Sequence[SourceQuery],
    *,
    run_id: str,
    mode: DiscoveryMode,
    limit: int,
    request_delay_seconds: float,
) -> None:
    validate_run_id(run_id)
    if not queries:
        raise ValueError("at least one query must be selected")
    if mode not in {"hit_count", "discover"}:
        raise ValueError(f"unsupported discovery mode: {mode!r}")
    require_int(limit, "limit", minimum=1)
    if (
        isinstance(request_delay_seconds, bool)
        or not isinstance(request_delay_seconds, (int, float))
        or not math.isfinite(request_delay_seconds)
        or request_delay_seconds < 0
    ):
        raise ValueError("request_delay_seconds must be non-negative")
    query_ids = [query.query_id for query in queries]
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("selected queries must have unique query_id values")
