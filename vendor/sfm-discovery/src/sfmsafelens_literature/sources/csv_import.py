from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path

from .common import (
    RawCandidate,
    SourceParseError,
    SourceParseResult,
    SourceQuery,
    canonical_source_url,
    normalize_arxiv_id,
    normalize_doi,
    normalize_space,
    parse_int,
    source_id,
    split_multi_value,
)


class CsvImportAdapter:
    """Import a local CSV export into the common raw-candidate contract."""

    source = "csv_import"

    def load(
        self,
        path: Path,
        query: SourceQuery,
        *,
        source: str = "csv_import",
        source_type: str = "unknown",
        limit: int | None = None,
        hit_count_only: bool = False,
    ) -> SourceParseResult:
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            _validate_headers(reader.fieldnames, path)
            rows = list(reader)
        for row_number, row in enumerate(rows, start=2):
            if None in row or any(value is None for value in row.values()):
                raise SourceParseError(f"{path}: malformed CSV row {row_number}")

        selected = rows if limit is None else rows[:limit]
        candidates = (
            ()
            if hit_count_only
            else tuple(
                _row_to_candidate(
                    row,
                    query,
                    row_number=row_number,
                    source=source,
                    default_source_type=source_type,
                )
                for row_number, row in enumerate(selected, start=2)
            )
        )
        return SourceParseResult(
            source=source,
            query=query,
            hit_count=len(rows),
            candidates=candidates,
        )


def _validate_headers(fieldnames: Sequence[str] | None, path: Path) -> None:
    if not fieldnames:
        raise SourceParseError(f"{path}: CSV header is missing")
    normalized = [_normalize_header(name) for name in fieldnames]
    if any(not name for name in normalized):
        raise SourceParseError(f"{path}: CSV header contains an empty field")
    if len(normalized) != len(set(normalized)):
        raise SourceParseError(f"{path}: CSV headers collide after normalization")


def _row_to_candidate(
    row: Mapping[str, str],
    query: SourceQuery,
    *,
    row_number: int,
    source: str,
    default_source_type: str,
) -> RawCandidate:
    normalized = {
        _normalize_header(key): normalize_space(value) for key, value in row.items()
    }
    doi = normalize_doi(_first_field(normalized, "doi"))
    arxiv_id = normalize_arxiv_id(_first_field(normalized, "arxiv_id"))
    title = _first_field(normalized, "title", "article_title", "document_title")
    year = parse_int(_first_field(normalized, "year", "publication_year"))
    url = canonical_source_url(
        _first_field(normalized, "url", "source_url", "link"),
        doi=doi,
        arxiv_id=arxiv_id,
    )
    try:
        return RawCandidate(
            source=source,
            source_id=source_id(
                source,
                _first_field(normalized, "source_id", "id", "record_id", "eid"),
                doi=doi,
                arxiv_id=arxiv_id,
                source_url=url,
                title=title,
                year=year,
            ),
            source_type=_first_field(
                normalized, "source_type", default=default_source_type
            ),
            title=title,
            source_url=url,
            topic_track=query.topic_track,
            query_id=query.query_id,
            query_variant=query.query_variant,
            query_purpose=query.query_purpose,
            platform=query.platform,
            expected_entities=query.expected_entities,
            safety_level=query.safety_level,
            authors=split_multi_value(
                _first_field(normalized, "authors", "author_names")
            ),
            venue=_first_field(
                normalized, "venue", "journal", "source_title", "container_title"
            ),
            year=year,
            doi=doi,
            arxiv_id=arxiv_id,
            abstract=_first_field(normalized, "abstract", "description"),
            keywords=split_multi_value(
                _first_field(normalized, "keywords", "author_keywords")
            ),
            citation_count=parse_int(
                _first_field(
                    normalized, "citation_count", "cited_by_count", "times_cited"
                )
            ),
            raw=dict(row),
        )
    except ValueError as exc:
        raise SourceParseError(
            f"{source}: invalid CSV record at row {row_number}: {exc}"
        ) from exc


def _normalize_header(value: str) -> str:
    return normalize_space(value).lower().replace(" ", "_").replace("-", "_")


def _first_field(
    row: Mapping[str, str],
    *names: str,
    default: str = "",
) -> str:
    for name in names:
        if value := normalize_space(row.get(name, "")):
            return value
    return default
