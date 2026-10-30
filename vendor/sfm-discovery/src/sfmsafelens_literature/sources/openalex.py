from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlparse

from .common import (
    RawCandidate,
    SourceParseError,
    SourceParseResult,
    SourceQuery,
    canonical_source_url,
    first_text,
    load_json_object,
    normalize_arxiv_id,
    normalize_doi,
    normalize_space,
    parse_int,
    required_nonnegative_int,
    source_id,
)


class OpenAlexAdapter:
    """Parse an OpenAlex works response without performing network I/O."""

    source = "openalex"

    def parse_response(
        self,
        text: str,
        query: SourceQuery,
        *,
        hit_count_only: bool = False,
    ) -> SourceParseResult:
        payload = load_json_object(text, source=self.source)
        if "meta" not in payload or "results" not in payload:
            raise SourceParseError(
                "openalex: expected a list response with meta and results"
            )
        meta = payload["meta"]
        if not isinstance(meta, Mapping):
            raise SourceParseError("openalex: meta must be an object")
        raw_results = payload["results"]
        if not isinstance(raw_results, list) or not all(
            isinstance(item, Mapping) for item in raw_results
        ):
            raise SourceParseError("openalex: results must be a list of objects")
        results = () if hit_count_only else raw_results
        candidates = _parse_works(results, query)
        hit_count = required_nonnegative_int(
            meta.get("count"), label="openalex: meta.count"
        )
        return SourceParseResult(
            source=self.source,
            query=query,
            hit_count=hit_count,
            candidates=candidates,
        )


def _parse_works(
    works: Sequence[Mapping[str, Any]], query: SourceQuery
) -> tuple[RawCandidate, ...]:
    candidates: list[RawCandidate] = []
    for index, work in enumerate(works, start=1):
        try:
            candidates.append(_work_to_candidate(work, query))
        except (TypeError, ValueError) as exc:
            raise SourceParseError(f"openalex: invalid work {index}: {exc}") from exc
    return tuple(candidates)


def _work_to_candidate(work: Mapping[str, Any], query: SourceQuery) -> RawCandidate:
    ids = work.get("ids") or {}
    if not isinstance(ids, Mapping):
        raise SourceParseError("openalex: work ids must be an object")
    doi = normalize_doi(ids.get("doi") or work.get("doi"))
    arxiv_id = _arxiv_id_from_locations(work)
    openalex_url = first_text(work.get("id") or ids.get("openalex"))
    openalex_id = openalex_url.rstrip("/").split("/")[-1]
    title = first_text(work.get("display_name") or work.get("title"))
    year = parse_int(work.get("publication_year"))
    url = canonical_source_url(
        _landing_page_url(work) or first_text(ids.get("doi")) or openalex_url,
        doi=doi,
        arxiv_id=arxiv_id,
    )
    return RawCandidate(
        source="openalex",
        source_id=source_id(
            "openalex",
            openalex_id,
            doi=doi,
            arxiv_id=arxiv_id,
            source_url=url,
            title=title,
            year=year,
        ),
        source_type=_source_type(work),
        title=title,
        source_url=url,
        topic_track=query.topic_track,
        query_id=query.query_id,
        query_variant=query.query_variant,
        query_purpose=query.query_purpose,
        platform=query.platform,
        expected_entities=query.expected_entities,
        safety_level=query.safety_level,
        authors=_authors(work),
        venue=_source_display_name(work),
        year=year,
        doi=doi,
        arxiv_id=arxiv_id,
        abstract=_abstract_from_inverted_index(work.get("abstract_inverted_index")),
        keywords=_keywords(work),
        citation_count=parse_int(work.get("cited_by_count")),
        raw=work,
    )


def _landing_page_url(work: Mapping[str, Any]) -> str:
    primary = work.get("primary_location") or {}
    if not isinstance(primary, Mapping):
        return ""
    return first_text(primary.get("landing_page_url"))


def _arxiv_id_from_locations(work: Mapping[str, Any]) -> str:
    locations: list[Mapping[str, Any]] = []
    for field in ("primary_location", "best_oa_location"):
        value = work.get(field)
        if isinstance(value, Mapping):
            locations.append(value)
    extra_locations = work.get("locations") or []
    if isinstance(extra_locations, list):
        locations.extend(
            location for location in extra_locations if isinstance(location, Mapping)
        )

    for location in locations:
        for field in ("landing_page_url", "pdf_url"):
            value = first_text(location.get(field))
            parsed = urlparse(value)
            hostname = parsed.hostname.casefold() if parsed.hostname else ""
            if hostname == "arxiv.org" or hostname.endswith(".arxiv.org"):
                return normalize_arxiv_id(value)
    return ""


def _source_type(work: Mapping[str, Any]) -> str:
    work_type = normalize_space(work.get("type")).casefold()
    if work_type == "preprint":
        return "preprint"
    if work_type in {
        "article",
        "book",
        "book-chapter",
        "dissertation",
        "report",
        "review",
        "standard",
    }:
        return "paper"
    return "unknown"


def _authors(work: Mapping[str, Any]) -> tuple[str, ...]:
    authorships = work.get("authorships") or []
    if not isinstance(authorships, list):
        return ()
    names: list[str] = []
    for item in authorships:
        if not isinstance(item, Mapping):
            continue
        author = item.get("author") or {}
        if isinstance(author, Mapping):
            name = normalize_space(author.get("display_name", ""))
            if name:
                names.append(name)
    return tuple(names)


def _source_display_name(work: Mapping[str, Any]) -> str:
    primary = work.get("primary_location") or {}
    if isinstance(primary, Mapping):
        source = primary.get("source") or {}
        if isinstance(source, Mapping) and source.get("display_name"):
            return normalize_space(source["display_name"])
    host = work.get("host_venue") or {}
    return (
        normalize_space(host.get("display_name", ""))
        if isinstance(host, Mapping)
        else ""
    )


def _abstract_from_inverted_index(value: object) -> str:
    if not isinstance(value, Mapping):
        return ""
    positioned: list[tuple[int, str]] = []
    for word, positions in value.items():
        if not isinstance(positions, list):
            continue
        for position in positions:
            parsed = parse_int(position)
            if parsed is not None and parsed >= 0:
                positioned.append((parsed, str(word)))
    return " ".join(word for _, word in sorted(positioned))


def _keywords(work: Mapping[str, Any]) -> tuple[str, ...]:
    values: list[str] = []
    for field in ("keywords", "topics"):
        entries = work.get(field) or []
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if isinstance(entry, Mapping):
                label = normalize_space(
                    entry.get("display_name") or entry.get("keyword")
                )
                if label and label not in values:
                    values.append(label)
    return tuple(values)
