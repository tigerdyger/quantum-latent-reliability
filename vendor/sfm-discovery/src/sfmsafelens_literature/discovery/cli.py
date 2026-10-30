from __future__ import annotations

import argparse
import math
import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from ..sources import SourceQuery
from .io import DiscoveryOutputStore
from .models import PilotThresholds
from .network import SUPPORTED_LIVE_PLATFORMS, build_live_adapter_factory
from .runner import load_source_queries, run_discovery_queries

DEFAULT_USER_AGENT = "SFMSafeLensLiteratureMining/0.1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run metadata-only literature discovery; this command never downloads "
            "artifacts or calls an LLM."
        )
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--hit-count-only",
        action="store_true",
        help="Record hit counts, pilot decisions, and query revisions only.",
    )
    mode.add_argument(
        "--discover-only",
        action="store_true",
        help="Import candidate metadata without downloading artifacts.",
    )
    parser.add_argument(
        "--allow-network",
        action="store_true",
        help="Acknowledge that the selected arXiv/OpenAlex queries use live network I/O.",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        required=True,
        help="Generated query CSV to execute.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Output directory for raw metadata and audit logs.",
    )
    parser.add_argument("--query-id", action="append", default=[])
    parser.add_argument("--platform", action="append", default=[])
    parser.add_argument("--topic-track", action="append", default=[])
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--max-queries", type=int)
    selection.add_argument(
        "--all-matching",
        action="store_true",
        help="Run every query selected by the query, platform, and track filters.",
    )
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--too-narrow-max", type=int, default=2)
    parser.add_argument("--too-broad-min", type=int, default=10_000)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--request-delay-seconds", type=float, default=1.0)
    parser.add_argument(
        "--user-agent",
        default=os.environ.get("SFMSAFELENS_LITERATURE_USER_AGENT", DEFAULT_USER_AGENT),
    )
    parser.add_argument(
        "--openalex-api-key",
        default=os.environ.get("SFMSAFELENS_LITERATURE_OPENALEX_API_KEY", ""),
        help="OpenAlex API key; prefer the environment variable over shell history.",
    )
    parser.add_argument(
        "--allow-openalex-cost",
        action="store_true",
        help="Acknowledge that OpenAlex search requests may incur API cost.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_cli_options(parser, args)
    try:
        thresholds = PilotThresholds(
            too_narrow_max=args.too_narrow_max,
            too_broad_min=args.too_broad_min,
        )
        queries = _load_selected_queries(parser, args)
        _validate_source_access(parser, args, queries)
        if args.discover_only:
            DiscoveryOutputStore(args.results_dir).require_importable_pilot(queries)
        factory = build_live_adapter_factory(
            user_agent=args.user_agent,
            timeout=args.timeout,
            openalex_api_key=args.openalex_api_key,
        )
        records = run_discovery_queries(
            queries,
            adapter_factory=factory,
            results_dir=args.results_dir,
            run_id=args.run_id,
            mode="hit_count" if args.hit_count_only else "discover",
            limit=args.limit,
            thresholds=thresholds,
            request_delay_seconds=args.request_delay_seconds,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    statuses = Counter(record.outcome.status for record in records)
    print(
        f"queries={len(records)} ok={statuses['ok']} failed={statuses['failed']} "
        f"results_dir={args.results_dir}"
    )
    return 1 if statuses["failed"] else 0


def _validate_cli_options(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    if not args.allow_network:
        parser.error("live discovery requires explicit --allow-network")
    if not args.query_id and not args.topic_track:
        parser.error("select at least one --topic-track or --query-id")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.limit <= 0:
        parser.error("--limit must be positive")
    if not math.isfinite(args.request_delay_seconds) or args.request_delay_seconds < 0:
        parser.error("--request-delay-seconds must be non-negative")
    if not args.user_agent.strip():
        parser.error("--user-agent must not be empty")


def _load_selected_queries(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> list[SourceQuery]:
    queries = load_source_queries(
        args.queries,
        query_ids=args.query_id,
        platforms=args.platform,
        topic_tracks=args.topic_track,
        max_queries=None if args.all_matching else args.max_queries,
    )
    if not queries:
        parser.error("no queries matched the requested filters")
    return queries


def _validate_source_access(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    queries: Sequence[SourceQuery],
) -> None:
    platforms = {query.platform for query in queries}
    unsupported = sorted(platforms - SUPPORTED_LIVE_PLATFORMS)
    if unsupported:
        parser.error(
            f"live discovery is not implemented for selected platforms: {unsupported!r}"
        )
    if "openalex" not in platforms:
        return
    if not args.allow_openalex_cost:
        parser.error("OpenAlex discovery requires --allow-openalex-cost")
    if not args.openalex_api_key.strip():
        parser.error(
            "OpenAlex discovery requires --openalex-api-key or "
            "SFMSAFELENS_LITERATURE_OPENALEX_API_KEY"
        )
    if args.limit > 100:
        parser.error("OpenAlex --limit must not exceed 100")


if __name__ == "__main__":
    raise SystemExit(main())
