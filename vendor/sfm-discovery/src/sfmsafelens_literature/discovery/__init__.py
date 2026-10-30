"""Auditable candidate discovery without artifact downloads or LLM calls."""

from .models import (
    DiscoveryOutcome,
    DiscoveryRunRecord,
    PilotThresholds,
)
from .runner import (
    classify_hit_count,
    load_source_queries,
    run_discovery_queries,
)

__all__ = [
    "DiscoveryOutcome",
    "DiscoveryRunRecord",
    "PilotThresholds",
    "classify_hit_count",
    "load_source_queries",
    "run_discovery_queries",
]
