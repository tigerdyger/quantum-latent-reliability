from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..sources import RawCandidate, SourceParseResult, SourceQuery

DiscoveryMode = Literal["hit_count", "discover"]
OutcomeStatus = Literal["ok", "failed"]
PilotDecision = Literal[
    "no_hit",
    "too_narrow",
    "too_broad",
    "ok_for_import",
    "error",
]


@dataclass(frozen=True)
class PilotThresholds:
    """Heuristic query-triage thresholds, not inclusion criteria."""

    too_narrow_max: int = 2
    too_broad_min: int = 10_000

    def __post_init__(self) -> None:
        for field_name in ("too_narrow_max", "too_broad_min"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer")
        if self.too_narrow_max < 0:
            raise ValueError("too_narrow_max must be non-negative")
        if self.too_broad_min <= self.too_narrow_max:
            raise ValueError("too_broad_min must be greater than too_narrow_max")


@dataclass(frozen=True)
class DiscoveryOutcome:
    """One query outcome, including failures that cannot form a parse result."""

    query: SourceQuery
    source: str
    mode: DiscoveryMode
    status: OutcomeStatus
    hit_count: int | None
    candidates: tuple[RawCandidate, ...] = ()
    error_code: str = ""
    error_message: str = ""

    def __post_init__(self) -> None:
        if not self.source or self.source != self.source.strip():
            raise ValueError("discovery source must be non-empty and stripped")
        if self.mode not in {"hit_count", "discover"}:
            raise ValueError(f"unsupported discovery mode: {self.mode!r}")
        if self.status not in {"ok", "failed"}:
            raise ValueError(f"unsupported discovery status: {self.status!r}")
        if self.status == "ok":
            if self.hit_count is None:
                raise ValueError("successful discovery outcome requires hit_count")
            if self.error_code or self.error_message:
                raise ValueError("successful discovery outcome cannot contain an error")
            if self.hit_count < len(self.candidates):
                raise ValueError("hit_count cannot be smaller than exported candidates")
        else:
            if self.hit_count is not None or self.candidates:
                raise ValueError("failed discovery outcome cannot contain results")
            if not self.error_code:
                raise ValueError("failed discovery outcome requires error_code")
        if self.mode == "hit_count" and self.candidates:
            raise ValueError("hit-count outcome cannot contain candidates")

    @classmethod
    def success(
        cls,
        result: SourceParseResult,
        *,
        mode: DiscoveryMode,
    ) -> DiscoveryOutcome:
        return cls(
            query=result.query,
            source=result.source,
            mode=mode,
            status="ok",
            hit_count=result.hit_count,
            candidates=result.candidates,
        )

    @classmethod
    def failure(
        cls,
        query: SourceQuery,
        *,
        source: str,
        mode: DiscoveryMode,
        error: Exception,
    ) -> DiscoveryOutcome:
        return cls(
            query=query,
            source=source,
            mode=mode,
            status="failed",
            hit_count=None,
            error_code=_error_code(error),
            error_message=str(error),
        )

    @property
    def exported_count(self) -> int:
        return len(self.candidates)


@dataclass(frozen=True)
class DiscoveryRunRecord:
    outcome: DiscoveryOutcome
    raw_path: str
    search_log_path: str
    pilot_decision: PilotDecision | None = None


def _error_code(error: Exception) -> str:
    status_code = getattr(error, "code", None)
    if isinstance(status_code, int) and 100 <= status_code <= 599:
        return f"http_{status_code}"
    return error.__class__.__name__
