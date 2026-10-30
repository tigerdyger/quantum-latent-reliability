"""Offline adapters for literature-candidate source records."""

from .arxiv import ArxivAdapter
from .common import (
    SOURCE_TYPES,
    RawCandidate,
    SourceParseError,
    SourceParseResult,
    SourceQuery,
)
from .crossref import CrossrefAdapter
from .csv_import import CsvImportAdapter
from .openalex import OpenAlexAdapter

__all__ = [
    "ArxivAdapter",
    "CrossrefAdapter",
    "CsvImportAdapter",
    "OpenAlexAdapter",
    "RawCandidate",
    "SOURCE_TYPES",
    "SourceParseError",
    "SourceParseResult",
    "SourceQuery",
]
