from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Protocol
from urllib.parse import urlencode, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .._runtime import require_int
from ..sources import ArxivAdapter, OpenAlexAdapter, SourceParseResult, SourceQuery
from .runner import AdapterFactory, DiscoveryAdapter

ARXIV_API_URL = "https://export.arxiv.org/api/query"
OPENALEX_WORKS_URL = "https://api.openalex.org/works"
MAX_RESPONSE_BYTES = 20 * 1024 * 1024
SUPPORTED_LIVE_PLATFORMS = frozenset({"arxiv", "openalex"})
ALLOWED_SOURCE_HOSTS = frozenset({"api.openalex.org", "export.arxiv.org"})


class TextHttpClient(Protocol):
    def get_text(
        self,
        url: str,
        *,
        params: Mapping[str, str | int],
        headers: Mapping[str, str],
        timeout: float,
    ) -> str:
        """Fetch one bounded text response."""


class UrlLibTextClient:
    """Small standard-library HTTP client used only by explicit live CLI runs."""

    def get_text(
        self,
        url: str,
        *,
        params: Mapping[str, str | int],
        headers: Mapping[str, str],
        timeout: float,
    ) -> str:
        _validate_source_url(url)
        request = Request(f"{url}?{urlencode(params)}", headers=dict(headers))
        opener = build_opener(_SourceRedirectHandler())
        with opener.open(request, timeout=timeout) as response:  # nosec B310
            _validate_source_url(response.geturl())
            payload = response.read(MAX_RESPONSE_BYTES + 1)
            if not isinstance(payload, bytes):
                raise TypeError("source response body must be bytes")
            if len(payload) > MAX_RESPONSE_BYTES:
                raise ValueError("source response exceeds the 20 MiB safety limit")
            charset = response.headers.get_content_charset()
            if not isinstance(charset, str):
                charset = "utf-8"
        return payload.decode(charset)


class _SourceRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_source_url(newurl)
        old_host = (urlparse(req.full_url).hostname or "").casefold()
        new_host = (urlparse(newurl).hostname or "").casefold()
        if old_host != new_host:
            raise ValueError("source redirects must not cross hosts")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class ArxivDiscoveryAdapter:
    source = "arxiv"
    platform = "arxiv"

    def __init__(
        self,
        http_client: TextHttpClient,
        *,
        user_agent: str,
        timeout: float,
    ) -> None:
        self._http_client = http_client
        self._parser = ArxivAdapter()
        self._user_agent = _required_text(user_agent, "user_agent")
        self._timeout = _positive_float(timeout, "timeout")

    def search(
        self,
        query: SourceQuery,
        *,
        limit: int,
        hit_count_only: bool,
    ) -> SourceParseResult:
        _validate_request(query, platform=self.platform, limit=limit)
        text = self._http_client.get_text(
            ARXIV_API_URL,
            params={
                "search_query": query.query_string,
                "start": 0,
                "max_results": 1 if hit_count_only else limit,
            },
            headers={"User-Agent": self._user_agent},
            timeout=self._timeout,
        )
        return self._parser.parse_response(
            text,
            query,
            hit_count_only=hit_count_only,
        )


class OpenAlexDiscoveryAdapter:
    source = "openalex"
    platform = "openalex"

    def __init__(
        self,
        http_client: TextHttpClient,
        *,
        user_agent: str,
        timeout: float,
        api_key: str,
    ) -> None:
        self._http_client = http_client
        self._parser = OpenAlexAdapter()
        self._user_agent = _required_text(user_agent, "user_agent")
        self._timeout = _positive_float(timeout, "timeout")
        self._api_key = _required_text(api_key, "OpenAlex API key")

    def search(
        self,
        query: SourceQuery,
        *,
        limit: int,
        hit_count_only: bool,
    ) -> SourceParseResult:
        _validate_request(
            query,
            platform=self.platform,
            limit=limit,
            maximum_limit=100,
        )
        params: dict[str, str | int] = {
            "search": query.query_string,
            "per_page": 1 if hit_count_only else limit,
            "api_key": self._api_key,
        }
        text = self._http_client.get_text(
            OPENALEX_WORKS_URL,
            params=params,
            headers={"User-Agent": self._user_agent},
            timeout=self._timeout,
        )
        return self._parser.parse_response(
            text,
            query,
            hit_count_only=hit_count_only,
        )


def build_live_adapter_factory(
    *,
    user_agent: str,
    timeout: float,
    openalex_api_key: str = "",
    http_client: TextHttpClient | None = None,
) -> AdapterFactory:
    client = http_client or UrlLibTextClient()

    def factory(query: SourceQuery) -> DiscoveryAdapter:
        if query.platform == "arxiv":
            return ArxivDiscoveryAdapter(
                client,
                user_agent=user_agent,
                timeout=timeout,
            )
        if query.platform == "openalex":
            return OpenAlexDiscoveryAdapter(
                client,
                user_agent=user_agent,
                timeout=timeout,
                api_key=openalex_api_key,
            )
        raise ValueError(
            f"live discovery is not implemented for platform {query.platform!r}; "
            f"supported platforms are {sorted(SUPPORTED_LIVE_PLATFORMS)!r}"
        )

    return factory


def _validate_request(
    query: SourceQuery,
    *,
    platform: str,
    limit: int,
    maximum_limit: int | None = None,
) -> None:
    if query.platform != platform:
        raise ValueError(
            f"query platform {query.platform!r} does not match adapter {platform!r}"
        )
    require_int(limit, "limit", minimum=1)
    if maximum_limit is not None and limit > maximum_limit:
        raise ValueError(f"{platform} limit must not exceed {maximum_limit}")


def _required_text(value: str, label: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{label} must not be empty")
    return normalized


def _validate_source_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_SOURCE_HOSTS:
        raise ValueError(f"source URL is not allowlisted: {url!r}")


def _positive_float(value: float, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{label} must be positive")
    return float(value)
