"""OpenAlex public REST API client for peer-reviewed scientific literature."""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from src.research.models import (
    ResearchClientError,
    ResearchSource,
    sanitize_untrusted_text,
    utc_now_iso,
)

logger = logging.getLogger(__name__)

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
DEFAULT_OPENALEX_KEY_PATH = Path("credentials") / "openalex_api_key.txt"
DEFAULT_OPENALEX_USER_AGENT = "ScienceShorts-AI/1.0 (local-research)"

_RETRYABLE_CODES = frozenset({429, 500, 502, 503, 504})


def _load_optional_openalex_key(
    *,
    api_key: str | None = None,
    api_key_path: Path | str = DEFAULT_OPENALEX_KEY_PATH,
) -> str:
    if api_key and api_key.strip():
        return api_key.strip()
    key_file = Path(api_key_path)
    if key_file.exists() and key_file.is_file():
        try:
            text = key_file.read_text(encoding="utf-8").strip()
            if text:
                return text
        except OSError:
            pass
    return os.environ.get("OPENALEX_API_KEY", "").strip()


def reconstruct_abstract(inverted_index: Any, *, max_length: int = 1800) -> str:
    """Reconstruct plain-text abstract from OpenAlex abstract_inverted_index without fabrication."""
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    positioned: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        if not isinstance(word, str) or not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int) and pos >= 0:
                positioned.append((pos, word))
    if not positioned:
        return ""
    positioned.sort(key=lambda item: item[0])
    joined = " ".join(word for _, word in positioned)
    return sanitize_untrusted_text(joined, max_length=max_length)


class OpenAlexClient:
    """Retrieves peer-reviewed works and abstracts from OpenAlex's free public API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_key_path: Path | str = DEFAULT_OPENALEX_KEY_PATH,
        user_agent: str = DEFAULT_OPENALEX_USER_AGENT,
        timeout: float = 10.0,
        max_results: int = 5,
        max_retries: int = 2,
        base_backoff_seconds: float = 0.5,
        max_backoff_seconds: float = 4.0,
        max_requests: int = 4,
        sleep_fn: Callable[[float], None] = time.sleep,
        opener: Any | None = None,
    ) -> None:
        self._explicit_api_key = api_key
        self.api_key_path = Path(api_key_path)
        self.user_agent = user_agent.strip() or DEFAULT_OPENALEX_USER_AGENT
        self.timeout = max(1.0, float(timeout))
        self.max_results = min(max(1, int(max_results)), 10)
        self.max_retries = max(0, int(max_retries))
        self.base_backoff_seconds = max(0.0, float(base_backoff_seconds))
        self.max_backoff_seconds = max(0.0, float(max_backoff_seconds))
        self.max_requests = max(1, int(max_requests))
        self._sleep = sleep_fn
        self._opener = opener

    def _fetch_json(self, url: str) -> dict[str, Any] | None:
        api_key = _load_optional_openalex_key(
            api_key=self._explicit_api_key,
            api_key_path=self.api_key_path,
        )
        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        retries = 0
        attempts = 0
        while attempts < self.max_requests:
            attempts += 1
            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                open_fn = self._opener.open if self._opener is not None else urllib.request.urlopen
                with open_fn(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, dict) else None
            except urllib.error.HTTPError as exc:
                if exc.code in _RETRYABLE_CODES and retries < self.max_retries:
                    delay = min(self.base_backoff_seconds * (2**retries), self.max_backoff_seconds)
                    retries += 1
                    self._sleep(delay)
                    continue
                logger.warning("OpenAlex API HTTP %s", exc.code)
                return None
            except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
                if isinstance(exc, (OSError, TimeoutError)) and retries < self.max_retries:
                    delay = min(self.base_backoff_seconds * (2**retries), self.max_backoff_seconds)
                    retries += 1
                    self._sleep(delay)
                    continue
                logger.warning("OpenAlex API request failed: %s", exc)
                return None
        return None

    def search(
        self,
        query: str,
        *,
        limit: int | None = None,
        raise_on_error: bool = False,
    ) -> list[ResearchSource]:
        """Search OpenAlex works and return normalized ResearchSource entries."""
        clean_query = sanitize_untrusted_text(query, max_length=200)
        if not clean_query:
            return []

        capped_limit = min(max(1, int(limit or self.max_results)), 10)
        params = urllib.parse.urlencode(
            {
                "search": clean_query,
                "per-page": capped_limit,
                "select": "id,title,doi,publication_date,primary_location,authorships,abstract_inverted_index,cited_by_count",
            }
        )
        payload = self._fetch_json(f"{OPENALEX_WORKS_URL}?{params}")
        if payload is None:
            if raise_on_error:
                raise ResearchClientError("OpenAlex search request failed or returned invalid data.")
            return []

        works = payload.get("results")
        if not isinstance(works, list) or not works:
            return []

        sources: list[ResearchSource] = []
        for work in works[:capped_limit]:
            if not isinstance(work, dict):
                continue
            work_id = sanitize_untrusted_text(work.get("id"), max_length=200)
            title = sanitize_untrusted_text(work.get("title"), max_length=300)
            if not work_id or not title:
                continue

            primary_loc = work.get("primary_location") or {}
            source_obj = primary_loc.get("source") or {} if isinstance(primary_loc, dict) else {}
            publisher = sanitize_untrusted_text(
                source_obj.get("display_name") if isinstance(source_obj, dict) else "",
                max_length=200,
            ) or "OpenAlex"
            doi = sanitize_untrusted_text(work.get("doi") or "", max_length=200)
            landing_url = (
                sanitize_untrusted_text(primary_loc.get("landing_page_url"), max_length=300)
                if isinstance(primary_loc, dict)
                else ""
            )
            url = landing_url or doi or work_id
            abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
            pub_date = sanitize_untrusted_text(work.get("publication_date") or "", max_length=32)

            authors: list[str] = []
            for authorship in work.get("authorships") or []:
                if isinstance(authorship, dict):
                    author_name = sanitize_untrusted_text(
                        (authorship.get("author") or {}).get("display_name"),
                        max_length=120,
                    )
                    if author_name:
                        authors.append(author_name)

            cited = work.get("cited_by_count")
            cited_int = int(cited) if isinstance(cited, int) and not isinstance(cited, bool) else None

            sources.append(
                ResearchSource(
                    source_id=work_id,
                    title=title,
                    url=url,
                    publisher=publisher,
                    excerpt=abstract,
                    publication_date=pub_date,
                    retrieved_at=utc_now_iso(),
                    source_type="openalex",
                    content_kind="abstract" if abstract else "metadata_only",
                    authors=tuple(authors[:5]),
                    doi=doi,
                    cited_by_count=cited_int,
                )
            )

        return sources
