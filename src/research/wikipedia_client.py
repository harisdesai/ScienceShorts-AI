"""Wikipedia public Action + REST API client for background scientific context."""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from src.research.models import (
    ResearchClientError,
    ResearchSource,
    sanitize_untrusted_text,
    utc_now_iso,
)

logger = logging.getLogger(__name__)

WIKIPEDIA_SEARCH_URL = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary"
DEFAULT_WIKIPEDIA_USER_AGENT = (
    "ScienceShorts-AI/1.0 (https://localhost/scienceshorts-ai; local-research)"
)

_RETRYABLE_CODES = frozenset({429, 500, 502, 503, 504})


class WikipediaClient:
    """Retrieves background summaries from Wikipedia's documented public APIs."""

    def __init__(
        self,
        *,
        user_agent: str = DEFAULT_WIKIPEDIA_USER_AGENT,
        timeout: float = 10.0,
        max_results: int = 3,
        max_retries: int = 2,
        base_backoff_seconds: float = 0.5,
        max_backoff_seconds: float = 4.0,
        max_requests: int = 8,
        sleep_fn: Callable[[float], None] = time.sleep,
        opener: Any | None = None,
    ) -> None:
        self.user_agent = user_agent.strip() or DEFAULT_WIKIPEDIA_USER_AGENT
        self.timeout = max(1.0, float(timeout))
        self.max_results = min(max(1, int(max_results)), 5)
        self.max_retries = max(0, int(max_retries))
        self.base_backoff_seconds = max(0.0, float(base_backoff_seconds))
        self.max_backoff_seconds = max(0.0, float(max_backoff_seconds))
        self.max_requests = max(1, int(max_requests))
        self._sleep = sleep_fn
        self._opener = opener

    def _fetch_json(self, url: str, budget: list[int]) -> dict[str, Any] | None:
        retries = 0
        while True:
            if budget[0] >= self.max_requests:
                return None
            budget[0] += 1

            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": self.user_agent,
                    "Accept": "application/json",
                },
                method="GET",
            )
            try:
                open_fn = self._opener.open if self._opener is not None else urllib.request.urlopen
                with open_fn(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, dict) else None
            except urllib.error.HTTPError as exc:
                if exc.code in _RETRYABLE_CODES and retries < self.max_retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    try:
                        delay = float(retry_after) if retry_after else (self.base_backoff_seconds * (2**retries))
                    except ValueError:
                        delay = self.base_backoff_seconds * (2**retries)
                    retries += 1
                    self._sleep(min(max(0.0, delay), self.max_backoff_seconds))
                    continue
                logger.warning("Wikipedia API HTTP %s for %s", exc.code, url)
                return None
            except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
                if isinstance(exc, (OSError, TimeoutError)) and retries < self.max_retries:
                    delay = min(self.base_backoff_seconds * (2**retries), self.max_backoff_seconds)
                    retries += 1
                    self._sleep(delay)
                    continue
                logger.warning("Wikipedia API request failed: %s", exc)
                return None

    def _select_relevant_sections(
        self,
        full_extract: str,
        query_terms: set[str],
        *,
        max_length: int = 1800,
    ) -> str:
        """Select lead summary plus the most query-relevant Wikipedia article sections."""
        parts = re.split(r"(?m)^==+\s*(.+?)\s*==+\s*$", full_extract)
        lead = sanitize_untrusted_text(parts[0], max_length=700)
        if len(parts) <= 1:
            return sanitize_untrusted_text(full_extract, max_length=max_length)

        scored_sections: list[tuple[int, str]] = []
        for idx in range(1, len(parts) - 1, 2):
            heading = sanitize_untrusted_text(parts[idx], max_length=120)
            body = sanitize_untrusted_text(parts[idx + 1], max_length=700)
            if not body or heading.lower() in ("see also", "references", "external links", "further reading", "notes"):
                continue
            section_tokens = set(re.findall(r"[a-z0-9]+", f"{heading} {body}".lower()))
            overlap = len(query_terms & section_tokens)
            scored_sections.append((overlap, f"{heading}: {body}"))

        scored_sections.sort(key=lambda item: item[0], reverse=True)
        chosen = [lead] if lead else []
        for _score, text in scored_sections[:2]:
            chosen.append(text)
        return sanitize_untrusted_text(" ".join(chosen), max_length=max_length)

    def search(
        self,
        query: str,
        *,
        limit: int | None = None,
        raise_on_error: bool = False,
    ) -> list[ResearchSource]:
        """Search Wikipedia and return normalized ResearchSource excerpts including relevant sections."""
        clean_query = sanitize_untrusted_text(query, max_length=200)
        if not clean_query:
            return []

        capped_limit = min(max(1, int(limit or self.max_results)), 5)
        budget = [0]
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "list": "search",
                "srsearch": clean_query,
                "srlimit": capped_limit,
                "format": "json",
            }
        )
        search_payload = self._fetch_json(f"{WIKIPEDIA_SEARCH_URL}?{params}", budget)
        if search_payload is None:
            if raise_on_error:
                raise ResearchClientError("Wikipedia search request failed or returned invalid data.")
            return []

        hits = (search_payload.get("query") or {}).get("search")
        if not isinstance(hits, list) or not hits:
            return []

        query_terms = {t for t in re.findall(r"[a-z0-9]+", clean_query.lower()) if len(t) >= 3}
        sources: list[ResearchSource] = []
        for hit in hits[:capped_limit]:
            if not isinstance(hit, dict):
                continue
            raw_title = sanitize_untrusted_text(hit.get("title"), max_length=200)
            if not raw_title:
                continue

            encoded_title = urllib.parse.quote(raw_title.replace(" ", "_"), safe="")
            summary_payload = self._fetch_json(f"{WIKIPEDIA_SUMMARY_URL}/{encoded_title}", budget)
            if summary_payload is None:
                continue

            title = sanitize_untrusted_text(summary_payload.get("title") or raw_title, max_length=200)
            summary_extract = sanitize_untrusted_text(summary_payload.get("extract"), max_length=1500)

            # Enrich with relevant article sections via Action API extracts when budget allows.
            extract_params = urllib.parse.urlencode(
                {
                    "action": "query",
                    "prop": "extracts",
                    "explaintext": 1,
                    "exsectionformat": "wiki",
                    "titles": title,
                    "format": "json",
                }
            )
            full_payload = self._fetch_json(f"{WIKIPEDIA_SEARCH_URL}?{extract_params}", budget)
            full_extract = ""
            if isinstance(full_payload, dict):
                pages = (full_payload.get("query") or {}).get("pages")
                if isinstance(pages, dict):
                    for page_obj in pages.values():
                        if isinstance(page_obj, dict) and isinstance(page_obj.get("extract"), str):
                            full_extract = page_obj["extract"]
                            break

            excerpt = (
                self._select_relevant_sections(full_extract, query_terms)
                if full_extract.strip()
                else summary_extract
            )
            desktop_url = (
                ((summary_payload.get("content_urls") or {}).get("desktop") or {}).get("page")
                or f"https://en.wikipedia.org/wiki/{encoded_title}"
            )
            page_id = summary_payload.get("pageid") or hit.get("pageid") or encoded_title
            pub_date = sanitize_untrusted_text(
                summary_payload.get("timestamp") or hit.get("timestamp") or "",
                max_length=64,
            )

            sources.append(
                ResearchSource(
                    source_id=f"wikipedia:{page_id}",
                    title=title,
                    url=str(desktop_url),
                    publisher="Wikipedia",
                    excerpt=excerpt,
                    publication_date=pub_date,
                    retrieved_at=utc_now_iso(),
                    source_type="wikipedia",
                    content_kind="excerpt" if excerpt else "metadata_only",
                )
            )

        return sources
