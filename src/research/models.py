"""Shared data models and untrusted-text sanitization for scientific research retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

SOURCE_TYPES: tuple[str, ...] = ("wikipedia", "openalex")
CONTENT_KINDS: tuple[str, ...] = ("excerpt", "abstract", "metadata_only")

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def sanitize_untrusted_text(value: Any, *, max_length: int = 2000) -> str:
    """Strip HTML/control characters and normalize whitespace from external API text."""
    if not isinstance(value, str):
        return ""
    cleaned = _CONTROL_CHARS_RE.sub(" ", value)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = " ".join(cleaned.split())
    if max_length > 0 and len(cleaned) > max_length:
        clipped = cleaned[: max(1, max_length - 3)].rsplit(" ", 1)[0].strip()
        if not clipped:
            clipped = cleaned[: max(1, max_length - 3)].strip()
        return f"{clipped}..."
    return cleaned


class ResearchClientError(RuntimeError):
    """Raised when a research API client encounters an unrecoverable failure."""


@dataclass(frozen=True)
class ResearchSource:
    """Normalized scientific or background source retrieved from a public API."""

    source_id: str
    title: str
    url: str
    publisher: str
    excerpt: str
    publication_date: str
    retrieved_at: str
    source_type: str
    content_kind: str = "metadata_only"
    authors: tuple[str, ...] = ()
    doi: str = ""
    cited_by_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "title": self.title,
            "url": self.url,
            "publisher": self.publisher,
            "excerpt": self.excerpt,
            "publication_date": self.publication_date,
            "retrieved_at": self.retrieved_at,
            "source_type": self.source_type,
            "content_kind": self.content_kind,
            "authors": list(self.authors),
            "doi": self.doi,
            "cited_by_count": self.cited_by_count,
        }
