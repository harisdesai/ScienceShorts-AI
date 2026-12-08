"""YouTube Shorts metadata generation from approved scripts and verified facts."""

from __future__ import annotations

import gc
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from src.llm.gemini_client import GeminiClient, GeminiError
from src.llm.ollama_client import OllamaClient, OllamaError

PREFERRED_TITLE_LENGTH = 70
MAX_TITLE_LENGTH = 100
MAX_DESCRIPTION_LENGTH = 5000
MAX_TAGS_TOTAL_CHARS = 500
MAX_HASHTAGS = 6

_HYPOTHETICAL_MARKERS = ("what if", "imagine", "hypothetical", "suppose", "if earth", "if the sun")

_METADATA_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "description": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "hashtags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["title", "description", "tags", "hashtags"],
}


class YouTubeMetadataError(ValueError):
    """Raised when script inputs or YouTube metadata fields are invalid."""


@dataclass(frozen=True)
class YouTubeMetadata:
    """Validated structured metadata for a YouTube Short."""

    title: str
    description: str
    tags: tuple[str, ...]
    hashtags: tuple[str, ...]
    used_fallback: bool = False
    engine: str = ""
    model: str = ""
    token_usage: dict[str, int] | None = None
    duration_seconds: float = 0.0
    fallback_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        usage = self.token_usage or {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        return {
            "title": self.title,
            "description": self.description,
            "tags": list(self.tags),
            "hashtags": list(self.hashtags),
            "used_fallback": self.used_fallback,
            "generation_metadata": {
                "engine": self.engine,
                "model": self.model,
                "token_usage": dict(usage),
                "duration_seconds": self.duration_seconds,
                "fallback_used": self.used_fallback,
                "fallback_reason": self.fallback_reason,
            },
        }


def _truncate_clean(text: str, limit: int) -> str:
    clean = " ".join(text.strip().split())
    if len(clean) <= limit:
        return clean
    clipped = clean[: max(1, limit - 3)].rsplit(" ", 1)[0].strip()
    if not clipped:
        clipped = clean[: max(1, limit - 3)].strip()
    return f"{clipped}..."


def _normalize_hashtags(raw_hashtags: Sequence[str], *, topic_hints: Sequence[str] = ()) -> tuple[str, ...]:
    cleaned: list[str] = ["#Shorts"]
    seen: set[str] = {"#shorts"}

    for item in list(raw_hashtags) + list(topic_hints):
        token = re.sub(r"[^A-Za-z0-9_]", "", str(item).lstrip("#").strip())
        if not token:
            continue
        tag = f"#{token}"
        if tag.lower() in seen:
            continue
        seen.add(tag.lower())
        cleaned.append(tag)
        if len(cleaned) >= MAX_HASHTAGS:
            break

    return tuple(cleaned)


def _normalize_tags(raw_tags: Sequence[str]) -> tuple[str, ...]:
    cleaned: list[str] = []
    seen: set[str] = set()
    total_chars = 0

    for raw in raw_tags:
        tag = " ".join(str(raw).lstrip("#").strip().split())
        if not tag or tag.lower() in seen:
            continue
        if total_chars + len(tag) > MAX_TAGS_TOTAL_CHARS:
            continue
        seen.add(tag.lower())
        cleaned.append(tag)
        total_chars += len(tag)

    return tuple(cleaned)


def _format_attributions_block(attributions: Sequence[dict[str, Any]]) -> str:
    lines: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for item in attributions:
        if not isinstance(item, dict):
            continue
        credit = str(item.get("attribution") or item.get("credit") or "").strip()
        license_name = str(item.get("license") or "").strip()
        source_url = str(item.get("source_url") or "").strip()
        if not (credit or license_name or source_url):
            continue
        key = (credit, license_name, source_url)
        if key in seen:
            continue
        seen.add(key)
        parts = [p for p in (credit, license_name, source_url) if p]
        lines.append(f"- {' | '.join(parts)}")
    if not lines:
        return ""
    return "Visual Credits & Licenses:\n" + "\n".join(lines)


def _is_hypothetical(script_data: dict[str, Any], narrations: list[str]) -> bool:
    combined = " ".join(
        [str(script_data.get("title") or ""), str(script_data.get("hook") or ""), *narrations]
    ).lower()
    return any(marker in combined for marker in _HYPOTHETICAL_MARKERS)


def _build_final_description(
    base_description: str,
    *,
    hashtags: tuple[str, ...],
    attributions: Sequence[dict[str, Any]],
    hypothetical: bool,
) -> str:
    sections: list[str] = [base_description.strip()]

    if hypothetical and "hypothetical" not in base_description.lower():
        sections.append(
            "Note: This video explores a hypothetical scenario grounded in verified scientific principles."
        )

    attr_block = _format_attributions_block(attributions)
    if attr_block:
        sections.append(attr_block)

    hashtag_line = " ".join(hashtags)
    if hashtag_line and "#shorts" not in base_description.lower():
        sections.append(hashtag_line)

    combined = "\n\n".join(part for part in sections if part)
    if len(combined) <= MAX_DESCRIPTION_LENGTH:
        return combined

    # Preserve attributions and hashtags while trimming the body if needed.
    if attr_block and len(attr_block) > MAX_DESCRIPTION_LENGTH:
        raise YouTubeMetadataError(
            f"Mandatory visual attribution exceeds YouTube's {MAX_DESCRIPTION_LENGTH}-character description limit."
        )
    tail_parts = [p for p in (attr_block, hashtag_line) if p]
    tail = "\n\n".join(tail_parts)
    available = MAX_DESCRIPTION_LENGTH - len(tail) - (2 if tail else 0)
    if available <= 0:
        raise YouTubeMetadataError(
            f"Mandatory visual attribution and hashtags exceed YouTube's {MAX_DESCRIPTION_LENGTH}-character description limit."
        )
    trimmed_body = _truncate_clean(base_description, available)
    return f"{trimmed_body}\n\n{tail}".strip() if tail else trimmed_body


def validate_youtube_metadata(
    *,
    title: str,
    description: str,
    tags: Sequence[str],
    hashtags: Sequence[str] = ("#Shorts",),
    used_fallback: bool = False,
    engine: str = "",
    model: str = "",
    token_usage: dict[str, int] | None = None,
    duration_seconds: float = 0.0,
    fallback_reason: str = "",
) -> YouTubeMetadata:
    """Validate manual or generated metadata against YouTube limits."""
    clean_title = " ".join(str(title).strip().split())
    if not clean_title:
        raise YouTubeMetadataError("Metadata title must not be empty.")
    if len(clean_title) > MAX_TITLE_LENGTH:
        raise YouTubeMetadataError(
            f"Title exceeds YouTube's {MAX_TITLE_LENGTH}-character limit ({len(clean_title)})."
        )

    clean_desc = str(description).strip()
    if not clean_desc:
        raise YouTubeMetadataError("Metadata description must not be empty.")
    if len(clean_desc) > MAX_DESCRIPTION_LENGTH:
        raise YouTubeMetadataError(
            f"Description exceeds YouTube's {MAX_DESCRIPTION_LENGTH}-character limit ({len(clean_desc)})."
        )

    norm_tags = _normalize_tags(tags)
    if sum(len(t) for t in norm_tags) > MAX_TAGS_TOTAL_CHARS:
        raise YouTubeMetadataError(
            f"Tags exceed YouTube's {MAX_TAGS_TOTAL_CHARS}-character limit."
        )

    norm_hashtags = _normalize_hashtags(hashtags)
    return YouTubeMetadata(
        title=clean_title,
        description=clean_desc,
        tags=norm_tags,
        hashtags=norm_hashtags,
        used_fallback=used_fallback,
        engine=engine,
        model=model,
        token_usage=token_usage,
        duration_seconds=duration_seconds,
        fallback_reason=fallback_reason,
    )


def edit_youtube_metadata(
    metadata: YouTubeMetadata,
    *,
    title: str | None = None,
    description: str | None = None,
    tags: Sequence[str] | None = None,
    hashtags: Sequence[str] | None = None,
) -> YouTubeMetadata:
    """Return a validated copy of YouTubeMetadata with manual edits applied."""
    return validate_youtube_metadata(
        title=metadata.title if title is None else title,
        description=metadata.description if description is None else description,
        tags=metadata.tags if tags is None else tags,
        hashtags=metadata.hashtags if hashtags is None else hashtags,
        used_fallback=metadata.used_fallback,
        engine=metadata.engine,
        model=metadata.model,
        token_usage=metadata.token_usage,
        duration_seconds=metadata.duration_seconds,
        fallback_reason=metadata.fallback_reason,
    )


def _deterministic_fallback_metadata(
    script_data: dict[str, Any],
    *,
    narrations: list[str],
    facts: list[str],
    attributions: Sequence[dict[str, Any]],
    fallback_reason: str = "",
) -> YouTubeMetadata:
    raw_title = str(script_data.get("title") or script_data.get("hook") or "Science Short")
    title = _truncate_clean(raw_title, PREFERRED_TITLE_LENGTH)

    hook = str(script_data.get("hook") or (narrations[0] if narrations else title)).strip()
    fact_lines = [f"- {f}" for f in facts[:3]]
    desc_parts = [hook]
    if fact_lines:
        desc_parts.append("Verified Science Facts:\n" + "\n".join(fact_lines))

    script_hashtags = [str(h) for h in (script_data.get("hashtags") or [])]
    hashtags = _normalize_hashtags(script_hashtags, topic_hints=("Science", "Space", "Physics"))
    tags = _normalize_tags(["Shorts", "Science", *[h.lstrip("#") for h in hashtags]])

    description = _build_final_description(
        "\n\n".join(desc_parts),
        hashtags=hashtags,
        attributions=attributions,
        hypothetical=_is_hypothetical(script_data, narrations),
    )
    return validate_youtube_metadata(
        title=title,
        description=description,
        tags=tags,
        hashtags=hashtags,
        used_fallback=True,
        engine="deterministic",
        model="",
        token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        duration_seconds=0.0,
        fallback_reason=fallback_reason,
    )


def _finalize_llm_metadata(
    raw: dict[str, Any],
    *,
    attributions: Sequence[dict[str, Any]],
    hypothetical: bool,
    used_fallback: bool,
    engine: str,
    model: str,
    token_usage: dict[str, int] | None,
    duration_seconds: float,
    fallback_reason: str,
) -> YouTubeMetadata:
    if not isinstance(raw, dict):
        raise ValueError("Metadata output must be a JSON object")
    raw_title = str(raw.get("title") or "").strip()
    raw_desc = str(raw.get("description") or "").strip()
    raw_tags = raw.get("tags") if isinstance(raw.get("tags"), list) else []
    raw_hashtags = raw.get("hashtags") if isinstance(raw.get("hashtags"), list) else []

    if not raw_title or not raw_desc:
        raise ValueError("LLM metadata output missing title or description")

    title = _truncate_clean(raw_title, MAX_TITLE_LENGTH)
    hashtags = _normalize_hashtags([str(h) for h in raw_hashtags])
    tags = _normalize_tags([str(t) for t in raw_tags] + [h.lstrip("#") for h in hashtags])
    description = _build_final_description(
        raw_desc,
        hashtags=hashtags,
        attributions=attributions,
        hypothetical=hypothetical,
    )
    return validate_youtube_metadata(
        title=title,
        description=description,
        tags=tags,
        hashtags=hashtags,
        used_fallback=used_fallback,
        engine=engine,
        model=model,
        token_usage=token_usage,
        duration_seconds=duration_seconds,
        fallback_reason=fallback_reason,
    )


def generate_youtube_metadata(
    script_path: Path | str,
    *,
    attributions: Sequence[dict[str, Any]] = (),
    ollama_client: OllamaClient | None = None,
    model: str | None = None,
    gemini_client: GeminiClient | None = None,
) -> YouTubeMetadata:
    """Generate validated YouTube Shorts metadata from an approved script JSON."""
    path = Path(script_path)
    if not path.exists():
        raise YouTubeMetadataError(f"Approved script file not found: {path}")

    try:
        script_data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise YouTubeMetadataError(f"Failed to parse script JSON {path}: {exc}") from exc

    if not isinstance(script_data, dict):
        raise YouTubeMetadataError(f"Script file must contain a JSON object: {path}")

    review_status = ((script_data.get("review") or {}).get("status") or "").strip()
    if review_status != "approved":
        raise YouTubeMetadataError(
            f"Script '{path.name}' must be approved before generating YouTube metadata (status={review_status!r})."
        )

    narrations = [
        str(s.get("narration") or "").strip()
        for s in (script_data.get("scenes") or [])
        if isinstance(s, dict) and str(s.get("narration") or "").strip()
    ]
    facts = [
        str(f.get("text") or "").strip()
        for f in (script_data.get("verified_facts") or [])
        if isinstance(f, dict) and str(f.get("text") or "").strip()
    ]
    if not narrations:
        raise YouTubeMetadataError(f"Approved script '{path.name}' has no scene narrations.")

    hypothetical = _is_hypothetical(script_data, narrations)
    system_prompt = (
        "You are a careful science communicator writing accurate, search-friendly YouTube Shorts metadata."
    )
    prompt = (
        "Generate YouTube Shorts metadata strictly from the approved narration and verified facts below.\n"
        "- Title: compelling and curiosity-driven, preferably under 70 characters (never > 100).\n"
        "- Description: concise, search-friendly summary grounded strictly in the script.\n"
        "- Avoid misleading clickbait, keyword stuffing, unsupported scientific claims, and promises of virality.\n"
        "- Clearly distinguish hypothetical scenarios from real scientific facts.\n"
        "- Include #Shorts and 2-5 relevant science hashtags, plus relevant search tags.\n\n"
        f"Script Title: {script_data.get('title', '')}\n"
        f"Approved Narration:\n" + "\n".join(f"- {n}" for n in narrations) + "\n\n"
        f"Verified Facts:\n" + ("\n".join(f"- {f}" for f in facts) or "- None listed")
    )

    fallback_reasons: list[str] = []

    if gemini_client is not None:
        try:
            res = gemini_client.generate_json(
                prompt=prompt,
                schema=_METADATA_SCHEMA,
                system=system_prompt,
                temperature=0.3,
            )
            return _finalize_llm_metadata(
                res.parsed_json if isinstance(res.parsed_json, dict) else {},
                attributions=attributions,
                hypothetical=hypothetical,
                used_fallback=False,
                engine="gemini",
                model=res.model,
                token_usage={
                    "prompt_tokens": res.usage.prompt_tokens,
                    "completion_tokens": res.usage.completion_tokens,
                    "total_tokens": res.usage.total_tokens,
                },
                duration_seconds=res.duration_seconds,
                fallback_reason="",
            )
        except YouTubeMetadataError:
            raise
        except (GeminiError, OSError, ValueError, TypeError) as exc:
            fallback_reasons.append(f"gemini: {exc}")

    client = ollama_client or OllamaClient(model=model or "qwen2.5:3b", keep_alive=0)
    ollama_start = time.monotonic()
    try:
        raw = client.generate_json(
            prompt=prompt,
            schema=_METADATA_SCHEMA,
            system=system_prompt,
            model=model,
            options={"temperature": 0.3},
        )
        return _finalize_llm_metadata(
            raw,
            attributions=attributions,
            hypothetical=hypothetical,
            used_fallback=bool(fallback_reasons),
            engine="ollama",
            model=str(model or getattr(client, "model", "ollama")),
            token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            duration_seconds=round(time.monotonic() - ollama_start, 3),
            fallback_reason="; ".join(fallback_reasons),
        )
    except YouTubeMetadataError:
        raise
    except (OllamaError, OSError, ValueError, TypeError) as exc:
        fallback_reasons.append(f"ollama: {exc}")
        return _deterministic_fallback_metadata(
            script_data,
            narrations=narrations,
            facts=facts,
            attributions=attributions,
            fallback_reason="; ".join(fallback_reasons),
        )
    finally:
        gc.collect()
