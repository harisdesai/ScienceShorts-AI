"""Coordinates Wikipedia and OpenAlex retrieval with deduplication, ranking, and caching."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.research.models import ResearchSource, sanitize_untrusted_text, utc_now_iso
from src.research.openalex_client import OpenAlexClient
from src.research.wikipedia_client import WikipediaClient

DEFAULT_RESEARCH_OUTPUT_DIR = Path("outputs") / "research"
DEFAULT_CACHE_TTL_SECONDS = 86400.0

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "why",
        "with",
    }
)
_GENERIC_FRAMING_TERMS = frozenset(
    {
        "effect", "effects", "impact", "impacts", "increase", "increased", "increases",
        "decrease", "decreased", "change", "changes", "system", "systems",
        "high", "low", "large", "small", "load", "loads", "due", "under",
        "condition", "conditions", "factor", "factors", "limit", "limits",
        "limitation", "limitations", "doubled", "double", "halved", "sudden",
        "suddenly", "result", "results", "physical", "science", "scientific",
        "law", "laws", "study", "studies", "measurement", "measurements",
    }
)


def _safe_slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:48] or "research"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".staging_res_") as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        shutil.move(str(staged), str(path))


def _normalize_doi(doi: str) -> str:
    clean = doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "http://dx.doi.org/", "https://dx.doi.org/", "doi:"):
        if clean.startswith(prefix):
            clean = clean[len(prefix) :]
    return clean.strip()


def _normalize_url(url: str) -> str:
    clean = url.strip()
    if not clean:
        return ""
    parsed = urllib.parse.urlparse(clean)
    if not parsed.netloc:
        return clean.lower().rstrip("/")
    path = parsed.path.rstrip("/")
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{path}"


def _keywords_for(texts: Sequence[str]) -> set[str]:
    tokens: set[str] = set()
    for text in texts:
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            if len(tok) >= 2 and tok not in _STOPWORDS:
                tokens.add(tok)
    return tokens


def compute_relevance_score(
    source: ResearchSource,
    query_keywords: set[str],
    *,
    evidence_keywords: set[str] | None = None,
) -> float:
    """Compute lightweight keyword-overlap score (never a measure of scientific truth)."""
    if not query_keywords and not evidence_keywords:
        return 0.0
    title_tokens = _keywords_for((source.title,))
    excerpt_tokens = _keywords_for((source.excerpt,))
    combined_tokens = title_tokens | excerpt_tokens

    if evidence_keywords:
        ev_overlap = len(evidence_keywords & combined_tokens) / len(evidence_keywords)
        title_overlap = (
            len(query_keywords & title_tokens) / len(query_keywords) if query_keywords else 0.0
        )
        excerpt_overlap = (
            len(query_keywords & excerpt_tokens) / len(query_keywords) if query_keywords else 0.0
        )
        return round(
            min(1.0, (ev_overlap * 0.5) + (title_overlap * 0.3) + (excerpt_overlap * 0.2)),
            4,
        )

    title_overlap = len(query_keywords & title_tokens) / len(query_keywords)
    excerpt_overlap = len(query_keywords & excerpt_tokens) / len(query_keywords)
    return round(min(1.0, (title_overlap * 0.6) + (excerpt_overlap * 0.4)), 4)


def _balance_ranked_sources(
    scored: list[tuple[ResearchSource, float]],
    *,
    max_sources: int,
) -> list[tuple[ResearchSource, float]]:
    """Interleave usable evidence candidates across providers so neither dominates."""
    usable_wiki = [
        item for item in scored
        if item[0].excerpt and item[0].content_kind in ("excerpt", "abstract") and item[0].source_type == "wikipedia"
    ]
    usable_oa = [
        item for item in scored
        if item[0].excerpt and item[0].content_kind in ("excerpt", "abstract") and item[0].source_type == "openalex"
    ]
    others = [
        item for item in scored
        if not (item[0].excerpt and item[0].content_kind in ("excerpt", "abstract"))
    ]

    balanced: list[tuple[ResearchSource, float]] = []
    seen_ids: set[int] = set()
    w_idx = 0
    o_idx = 0
    while len(balanced) < max_sources and (w_idx < len(usable_wiki) or o_idx < len(usable_oa)):
        if w_idx < len(usable_wiki):
            item = usable_wiki[w_idx]
            w_idx += 1
            if id(item) not in seen_ids:
                balanced.append(item)
                seen_ids.add(id(item))
        if len(balanced) >= max_sources:
            break
        if o_idx < len(usable_oa):
            item = usable_oa[o_idx]
            o_idx += 1
            if id(item) not in seen_ids:
                balanced.append(item)
                seen_ids.add(id(item))

    for item in scored:
        if len(balanced) >= max_sources:
            break
        if id(item) not in seen_ids and item not in others:
            balanced.append(item)
            seen_ids.add(id(item))

    for item in others:
        if len(balanced) >= max_sources:
            break
        if id(item) not in seen_ids:
            balanced.append(item)
            seen_ids.add(id(item))

    return balanced


def _select_requirement_aware_sources(
    scored: list[tuple[ResearchSource, float]],
    required_evidence: Sequence[str],
    *,
    max_sources: int,
    query_sources: dict[str, list[ResearchSource]] | None = None,
) -> tuple[list[tuple[ResearchSource, float]], dict[str, list[str]], list[str]]:
    """Allocate source slots across essential requirements and queries without forcing irrelevant matches."""
    usable = [
        item for item in scored
        if item[0].excerpt and item[0].content_kind in ("excerpt", "abstract")
    ]
    if not required_evidence and not query_sources:
        return (
            _balance_ranked_sources(scored, max_sources=max_sources),
            {},
            [],
        )

    doc_freq: dict[str, int] = {}
    usable_tokens: dict[str, tuple[set[str], set[str]]] = {}
    for src, _ in usable:
        t_toks = _keywords_for((src.title,))
        e_toks = _keywords_for((src.excerpt,))
        usable_tokens[src.source_id] = (t_toks, e_toks)
        for tok in (t_toks | e_toks):
            doc_freq[tok] = doc_freq.get(tok, 0) + 1
    common_cutoff = max(2, int(len(usable) * 0.6)) if len(usable) >= 4 else len(usable) + 1

    req_pools: dict[str, list[tuple[ResearchSource, float, float]]] = {}
    selected_by_req: dict[str, list[str]] = {req: [] for req in required_evidence}
    uncovered: list[str] = []

    for req in required_evidence:
        req_kw = _keywords_for((req,))
        subject_kw = {t for t in req_kw if t not in _GENERIC_FRAMING_TERMS}
        if not subject_kw:
            subject_kw = req_kw
        if not subject_kw:
            uncovered.append(req)
            continue
        discriminating_kw = {t for t in subject_kw if doc_freq.get(t, 0) <= common_cutoff}
        needed_subject = min(2, len(subject_kw))

        matches: list[tuple[ResearchSource, float, float]] = []
        for src, global_score in usable:
            title_toks, excerpt_toks = usable_tokens[src.source_id]
            combined = title_toks | excerpt_toks
            subj_hits = len(subject_kw & combined)
            if subj_hits < needed_subject:
                continue
            if discriminating_kw and not (discriminating_kw & combined):
                continue
            req_score = round(
                (len(subject_kw & title_toks) / len(subject_kw)) * 0.6
                + (len(subject_kw & excerpt_toks) / len(subject_kw)) * 0.4,
                4,
            )
            matches.append((src, global_score, req_score))
        matches.sort(
            key=lambda m: (m[2], m[1], m[0].cited_by_count or 0),
            reverse=True,
        )
        if not matches:
            uncovered.append(req)
        req_pools[req] = matches

    selected: list[tuple[ResearchSource, float]] = []
    seen_ids: set[str] = set()
    preferred_provider = "wikipedia"
    score_by_id = {src.source_id: score for src, score in scored}

    def _pick_for_req(req: str) -> bool:
        nonlocal preferred_provider
        pool = [m for m in req_pools.get(req, []) if m[0].source_id not in seen_ids]
        if not pool:
            return False
        preferred = [m for m in pool if m[0].source_type == preferred_provider]
        chosen = preferred[0] if preferred and preferred[0][2] >= pool[0][2] * 0.75 else pool[0]
        selected.append((chosen[0], chosen[1]))
        seen_ids.add(chosen[0].source_id)
        selected_by_req[req].append(chosen[0].source_id)
        preferred_provider = "openalex" if chosen[0].source_type == "wikipedia" else "wikipedia"
        return True

    # 1. Allocate 1 best relevant source per essential requirement first.
    for req in required_evidence:
        if len(selected) >= max_sources:
            break
        _pick_for_req(req)

    # 2. Preserve the highest-ranked query-relevant usable candidate per query before deeper fill.
    if query_sources and len(selected) < max_sources:
        for query, q_hits in query_sources.items():
            if len(selected) >= max_sources:
                break
            q_kw = _keywords_for((query,))
            already_represented = any(
                h.source_id in seen_ids
                and (not q_kw or bool(q_kw & _keywords_for((h.title, h.excerpt))))
                for h in q_hits
            )
            if already_represented:
                continue
            usable_q_hits = [
                cand
                for cand in q_hits
                if cand.source_id not in seen_ids
                and cand.excerpt
                and cand.content_kind in ("excerpt", "abstract")
                and cand.source_id in score_by_id
            ]
            if usable_q_hits:
                usable_q_hits.sort(
                    key=lambda c: (
                        len(q_kw & _keywords_for((c.title, c.excerpt))) if q_kw else 0,
                        score_by_id[c.source_id],
                        c.cited_by_count or 0,
                    ),
                    reverse=True,
                )
                best = usable_q_hits[0]
                selected.append((best, score_by_id[best.source_id]))
                seen_ids.add(best.source_id)

    # 3. Round-robin additional requirement matches for remaining slots.
    made_progress = True
    while len(selected) < max_sources and made_progress:
        made_progress = False
        for req in required_evidence:
            if len(selected) >= max_sources:
                break
            if _pick_for_req(req):
                made_progress = True

    # 4. Fill any still-remaining slots with provider-balanced global relevance.
    if len(selected) < max_sources:
        remaining = [item for item in scored if item[0].source_id not in seen_ids]
        extra = _balance_ranked_sources(remaining, max_sources=max_sources - len(selected))
        for item in extra:
            if item[0].source_id not in seen_ids:
                selected.append(item)
                seen_ids.add(item[0].source_id)

    return selected, selected_by_req, uncovered


def deduplicate_sources(sources: Sequence[ResearchSource]) -> list[ResearchSource]:
    """Deduplicate sources by DOI, normalized URL, and source_id, preferring richer content."""
    kept: list[ResearchSource] = []
    index_by_key: dict[str, int] = {}

    for src in sources:
        keys: list[str] = []
        norm_doi = _normalize_doi(src.doi)
        norm_url = _normalize_url(src.url)
        if norm_doi:
            keys.append(f"doi:{norm_doi}")
        if norm_url:
            keys.append(f"url:{norm_url}")
        if src.source_id:
            keys.append(f"id:{src.source_id.strip().lower()}")

        existing_idx: int | None = None
        for k in keys:
            if k in index_by_key:
                existing_idx = index_by_key[k]
                break

        if existing_idx is None:
            new_idx = len(kept)
            kept.append(src)
            for k in keys:
                index_by_key[k] = new_idx
        else:
            existing = kept[existing_idx]
            if not existing.excerpt and src.excerpt:
                kept[existing_idx] = src
                for k in keys:
                    index_by_key[k] = existing_idx

    return kept


class ResearchOrchestrator:
    """Coordinates Wikipedia and OpenAlex retrieval with caching and atomic JSON reports."""

    def __init__(
        self,
        *,
        wikipedia_client: WikipediaClient | None = None,
        openalex_client: OpenAlexClient | None = None,
        output_dir: Path | str = DEFAULT_RESEARCH_OUTPUT_DIR,
        cache_ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
        max_queries: int = 4,
        max_sources: int = 10,
        per_query_limit: int = 3,
    ) -> None:
        self.wikipedia = wikipedia_client or WikipediaClient()
        self.openalex = openalex_client or OpenAlexClient()
        self.output_dir = Path(output_dir)
        self.cache_ttl_seconds = max(0.0, float(cache_ttl_seconds))
        self.max_queries = min(max(1, int(max_queries)), 6)
        self.max_sources = min(max(1, int(max_sources)), 25)
        self.per_query_limit = min(max(1, int(per_query_limit)), 5)

    def _build_queries(self, topic: str, queries: Sequence[str] | None) -> list[str]:
        seen: set[str] = set()
        ordered: list[str] = []
        for raw in [topic, *(queries or ())]:
            clean = sanitize_untrusted_text(raw, max_length=200)
            if clean and clean.lower() not in seen:
                seen.add(clean.lower())
                ordered.append(clean)
                if len(ordered) >= self.max_queries:
                    break
        return ordered

    def _cache_path(
        self,
        topic: str,
        queries: list[str],
        required_evidence: Sequence[str] | None = None,
    ) -> Path:
        digest = hashlib.sha256(
            json.dumps(
                {
                    "topic": topic.lower(),
                    "queries": [q.lower() for q in queries],
                    "required_evidence": [
                        sanitize_untrusted_text(e, max_length=200).lower()
                        for e in (required_evidence or ())
                    ],
                    "max_sources": self.max_sources,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:12]
        return self.output_dir / "cache" / f"{_safe_slug(topic)}_{digest}.json"

    def _load_cached(self, cache_path: Path) -> dict[str, Any] | None:
        if not cache_path.exists() or self.cache_ttl_seconds <= 0:
            return None
        try:
            age = time.time() - cache_path.stat().st_mtime
            if age > self.cache_ttl_seconds:
                return None
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "evidence_candidates" in data:
                cached = dict(data)
                cached["from_cache"] = True
                return cached
        except (OSError, json.JSONDecodeError, ValueError):
            return None
        return None

    def research(
        self,
        topic: str,
        *,
        queries: Sequence[str] | None = None,
        required_evidence: Sequence[str] | None = None,
        use_cache: bool = True,
        save: bool = True,
    ) -> dict[str, Any]:
        """Run bounded multi-provider research, deduplicate, rank, cache, and save report."""
        clean_topic = sanitize_untrusted_text(topic, max_length=200)
        if not clean_topic:
            raise ValueError("topic must be a non-empty string")

        clean_required_evidence = [
            sanitize_untrusted_text(item, max_length=240)
            for item in (required_evidence or ())
            if sanitize_untrusted_text(item, max_length=240)
        ]
        bounded_queries = self._build_queries(clean_topic, queries)
        cache_path = self._cache_path(clean_topic, bounded_queries, clean_required_evidence)

        if use_cache:
            cached = self._load_cached(cache_path)
            if cached is not None:
                return cached

        raw_sources: list[ResearchSource] = []
        query_sources: dict[str, list[ResearchSource]] = {q: [] for q in bounded_queries}
        provider_errors: list[dict[str, str]] = []

        for query in bounded_queries:
            for provider_name, client in (
                ("wikipedia", self.wikipedia),
                ("openalex", self.openalex),
            ):
                try:
                    hits = client.search(
                        query,
                        limit=self.per_query_limit,
                        raise_on_error=True,
                    )
                    raw_sources.extend(hits)
                    query_sources[query].extend(hits)
                except Exception as exc:
                    provider_errors.append(
                        {
                            "provider": provider_name,
                            "query": query,
                            "error": str(exc),
                        }
                    )

        deduped = deduplicate_sources(raw_sources)
        keywords = _keywords_for(bounded_queries)
        ev_keywords = _keywords_for(clean_required_evidence)

        scored: list[tuple[ResearchSource, float]] = [
            (
                src,
                compute_relevance_score(
                    src, keywords, evidence_keywords=ev_keywords or None
                ),
            )
            for src in deduped
        ]
        scored.sort(
            key=lambda item: (
                1 if item[0].excerpt and item[0].content_kind in ("excerpt", "abstract") else 0,
                item[1],
                item[0].cited_by_count or 0,
            ),
            reverse=True,
        )
        bounded_scored, selected_by_req, uncovered_reqs = _select_requirement_aware_sources(
            scored,
            clean_required_evidence,
            max_sources=self.max_sources,
            query_sources=query_sources,
        )

        evidence_candidates: list[dict[str, Any]] = []
        metadata_only_sources: list[dict[str, Any]] = []

        for src, score in bounded_scored:
            entry = {
                **src.to_dict(),
                "relevance_score": score,
                "verified": False,
            }
            if src.excerpt and src.content_kind in ("excerpt", "abstract"):
                evidence_candidates.append(entry)
            else:
                metadata_only_sources.append(entry)

        report: dict[str, Any] = {
            "topic": clean_topic,
            "queries": bounded_queries,
            "required_evidence": clean_required_evidence,
            "retrieved_at": utc_now_iso(),
            "from_cache": False,
            "verification_note": (
                "Relevance scores measure keyword overlap only and do not verify scientific claims."
            ),
            "total_sources": len(bounded_scored),
            "selected_sources_by_requirement": selected_by_req,
            "requirements_without_relevant_sources": uncovered_reqs,
            "evidence_candidates": evidence_candidates,
            "metadata_only_sources": metadata_only_sources,
            "provider_errors": provider_errors,
        }

        if not provider_errors or bounded_scored:
            _atomic_write_json(cache_path, report)

        if save:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            report_path = self.output_dir / f"{_safe_slug(clean_topic)}_{stamp}.json"
            report["report_path"] = str(report_path)
            _atomic_write_json(report_path, report)

        return report
