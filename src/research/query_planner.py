"""Converts hypothetical science topics into focused, physics-grounded research queries."""

from __future__ import annotations

import re
from typing import Any, Sequence

from src.llm.gemini_client import GeminiClient, GeminiError
from src.research.models import sanitize_untrusted_text, utc_now_iso

MAX_PLANNED_QUERIES = 4
MAX_ESSENTIAL_EVIDENCE = 2
MAX_SCENARIO_ASSUMPTIONS = 3

QUERY_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "scenario_assumptions": {"type": "array", "items": {"type": "string"}},
        "scientific_principles": {"type": "array", "items": {"type": "string"}},
        "required_evidence": {"type": "array", "items": {"type": "string"}},
        "optional_evidence": {"type": "array", "items": {"type": "string"}},
        "knowledge_gaps": {"type": "array", "items": {"type": "string"}},
        "queries": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "scenario_assumptions",
        "scientific_principles",
        "required_evidence",
        "knowledge_gaps",
        "queries",
    ],
}

_HYPOTHETICAL_PREFIX_RE = re.compile(
    r"^\s*(?:what\s+if|suppose|imagine\s+if|imagine)\s+", re.IGNORECASE
)
_SPECULATIVE_QUERY_PHRASES_RE = re.compile(
    r"\b(?:what\s+if|effects?\s+of\s+(?:doubled|halved|sudden|instantaneous|missing)|"
    r"suddenly\s+(?:doubled|halved|stopped|vanished|disappeared)|"
    r"hypothetically|if\s+earth)\b",
    re.IGNORECASE,
)
_SPECULATIVE_STOPWORDS = frozenset(
    {
        "what",
        "if",
        "would",
        "happen",
        "suddenly",
        "for",
        "the",
        "a",
        "an",
        "in",
        "on",
        "of",
        "to",
        "and",
        "or",
        "seconds",
        "minutes",
        "hours",
        "days",
        "effect",
        "effects",
        "impact",
        "impacts",
        "increase",
        "increased",
        "decrease",
        "decreased",
        "due",
        "under",
    }
)


def _clean_string_list(raw: Any, *, max_items: int = 8, max_len: int = 240) -> list[str]:
    if not isinstance(raw, list):
        return []
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw:
        text = sanitize_untrusted_text(item, max_length=max_len)
        if text and text.lower() not in seen:
            seen.add(text.lower())
            cleaned.append(text)
            if len(cleaned) >= max_items:
                break
    return cleaned


def _sanitize_search_query(raw_query: Any) -> str:
    q = sanitize_untrusted_text(raw_query, max_length=140)
    stripped = _SPECULATIVE_QUERY_PHRASES_RE.sub("", q)
    stripped = " ".join(stripped.split()).strip(" ,.;:-")
    # Keep stripped foundational form when at least 2 meaningful tokens remain.
    tokens = [t for t in re.findall(r"[A-Za-z0-9\-]+", stripped) if len(t) > 1]
    return stripped if len(tokens) >= 2 else q


def _dedupe_queries(raw_queries: Sequence[Any], *, max_queries: int) -> list[str]:
    limit = min(max(1, int(max_queries)), MAX_PLANNED_QUERIES)
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_queries:
        q = _sanitize_search_query(item)
        if len(q) < 3:
            continue
        key = " ".join(q.lower().split())
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(q)
        if len(cleaned) >= limit:
            break
    return cleaned


def _query_covers_requirement(query: str, requirement: str) -> bool:
    q_toks = [
        t.lower()
        for t in re.findall(r"[A-Za-z0-9]+", query)
        if t.lower() not in _SPECULATIVE_STOPWORDS and len(t) >= 3
    ]
    r_toks = [
        t.lower()
        for t in re.findall(r"[A-Za-z0-9]+", requirement)
        if t.lower() not in _SPECULATIVE_STOPWORDS and len(t) >= 3
    ]
    if not r_toks or not q_toks:
        return False
    matches = sum(
        1
        for rt in r_toks
        if any(rt == qt or (len(rt) >= 5 and len(qt) >= 5 and rt[:5] == qt[:5]) for qt in q_toks)
    )
    return matches >= min(2, len(r_toks))


def _ensure_required_evidence_coverage(
    queries: list[str],
    required_ev: list[str],
    *,
    max_queries: int,
) -> list[str]:
    if not queries or not required_ev:
        return queries
    result = list(queries)
    for req in required_ev:
        if any(_query_covers_requirement(q, req) for q in result):
            continue
        req_tokens = [
            tok
            for tok in re.findall(r"[A-Za-z0-9\-]+", req)
            if tok.lower() not in _SPECULATIVE_STOPWORDS and len(tok) > 2
        ]
        if not req_tokens:
            continue
        candidate = " ".join(req_tokens[:5])
        if len(result) < max_queries:
            result = _dedupe_queries([*result, candidate], max_queries=max_queries)
        else:
            # Replace the last query that is not uniquely covering an earlier requirement.
            for idx in range(len(result) - 1, -1, -1):
                others = [q for j, q in enumerate(result) if j != idx]
                keeps_covered = all(
                    any(_query_covers_requirement(q, prev) for q in others)
                    for prev in required_ev
                    if any(_query_covers_requirement(q, prev) for q in result)
                )
                if keeps_covered:
                    result[idx] = candidate
                    result = _dedupe_queries(result, max_queries=max_queries)
                    break
    return result


_ADVANCED_STUDY_RE = re.compile(
    r"\b(monte\s+carlo|finite\s+element|cfd|meta-analysis|regression\s+analysis|"
    r"numerical\s+fluid\s+simulation|cohort\s+study|parameterized\s+model|"
    r"numerical\s+comparison|quantitative\s+comparison|comparative\s+study|"
    r"case\s+study|for\s+example|such\s+as|illustrative\s+example|epidemiological)\b",
    re.IGNORECASE,
)
_FICTIONAL_MECHANISM_RE = re.compile(
    r"\b(empirical\s+evidence\s+(?:of|for)\s+(?:instantaneous|sudden|magical)|"
    r"experimental\s+proof\s+(?:of|that)\s+.*\b(?:vanish|disappear|stop|halt)|"
    r"how\s+.*\b(?:instantaneously|magically)\s+(?:stop|halt|vanish|disappear))\b",
    re.IGNORECASE,
)
_CONTRADICTION_PAIRS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (
        re.compile(r"\b(external\s+(?:force|intervention)|instantaneously\s+(?:stops?|halts?|vanishes?))\b", re.IGNORECASE),
        re.compile(r"\b(no\s+external\s+(?:force|intervention)|closed\s+system\s+conservation\s+for\s+(?:the\s+entire|all)|continues?\s+rotating\s+normally)\b", re.IGNORECASE),
    ),
    (
        re.compile(r"\b(zero\s+gravity|gravity\s+(?:vanishes?|disappears?)|atmosphere\s+(?:vanishes?|lost))\b", re.IGNORECASE),
        re.compile(r"\b(normal\s+gravity\s+remains|atmosphere\s+remains\s+intact)\b", re.IGNORECASE),
    ),
)


def _partition_evidence_scope(
    raw_required: Any,
    raw_optional: Any,
    *,
    max_essential: int = MAX_ESSENTIAL_EVIDENCE,
) -> tuple[list[str], list[str], list[str]]:
    """Keep 2-3 foundational concepts in required_evidence; demote overflow/advanced items to optional."""
    req_candidates = _clean_string_list(raw_required, max_items=10)
    opt_candidates = _clean_string_list(raw_optional, max_items=10)

    essential: list[str] = []
    optional: list[str] = list(opt_candidates)
    fictional_notes: list[str] = []
    seen_opt = {o.lower() for o in optional}

    for item in req_candidates:
        if _FICTIONAL_MECHANISM_RE.search(item):
            fictional_notes.append(
                f"Fictional premise excluded from empirical requirements: {item}"
            )
            continue
        if _ADVANCED_STUDY_RE.search(item) or len(essential) >= max_essential:
            if item.lower() not in seen_opt:
                seen_opt.add(item.lower())
                optional.append(item)
            continue
        essential.append(item)

    # If all items were demoted as advanced studies, promote the first back so essential isn't empty
    # when valid candidates existed.
    if not essential and optional and req_candidates:
        for item in req_candidates:
            if not _FICTIONAL_MECHANISM_RE.search(item):
                essential.append(item)
                optional = [o for o in optional if o.lower() != item.lower()]
                break

    return essential[:max_essential], optional[:8], fictional_notes


def _reconcile_assumptions(raw_assumptions: Any) -> tuple[list[str], list[str]]:
    """Keep simple, internally consistent assumptions and flag dropped contradictions."""
    assumptions = _clean_string_list(raw_assumptions, max_items=6)
    kept: list[str] = []
    notes: list[str] = []

    for candidate in assumptions:
        contradicts = False
        for existing in kept:
            for pat_a, pat_b in _CONTRADICTION_PAIRS:
                if (pat_a.search(existing) and pat_b.search(candidate)) or (
                    pat_b.search(existing) and pat_a.search(candidate)
                ):
                    contradicts = True
                    break
            if contradicts:
                break
        if contradicts:
            notes.append(f"Removed contradictory scenario assumption: {candidate}")
        else:
            kept.append(candidate)
            if len(kept) >= MAX_SCENARIO_ASSUMPTIONS:
                break

    return kept, notes


def _deterministic_fallback_plan(topic: str, *, max_queries: int, error: str = "") -> dict[str, Any]:
    stripped = _HYPOTHETICAL_PREFIX_RE.sub("", topic).rstrip("?.! ").strip()
    core_tokens = [
        tok
        for tok in re.findall(r"[A-Za-z0-9\-]+", stripped)
        if tok.lower() not in _SPECULATIVE_STOPWORDS and len(tok) > 1
    ]
    core_phrase = " ".join(core_tokens[:6]) or stripped or topic

    candidate_queries = [
        core_phrase,
        f"{core_phrase} physics",
        f"{core_phrase} basic science",
        f"{core_phrase} textbook explanation",
    ]
    queries = _dedupe_queries(candidate_queries, max_queries=max_queries)

    return {
        "topic": topic,
        "scenario_assumptions": [
            f"Hypothetical premise: {topic}",
        ],
        "scientific_principles": [
            f"Textbook physical laws governing {core_phrase}",
        ],
        "required_evidence": [
            f"Foundational physical principles and baseline properties of {core_phrase}",
        ],
        "optional_evidence": [],
        "knowledge_gaps": [
            "Direct experimental observation of the hypothetical premise is unavailable; relies on established physics.",
        ],
        "queries": queries,
        "used_fallback": True,
        "model": "",
        "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "duration_seconds": 0.0,
        "planned_at": utc_now_iso(),
        "error": error,
    }


class QueryPlanner:
    """Plans focused scientific search queries for ResearchOrchestrator."""

    def __init__(
        self,
        *,
        gemini_client: GeminiClient | None = None,
        max_queries: int = MAX_PLANNED_QUERIES,
    ) -> None:
        self.gemini = gemini_client or GeminiClient(max_total_requests=2)
        self.max_queries = min(max(1, int(max_queries)), MAX_PLANNED_QUERIES)

    def plan(self, topic: str) -> dict[str, Any]:
        """Analyze topic assumptions/principles and return <= 4 focused search queries."""
        clean_topic = sanitize_untrusted_text(topic, max_length=200)
        if not clean_topic:
            raise ValueError("topic must be a non-empty string")

        system_prompt = (
            "You are a scientific research query planner for 45-second educational science Shorts. "
            "Convert a topic into concise, foundational textbook-level search queries suitable for "
            "Wikipedia and OpenAlex. Always use real-world encyclopedic scientific terms (e.g. physical "
            "laws, material properties, physiological mechanisms) and NEVER use speculative hypothetical "
            "phrases like 'what if', 'effects of doubled', or 'suddenly'. "
            "Require ONLY 1-2 indispensable foundational scientific principles in required_evidence; "
            "classify supplementary examples, numerical comparisons, and specialized studies as optional_evidence "
            "unless central to the topic. Keep scenario_assumptions simple and internally "
            "consistent, and NEVER demand empirical evidence for physically impossible fictional mechanisms. "
            "Ensure queries collectively cover every required_evidence item within the 4-query limit. "
            "Clearly separate hypothetical consequences (to be derived later) from established "
            "scientific_principles and explicit scenario_assumptions."
        )
        prompt = (
            f"Topic: {clean_topic}\n\n"
            f"Return at most {self.max_queries} focused scientific search queries for a 45-second Short, plus:\n"
            "- scenario_assumptions: 1-3 simple, internally consistent counterfactual premises\n"
            "- scientific_principles: established real-world physics/biology laws (NOT hypothetical consequences)\n"
            "- required_evidence: ONLY 1-2 indispensable foundational principles needed to explain the core science\n"
            "- optional_evidence: supplementary examples, numerical comparisons, and specialized studies\n"
            "- knowledge_gaps: fictional mechanisms or unobservable premises that cannot be empirically tested\n"
            "- queries: short 2-5 word real-world encyclopedic search queries (NO hypothetical wording) "
            "using specific subject nouns (avoid generic words like 'effects' or 'impacts') covering every required_evidence item"
        )

        try:
            res = self.gemini.generate_json(
                prompt=prompt,
                schema=QUERY_PLAN_SCHEMA,
                system=system_prompt,
                temperature=0.2,
            )
        except (GeminiError, ValueError) as exc:
            return _deterministic_fallback_plan(
                clean_topic,
                max_queries=self.max_queries,
                error=str(exc),
            )

        parsed = res.parsed_json if isinstance(res.parsed_json, dict) else {}
        required_ev, optional_ev, fictional_notes = _partition_evidence_scope(
            parsed.get("required_evidence"),
            parsed.get("optional_evidence"),
        )
        assumptions, assumption_notes = _reconcile_assumptions(parsed.get("scenario_assumptions"))
        knowledge_gaps = _clean_string_list(
            [*(parsed.get("knowledge_gaps") or []), *fictional_notes, *assumption_notes]
            if isinstance(parsed.get("knowledge_gaps"), list)
            else [*fictional_notes, *assumption_notes]
        )
        queries = _dedupe_queries(
            parsed.get("queries") if isinstance(parsed.get("queries"), list) else [],
            max_queries=self.max_queries,
        )
        if queries and required_ev:
            queries = _ensure_required_evidence_coverage(
                queries,
                required_ev,
                max_queries=self.max_queries,
            )
        if not queries:
            fallback = _deterministic_fallback_plan(
                clean_topic,
                max_queries=self.max_queries,
                error="Gemini returned no valid search queries; used deterministic fallback.",
            )
            fallback["model"] = res.model
            fallback["token_usage"] = {
                "prompt_tokens": res.usage.prompt_tokens,
                "completion_tokens": res.usage.completion_tokens,
                "total_tokens": res.usage.total_tokens,
            }
            fallback["duration_seconds"] = res.duration_seconds
            return fallback

        return {
            "topic": clean_topic,
            "scenario_assumptions": assumptions,
            "scientific_principles": _clean_string_list(parsed.get("scientific_principles")),
            "required_evidence": required_ev,
            "optional_evidence": optional_ev,
            "knowledge_gaps": knowledge_gaps,
            "queries": queries,
            "used_fallback": False,
            "model": res.model,
            "token_usage": {
                "prompt_tokens": res.usage.prompt_tokens,
                "completion_tokens": res.usage.completion_tokens,
                "total_tokens": res.usage.total_tokens,
            },
            "duration_seconds": res.duration_seconds,
            "planned_at": utc_now_iso(),
            "error": "",
        }
