"""Evidence-grounded YouTube Shorts script generator using GeminiClient with Ollama fallback."""

from __future__ import annotations

import gc
import json
import re
import time
from pathlib import Path
from typing import Any, Sequence

from src.llm.gemini_client import GeminiClient, GeminiError
from src.llm.ollama_client import OllamaClient, OllamaResponseError
from src.scripts.generator import (
    DEFAULT_VISUAL_STYLE,
    LLM_SCRIPT_SCHEMA,
    MAX_WORDS,
    MIN_WORDS,
    SCENE_COUNT,
    TARGET_WORDS,
    ScriptValidationError,
    _has_excessive_repetition,
    _validate_raw_llm_output,
    assemble_script,
    count_words,
    save_script,
    validate_script,
)

GENERIC_OPENING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(in this video|today we|welcome back|welcome to|let'?s talk about)\b", re.IGNORECASE),
)

DEFINITION_HOOK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:is|are)\s+defined\s+as\b", re.IGNORECASE),
    re.compile(r"\bby\s+definition\b", re.IGNORECASE),
    re.compile(r"\brefers?\s+to\b", re.IGNORECASE),
    re.compile(
        r"^\s*[a-z][a-z\s-]{1,40}\b(?:is|are)\s+(?:a|an|the)?\s*"
        r"(?:types?\s+of|forms?\s+of|kinds?\s+of|process(?:es)?\s+(?:of|by\s+which)|"
        r"phenomenon|measure\s+of|mechanical\s+waves?|branch\s+of)\b",
        re.IGNORECASE,
    ),
)


class EnhancedScriptError(RuntimeError):
    """Base error for evidence-grounded script generation."""


class InsufficientEvidenceError(EnhancedScriptError):
    """Raised when essential evidence is missing or no usable verified claims exist."""


class ApprovalRequiredError(EnhancedScriptError):
    """Raised when human approval of verified claims is absent."""


def _load_verification_report(report: dict[str, Any] | Path | str) -> dict[str, Any]:
    if isinstance(report, dict):
        return report
    path = Path(report)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EnhancedScriptError(f"Could not load verification report from {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise EnhancedScriptError(f"Verification report in {path} must be a JSON object.")
    return data


def _extract_approved_facts(
    report: dict[str, Any],
    *,
    approved_fact_ids: Sequence[str] | None,
    human_approved: bool | None,
) -> list[dict[str, Any]]:
    """Validate evidence sufficiency and human approval, returning traceable fact entries."""
    if report.get("status") == "insufficient_evidence":
        raise InsufficientEvidenceError(
            "Cannot generate script: verification report status is 'insufficient_evidence'."
        )
    missing = report.get("missing_essential_evidence")
    if isinstance(missing, list) and len(missing) > 0:
        raise InsufficientEvidenceError(
            f"Cannot generate script: missing essential evidence ({', '.join(str(m) for m in missing)})."
        )

    raw_claims = report.get("claims")
    claims = [c for c in raw_claims if isinstance(c, dict)] if isinstance(raw_claims, list) else []
    if not claims:
        raise InsufficientEvidenceError("Cannot generate script: verification report contains no claims.")

    report_approved = bool(report.get("verified") is True or report.get("human_approved") is True)
    explicit_ids = {str(fid).strip() for fid in approved_fact_ids if isinstance(fid, str) and fid.strip()} if approved_fact_ids is not None else None

    if human_approved is False:
        raise ApprovalRequiredError("Cannot generate script: human approval was explicitly denied.")

    has_any_claim_verified = any(c.get("verified") is True for c in claims)
    if human_approved is not True and not report_approved and not has_any_claim_verified:
        raise ApprovalRequiredError(
            "Cannot generate script: human approval of the verification report is required."
        )

    human_review = report.get("human_review") if isinstance(report.get("human_review"), dict) else {}
    excluded_ids = {
        str(fid).strip()
        for fid in (human_review.get("excluded_fact_ids") or [])
        if isinstance(fid, str) and fid.strip()
    }

    approved_facts: list[dict[str, Any]] = []
    unapproved_revision_ids: list[str] = []
    for c in claims:
        fid = str(c.get("fact_id") or "").strip()
        if not fid:
            continue
        if explicit_ids is not None and fid not in explicit_ids:
            continue

        human_approval = c.get("human_approval") if isinstance(c.get("human_approval"), dict) else {}
        decision = str(human_approval.get("decision") or "").strip().lower()
        if fid in excluded_ids or decision.startswith(("excluded", "rejected")):
            continue

        if explicit_ids is None and not report_approved and human_approved is not True and c.get("verified") is not True:
            continue
        if explicit_ids is None and report_approved and has_any_claim_verified and c.get("verified") is False:
            continue

        v_status = str(c.get("verification_status") or "").strip()
        if v_status not in ("supported", "partially_supported"):
            continue

        original_text = str(c.get("original_claim") or c.get("claim") or "").strip()
        corrected_text = str(c.get("corrected_claim") or "").strip()
        corrected_verified = bool(c.get("corrected_claim_verified") is True)

        if v_status == "partially_supported":
            if not corrected_text or not corrected_verified:
                unapproved_revision_ids.append(fid)
                continue
            text = corrected_text
        else:
            revision_requested = (
                decision in ("approved_as_revised", "revised")
                or corrected_verified
                or (bool(corrected_text) and decision != "approved_as_written")
            )
            if revision_requested:
                if not corrected_text or not corrected_verified:
                    unapproved_revision_ids.append(fid)
                    continue
                text = corrected_text
            else:
                text = original_text

        if not text:
            continue

        orig_lim = str(c.get("conditions_or_limitations") or "").strip()
        human_lim = str(human_approval.get("limitations") or "").strip()
        if orig_lim and human_lim and human_lim not in orig_lim:
            combined_limitations = f"{orig_lim} {human_lim}"
        else:
            combined_limitations = human_lim or orig_lim

        approved_facts.append(
            {
                "fact_id": fid,
                "text": text,
                "original_claim": original_text,
                "classification": str(c.get("classification") or "established_fact"),
                "verification_status": v_status,
                "source_ids": [str(s).strip() for s in (c.get("source_ids") or []) if isinstance(s, str)],
                "supporting_quotes": [
                    str(q).strip() for q in (c.get("supporting_quotes") or []) if isinstance(q, str)
                ],
                "conditions_or_limitations": combined_limitations,
            }
        )

    if explicit_ids is not None:
        matched_ids = {f["fact_id"] for f in approved_facts}
        unmatched = sorted(explicit_ids - matched_ids)
        if unmatched:
            if any(fid in unapproved_revision_ids for fid in unmatched):
                raise ApprovalRequiredError(
                    f"Revised claims {unmatched} require corrected_claim_verified=True and non-empty corrected_claim."
                )
            raise InsufficientEvidenceError(
                f"Approved fact_ids {unmatched} are missing, excluded, unsupported, or contradictory."
            )

    if not approved_facts:
        if unapproved_revision_ids:
            raise ApprovalRequiredError(
                f"Revised claims {unapproved_revision_ids} cannot be used until corrected_claim_verified=True and corrected_claim is non-empty."
            )
        raise InsufficientEvidenceError(
            "Cannot generate script: no supported and approved scientific claims available."
        )
    return approved_facts


def _validate_enhanced_narration(raw: dict[str, Any]) -> None:
    """Enforce Shorts pacing, non-repetitive narration, and non-generic hook rules."""
    errors: list[str] = []
    scenes = raw.get("scenes") or []
    narrations = [
        " ".join(str(s.get("narration") or "").strip().split())
        for s in scenes
        if isinstance(s, dict)
    ]
    if narrations:
        first = narrations[0]
        for pattern in GENERIC_OPENING_PATTERNS:
            if pattern.search(first):
                errors.append("Scene 1 narration must start with a strong hook, not a generic intro.")
                break
        for pattern in DEFINITION_HOOK_PATTERNS:
            if pattern.search(first):
                errors.append(
                    "Scene 1 narration must open with an intriguing hook, not a textbook definition."
                )
                break
        if count_words(first) < 3:
            errors.append("Scene 1 hook must contain at least 3 words.")

    combined = " ".join(narrations)
    if _has_excessive_repetition(combined):
        errors.append("Combined narration contains excessive phrase or word repetition.")

    if errors:
        raise ScriptValidationError(errors, raw_response=raw)


def _format_fact_line(fact: dict[str, Any]) -> str:
    lim = str(fact.get("conditions_or_limitations") or "").strip()
    lim_suffix = f" | conditions/limitations: {lim}" if lim else ""
    return (
        f"{fact['fact_id']} [{fact['classification']} | sources: {', '.join(fact['source_ids'])}"
        f"{lim_suffix}]: {fact['text']}"
    )


def _build_enhanced_prompt(
    *,
    topic: str,
    approved_facts: list[dict[str, Any]],
    visual_style: str,
    feedback: str | None = None,
) -> str:
    established = [f for f in approved_facts if f["classification"] != "hypothetical_inference"]
    hypothetical = [f for f in approved_facts if f["classification"] == "hypothetical_inference"]

    est_block = "\n".join(_format_fact_line(f) for f in established) or "(none)"
    hyp_block = "\n".join(_format_fact_line(f) for f in hypothetical) or "(none)"

    prompt = (
        f"Topic: {topic}\n"
        f"Write a high-retention 30-60 second YouTube Shorts script with exactly {SCENE_COUNT} scenes.\n"
        f"Word budget: Aim for {TARGET_WORDS} total narration words ({MIN_WORDS}-{MAX_WORDS} acceptable).\n\n"
        "Narrative progression:\n"
        "- Scene 1 (Hook): Open with an intriguing hypothetical consequence or curiosity-driven hook, "
        "NOT a textbook definition or generic intro.\n"
        "- Scene 2 (Real-world science): Explain the core real-world physics naturally in simple, "
        "conversational English instead of copying source claims verbatim.\n"
        "- Scene 3 (Hypothetical change): Introduce the hypothetical change clearly as a thought experiment.\n"
        "- Scenes 4-5 (Consequences): Show escalating consequences grounded in the approved facts while "
        "preserving scientifically important conditions and limitations.\n"
        "- Scene 6 (Conclusion): End with a surprising, memorable takeaway that separates reality from the scenario.\n\n"
        f"Established Facts & Research Findings (state as real-world science):\n{est_block}\n\n"
        "Hypothetical Consequences (MUST be framed conditionally with 'would'/'could'/'in this scenario', "
        f"never as real-world fact):\n{hyp_block}\n\n"
        "Rules:\n"
        "1. Use simple conversational English; avoid unnecessary technical definitions and repetitive explanations.\n"
        "2. Use ONLY the approved claims above; never invent magnitudes, numbers, causes, or exaggerated consequences.\n"
        "3. Preserve important conditions and limitations (e.g., ideal point source, negligible absorption/reflections).\n"
        "4. Set each scene's 'fact_ids' to the exact IDs supporting that scene.\n"
        "5. Write a concise, unique 20-40 word 'image_prompt' per scene combining concrete visuals "
        f"with: \"{visual_style}\".\n"
        "6. Provide a concise 'title', 'description', and 4-6 '#'-prefixed 'hashtags'.\n"
    )
    if feedback:
        prompt += f"\nPREVIOUS ATTEMPT FAILED VALIDATION: {feedback}\nFix all issues strictly."
    return prompt


class EnhancedScriptGenerator:
    """Evidence-grounded script generator using GeminiClient primary and OllamaClient fallback."""

    def __init__(
        self,
        *,
        gemini_client: GeminiClient | None = None,
        ollama_client: OllamaClient | None = None,
        ollama_model: str | None = None,
        visual_style: str = DEFAULT_VISUAL_STYLE,
        output_dir: Path | str = Path("outputs/scripts"),
        allow_ollama_fallback: bool = True,
    ) -> None:
        self.gemini = gemini_client or GeminiClient(max_total_requests=3)
        self.ollama = ollama_client
        self.ollama_model = ollama_model
        self.visual_style = visual_style
        self.output_dir = Path(output_dir)
        self.allow_ollama_fallback = allow_ollama_fallback

    def generate(
        self,
        verification_report: dict[str, Any] | Path | str,
        *,
        approved_fact_ids: Sequence[str] | None = None,
        human_approved: bool | None = None,
        save: bool = True,
    ) -> tuple[dict[str, Any], dict[str, Any], Path | None]:
        """Generate, validate, and optionally save a Shorts script from an approved verification report."""
        report = _load_verification_report(verification_report)
        topic = str(report.get("topic") or "").strip()
        if not topic:
            raise InsufficientEvidenceError("Verification report is missing a valid 'topic'.")

        # Enforce evidence and human approval safeguards BEFORE any LLM generation.
        approved_facts = _extract_approved_facts(
            report,
            approved_fact_ids=approved_fact_ids,
            human_approved=human_approved,
        )
        valid_fact_ids = {f["fact_id"] for f in approved_facts}

        system_prompt = (
            "You are an expert science YouTube Shorts scriptwriter. "
            "Follow the JSON schema strictly. Write in simple conversational English, open with an "
            "intriguing hypothetical consequence or curiosity-driven hook (never a textbook definition "
            "or generic intro), explain facts naturally without copying verbatim, preserve important "
            "conditions and limitations, clearly distinguish hypothetical scenarios from reality, avoid "
            "unsupported numbers or exaggerated consequences, and reference exact fact_ids on every scene."
        )

        gemini_error: Exception | None = None
        feedback: str | None = None

        for attempt in range(2):
            prompt = _build_enhanced_prompt(
                topic=topic,
                approved_facts=approved_facts,
                visual_style=self.visual_style,
                feedback=feedback,
            )
            try:
                res = self.gemini.generate_json(
                    prompt=prompt,
                    schema=LLM_SCRIPT_SCHEMA,
                    system=system_prompt,
                    temperature=0.4,
                )
                raw = res.parsed_json if isinstance(res.parsed_json, dict) else None
                if raw is None:
                    raise ScriptValidationError(["Gemini returned empty or non-object JSON."])

                return self._finalize_script(
                    raw=raw,
                    topic=topic,
                    approved_facts=approved_facts,
                    valid_fact_ids=valid_fact_ids,
                    save=save,
                    generation_metadata={
                        "engine": "gemini",
                        "model": res.model,
                        "token_usage": {
                            "prompt_tokens": res.usage.prompt_tokens,
                            "completion_tokens": res.usage.completion_tokens,
                            "total_tokens": res.usage.total_tokens,
                        },
                        "duration_seconds": res.duration_seconds,
                        "fallback_used": False,
                        "fallback_reason": "",
                    },
                )
            except (GeminiError, ScriptValidationError, ValueError) as exc:
                gemini_error = exc
                if attempt == 0 and isinstance(exc, ScriptValidationError):
                    feedback = str(exc)[:300]
                    continue
                break

        if not self.allow_ollama_fallback:
            assert gemini_error is not None
            raise gemini_error

        ollama = self.ollama or OllamaClient()
        start = time.monotonic()
        try:
            prompt = _build_enhanced_prompt(
                topic=topic,
                approved_facts=approved_facts,
                visual_style=self.visual_style,
                feedback=str(gemini_error)[:200] if isinstance(gemini_error, ScriptValidationError) else None,
            )
            raw_ollama = ollama.generate_json(
                prompt=prompt,
                schema=LLM_SCRIPT_SCHEMA,
                system=system_prompt,
                model=self.ollama_model,
                options={"temperature": 0.4, "repeat_penalty": 1.2, "num_predict": 1200},
            )
            duration = round(time.monotonic() - start, 3)
            model_name = self.ollama_model or getattr(ollama, "default_model", "ollama")
            return self._finalize_script(
                raw=raw_ollama,
                topic=topic,
                approved_facts=approved_facts,
                valid_fact_ids=valid_fact_ids,
                save=save,
                generation_metadata={
                    "engine": "ollama",
                    "model": str(model_name),
                    "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    "duration_seconds": duration,
                    "fallback_used": True,
                    "fallback_reason": str(gemini_error),
                },
            )
        except (OllamaResponseError, ScriptValidationError) as exc:
            raise EnhancedScriptError(
                f"Both Gemini ({gemini_error}) and Ollama fallback ({exc}) failed."
            ) from exc
        finally:
            gc.collect()

    def _finalize_script(
        self,
        *,
        raw: dict[str, Any],
        topic: str,
        approved_facts: list[dict[str, Any]],
        valid_fact_ids: set[str],
        save: bool,
        generation_metadata: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], Path | None]:
        _validate_raw_llm_output(
            raw,
            valid_fact_ids=valid_fact_ids,
            visual_style=self.visual_style,
        )
        _validate_enhanced_narration(raw)
        script = assemble_script(raw, verified_facts=approved_facts)
        script["generation_metadata"] = generation_metadata
        validation = validate_script(script, visual_style=self.visual_style)
        validation["generation_metadata"] = generation_metadata
        saved_path = (
            save_script(script, topic=topic, output_dir=self.output_dir)
            if save
            else None
        )
        return script, validation, saved_path
