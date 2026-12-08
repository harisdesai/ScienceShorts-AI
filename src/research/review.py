"""Human evidence review, approval, and hash-bound integrity checks."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping

from src.pipeline.state import (
    INTELLIGENT_PRE_STAGES,
    PipelineState,
    load_state,
    save_state,
    utc_now_iso,
)
from src.storage.job_store import JobStore

_APPROVE_DECISIONS = frozenset({"approve", "approved", "approved_as_written"})
_REVISE_DECISIONS = frozenset({"revise", "revised", "approved_as_revised"})
_EXCLUDE_DECISIONS = frozenset({"exclude", "excluded", "excluded_as_irrelevant", "reject", "rejected"})

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
        "if", "in", "into", "is", "it", "of", "on", "or", "that", "the", "this",
        "to", "what", "when", "why", "with",
    }
)


class EvidenceReviewError(RuntimeError):
    """Raised when evidence review, approval, or integrity validation fails."""


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".staging_rev_") as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        shutil.move(str(staged), str(path))


def _stem(tok: str) -> str:
    for suffix in ("ational", "ation", "ical", "ment", "ness", "ing", "ic", "al", "ed", "es", "ly", "s", "e"):
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 4:
            return tok[: -len(suffix)]
    return tok


def _tokens(text: str) -> set[str]:
    return {
        _stem(tok)
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) >= 3 and tok not in _STOPWORDS
    }


def _token_matches(a: str, b: str) -> bool:
    if a == b:
        return True
    return len(a) >= 5 and len(b) >= 5 and a[:5] == b[:5]


def _overlap_count(req_toks: set[str], blob_toks: set[str]) -> int:
    return sum(1 for rt in req_toks if any(_token_matches(rt, bt) for bt in blob_toks))


def _claim_blob(claim: dict[str, Any]) -> str:
    # For revised claims, evaluate the approved revised text + quotes (never unapproved original text).
    if claim.get("corrected_claim_verified") is True and str(claim.get("corrected_claim") or "").strip():
        primary = str(claim.get("corrected_claim") or "")
    else:
        primary = str(claim.get("original_claim") or "")
    quotes = " ".join(str(q) for q in (claim.get("supporting_quotes") or []))
    return f"{primary} {quotes}".strip()


def _check_essential_coverage(
    required_evidence: list[str],
    approved_claims: list[dict[str, Any]],
    excluded_claims: list[dict[str, Any]],
) -> None:
    if not required_evidence:
        return
    approved_blobs = [_tokens(_claim_blob(c)) for c in approved_claims]

    for req in required_evidence:
        req_toks = _tokens(str(req))
        if not req_toks:
            if excluded_claims:
                raise EvidenceReviewError(
                    f"Cannot verify essential evidence coverage for {req!r} after claim exclusion."
                )
            continue
        needed = min(2, len(req_toks))
        covered_by_approved = any(
            _overlap_count(req_toks, blob) >= needed for blob in approved_blobs
        )
        if not covered_by_approved:
            raise EvidenceReviewError(
                f"Essential evidence requirement {req!r} is not covered by the approved claims."
            )


def _research_stages_completed(state: PipelineState) -> bool:
    """Return True only when all intelligent pre-stages are completed with existing outputs."""
    for stage_name in INTELLIGENT_PRE_STAGES:
        rec = state.stages.get(stage_name) or {}
        if rec.get("status") != "completed":
            return False
        out_raw = str(rec.get("output_path") or "").strip()
        if not out_raw or not Path(out_raw).is_file():
            return False
    ver_out = str((state.stages.get("verification") or {}).get("output_path") or "").strip()
    if str(state.verification_report_path or "").strip() and ver_out != str(state.verification_report_path).strip():
        return False
    return True


def _sync_job_store(state: PipelineState, saved_path: Path, job_store: JobStore | None) -> None:
    if job_store is not None:
        job_store.sync_from_state(state, state_path=saved_path)
        return
    if saved_path.parent.parent.name == "pipeline":
        db_path = saved_path.parent.parent.parent / "database" / "jobs.db"
    else:
        db_path = saved_path.parent / "jobs.db"
    JobStore(db_path).sync_from_state(state, state_path=saved_path)


def approve_evidence(
    state_path: Path | str,
    *,
    decisions: Mapping[str, Mapping[str, Any]] | None = None,
    notes: str = "",
    job_store: JobStore | None = None,
) -> PipelineState:
    """Apply human review decisions, save reviewed evidence atomically, and bind hashes."""
    s_path = Path(state_path)
    if not s_path.exists():
        raise EvidenceReviewError(f"Pipeline state file not found: {s_path}")
    state = load_state(s_path)
    if not _research_stages_completed(state):
        raise EvidenceReviewError(
            "Cannot approve evidence: all intelligent research stages "
            "(query_planning, research, evidence_extraction, verification) must be completed and current."
        )

    ver_path_raw = str(state.verification_report_path or "").strip()
    if not ver_path_raw:
        raise EvidenceReviewError("No verification_report_path recorded on pipeline state.")
    ver_path = Path(ver_path_raw)
    if not ver_path.exists() or not ver_path.is_file():
        raise EvidenceReviewError(f"Verification report not found: {ver_path}")

    try:
        orig_report = json.loads(ver_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceReviewError(f"Invalid verification report JSON {ver_path}: {exc}") from exc
    if not isinstance(orig_report, dict):
        raise EvidenceReviewError(f"Verification report must be a JSON object: {ver_path}")

    if orig_report.get("status") == "insufficient_evidence":
        raise EvidenceReviewError(
            "Cannot approve evidence: verification report status is 'insufficient_evidence'."
        )
    missing = orig_report.get("missing_essential_evidence")
    if isinstance(missing, list) and missing:
        raise EvidenceReviewError(
            f"Cannot approve evidence: missing essential evidence ({', '.join(str(m) for m in missing)})."
        )

    raw_claims = orig_report.get("claims")
    if not isinstance(raw_claims, list) or not raw_claims:
        raise EvidenceReviewError("Cannot approve evidence: verification report contains no claims.")

    original_hash = _file_sha256(ver_path)
    reviewed = copy.deepcopy(orig_report)
    decision_map = dict(decisions or {})

    approved_ids: list[str] = []
    excluded_ids: list[str] = []
    decision_summary: dict[str, str] = {}
    approved_claims: list[dict[str, Any]] = []
    excluded_claims: list[dict[str, Any]] = []

    for claim in reviewed["claims"]:
        if not isinstance(claim, dict):
            continue
        fid = str(claim.get("fact_id") or "").strip()
        v_status = str(claim.get("verification_status") or "").strip()
        entry = decision_map.get(fid, {})
        raw_dec = str(entry.get("decision") or "").strip().lower()

        if not raw_dec:
            if v_status == "supported":
                raw_dec = "approve"
            else:
                raise EvidenceReviewError(
                    f"Claim {fid!r} (status={v_status!r}) requires an explicit human decision ('revise' or 'exclude')."
                )

        if raw_dec in _EXCLUDE_DECISIONS:
            reason = str(entry.get("reason") or "Excluded by human reviewer.").strip()
            claim["verified"] = False
            claim["human_approval"] = {"decision": "excluded", "reason": reason}
            excluded_ids.append(fid)
            excluded_claims.append(claim)
            decision_summary[fid] = "excluded"
        elif raw_dec in _APPROVE_DECISIONS:
            if v_status != "supported":
                raise EvidenceReviewError(
                    f"Claim {fid!r} with verification_status={v_status!r} cannot be approved as written."
                )
            limitations = str(entry.get("limitations") or "").strip()
            claim["verified"] = True
            claim["human_approval"] = {
                "decision": "approved_as_written",
                "limitations": limitations,
            }
            approved_ids.append(fid)
            approved_claims.append(claim)
            decision_summary[fid] = "approved_as_written"
        elif raw_dec in _REVISE_DECISIONS:
            if v_status not in ("supported", "partially_supported"):
                raise EvidenceReviewError(
                    f"Claim {fid!r} with verification_status={v_status!r} cannot be approved as revised."
                )
            revised_text = str(entry.get("revised_claim") or "").strip()
            if not revised_text:
                raise EvidenceReviewError(
                    f"Claim {fid!r} marked 'revise' must provide a non-empty 'revised_claim'."
                )
            limitations = str(entry.get("limitations") or "").strip()
            claim["corrected_claim"] = revised_text
            claim["corrected_claim_verified"] = True
            claim["verified"] = True
            claim["human_approval"] = {
                "decision": "approved_as_revised",
                "revised_claim": revised_text,
                "limitations": limitations,
            }
            approved_ids.append(fid)
            approved_claims.append(claim)
            decision_summary[fid] = "approved_as_revised"
        else:
            raise EvidenceReviewError(f"Unsupported review decision {raw_dec!r} for claim {fid!r}.")

    if not approved_claims:
        raise EvidenceReviewError("Cannot approve evidence: no claims remain approved.")

    required_ev = [
        str(r) for r in (orig_report.get("required_evidence") or []) if isinstance(r, str) and r.strip()
    ]
    _check_essential_coverage(required_ev, approved_claims, excluded_claims)

    reviewed["verified"] = True
    reviewed["human_approved"] = True
    reviewed["human_review"] = {
        "reviewed_at": utc_now_iso(),
        "notes": notes.strip(),
        "original_report_path": str(ver_path),
        "original_report_hash": original_hash,
        "approved_fact_ids": approved_ids,
        "excluded_fact_ids": excluded_ids,
        "decisions": decision_summary,
    }

    reviewed_path = ver_path.with_name(f"{ver_path.stem}_reviewed.json")
    _atomic_write_json(reviewed_path, reviewed)
    reviewed_hash = _file_sha256(reviewed_path)

    prev_hash = str(state.evidence_review.get("approved_hash") or "")
    if (
        (prev_hash and prev_hash != reviewed_hash)
        or state.stages.get("script", {}).get("status") not in ("pending", None)
    ):
        state.invalidate_from("script")

    state.reviewed_evidence_path = str(reviewed_path)
    state.evidence_review = {
        "status": "approved",
        "notes": notes.strip(),
        "rejection_reason": "",
        "approved_hash": reviewed_hash,
        "original_report_hash": original_hash,
    }
    if state.status in ("pending_evidence_approval", "evidence_rejected", "running"):
        state.status = "pending_script_approval"

    saved_path = save_state(state, s_path)
    _sync_job_store(state, saved_path, job_store)
    return state


def reject_evidence(
    state_path: Path | str,
    *,
    reason: str,
    job_store: JobStore | None = None,
) -> PipelineState:
    """Reject verification evidence, clear approval hashes, and invalidate downstream stages."""
    clean_reason = str(reason or "").strip()
    if not clean_reason:
        raise EvidenceReviewError("Rejection reason must be non-empty.")

    s_path = Path(state_path)
    if not s_path.exists():
        raise EvidenceReviewError(f"Pipeline state file not found: {s_path}")
    state = load_state(s_path)

    if state.stages.get("script", {}).get("status") not in ("pending", None):
        state.invalidate_from("script")

    state.reviewed_evidence_path = ""
    state.evidence_review = {
        "status": "rejected",
        "notes": "",
        "rejection_reason": clean_reason,
        "approved_hash": "",
        "original_report_hash": "",
    }
    state.status = "evidence_rejected"

    saved_path = save_state(state, s_path)
    _sync_job_store(state, saved_path, job_store)
    return state


def has_valid_evidence_approval(state: PipelineState) -> bool:
    """Return True only when research stages are current, evidence is approved, and hashes match."""
    if not _research_stages_completed(state):
        return False
    if state.evidence_review.get("status") != "approved":
        return False

    ver_raw = str(state.verification_report_path or "").strip()
    rev_raw = str(state.reviewed_evidence_path or "").strip()
    if not ver_raw or not rev_raw:
        return False

    ver_path = Path(ver_raw)
    rev_path = Path(rev_raw)
    if not ver_path.exists() or not ver_path.is_file() or not rev_path.exists() or not rev_path.is_file():
        return False

    expected_orig_hash = str(state.evidence_review.get("original_report_hash") or "")
    expected_rev_hash = str(state.evidence_review.get("approved_hash") or "")
    if not expected_orig_hash or not expected_rev_hash:
        return False

    if _file_sha256(ver_path) != expected_orig_hash:
        return False
    if _file_sha256(rev_path) != expected_rev_hash:
        return False

    try:
        reviewed = json.loads(rev_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    if not isinstance(reviewed, dict):
        return False
    if reviewed.get("status") == "insufficient_evidence" or reviewed.get("missing_essential_evidence"):
        return False
    if reviewed.get("verified") is not True or reviewed.get("human_approved") is not True:
        return False

    claims = reviewed.get("claims")
    if not isinstance(claims, list) or not any(
        isinstance(c, dict) and c.get("verified") is True for c in claims
    ):
        return False
    return True
