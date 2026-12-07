"""Lightweight human review workflow for generated science Shorts scripts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REVIEW_STATUSES: tuple[str, ...] = ("pending_review", "approved", "rejected")

ALLOWED_TRANSITIONS: dict[str, tuple[str, ...]] = {
    "pending_review": ("approved", "rejected"),
    "rejected": ("pending_review",),
    "approved": ("rejected",),
}


class ReviewError(ValueError):
    """Raised when a review status or transition is invalid."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_initial_review() -> dict[str, str]:
    """Create the default review metadata for every newly generated script."""
    return {
        "status": "pending_review",
        "notes": "",
        "rejection_reason": "",
        "updated_at": _utc_now_iso(),
    }


def update_review_status(
    script: dict[str, Any],
    new_status: str,
    *,
    notes: str = "",
    rejection_reason: str = "",
) -> dict[str, Any]:
    """Validate and apply a review status transition on a script dict."""
    if new_status not in REVIEW_STATUSES:
        raise ReviewError(
            f"Unsupported review status {new_status!r}; expected one of {REVIEW_STATUSES}"
        )

    review = script.get("review")
    if not isinstance(review, dict):
        raise ReviewError("Script is missing 'review' metadata object")

    current_status = review.get("status")
    if current_status not in REVIEW_STATUSES:
        raise ReviewError(f"Invalid current review status {current_status!r}")

    allowed = ALLOWED_TRANSITIONS.get(current_status, ())
    if new_status not in allowed:
        raise ReviewError(
            f"Invalid review transition from {current_status!r} to {new_status!r}"
        )

    clean_reason = rejection_reason.strip()
    clean_notes = notes.strip()

    if new_status == "rejected" and not clean_reason:
        raise ReviewError("A non-empty 'rejection_reason' is required when rejecting a script")

    updated_review = {
        "status": new_status,
        "notes": clean_notes if clean_notes else review.get("notes", ""),
        "rejection_reason": clean_reason if new_status == "rejected" else "",
        "updated_at": _utc_now_iso(),
    }
    script["review"] = updated_review
    return script


def review_script_file(
    file_path: Path | str,
    new_status: str,
    *,
    notes: str = "",
    rejection_reason: str = "",
) -> dict[str, Any]:
    """Load a saved script JSON, apply a review transition, and persist it."""
    path = Path(file_path)
    script = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(script, dict):
        raise ReviewError(f"Expected JSON object in {path}")
    updated = update_review_status(
        script,
        new_status,
        notes=notes,
        rejection_reason=rejection_reason,
    )
    path.write_text(json.dumps(updated, indent=2, ensure_ascii=False), encoding="utf-8")
    return updated
