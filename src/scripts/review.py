"""Lightweight human review and manual editing workflow for science Shorts scripts."""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REVIEW_STATUSES: tuple[str, ...] = ("pending_review", "approved", "rejected")
MANUAL_EDIT_MIN_WORDS = 60

ALLOWED_TRANSITIONS: dict[str, tuple[str, ...]] = {
    "pending_review": ("approved", "rejected"),
    "rejected": ("pending_review",),
    "approved": ("rejected",),
}


class ReviewError(ValueError):
    """Raised when a review status, transition, or manual edit is invalid."""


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


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".staging_script_") as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        shutil.move(str(staged), str(path))


def review_script_file(
    file_path: Path | str,
    new_status: str,
    *,
    notes: str = "",
    rejection_reason: str = "",
) -> dict[str, Any]:
    """Load a saved script JSON, apply a review transition, and persist atomically."""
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
    _atomic_write_json(path, updated)
    return updated


def edit_script(
    script: dict[str, Any],
    *,
    title: str | None = None,
    scene_edits: dict[int, dict[str, Any]] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Manually edit title or scene fields, recalculate durations, revalidate, and reset review."""
    from src.scripts.generator import (
        TARGET_DURATION_SECONDS,
        compute_scene_durations,
        count_words,
        extract_hook,
        validate_script,
    )

    updated = copy.deepcopy(script)

    if title is not None:
        if not isinstance(title, str) or not title.strip():
            raise ReviewError("'title' must be a non-empty string")
        updated["title"] = title.strip()

    scenes = updated.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise ReviewError("Script has no scenes to edit")

    if scene_edits:
        scenes_by_id = {
            s.get("scene_id"): s for s in scenes if isinstance(s, dict) and "scene_id" in s
        }
        for sid, patch in scene_edits.items():
            if sid not in scenes_by_id:
                raise ReviewError(f"Unknown scene_id {sid!r} in scene_edits")
            target_scene = scenes_by_id[sid]
            if "narration" in patch:
                target_scene["narration"] = " ".join(str(patch["narration"]).strip().split())
            if "image_prompt" in patch:
                target_scene["image_prompt"] = " ".join(str(patch["image_prompt"]).strip().split())
            if "fact_ids" in patch:
                raw_fids = patch["fact_ids"]
                if not isinstance(raw_fids, list):
                    raise ReviewError(f"Scene {sid} 'fact_ids' must be a list")
                target_scene["fact_ids"] = [str(f).strip() for f in raw_fids]

    # Recalculate hook and proportional estimated scene durations
    updated["hook"] = extract_hook(str(scenes[0].get("narration", "")))
    word_counts = [count_words(str(s.get("narration", ""))) for s in scenes]
    durations = compute_scene_durations(word_counts, TARGET_DURATION_SECONDS)
    for scene, dur in zip(scenes, durations):
        scene["estimated_duration"] = dur

    # Always reset approval status to pending_review after manual edits
    reset_review = create_initial_review()
    if notes.strip():
        reset_review["notes"] = notes.strip()
    updated["review"] = reset_review

    validate_script(updated, min_words=MANUAL_EDIT_MIN_WORDS)
    return updated


def edit_script_file(
    file_path: Path | str,
    *,
    title: str | None = None,
    scene_edits: dict[int, dict[str, Any]] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Load a script JSON, apply manual edits, revalidate, reset to pending_review, and save atomically."""
    path = Path(file_path)
    script = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(script, dict):
        raise ReviewError(f"Expected JSON object in {path}")
    updated = edit_script(
        script,
        title=title,
        scene_edits=scene_edits,
        notes=notes,
    )
    _atomic_write_json(path, updated)
    return updated
