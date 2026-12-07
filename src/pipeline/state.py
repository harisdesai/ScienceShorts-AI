"""Atomic JSON state persistence for pipeline jobs."""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PIPELINE_STAGES: tuple[str, ...] = (
    "script",
    "audio",
    "shot_plan",
    "images",
    "transcription",
    "captions",
    "overlays",
    "video",
    "audio_mix",
)

DOWNSTREAM_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "script": (
        "audio",
        "shot_plan",
        "images",
        "transcription",
        "captions",
        "overlays",
        "video",
        "audio_mix",
    ),
    "audio": ("shot_plan", "transcription", "captions", "video", "audio_mix"),
    "shot_plan": ("images", "video", "audio_mix"),
    "images": ("video", "audio_mix"),
    "transcription": ("captions", "video", "audio_mix"),
    "captions": ("video", "audio_mix"),
    "overlays": ("video", "audio_mix"),
    "video": ("audio_mix",),
    "audio_mix": (),
}


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def default_stages() -> dict[str, dict[str, Any]]:
    """Create initial pending stage records."""
    return {
        stage: {
            "status": "pending",
            "execution_time": 0.0,
            "error": "",
            "input_hash": "",
            "output_path": "",
            "updated_at": "",
        }
        for stage in PIPELINE_STAGES
    }


def _default_review() -> dict[str, str]:
    return {
        "status": "pending_review",
        "notes": "",
        "rejection_reason": "",
        "approved_hash": "",
    }


@dataclass
class PipelineState:
    """Serializable state for a single ScienceShorts-AI generation job."""

    job_id: str
    topic: str
    status: str = "pending_script_approval"
    progress: float = 0.0
    script_path: str = ""
    final_video_path: str = ""
    visual_review: dict[str, str] = field(default_factory=_default_review)
    video_review: dict[str, str] = field(default_factory=_default_review)
    attributions: list[dict[str, Any]] = field(default_factory=list)
    config_snapshot: dict[str, Any] = field(default_factory=dict)
    stages: dict[str, dict[str, Any]] = field(default_factory=default_stages)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def recalculate_progress(self) -> None:
        completed = sum(
            1 for s in PIPELINE_STAGES if self.stages.get(s, {}).get("status") == "completed"
        )
        self.progress = round(completed / len(PIPELINE_STAGES), 3)
        self.updated_at = utc_now_iso()

    def invalidate_from(self, stage_name: str) -> None:
        """Mark stage_name and its dependent downstream stages as invalidated."""
        targets = (stage_name,) + DOWNSTREAM_DEPENDENCIES.get(stage_name, ())
        for name in targets:
            if name in self.stages and self.stages[name]["status"] != "pending":
                self.stages[name]["status"] = "invalidated"
                self.stages[name]["error"] = ""
        if "video" in targets or "audio_mix" in targets:
            self.final_video_path = ""
        if stage_name in ("script", "audio", "shot_plan", "images"):
            self.visual_review = _default_review()
        self.video_review = _default_review()
        self.recalculate_progress()

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "topic": self.topic,
            "status": self.status,
            "progress": self.progress,
            "script_path": self.script_path,
            "final_video_path": self.final_video_path,
            "visual_review": self.visual_review,
            "video_review": self.video_review,
            "attributions": self.attributions,
            "config_snapshot": self.config_snapshot,
            "stages": self.stages,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineState":
        stages = default_stages()
        for name, record in (data.get("stages") or {}).items():
            if name in stages and isinstance(record, dict):
                stages[name].update(record)
        final_video_path = str(data.get("final_video_path", ""))
        if (
            stages.get("video", {}).get("status") != "completed"
            or stages.get("audio_mix", {}).get("status") != "completed"
        ):
            final_video_path = ""

        return cls(
            job_id=str(data["job_id"]),
            topic=str(data["topic"]),
            status=str(data.get("status", "pending_script_approval")),
            progress=float(data.get("progress", 0.0)),
            script_path=str(data.get("script_path", "")),
            final_video_path=final_video_path,
            visual_review=dict(data.get("visual_review") or _default_review()),
            video_review=dict(data.get("video_review") or _default_review()),
            attributions=list(data.get("attributions") or []),
            config_snapshot=dict(data.get("config_snapshot") or {}),
            stages=stages,
            created_at=str(data.get("created_at", utc_now_iso())),
            updated_at=str(data.get("updated_at", utc_now_iso())),
        )


def save_state(state: PipelineState, state_path: Path | str) -> Path:
    """Persist pipeline state atomically to JSON."""
    target = Path(state_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    state.recalculate_progress()

    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".staging_state_") as tmp:
        staged = Path(tmp) / target.name
        staged.write_text(
            json.dumps(state.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        shutil.move(str(staged), str(target))
    return target


def load_state(state_path: Path | str) -> PipelineState:
    """Load pipeline state from JSON."""
    path = Path(state_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    return PipelineState.from_dict(data)
