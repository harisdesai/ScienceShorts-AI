"""Atomic JSON state persistence for pipeline jobs."""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

INTELLIGENT_PRE_STAGES: tuple[str, ...] = (
    "query_planning",
    "research",
    "evidence_extraction",
    "verification",
)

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

INTELLIGENT_PIPELINE_STAGES: tuple[str, ...] = INTELLIGENT_PRE_STAGES + PIPELINE_STAGES

DOWNSTREAM_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "query_planning": (
        "research",
        "evidence_extraction",
        "verification",
        "script",
        "audio",
        "shot_plan",
        "images",
        "transcription",
        "captions",
        "overlays",
        "video",
        "audio_mix",
    ),
    "research": (
        "evidence_extraction",
        "verification",
        "script",
        "audio",
        "shot_plan",
        "images",
        "transcription",
        "captions",
        "overlays",
        "video",
        "audio_mix",
    ),
    "evidence_extraction": (
        "verification",
        "script",
        "audio",
        "shot_plan",
        "images",
        "transcription",
        "captions",
        "overlays",
        "video",
        "audio_mix",
    ),
    "verification": (
        "script",
        "audio",
        "shot_plan",
        "images",
        "transcription",
        "captions",
        "overlays",
        "video",
        "audio_mix",
    ),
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


def default_stages(pipeline_mode: str = "legacy") -> dict[str, dict[str, Any]]:
    """Create initial pending stage records for legacy or intelligent mode."""
    stage_names = (
        INTELLIGENT_PIPELINE_STAGES if pipeline_mode == "intelligent" else PIPELINE_STAGES
    )
    return {
        stage: {
            "status": "pending",
            "execution_time": 0.0,
            "error": "",
            "input_hash": "",
            "output_path": "",
            "updated_at": "",
        }
        for stage in stage_names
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
    pipeline_mode: str = "legacy"
    status: str = "pending_script_approval"
    progress: float = 0.0
    query_plan_path: str = ""
    research_report_path: str = ""
    evidence_report_path: str = ""
    verification_report_path: str = ""
    reviewed_evidence_path: str = ""
    script_path: str = ""
    final_video_path: str = ""
    evidence_review: dict[str, str] = field(default_factory=_default_review)
    visual_review: dict[str, str] = field(default_factory=_default_review)
    video_review: dict[str, str] = field(default_factory=_default_review)
    attributions: list[dict[str, Any]] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)
    config_snapshot: dict[str, Any] = field(default_factory=dict)
    stages: dict[str, dict[str, Any]] = field(default_factory=default_stages)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        if self.pipeline_mode == "intelligent":
            ordered = default_stages("intelligent")
            for name, record in self.stages.items():
                if name in ordered and isinstance(record, dict):
                    ordered[name].update(record)
            self.stages = ordered

    def _active_stage_names(self) -> tuple[str, ...]:
        if self.pipeline_mode == "intelligent":
            return INTELLIGENT_PIPELINE_STAGES
        return PIPELINE_STAGES

    def recalculate_progress(self) -> None:
        active_stages = self._active_stage_names()
        completed = sum(
            1 for s in active_stages if self.stages.get(s, {}).get("status") == "completed"
        )
        self.progress = round(completed / len(active_stages), 3)
        self.updated_at = utc_now_iso()

    def invalidate_from(self, stage_name: str) -> None:
        """Mark stage_name and its dependent downstream stages as invalidated."""
        targets = (stage_name,) + DOWNSTREAM_DEPENDENCIES.get(stage_name, ())
        for name in targets:
            if name in self.stages and self.stages[name]["status"] != "pending":
                self.stages[name]["status"] = "invalidated"
                self.stages[name]["error"] = ""
                self.stages[name]["input_hash"] = ""
                self.stages[name]["output_path"] = ""
        if "query_planning" in targets:
            self.query_plan_path = ""
        if "research" in targets:
            self.research_report_path = ""
        if "evidence_extraction" in targets:
            self.evidence_report_path = ""
        if "verification" in targets:
            self.verification_report_path = ""
        if "video" in targets or "audio_mix" in targets:
            self.final_video_path = ""
        if stage_name in INTELLIGENT_PRE_STAGES:
            self.evidence_review = _default_review()
            self.reviewed_evidence_path = ""
        if stage_name in (*INTELLIGENT_PRE_STAGES, "script", "audio", "shot_plan", "images"):
            self.visual_review = _default_review()
        self.video_review = _default_review()
        self.recalculate_progress()

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "topic": self.topic,
            "pipeline_mode": self.pipeline_mode,
            "status": self.status,
            "progress": self.progress,
            "query_plan_path": self.query_plan_path,
            "research_report_path": self.research_report_path,
            "evidence_report_path": self.evidence_report_path,
            "verification_report_path": self.verification_report_path,
            "reviewed_evidence_path": self.reviewed_evidence_path,
            "script_path": self.script_path,
            "final_video_path": self.final_video_path,
            "evidence_review": self.evidence_review,
            "visual_review": self.visual_review,
            "video_review": self.video_review,
            "attributions": self.attributions,
            "facts": self.facts,
            "config_snapshot": self.config_snapshot,
            "stages": self.stages,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineState":
        pipeline_mode = str(data.get("pipeline_mode") or "legacy")
        stages = default_stages(pipeline_mode)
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
            pipeline_mode=pipeline_mode,
            status=str(data.get("status", "pending_script_approval")),
            progress=float(data.get("progress", 0.0)),
            query_plan_path=str(data.get("query_plan_path", "")),
            research_report_path=str(data.get("research_report_path", "")),
            evidence_report_path=str(data.get("evidence_report_path", "")),
            verification_report_path=str(data.get("verification_report_path", "")),
            reviewed_evidence_path=str(data.get("reviewed_evidence_path", "")),
            script_path=str(data.get("script_path", "")),
            final_video_path=final_video_path,
            evidence_review=dict(data.get("evidence_review") or _default_review()),
            visual_review=dict(data.get("visual_review") or _default_review()),
            video_review=dict(data.get("video_review") or _default_review()),
            attributions=list(data.get("attributions") or []),
            facts=list(data.get("facts") or []),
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
