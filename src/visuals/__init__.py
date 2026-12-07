"""Multi-shot visual planning package for ScienceShorts-AI."""

from src.visuals.shot_planner import (
    CAMERA_MOVEMENTS,
    CINEMATIC_DOC_STYLE,
    DEFAULT_NEGATIVE_PROMPT,
    SHOT_TYPES,
    ShotPlanError,
    ShotPlanner,
    compute_shot_count,
    edit_shot_manifest,
    edit_shot_manifest_file,
    format_sd15_prompt,
    plan_shots,
    split_scene_duration,
)

__all__ = [
    "CAMERA_MOVEMENTS",
    "CINEMATIC_DOC_STYLE",
    "DEFAULT_NEGATIVE_PROMPT",
    "SHOT_TYPES",
    "ShotPlanError",
    "ShotPlanner",
    "compute_shot_count",
    "edit_shot_manifest",
    "edit_shot_manifest_file",
    "format_sd15_prompt",
    "plan_shots",
    "split_scene_duration",
]
