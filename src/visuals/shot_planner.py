"""Backward-compatible multi-shot visual planner backed by script and audio manifests."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

SHOT_TYPES: tuple[str, ...] = (
    "wide_shot",
    "close_up",
    "detail_shot",
    "environmental_shot",
    "scientific_illustration",
)

CAMERA_MOVEMENTS: tuple[str, ...] = (
    "zoom_in",
    "zoom_out",
    "pan_left",
    "pan_right",
    "static",
)

DEFAULT_NEGATIVE_PROMPT = (
    "distorted planet, duplicate planets, multiple Earths, text, numbers, labels, "
    "watermark, excessive glow, neon, abstract shapes, blurry, low quality, "
    "unrealistic geometry, deformed"
)

CINEMATIC_DOC_STYLE = (
    "cinematic science documentary style, realistic natural lighting, sharp detail, 9:16 vertical"
)

_SHOT_TYPE_TAGS: dict[str, str] = {
    "wide_shot": "wide shot",
    "close_up": "close-up",
    "detail_shot": "detail shot",
    "environmental_shot": "environmental view",
    "scientific_illustration": "realistic scientific visualization",
}

_BANNED_STYLE_WORDS_RE = re.compile(
    r"\b(glowing|neon|abstract|magical|fantasy|dramatic|high-detail|cinematic 3D scientific visualization)\b",
    re.IGNORECASE,
)


class ShotPlanError(Exception):
    """Raised when script/audio validation or shot planning fails."""


def compute_shot_count(
    scene_duration: float,
    *,
    target_shot_duration: float = 3.0,
    min_shot_duration: float = 2.0,
    max_shot_duration: float = 4.0,
) -> int:
    """Choose a shot count so individual shots stay close to 2-4 seconds."""
    if scene_duration <= 0:
        raise ShotPlanError(f"scene_duration must be positive, got {scene_duration}")
    if scene_duration <= max_shot_duration:
        return 1

    count = max(1, round(scene_duration / target_shot_duration))
    while count > 1 and (scene_duration / count) < min_shot_duration:
        count -= 1
    while (scene_duration / count) > max_shot_duration:
        count += 1
    return count


def split_scene_duration(
    scene_duration: float,
    scene_start: float,
    shot_count: int,
) -> list[tuple[float, float, float]]:
    """Split a scene duration into shot_count (duration, start_time, end_time) tuples."""
    if shot_count < 1:
        raise ShotPlanError(f"shot_count must be >= 1, got {shot_count}")

    base = round(scene_duration / shot_count, 3)
    running = round(scene_start, 3)
    target_end = round(scene_start + scene_duration, 3)
    slices: list[tuple[float, float, float]] = []

    for idx in range(shot_count):
        if idx == shot_count - 1:
            end_t = target_end
            dur = round(end_t - running, 3)
        else:
            dur = base
            end_t = round(running + dur, 3)
        slices.append((dur, running, end_t))
        running = end_t

    return slices


def _sanitize_prompt_fragment(text: str) -> str:
    cleaned = _BANNED_STYLE_WORDS_RE.sub("", text)
    cleaned = cleaned.replace("9:16 vertical composition", "")
    return " ".join(cleaned.split()).strip(" ,.;:")


def format_sd15_prompt(subject: str, *, shot_type: str | None = None) -> str:
    """Build a concise, subject-first SD 1.5 prompt with a consistent documentary aesthetic."""
    clean_subject = _sanitize_prompt_fragment(subject)
    if not clean_subject:
        raise ShotPlanError("Shot subject must be non-empty")
    parts = [clean_subject]
    if shot_type and shot_type in _SHOT_TYPE_TAGS:
        parts.append(_SHOT_TYPE_TAGS[shot_type])
    parts.append(CINEMATIC_DOC_STYLE)
    return ", ".join(parts)


def _build_shot_prompt(
    scene: dict[str, Any],
    shot_type: str,
    shot_index_in_scene: int,
    total_shots_in_scene: int,
) -> str:
    base_subject = _sanitize_prompt_fragment(str(scene.get("image_prompt", "")))
    if not base_subject:
        base_subject = "Earth from space"
    return format_sd15_prompt(base_subject, shot_type=shot_type)


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.exists():
        raise ShotPlanError(f"{label} not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ShotPlanError(f"Failed to parse {label} {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ShotPlanError(f"{label} must be a JSON object: {path}")
    return data


class ShotPlanner:
    """Plans 2-4 second visual shots aligned with actual scene audio durations."""

    def __init__(
        self,
        *,
        target_shot_duration: float = 3.0,
        min_shot_duration: float = 2.0,
        max_shot_duration: float = 4.0,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    ) -> None:
        self.target_shot_duration = target_shot_duration
        self.min_shot_duration = min_shot_duration
        self.max_shot_duration = max_shot_duration
        self.negative_prompt = negative_prompt

    def plan(
        self,
        script_path: Path | str,
        audio_manifest_path: Path | str,
        *,
        output_root: Path | str = Path("outputs/images"),
        require_approved: bool = True,
    ) -> dict[str, Any]:
        """Generate and atomically save shot_manifest.json from an approved script and audio manifest."""
        s_path = Path(script_path)
        a_path = Path(audio_manifest_path)

        script = _load_json(s_path, "script")
        audio_manifest = _load_json(a_path, "audio_manifest")

        if require_approved:
            status = (script.get("review") or {}).get("status")
            if status != "approved":
                raise ShotPlanError(
                    f"Script {s_path.name} must be approved before shot planning (status={status!r})"
                )

        script_id = str(audio_manifest.get("script_id") or s_path.stem).strip()
        if not script_id:
            raise ShotPlanError("Unable to resolve non-empty script_id")

        script_scenes = script.get("scenes")
        audio_scenes = audio_manifest.get("scenes")
        if not isinstance(script_scenes, list) or not script_scenes:
            raise ShotPlanError("Script has no scenes")
        if not isinstance(audio_scenes, list) or len(audio_scenes) != len(script_scenes):
            raise ShotPlanError("Script scene count does not match audio manifest scene count")

        shots: list[dict[str, Any]] = []
        global_shot_id = 1
        prev_shot_type: str | None = None
        prev_movement: str | None = None

        for idx, (s_scene, a_scene) in enumerate(zip(script_scenes, audio_scenes), start=1):
            s_id = s_scene.get("scene_id")
            a_id = a_scene.get("scene_id")
            if s_id != a_id:
                raise ShotPlanError(f"Scene ID mismatch at position {idx}: script={s_id!r}, audio={a_id!r}")

            duration = float(a_scene.get("duration", 0.0))
            start_time = float(a_scene.get("start_time", 0.0))
            if duration <= 0:
                raise ShotPlanError(f"Scene {s_id} has non-positive audio duration: {duration}")

            shot_count = compute_shot_count(
                duration,
                target_shot_duration=self.target_shot_duration,
                min_shot_duration=self.min_shot_duration,
                max_shot_duration=self.max_shot_duration,
            )
            timing_slices = split_scene_duration(duration, start_time, shot_count)

            for sub_idx, (shot_dur, shot_start, shot_end) in enumerate(timing_slices):
                shot_type = SHOT_TYPES[(global_shot_id - 1) % len(SHOT_TYPES)]
                if shot_type == prev_shot_type:
                    shot_type = SHOT_TYPES[global_shot_id % len(SHOT_TYPES)]
                prev_shot_type = shot_type

                movement = CAMERA_MOVEMENTS[(global_shot_id - 1) % len(CAMERA_MOVEMENTS)]
                if movement == prev_movement:
                    movement = CAMERA_MOVEMENTS[global_shot_id % len(CAMERA_MOVEMENTS)]
                prev_movement = movement

                prompt = _build_shot_prompt(s_scene, shot_type, sub_idx, shot_count)
                shots.append(
                    {
                        "shot_id": global_shot_id,
                        "scene_id": s_id,
                        "shot_type": shot_type,
                        "start_time": shot_start,
                        "end_time": shot_end,
                        "duration": shot_dur,
                        "image_prompt": prompt,
                        "negative_prompt": self.negative_prompt,
                        "camera_movement": movement,
                    }
                )
                global_shot_id += 1

        total_duration = round(sum(s["duration"] for s in shots), 3)
        manifest: dict[str, Any] = {
            "script_id": script_id,
            "script_path": str(s_path),
            "audio_manifest_path": str(a_path),
            "scene_count": len(script_scenes),
            "total_shots": len(shots),
            "total_duration": total_duration,
            "shots": shots,
        }

        root_dir = Path(output_root)
        root_dir.mkdir(parents=True, exist_ok=True)
        final_dir = root_dir / script_id
        final_path = final_dir / "shot_manifest.json"

        with tempfile.TemporaryDirectory(dir=root_dir, prefix=f".staging_shots_{script_id}_") as tmp:
            staged = Path(tmp) / "shot_manifest.json"
            staged.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
            final_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staged), str(final_path))

        manifest["manifest_path"] = str(final_path)
        return manifest


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".staging_shots_") as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        shutil.move(str(staged), str(path))


def edit_shot_manifest(
    manifest: dict[str, Any],
    shot_edits: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Update per-shot prompts or negative prompts while preserving timings, IDs, and movements."""
    import copy

    updated = copy.deepcopy(manifest)
    shots = updated.get("shots")
    if not isinstance(shots, list) or not shots:
        raise ShotPlanError("Shot manifest has no shots to edit")

    shots_by_id = {s.get("shot_id"): s for s in shots if isinstance(s, dict) and "shot_id" in s}
    for shot_id, patch in shot_edits.items():
        if shot_id not in shots_by_id:
            raise ShotPlanError(f"Unknown shot_id {shot_id!r} in shot_edits")
        target = shots_by_id[shot_id]
        if "subject" in patch:
            target["image_prompt"] = format_sd15_prompt(
                str(patch["subject"]),
                shot_type=target.get("shot_type"),
            )
        elif "image_prompt" in patch:
            prompt = str(patch["image_prompt"]).strip()
            if not prompt:
                raise ShotPlanError(f"Shot {shot_id} 'image_prompt' must be non-empty")
            target["image_prompt"] = prompt

        if "negative_prompt" in patch:
            neg = str(patch["negative_prompt"]).strip()
            if not neg:
                raise ShotPlanError(f"Shot {shot_id} 'negative_prompt' must be non-empty")
            target["negative_prompt"] = neg

    return updated


def edit_shot_manifest_file(
    manifest_path: Path | str,
    shot_edits: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Load shot_manifest.json, apply per-shot prompt edits, and save atomically."""
    path = Path(manifest_path)
    manifest = _load_json(path, "shot_manifest")
    updated = edit_shot_manifest(manifest, shot_edits)
    _atomic_write_json(path, updated)
    updated["manifest_path"] = str(path)
    return updated


def plan_shots(
    script_path: Path | str,
    audio_manifest_path: Path | str,
    *,
    output_root: Path | str = Path("outputs/images"),
    require_approved: bool = True,
) -> dict[str, Any]:
    """Convenience wrapper around ShotPlanner.plan."""
    return ShotPlanner().plan(
        script_path,
        audio_manifest_path,
        output_root=output_root,
        require_approved=require_approved,
    )
