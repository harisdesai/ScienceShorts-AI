"""Scene-level audio generation for approved science YouTube Shorts scripts."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

from src.tts.engine import DEFAULT_DEVICE, DEFAULT_SPEED, DEFAULT_VOICE, KokoroTTS, TTSError

MIN_SHORT_DURATION = 30.0
MAX_SHORT_DURATION = 60.0


class SceneAudioError(Exception):
    """Raised when script validation or scene-level audio generation fails."""


def _load_approved_script(script_path: Path) -> dict[str, Any]:
    if not script_path.exists():
        raise SceneAudioError(f"Script file not found: {script_path}")

    try:
        script = json.loads(script_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SceneAudioError(f"Failed to read script JSON {script_path}: {exc}") from exc

    if not isinstance(script, dict):
        raise SceneAudioError(f"Script JSON must be an object: {script_path}")

    review = script.get("review")
    status = review.get("status") if isinstance(review, dict) else None
    if status != "approved":
        raise SceneAudioError(
            f"Script {script_path.name} is not approved for audio generation "
            f"(review.status={status!r})"
        )

    scenes = script.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise SceneAudioError(f"Script {script_path.name} has no scenes")

    return script


def generate_scene_audio(
    script_path: Path | str,
    *,
    tts: KokoroTTS | None = None,
    output_root: Path | str = Path("outputs/audio"),
    voice: str = DEFAULT_VOICE,
    speed: float = DEFAULT_SPEED,
    script_id: str | None = None,
) -> dict[str, Any]:
    """Generate sequential WAV files and audio_manifest.json for an approved script."""
    source_path = Path(script_path)
    script = _load_approved_script(source_path)

    resolved_id = (script_id or source_path.stem).strip()
    if not resolved_id:
        raise SceneAudioError("Unable to resolve non-empty script_id")

    output_dir = Path(output_root) / resolved_id
    output_dir.mkdir(parents=True, exist_ok=True)

    engine = tts or KokoroTTS(voice=voice, device=DEFAULT_DEVICE, speed=speed)
    created_files: list[Path] = []
    manifest_scenes: list[dict[str, Any]] = []
    running_time = 0.0
    sample_rate: int | None = None
    effective_voice = voice

    try:
        for idx, scene in enumerate(script["scenes"], start=1):
            if not isinstance(scene, dict):
                raise SceneAudioError(f"Scene {idx} must be a JSON object")

            scene_id = scene.get("scene_id", idx)
            narration = scene.get("narration")
            if not isinstance(narration, str) or not narration.strip():
                raise SceneAudioError(f"Scene {scene_id} is missing non-empty 'narration'")

            wav_path = output_dir / f"scene_{int(scene_id):02d}.wav"
            result = engine.synthesize(
                narration,
                wav_path,
                voice=voice,
                speed=speed,
            )
            created_files.append(result.output_path)

            start_time = round(running_time, 3)
            end_time = round(running_time + result.duration_seconds, 3)
            running_time = end_time
            sample_rate = result.sample_rate
            effective_voice = result.voice

            manifest_scenes.append(
                {
                    "scene_id": scene_id,
                    "audio_path": str(result.output_path),
                    "duration": result.duration_seconds,
                    "start_time": start_time,
                    "end_time": end_time,
                }
            )
    except Exception as exc:
        for path in created_files:
            if path.exists():
                try:
                    path.unlink()
                except OSError:
                    pass
        if isinstance(exc, SceneAudioError):
            raise
        raise SceneAudioError(
            f"Scene audio generation failed after {len(created_files)} scene(s): {exc}"
        ) from exc
    finally:
        engine.release()

    total_duration = round(running_time, 3)
    duration_warnings: list[str] = []
    if total_duration < MIN_SHORT_DURATION or total_duration > MAX_SHORT_DURATION:
        msg = (
            f"Total narration duration ({total_duration:.3f}s) is outside the "
            f"{MIN_SHORT_DURATION:.0f}-{MAX_SHORT_DURATION:.0f}s Shorts target range."
        )
        duration_warnings.append(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)

    manifest: dict[str, Any] = {
        "script_id": resolved_id,
        "script_path": str(source_path),
        "voice": effective_voice,
        "sample_rate": sample_rate,
        "total_duration": total_duration,
        "warnings": duration_warnings,
        "scenes": manifest_scenes,
    }

    manifest_path = output_dir / "audio_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    manifest["manifest_path"] = str(manifest_path)
    return manifest
