"""Scene-level Faster Whisper transcription using audio_manifest.json."""

from __future__ import annotations

import difflib
import json
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from src.subtitles.transcriber import TranscriptionError, WhisperTranscriber

DURATION_TAIL_TOLERANCE = 0.5


class SceneTranscriptionError(Exception):
    """Raised when audio manifest validation or scene transcription fails."""


def _normalize_tokens(text: str) -> list[str]:
    return re.findall(r"\b[\w']+\b", text.lower())


def _load_audio_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        raise SceneTranscriptionError(f"Audio manifest not found: {manifest_path}")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SceneTranscriptionError(f"Failed to parse audio manifest {manifest_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise SceneTranscriptionError(f"Audio manifest must be a JSON object: {manifest_path}")
    if not isinstance(data.get("script_id"), str) or not data["script_id"].strip():
        raise SceneTranscriptionError("Audio manifest missing valid 'script_id'")
    scenes = data.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise SceneTranscriptionError("Audio manifest has no scenes")
    return data


def _load_script_narrations(
    script_path: Path | str | None,
    manifest_script_path: Any,
) -> dict[Any, str]:
    resolved_path: Path | None = None
    if script_path is not None:
        resolved_path = Path(script_path)
        if not resolved_path.exists():
            raise SceneTranscriptionError(f"Script file not found: {resolved_path}")
    elif isinstance(manifest_script_path, str) and manifest_script_path.strip():
        candidate = Path(manifest_script_path)
        if candidate.exists():
            resolved_path = candidate

    if resolved_path is None:
        return {}

    try:
        script = json.loads(resolved_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SceneTranscriptionError(f"Failed to parse script JSON {resolved_path}: {exc}") from exc

    narrations: dict[Any, str] = {}
    for scene in script.get("scenes", []):
        if isinstance(scene, dict) and "scene_id" in scene and isinstance(scene.get("narration"), str):
            narrations[scene["scene_id"]] = scene["narration"].strip()
    return narrations


def transcribe_scenes(
    audio_manifest_path: Path | str,
    *,
    script_path: Path | str | None = None,
    transcriber: WhisperTranscriber | None = None,
    output_root: Path | str = Path("outputs/subtitles"),
) -> dict[str, Any]:
    """Transcribe all scenes in audio_manifest.json sequentially and write transcription_manifest.json."""
    manifest_source = Path(audio_manifest_path)
    audio_manifest = _load_audio_manifest(manifest_source)
    script_id = audio_manifest["script_id"].strip()
    narrations = _load_script_narrations(script_path, audio_manifest.get("script_path"))

    root_dir = Path(output_root)
    root_dir.mkdir(parents=True, exist_ok=True)
    final_dir = root_dir / script_id
    final_manifest_path = final_dir / "transcription_manifest.json"

    engine = transcriber or WhisperTranscriber()
    start_clock = time.perf_counter()

    scene_entries: list[dict[str, Any]] = []
    mismatched_scenes: list[Any] = []
    total_words = 0

    try:
        for idx, scene in enumerate(audio_manifest["scenes"], start=1):
            if not isinstance(scene, dict):
                raise SceneTranscriptionError(f"Scene {idx} in audio manifest must be an object")

            scene_id = scene.get("scene_id", idx)
            audio_path = Path(str(scene.get("audio_path", "")))
            if not audio_path.exists():
                raise SceneTranscriptionError(f"Scene {scene_id} audio file missing: {audio_path}")

            duration = scene.get("duration")
            start_offset = scene.get("start_time")
            end_offset = scene.get("end_time")
            if (
                not isinstance(duration, (int, float))
                or isinstance(duration, bool)
                or duration <= 0
            ):
                raise SceneTranscriptionError(f"Scene {scene_id} has invalid duration: {duration!r}")
            if (
                not isinstance(start_offset, (int, float))
                or isinstance(start_offset, bool)
                or start_offset < 0
            ):
                raise SceneTranscriptionError(
                    f"Scene {scene_id} has invalid start_time: {start_offset!r}"
                )

            result = engine.transcribe(audio_path)

            words_payload: list[dict[str, Any]] = []
            for w in result.words:
                if w.start < 0.0 or w.end < w.start or w.end > float(duration) + DURATION_TAIL_TOLERANCE:
                    raise SceneTranscriptionError(
                        f"Scene {scene_id} word {w.word!r} timestamp ({w.start}-{w.end}s) "
                        f"exceeds scene duration ({duration}s)"
                    )
                words_payload.append(
                    {
                        "word": w.word,
                        "start": w.start,
                        "end": w.end,
                        "global_start": round(float(start_offset) + w.start, 3),
                        "global_end": round(float(start_offset) + w.end, 3),
                        "confidence": w.confidence,
                    }
                )

            total_words += len(words_payload)
            expected_narration = narrations.get(scene_id, "")
            has_mismatch = False
            word_match_ratio = 1.0

            if expected_narration:
                expected_tokens = _normalize_tokens(expected_narration)
                transcribed_tokens = _normalize_tokens(result.text)
                word_match_ratio = round(
                    difflib.SequenceMatcher(None, expected_tokens, transcribed_tokens).ratio(),
                    4,
                )
                if expected_tokens != transcribed_tokens:
                    has_mismatch = True
                    mismatched_scenes.append(scene_id)

            scene_entries.append(
                {
                    "scene_id": scene_id,
                    "audio_path": str(audio_path),
                    "start_time": float(start_offset),
                    "end_time": float(end_offset) if isinstance(end_offset, (int, float)) else round(float(start_offset) + float(duration), 3),
                    "duration": float(duration),
                    "transcribed_text": result.text,
                    "expected_narration": expected_narration,
                    "has_mismatch": has_mismatch,
                    "word_match_ratio": word_match_ratio,
                    "word_count": len(words_payload),
                    "words": words_payload,
                }
            )
    except TranscriptionError as exc:
        raise SceneTranscriptionError(f"Scene transcription failed: {exc}") from exc
    finally:
        engine.release()

    processing_time = round(time.perf_counter() - start_clock, 3)
    manifest: dict[str, Any] = {
        "script_id": script_id,
        "audio_manifest_path": str(manifest_source),
        "model": engine.model_size,
        "language": engine.language,
        "total_duration": audio_manifest.get("total_duration"),
        "total_words": total_words,
        "mismatched_scenes": mismatched_scenes,
        "needs_review": bool(mismatched_scenes),
        "processing_time": processing_time,
        "scenes": scene_entries,
    }

    with tempfile.TemporaryDirectory(dir=root_dir, prefix=f".staging_{script_id}_") as tmp:
        staged_manifest = Path(tmp) / "transcription_manifest.json"
        staged_manifest.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        final_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staged_manifest), str(final_manifest_path))

    manifest["manifest_path"] = str(final_manifest_path)
    return manifest
