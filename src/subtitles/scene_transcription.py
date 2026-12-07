"""Scene-level Faster Whisper transcription using audio_manifest.json."""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.subtitles.transcriber import TranscriptionError, WhisperTranscriber

DURATION_TAIL_TOLERANCE = 0.5

_ONES: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_SCALES: dict[str, int] = {
    "hundred": 100,
    "thousand": 1000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}

_UK_TO_US_SPELLINGS: dict[str, str] = {
    "travelling": "traveling",
    "travelled": "traveled",
    "traveller": "traveler",
    "cancelled": "canceled",
    "cancelling": "canceling",
    "modelling": "modeling",
    "modelled": "modeled",
    "labelling": "labeling",
    "labelled": "labeled",
    "colour": "color",
    "colours": "colors",
    "behaviour": "behavior",
    "behaviours": "behaviors",
    "flavour": "flavor",
    "vapour": "vapor",
    "centre": "center",
    "centres": "centers",
    "kilometre": "kilometer",
    "kilometres": "kilometers",
    "metre": "meter",
    "metres": "meters",
    "litre": "liter",
    "litres": "liters",
    "analyse": "analyze",
    "analysed": "analyzed",
    "organise": "organize",
    "organised": "organized",
    "stabilise": "stabilize",
    "stabilised": "stabilized",
    "defence": "defense",
    "grey": "gray",
}


class SceneTranscriptionError(Exception):
    """Raised when audio manifest validation or scene transcription fails."""


def _is_number_word(token: str) -> bool:
    return token in _ONES or token in _TENS or token in _SCALES


def _words_to_number_str(num_tokens: list[str]) -> str:
    total = 0
    current = 0
    for tok in num_tokens:
        if tok in _ONES:
            current += _ONES[tok]
        elif tok in _TENS:
            current += _TENS[tok]
        elif tok == "hundred":
            current = (current or 1) * 100
        elif tok in _SCALES:
            scale = _SCALES[tok]
            total += (current or 1) * scale
            current = 0
    return str(total + current)


def _normalize_tokens(text: str) -> list[str]:
    """Normalize numbers (words/digits/commas) and UK/US spellings for comparison only."""
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    raw_tokens = re.findall(r"\b[\w']+\b", cleaned)

    normalized: list[str] = []
    idx = 0
    while idx < len(raw_tokens):
        tok = raw_tokens[idx]
        if _is_number_word(tok):
            num_group = [tok]
            idx += 1
            while idx < len(raw_tokens):
                nxt = raw_tokens[idx]
                if _is_number_word(nxt):
                    num_group.append(nxt)
                    idx += 1
                elif nxt == "and" and idx + 1 < len(raw_tokens) and _is_number_word(raw_tokens[idx + 1]):
                    idx += 1
                else:
                    break
            normalized.append(_words_to_number_str(num_group))
            continue

        normalized.append(_UK_TO_US_SPELLINGS.get(tok, tok))
        idx += 1

    return normalized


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


def _atomic_write_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".staging_t_") as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        shutil.move(str(staged), str(path))


def compute_audio_manifest_hash(audio_manifest_path: Path | str) -> str:
    """Compute SHA-256 of the audio manifest JSON file for stale-review detection."""
    path = Path(audio_manifest_path)
    if not path.exists() or not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_transcription_content_hash(manifest: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 of transcription content excluding review metadata."""
    scenes_core: list[dict[str, Any]] = []
    for scene in manifest.get("scenes") or []:
        if not isinstance(scene, dict):
            continue
        scenes_core.append(
            {
                "scene_id": scene.get("scene_id"),
                "audio_path": scene.get("audio_path"),
                "transcribed_text": scene.get("transcribed_text"),
                "expected_narration": scene.get("expected_narration"),
                "has_mismatch": bool(scene.get("has_mismatch")),
                "word_match_ratio": scene.get("word_match_ratio"),
                "words": [
                    {
                        "word": w.get("word"),
                        "start": w.get("start"),
                        "end": w.get("end"),
                        "global_start": w.get("global_start"),
                        "global_end": w.get("global_end"),
                    }
                    for w in (scene.get("words") or [])
                    if isinstance(w, dict)
                ],
            }
        )
    core = {
        "script_id": manifest.get("script_id"),
        "audio_manifest_path": manifest.get("audio_manifest_path"),
        "mismatched_scenes": manifest.get("mismatched_scenes") or [],
        "scenes": scenes_core,
    }
    raw = json.dumps(core, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def has_valid_transcription_review(
    manifest: dict[str, Any],
    *,
    audio_manifest_path: Path | str | None = None,
) -> bool:
    """Return True only when all mismatches are explicitly resolved and hashes match."""
    review = manifest.get("transcription_review")
    if not isinstance(review, dict):
        return False
    if review.get("status") != "resolved" or review.get("confirmed") is not True:
        return False
    if not str(review.get("notes") or "").strip():
        return False

    mismatched_ids = set(manifest.get("mismatched_scenes") or [])
    for scene in manifest.get("scenes") or []:
        if isinstance(scene, dict) and scene.get("has_mismatch"):
            mismatched_ids.add(scene.get("scene_id"))

    resolved_ids = set(review.get("resolved_scenes") or [])
    if not mismatched_ids.issubset(resolved_ids):
        return False

    if review.get("transcription_hash") != compute_transcription_content_hash(manifest):
        return False

    resolved_audio = audio_manifest_path or manifest.get("audio_manifest_path")
    if resolved_audio:
        audio_hash = compute_audio_manifest_hash(resolved_audio)
        if not audio_hash or review.get("audio_hash") != audio_hash:
            return False

    return True


def update_caption_words(
    manifest_path: Path | str,
    *,
    scene_id: int,
    updated_words: list[str],
) -> dict[str, Any]:
    """Update caption display words for a scene while preserving timestamps and original transcription."""
    path = Path(manifest_path)
    if not path.exists():
        raise SceneTranscriptionError(f"Transcription manifest not found: {path}")

    manifest = json.loads(path.read_text(encoding="utf-8"))
    target_scene = next(
        (
            s
            for s in (manifest.get("scenes") or [])
            if isinstance(s, dict) and s.get("scene_id") == scene_id
        ),
        None,
    )
    if target_scene is None:
        raise SceneTranscriptionError(f"Scene {scene_id} not found in {path}")

    words = target_scene.get("words") or []
    if len(updated_words) != len(words):
        raise SceneTranscriptionError(
            f"Expected {len(words)} words for scene {scene_id}, got {len(updated_words)}"
        )

    cleaned_words = [str(w).strip() for w in updated_words]
    if any(not w for w in cleaned_words):
        raise SceneTranscriptionError("Caption words must not be empty.")

    if "original_words" not in target_scene:
        target_scene["original_words"] = [str(w.get("word", "")) for w in words]

    for word_entry, new_word in zip(words, cleaned_words):
        word_entry["word"] = new_word

    # Require fresh human confirmation after editing caption words.
    manifest.pop("transcription_review", None)
    _atomic_write_manifest(path, manifest)
    return manifest


def resolve_transcription_review(
    manifest_path: Path | str,
    *,
    notes: str,
    confirmed: bool,
    audio_manifest_path: Path | str | None = None,
) -> dict[str, Any]:
    """Persist an explicit human resolution for transcription mismatches tied to content hashes."""
    if confirmed is not True:
        raise SceneTranscriptionError(
            "Explicit human confirmation is required before resolving transcription mismatches."
        )
    clean_notes = notes.strip()
    if not clean_notes:
        raise SceneTranscriptionError(
            "Review notes are required before resolving transcription mismatches."
        )

    path = Path(manifest_path)
    if not path.exists():
        raise SceneTranscriptionError(f"Transcription manifest not found: {path}")

    manifest = json.loads(path.read_text(encoding="utf-8"))
    resolved_audio = audio_manifest_path or manifest.get("audio_manifest_path")
    if not resolved_audio:
        raise SceneTranscriptionError("Audio manifest path is missing from transcription manifest.")
    audio_hash = compute_audio_manifest_hash(resolved_audio)
    if not audio_hash:
        raise SceneTranscriptionError(f"Audio manifest not found: {resolved_audio}")

    mismatched_ids = list(manifest.get("mismatched_scenes") or [])
    for scene in manifest.get("scenes") or []:
        if isinstance(scene, dict) and scene.get("has_mismatch"):
            sid = scene.get("scene_id")
            if sid not in mismatched_ids:
                mismatched_ids.append(sid)

    manifest["transcription_review"] = {
        "status": "resolved",
        "confirmed": True,
        "notes": clean_notes,
        "audio_hash": audio_hash,
        "transcription_hash": compute_transcription_content_hash(manifest),
        "resolved_scenes": mismatched_ids,
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_manifest(path, manifest)
    return manifest
