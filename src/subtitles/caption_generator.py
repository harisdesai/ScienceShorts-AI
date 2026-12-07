"""ASS subtitle generator consuming transcription_manifest.json."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.subtitles.caption_style import CaptionStyle, build_ass_header
from src.subtitles.scene_transcription import has_valid_transcription_review


class CaptionError(Exception):
    """Raised when transcription manifest validation or ASS generation fails."""


@dataclass(frozen=True)
class CaptionWord:
    """Single word with global video timestamps."""

    text: str
    global_start: float
    global_end: float


def escape_ass_text(text: str) -> str:
    """Escape ASS override braces, backslashes, and newlines in plain caption text."""
    cleaned = text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return cleaned.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def format_ass_timestamp(seconds: float) -> str:
    """Format seconds as ASS H:MM:SS.cc timestamp."""
    total_cs = max(0, round(float(seconds) * 100))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _apply_case(text: str, style: CaptionStyle) -> str:
    return text.upper() if style.uppercase else text


def _load_and_validate_manifest(
    manifest_path: Path,
    *,
    allow_mismatches: bool,
) -> dict[str, Any]:
    if not manifest_path.exists():
        raise CaptionError(f"Transcription manifest not found: {manifest_path}")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CaptionError(f"Failed to parse transcription manifest {manifest_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise CaptionError(f"Transcription manifest must be a JSON object: {manifest_path}")

    script_id = data.get("script_id")
    if not isinstance(script_id, str) or not script_id.strip():
        raise CaptionError("Transcription manifest missing valid 'script_id'")

    if not allow_mismatches:
        mismatched = data.get("mismatched_scenes") or []
        has_mismatch_flag = bool(data.get("needs_review") or mismatched) or any(
            isinstance(s, dict) and s.get("has_mismatch")
            for s in (data.get("scenes") or [])
        )
        if has_mismatch_flag and not has_valid_transcription_review(data):
            raise CaptionError(
                f"Transcription manifest has unresolved mismatches in scenes {mismatched}; "
                "resolve mismatches or pass allow_mismatches=True"
            )

    scenes = data.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise CaptionError("Transcription manifest has no scenes")

    for idx, scene in enumerate(scenes, start=1):
        if not isinstance(scene, dict):
            raise CaptionError(f"Scene {idx} must be a JSON object")
        if (
            not allow_mismatches
            and scene.get("has_mismatch")
            and not has_valid_transcription_review(data)
        ):
            raise CaptionError(
                f"Scene {scene.get('scene_id', idx)} has an unresolved transcription mismatch"
            )
        words = scene.get("words")
        if not isinstance(words, list) or not words:
            raise CaptionError(f"Scene {scene.get('scene_id', idx)} has no word timestamps")

    return data


def _is_numeric_merge_pair(prev_text: str, curr_text: str) -> bool:
    """Detect split numeric fragments such as ('1,', '670'), ('3.', '14'), or ('100,', '000')."""
    p = prev_text.strip()
    c = curr_text.strip()
    if not p or not c:
        return False
    # Case 1: '1,' + '670' or '3.' + '14' or '100,' + '000'
    if re.fullmatch(r"[\d,]*\d[,.]", p) and re.match(r"^\d+([.,?!:;]*)$", c):
        return True
    # Case 2: '1' + ',670' or '3' + '.14'
    if re.fullmatch(r"[\d,]*\d", p) and re.match(r"^[,.]\d+([.,?!:;]*)$", c):
        return True
    return False


def merge_numeric_tokens(words: list[CaptionWord]) -> list[CaptionWord]:
    """Merge fragmented numeric tokens while preserving original word start/end timestamps."""
    if len(words) < 2:
        return list(words)
    merged: list[CaptionWord] = [words[0]]
    for curr in words[1:]:
        prev = merged[-1]
        if _is_numeric_merge_pair(prev.text, curr.text):
            merged[-1] = CaptionWord(
                text=f"{prev.text}{curr.text}",
                global_start=prev.global_start,
                global_end=max(prev.global_end, curr.global_end),
            )
        else:
            merged.append(curr)
    return merged


def _extract_caption_words(
    manifest: dict[str, Any],
    style: CaptionStyle,
) -> list[list[CaptionWord]]:
    """Extract per-scene CaptionWord lists using actual global timestamps."""
    scenes_words: list[list[CaptionWord]] = []
    for scene in manifest["scenes"]:
        scene_list: list[CaptionWord] = []
        for item in scene["words"]:
            raw_word = str(item.get("word", "")).strip()
            if not raw_word:
                continue
            g_start = float(item.get("global_start", -1.0))
            g_end = float(item.get("global_end", -1.0))
            if g_start < 0.0 or g_end < g_start:
                raise CaptionError(
                    f"Invalid global timestamps for word {raw_word!r}: "
                    f"global_start={g_start}, global_end={g_end}"
                )
            scene_list.append(
                CaptionWord(
                    text=_apply_case(raw_word, style),
                    global_start=round(g_start, 3),
                    global_end=round(g_end, 3),
                )
            )
        if scene_list:
            scenes_words.append(merge_numeric_tokens(scene_list))
    if not scenes_words:
        raise CaptionError("No valid words found in transcription manifest")
    return scenes_words


def group_words_into_phrases(
    scenes_words: list[list[CaptionWord]],
    style: CaptionStyle,
) -> list[list[CaptionWord]]:
    """Group words into readable 3-6 word phrases, breaking on pauses, punctuation, and line limits."""
    phrases: list[list[CaptionWord]] = []
    max_phrase_chars = style.max_chars_per_line * style.max_lines

    for scene_words in scenes_words:
        current: list[CaptionWord] = []
        for idx, word in enumerate(scene_words):
            if current:
                prev = current[-1]
                gap = word.global_start - prev.global_end
                projected_len = sum(len(w.text) for w in current) + len(current) + len(word.text)

                should_break = False
                if gap >= style.pause_threshold:
                    should_break = True
                elif len(current) >= style.max_words_per_phrase:
                    should_break = True
                elif projected_len > max_phrase_chars:
                    should_break = True
                elif (
                    len(current) >= style.min_words_per_phrase
                    and prev.text[-1:] in (".", "!", "?")
                ):
                    should_break = True

                if should_break:
                    phrases.append(current)
                    current = []

            current.append(word)

            # Avoid leaving a 1-word orphan when a sentence ends right before the last word.
            if idx == len(scene_words) - 1 and current:
                phrases.append(current)
                current = []

        if current:
            phrases.append(current)

    return phrases


def assign_word_lines(words: list[CaptionWord], style: CaptionStyle) -> list[int]:
    """Assign each word in a phrase to line 0 or line 1 without exceeding max_lines."""
    if style.max_lines == 1 or len(words) <= 1:
        return [0] * len(words)

    total_chars = sum(len(w.text) for w in words) + len(words) - 1
    if total_chars <= style.max_chars_per_line:
        return [0] * len(words)

    # Split as evenly as possible while keeping line 0 within max_chars_per_line.
    line_0_len = 0
    split_idx = len(words)
    for idx, word in enumerate(words):
        added = len(word.text) + (1 if idx > 0 else 0)
        if idx > 0 and (line_0_len + added > style.max_chars_per_line or line_0_len >= total_chars / 2):
            split_idx = idx
            break
        line_0_len += added

    return [0 if i < split_idx else 1 for i in range(len(words))]


def is_emphasized_token(text: str, keywords: frozenset[str]) -> bool:
    """Return True if token contains a number or matches a scientific keyword."""
    if re.search(r"\d", text):
        return True
    cleaned = re.sub(r"[^a-z0-9]", "", text.lower())
    return cleaned in keywords


def _render_highlighted_phrase(
    words: list[CaptionWord],
    active_index: int,
    line_indices: list[int],
    style: CaptionStyle,
) -> str:
    """Render phrase text with active-word yellow highlight, optional pop, and keyword emphasis."""
    lines: list[list[str]] = [[], []]
    for idx, (word, line_idx) in enumerate(zip(words, line_indices)):
        escaped = escape_ass_text(word.text)
        if idx == active_index:
            if style.enable_pop_animation and style.pop_scale_percent > 100:
                pop = style.pop_scale_percent
                token = (
                    f"{{\\c{style.highlight_color}"
                    f"\\t(0,70,\\fscx{pop}\\fscy{pop})"
                    f"\\t(70,150,\\fscx100\\fscy100)}}"
                    f"{escaped}"
                    f"{{\\c{style.primary_color}\\fscx100\\fscy100}}"
                )
            else:
                token = f"{{\\c{style.highlight_color}}}{escaped}{{\\c{style.primary_color}}}"
        elif style.emphasize_keywords and is_emphasized_token(word.text, style.keywords):
            token = f"{{\\c{style.keyword_color}}}{escaped}{{\\c{style.primary_color}}}"
        else:
            token = escaped
        lines[min(line_idx, style.max_lines - 1)].append(token)

    rendered_lines = [" ".join(tokens) for tokens in lines if tokens]
    return "\\N".join(rendered_lines)


def build_ass_events(
    phrases: list[list[CaptionWord]],
    style: CaptionStyle,
) -> list[str]:
    """Build non-overlapping ASS Dialogue lines with per-word yellow highlighting."""
    events: list[str] = []
    last_end = 0.0

    for p_idx, phrase in enumerate(phrases):
        line_indices = assign_word_lines(phrase, style)
        next_phrase_start = (
            phrases[p_idx + 1][0].global_start if p_idx + 1 < len(phrases) else None
        )

        for w_idx, word in enumerate(phrase):
            evt_start = max(last_end, word.global_start)

            if w_idx + 1 < len(phrase):
                next_word_start = phrase[w_idx + 1].global_start
                gap = next_word_start - word.global_end
                if gap < style.pause_threshold and next_word_start >= evt_start:
                    evt_end = next_word_start
                else:
                    evt_end = max(evt_start + 0.01, word.global_end)
                    evt_end = min(evt_end, next_word_start) if next_word_start > evt_start else evt_end
            else:
                evt_end = max(evt_start + 0.01, word.global_end)
                if next_phrase_start is not None and next_phrase_start > evt_start:
                    evt_end = min(evt_end, next_phrase_start)

            if evt_end <= evt_start:
                evt_end = round(evt_start + 0.01, 3)

            last_end = evt_end
            text = _render_highlighted_phrase(phrase, w_idx, line_indices, style)
            start_ts = format_ass_timestamp(evt_start)
            end_ts = format_ass_timestamp(evt_end)
            events.append(f"Dialogue: 0,{start_ts},{end_ts},Default,,0,0,0,,{text}")

    return events


def generate_captions(
    transcription_manifest_path: Path | str,
    *,
    style: CaptionStyle | None = None,
    output_root: Path | str = Path("outputs/subtitles"),
    allow_mismatches: bool = False,
) -> dict[str, Any]:
    """Generate captions.ass atomically from transcription_manifest.json."""
    cfg = style or CaptionStyle()
    manifest_source = Path(transcription_manifest_path)
    manifest = _load_and_validate_manifest(
        manifest_source,
        allow_mismatches=allow_mismatches,
    )

    script_id = manifest["script_id"].strip()
    scenes_words = _extract_caption_words(manifest, cfg)
    phrases = group_words_into_phrases(scenes_words, cfg)
    events = build_ass_events(phrases, cfg)

    ass_content = build_ass_header(cfg) + "\n" + "\n".join(events) + "\n"

    root_dir = Path(output_root)
    root_dir.mkdir(parents=True, exist_ok=True)
    final_dir = root_dir / script_id
    final_path = final_dir / "captions.ass"

    with tempfile.TemporaryDirectory(dir=root_dir, prefix=f".staging_{script_id}_") as tmp:
        staged_file = Path(tmp) / "captions.ass"
        staged_file.write_text(ass_content, encoding="utf-8")
        final_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staged_file), str(final_path))

    total_words = sum(len(p) for p in phrases)
    return {
        "script_id": script_id,
        "output_path": str(final_path),
        "event_count": len(events),
        "phrase_count": len(phrases),
        "word_count": total_words,
    }

