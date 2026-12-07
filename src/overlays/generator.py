"""Configurable scientific overlay generator (callouts, labels, arrows, rotation) via ASS."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from src.subtitles.caption_generator import escape_ass_text, format_ass_timestamp
from src.subtitles.caption_style import DEFAULT_KINETIC_FONTS, resolve_font_name

PLAY_RES_X = 1080
PLAY_RES_Y = 1920
SAFE_X_MIN = 80
SAFE_X_MAX = 960
SAFE_Y_MIN = 170
SAFE_Y_MAX = 1760
CAPTION_ZONE_Y_MIN = 1220
CAPTION_ZONE_Y_MAX = 1620

OVERLAY_TYPES: tuple[str, ...] = (
    "text_label",
    "numeric_callout",
    "motion_arrow",
    "rotation_indicator",
)


class OverlayError(Exception):
    """Raised when overlay manifest validation or ASS generation fails."""


def _ass_header(font_name: str) -> str:
    return "\n".join(
        [
            "[Script Info]",
            "Title: ScienceShorts-AI Scientific Overlays",
            "ScriptType: v4.00+",
            f"PlayResX: {PLAY_RES_X}",
            f"PlayResY: {PLAY_RES_Y}",
            "WrapStyle: 2",
            "ScaledBorderAndShadow: yes",
            "",
            "[V4+ Styles]",
            (
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                "Alignment, MarginL, MarginR, MarginV, Encoding"
            ),
            (
                f"Style: OverlayText,{font_name},54,&H00FFFFFF,&H0000FFFF,&H00000000,&H90000000,"
                "-1,0,0,0,100,100,1,0,1,4,2,5,60,60,60,1"
            ),
            (
                f"Style: OverlayBadge,{font_name},40,&H00FFFFFF,&H0000FFFF,&H00000000,&HC0101010,"
                "-1,0,0,0,100,100,2,0,3,10,0,5,60,60,60,1"
            ),
            (
                f"Style: OverlayDraw,{font_name},40,&H0000FFFF,&H0000FFFF,&H00000000,&H80000000,"
                "-1,0,0,0,100,100,0,0,1,3,1,7,0,0,0,1"
            ),
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )


def _arrow_vector_drawing(direction: str) -> str:
    """Return ASS vector drawing commands for a directional motion arrow."""
    if direction == "left":
        return "m 140 20 l 40 20 l 40 0 l 0 30 l 40 60 l 40 40 l 140 40"
    if direction == "up":
        return "m 20 140 l 20 40 l 0 40 l 30 0 l 60 40 l 40 40 l 40 140"
    if direction == "down":
        return "m 20 0 l 20 100 l 0 100 l 30 140 l 60 100 l 40 100 l 40 0"
    # default: right
    return "m 0 20 l 100 20 l 100 0 l 140 30 l 100 60 l 100 40 l 0 40"


def _rotation_vector_drawing(direction: str) -> str:
    """Return ASS vector drawing commands for a curved rotation indicator."""
    if direction == "ccw":
        return (
            "m 110 30 b 85 0 25 0 10 40 b -5 80 30 120 75 115 l 75 100 "
            "b 42 104 14 75 26 46 b 38 18 80 18 98 40 l 82 50 l 120 58 l 122 20"
        )
    # default: cw
    return (
        "m 10 30 b 35 0 95 0 110 40 b 125 80 90 120 45 115 l 45 100 "
        "b 78 104 106 75 94 46 b 82 18 40 18 22 40 l 38 50 l 0 58 l -2 20"
    )


def validate_overlay_manifest(
    manifest: dict[str, Any],
    *,
    avoid_caption_collision: bool = True,
) -> list[dict[str, Any]]:
    """Validate overlay_manifest structure, timing, safe zones, and caption collision avoidance."""
    if not isinstance(manifest, dict):
        raise OverlayError("Overlay manifest must be a JSON object")
    overlays = manifest.get("overlays")
    if not isinstance(overlays, list) or not overlays:
        raise OverlayError("Overlay manifest must contain a non-empty 'overlays' list")

    seen_ids: set[str] = set()
    validated: list[dict[str, Any]] = []

    for idx, item in enumerate(overlays, start=1):
        if not isinstance(item, dict):
            raise OverlayError(f"Overlay {idx} must be an object")

        oid = str(item.get("overlay_id", f"overlay_{idx}")).strip()
        if not oid or oid in seen_ids:
            raise OverlayError(f"Duplicate or empty overlay_id: {oid!r}")
        seen_ids.add(oid)

        otype = str(item.get("overlay_type", "")).strip()
        if otype not in OVERLAY_TYPES:
            raise OverlayError(
                f"Overlay {oid} has unsupported overlay_type {otype!r}; expected {OVERLAY_TYPES}"
            )

        start = float(item.get("start_time", -1.0))
        end = float(item.get("end_time", -1.0))
        if start < 0.0 or end <= start:
            raise OverlayError(f"Overlay {oid} has invalid timing ({start}..{end})")

        x = int(item.get("x", 540))
        y = int(item.get("y", 280))
        if not (SAFE_X_MIN <= x <= SAFE_X_MAX) or not (SAFE_Y_MIN <= y <= SAFE_Y_MAX):
            raise OverlayError(
                f"Overlay {oid} position ({x}, {y}) is outside safe zone "
                f"x=[{SAFE_X_MIN},{SAFE_X_MAX}], y=[{SAFE_Y_MIN},{SAFE_Y_MAX}]"
            )
        if avoid_caption_collision and (CAPTION_ZONE_Y_MIN <= y <= CAPTION_ZONE_Y_MAX):
            raise OverlayError(
                f"Overlay {oid} y={y} collides with bottom-center caption zone "
                f"[{CAPTION_ZONE_Y_MIN},{CAPTION_ZONE_Y_MAX}]"
            )

        if otype in ("text_label", "numeric_callout") and not str(item.get("text", "")).strip():
            raise OverlayError(f"Overlay {oid} ({otype}) requires non-empty 'text'")

        validated.append(item)

    return validated


def save_overlay_manifest(manifest: dict[str, Any], output_path: Path | str) -> Path:
    """Validate and atomically save overlay_manifest.json."""
    validate_overlay_manifest(manifest)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".staging_ovm_") as tmp:
        staged = Path(tmp) / target.name
        staged.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        shutil.move(str(staged), str(target))
    return target


def generate_overlays_ass(
    overlay_manifest_path: Path | str,
    *,
    output_path: Path | str | None = None,
    avoid_caption_collision: bool = True,
) -> dict[str, Any]:
    """Compile overlay_manifest.json into an ASS file with fade, scale, and vector drawings."""
    m_path = Path(overlay_manifest_path)
    if not m_path.exists():
        raise OverlayError(f"Overlay manifest not found: {m_path}")
    try:
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise OverlayError(f"Failed to parse overlay manifest {m_path}: {exc}") from exc

    overlays = validate_overlay_manifest(
        manifest,
        avoid_caption_collision=avoid_caption_collision,
    )
    font_name = str(manifest.get("font_name") or resolve_font_name(DEFAULT_KINETIC_FONTS))
    target_ass = Path(output_path) if output_path else m_path.parent / "overlays.ass"
    target_ass.parent.mkdir(parents=True, exist_ok=True)

    events: list[str] = []
    for item in overlays:
        otype = item["overlay_type"]
        start_ts = format_ass_timestamp(float(item["start_time"]))
        end_ts = format_ass_timestamp(float(item["end_time"]))
        x = int(item.get("x", 540))
        y = int(item.get("y", 280))
        fade_in = int(item.get("fade_in_ms", 250))
        fade_out = int(item.get("fade_out_ms", 250))
        scale_start = int(item.get("scale_start", 92))
        primary_color = str(item.get("primary_color", "&H00FFFFFF"))
        accent_color = str(item.get("accent_color", "&H0000FFFF"))

        anim_tags = (
            f"\\fad({fade_in},{fade_out})"
            f"\\fscx{scale_start}\\fscy{scale_start}"
            f"\\t(0,220,\\fscx100\\fscy100)"
        )

        if otype in ("text_label", "numeric_callout"):
            default_size = 82 if otype == "numeric_callout" else 52
            font_size = int(item.get("font_size", default_size))
            color = accent_color if otype == "numeric_callout" else primary_color
            main_text = escape_ass_text(str(item["text"]).strip())
            sublabel = str(item.get("sublabel", "")).strip()
            style_name = "OverlayBadge" if item.get("badge", False) else "OverlayText"

            if sublabel:
                esc_sub = escape_ass_text(sublabel)
                body = (
                    f"{{\\pos({x},{y}){anim_tags}\\fs{font_size}\\c{color}}}{main_text}"
                    f"\\N{{\\fs{max(28, font_size // 2)}\\c&H00E0E0E0}}{esc_sub}"
                )
            else:
                body = f"{{\\pos({x},{y}){anim_tags}\\fs{font_size}\\c{color}}}{main_text}"
            events.append(f"Dialogue: 1,{start_ts},{end_ts},{style_name},,0,0,0,,{body}")

        elif otype in ("motion_arrow", "rotation_indicator"):
            direction = str(item.get("direction", "right" if otype == "motion_arrow" else "cw"))
            drawing = (
                _arrow_vector_drawing(direction)
                if otype == "motion_arrow"
                else _rotation_vector_drawing(direction)
            )
            draw_x = max(SAFE_X_MIN, x - 70)
            draw_body = f"{{\\pos({draw_x},{y}){anim_tags}\\c{accent_color}\\p1}}{drawing}{{\\p0}}"
            events.append(f"Dialogue: 1,{start_ts},{end_ts},OverlayDraw,,0,0,0,,{draw_body}")

            label = str(item.get("text", "")).strip() or str(item.get("sublabel", "")).strip()
            if label:
                esc_lbl = escape_ass_text(label)
                lbl_y = min(SAFE_Y_MAX, y + 95)
                lbl_body = f"{{\\pos({x},{lbl_y}){anim_tags}\\fs34\\c{primary_color}}}{esc_lbl}"
                events.append(f"Dialogue: 1,{start_ts},{end_ts},OverlayBadge,,0,0,0,,{lbl_body}")

    ass_content = _ass_header(font_name) + "\n" + "\n".join(events) + "\n"
    with tempfile.TemporaryDirectory(dir=target_ass.parent, prefix=".staging_ov_") as tmp:
        staged = Path(tmp) / target_ass.name
        staged.write_text(ass_content, encoding="utf-8")
        shutil.move(str(staged), str(target_ass))

    return {
        "output_path": str(target_ass),
        "overlay_count": len(overlays),
        "event_count": len(events),
        "font_name": font_name,
    }
