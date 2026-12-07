"""Multi-shot ComfyUI image generation, recovery, and contact sheet builder."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import shutil
import struct
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Any

from src.images.generator import ImageGenerator

SUPPORTED_SOURCE_TYPES: tuple[str, ...] = (
    "ai_generated",
    "local_image",
    "remote_image",
)


class ShotImageError(Exception):
    """Raised when shot manifest loading, image generation, or contact sheet creation fails."""


def validate_image_bytes(data: bytes, label: str = "image") -> tuple[str, int | None, int | None]:
    """Validate PNG/JPEG/WebP magic bytes and return (format, width, height)."""
    if len(data) < 12:
        raise ShotImageError(f"Invalid or empty {label}: too few bytes ({len(data)})")

    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        w, h = struct.unpack(">II", data[16:24])
        if w <= 0 or h <= 0:
            raise ShotImageError(f"Invalid PNG dimensions in {label}: {w}x{h}")
        return ("png", w, h)

    if data.startswith(b"\xff\xd8\xff"):
        idx = 2
        while idx + 4 < len(data):
            if data[idx] != 0xFF:
                idx += 1
                continue
            marker = data[idx + 1]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3) and idx + 9 <= len(data):
                h, w = struct.unpack(">HH", data[idx + 5 : idx + 9])
                return ("jpg", w, h)
            if marker in (0xD8, 0xD9, 0x00) or (0xD0 <= marker <= 0xD7):
                idx += 2
                continue
            if idx + 4 > len(data):
                break
            seg_len = struct.unpack(">H", data[idx + 2 : idx + 4])[0]
            if seg_len < 2:
                break
            idx += 2 + seg_len
        return ("jpg", None, None)

    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ("webp", None, None)

    raise ShotImageError(f"Unsupported or corrupt image file format for {label}")


def _validate_external_rights(shot: dict[str, Any], shot_id: int, source_type: str) -> dict[str, Any]:
    """Enforce explicit usage rights, license, and attribution for external assets."""
    if shot.get("rights_confirmed") is not True:
        raise ShotImageError(
            f"Shot {shot_id} ({source_type}) rejected: 'rights_confirmed' must be explicitly True"
        )

    license_name = str(shot.get("license", "")).strip()
    if not license_name:
        raise ShotImageError(
            f"Shot {shot_id} ({source_type}) rejected: non-empty 'license' is required"
        )

    attribution = str(shot.get("attribution", "")).strip()
    credit = str(shot.get("credit", "")).strip()
    if not attribution and not credit:
        raise ShotImageError(
            f"Shot {shot_id} ({source_type}) rejected: 'attribution' or 'credit' is required"
        )

    source_url = str(shot.get("source_url", "")).strip()
    if source_type == "remote_image":
        if shot.get("approved_url") is not True:
            raise ShotImageError(
                f"Shot {shot_id} (remote_image) rejected: 'approved_url' must be explicitly True"
            )
        parsed = urllib.parse.urlparse(source_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ShotImageError(
                f"Shot {shot_id} (remote_image) has invalid 'source_url': {source_url!r}"
            )

    return {
        "source_url": source_url,
        "attribution": attribution or credit,
        "credit": credit or attribution,
        "license": license_name,
        "rights_confirmed": True,
    }


def compute_shot_seed(
    script_id: str,
    shot_id: int,
    *,
    seed_override: int | None = None,
) -> int:
    """Compute a deterministic unique seed for a shot, or return an explicit override."""
    if seed_override is not None:
        return int(seed_override) & 0x7FFFFFFF
    anchor = zlib.crc32(f"{script_id}:shots".encode("utf-8"))
    return (anchor + int(shot_id) * 1009) & 0x7FFFFFFF


def _shot_settings_hash(
    shot: dict[str, Any],
    seed: int,
    generator: ImageGenerator,
    source_type: str = "ai_generated",
) -> str:
    payload = {
        "source_type": source_type,
        "image_prompt": str(shot.get("image_prompt", "")).strip(),
        "negative_prompt": str(shot.get("negative_prompt", "")).strip(),
        "local_path": str(shot.get("local_path", "")).strip(),
        "source_url": str(shot.get("source_url", "")).strip(),
        "license": str(shot.get("license", "")).strip(),
        "attribution": str(shot.get("attribution", "")).strip(),
        "credit": str(shot.get("credit", "")).strip(),
        "seed": seed,
        "checkpoint": generator.checkpoint,
        "width": generator.width,
        "height": generator.height,
        "steps": generator.steps,
        "cfg": generator.cfg,
        "sampler_name": generator.sampler_name,
        "scheduler": generator.scheduler,
        "denoise": generator.denoise,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".staging_shot_manifest_") as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        shutil.move(str(staged), str(path))


def _release_comfyui_memory(generator: ImageGenerator) -> None:
    """Ask local ComfyUI to unload models if reachable and run Python GC."""
    base_url = getattr(getattr(generator, "client", None), "base_url", None)
    if isinstance(base_url, str) and base_url.startswith("http"):
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/free",
            data=json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0):
                pass
        except (urllib.error.URLError, OSError, TimeoutError):
            pass
    gc.collect()


def generate_shot_images(
    shot_manifest_path: Path | str,
    *,
    generator: ImageGenerator | None = None,
    output_root: Path | str = Path("outputs/images"),
    seed_overrides: dict[int, int] | None = None,
    regenerate_shots: set[int] | None = None,
    shot_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Generate sequential SD 1.5 images for each shot in shot_manifest.json."""
    m_path = Path(shot_manifest_path)
    if not m_path.exists():
        raise ShotImageError(f"Shot manifest not found: {m_path}")
    try:
        shot_manifest = json.loads(m_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ShotImageError(f"Failed to parse shot manifest {m_path}: {exc}") from exc

    script_id = str(shot_manifest.get("script_id", "")).strip()
    if not script_id:
        raise ShotImageError("Shot manifest missing valid 'script_id'")
    shots = shot_manifest.get("shots")
    if not isinstance(shots, list) or not shots:
        raise ShotImageError("Shot manifest has no shots")

    root_dir = Path(output_root)
    script_dir = root_dir / script_id
    shots_dir = script_dir / "shots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    manifest_out_path = script_dir / "shot_image_manifest.json"

    existing_by_id: dict[int, dict[str, Any]] = {}
    if manifest_out_path.exists():
        try:
            prev_data = json.loads(manifest_out_path.read_text(encoding="utf-8"))
            for item in prev_data.get("shots", []):
                if isinstance(item, dict) and isinstance(item.get("shot_id"), int):
                    existing_by_id[item["shot_id"]] = item
        except (OSError, json.JSONDecodeError):
            existing_by_id = {}

    engine = generator or ImageGenerator(output_dir=shots_dir)
    overrides = seed_overrides or {}
    force_regen = regenerate_shots or set()

    results_by_id: dict[int, dict[str, Any]] = dict(existing_by_id) if shot_ids is not None else {}
    total_generation_time = 0.0
    reused_count = 0
    generated_count = 0

    try:
        for idx, shot in enumerate(shots, start=1):
            shot_id = shot.get("shot_id", idx)
            if not isinstance(shot_id, int) or isinstance(shot_id, bool):
                raise ShotImageError(f"Shot {idx} has invalid 'shot_id': {shot_id!r}")
            if shot_ids is not None and shot_id not in shot_ids:
                continue

            source_type = str(shot.get("source_type", "ai_generated")).strip()
            if source_type not in SUPPORTED_SOURCE_TYPES:
                raise ShotImageError(
                    f"Shot {shot_id} has unsupported 'source_type' {source_type!r}; "
                    f"expected one of {SUPPORTED_SOURCE_TYPES}"
                )

            seed = compute_shot_seed(script_id, shot_id, seed_override=overrides.get(shot_id))
            settings_hash = _shot_settings_hash(shot, seed, engine, source_type=source_type)
            target_path = shots_dir / f"shot_{shot_id:02d}.png"

            prev = existing_by_id.get(shot_id)
            can_reuse = (
                shot_id not in force_regen
                and prev is not None
                and prev.get("settings_hash") == settings_hash
                and Path(str(prev.get("image_path", ""))).exists()
                and Path(str(prev.get("image_path", ""))).stat().st_size > 0
            )

            if can_reuse and prev is not None:
                entry = dict(prev)
                entry["reused"] = True
                entry["needs_replacement"] = bool(shot.get("needs_replacement", prev.get("needs_replacement", False)))
                reused_count += 1
            elif source_type == "ai_generated":
                prompt = str(shot.get("image_prompt", "")).strip()
                if not prompt:
                    raise ShotImageError(f"Shot {shot_id} is missing 'image_prompt'")
                neg_prompt = str(shot.get("negative_prompt", "")).strip() or None
                res = engine.generate(
                    prompt,
                    output_path=target_path,
                    negative_prompt=neg_prompt,
                    seed=seed,
                )
                entry = {
                    "shot_id": shot_id,
                    "scene_id": shot.get("scene_id"),
                    "source_type": "ai_generated",
                    "start_time": shot.get("start_time"),
                    "end_time": shot.get("end_time"),
                    "duration": shot.get("duration"),
                    "camera_movement": shot.get("camera_movement"),
                    "image_path": str(res.output_path),
                    "image_prompt": prompt,
                    "negative_prompt": neg_prompt or engine.negative_prompt,
                    "seed": res.seed,
                    "width": res.width,
                    "height": res.height,
                    "generation_time": res.generation_time,
                    "settings_hash": settings_hash,
                    "needs_replacement": bool(shot.get("needs_replacement", False)),
                    "reused": False,
                }
                generated_count += 1
                total_generation_time = round(total_generation_time + res.generation_time, 3)
            elif source_type == "local_image":
                rights = _validate_external_rights(shot, shot_id, "local_image")
                src_path = Path(str(shot.get("local_path", "")))
                if not src_path.exists() or not src_path.is_file():
                    raise ShotImageError(f"Shot {shot_id} local_path not found: {src_path}")
                img_bytes = src_path.read_bytes()
                fmt, img_w, img_h = validate_image_bytes(img_bytes, label=f"shot {shot_id} local_image")
                ext_target = shots_dir / f"shot_{shot_id:02d}.{fmt}"
                ext_target.write_bytes(img_bytes)
                entry = {
                    "shot_id": shot_id,
                    "scene_id": shot.get("scene_id"),
                    "source_type": "local_image",
                    "start_time": shot.get("start_time"),
                    "end_time": shot.get("end_time"),
                    "duration": shot.get("duration"),
                    "camera_movement": shot.get("camera_movement"),
                    "image_path": str(ext_target),
                    "width": img_w,
                    "height": img_h,
                    "generation_time": 0.0,
                    "settings_hash": settings_hash,
                    "needs_replacement": bool(shot.get("needs_replacement", False)),
                    "reused": False,
                    **rights,
                }
                generated_count += 1
            else:  # remote_image
                rights = _validate_external_rights(shot, shot_id, "remote_image")
                req = urllib.request.Request(
                    rights["source_url"],
                    headers={"User-Agent": "ScienceShorts-AI/1.0"},
                    method="GET",
                )
                try:
                    with urllib.request.urlopen(req, timeout=20.0) as resp:
                        img_bytes = resp.read()
                except (urllib.error.URLError, OSError, TimeoutError) as exc:
                    raise ShotImageError(
                        f"Shot {shot_id} failed to download remote_image {rights['source_url']}: {exc}"
                    ) from exc

                fmt, img_w, img_h = validate_image_bytes(img_bytes, label=f"shot {shot_id} remote_image")
                ext_target = shots_dir / f"shot_{shot_id:02d}.{fmt}"
                ext_target.write_bytes(img_bytes)
                entry = {
                    "shot_id": shot_id,
                    "scene_id": shot.get("scene_id"),
                    "source_type": "remote_image",
                    "fit_mode": str(shot.get("fit_mode", "contain_pad")),
                    "start_time": shot.get("start_time"),
                    "end_time": shot.get("end_time"),
                    "duration": shot.get("duration"),
                    "camera_movement": shot.get("camera_movement"),
                    "image_path": str(ext_target),
                    "width": img_w,
                    "height": img_h,
                    "generation_time": 0.0,
                    "settings_hash": settings_hash,
                    "needs_replacement": False,
                    "reused": False,
                    **rights,
                }
                generated_count += 1

            results_by_id[shot_id] = entry

            # Persist checkpoint atomically after each shot for crash/interrupt recovery.
            ordered_so_far = [results_by_id[sid] for sid in sorted(results_by_id)]
            _atomic_write_json(
                manifest_out_path,
                {
                    "script_id": script_id,
                    "shot_manifest_path": str(m_path),
                    "total_shots": len(shots),
                    "completed_shots": len(ordered_so_far),
                    "total_generation_time": total_generation_time,
                    "shots": ordered_so_far,
                },
            )
    except Exception as exc:
        if isinstance(exc, ShotImageError):
            raise
        raise ShotImageError(
            f"Shot image generation failed ({generated_count} generated, {reused_count} reused): {exc}"
        ) from exc
    finally:
        _release_comfyui_memory(engine)

    ordered = [results_by_id[s.get("shot_id")] for s in shots if s.get("shot_id") in results_by_id]
    final_manifest: dict[str, Any] = {
        "script_id": script_id,
        "shot_manifest_path": str(m_path),
        "total_shots": len(ordered),
        "completed_shots": len(ordered),
        "generated_count": generated_count,
        "reused_count": reused_count,
        "total_generation_time": total_generation_time,
        "shots": ordered,
        "manifest_path": str(manifest_out_path),
    }
    _atomic_write_json(manifest_out_path, final_manifest)
    return final_manifest


def build_contact_sheet(
    shot_image_manifest_path: Path | str,
    *,
    output_path: Path | str | None = None,
    columns: int = 4,
    thumb_width: int = 256,
    thumb_height: int = 448,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Build a numbered PNG contact sheet of all shots using FFmpeg."""
    m_path = Path(shot_image_manifest_path)
    if not m_path.exists():
        raise ShotImageError(f"Shot image manifest not found: {m_path}")
    data = json.loads(m_path.read_text(encoding="utf-8"))
    shots = data.get("shots", [])
    if not shots:
        raise ShotImageError("Shot image manifest has no shots for contact sheet")

    target_path = Path(output_path) if output_path else m_path.parent / "shots_contact_sheet.png"
    target_path.parent.mkdir(parents=True, exist_ok=True)

    rows = max(1, math.ceil(len(shots) / columns))
    args = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y"]
    filter_parts: list[str] = []

    for idx, shot in enumerate(shots):
        img_path = Path(str(shot["image_path"]))
        if not img_path.exists():
            raise ShotImageError(f"Missing shot image for contact sheet: {img_path}")
        args.extend(["-i", str(img_path)])
        label = f"Shot {int(shot['shot_id']):02d}"
        filter_parts.append(
            f"[{idx}:v]scale={thumb_width}:{thumb_height}:force_original_aspect_ratio=decrease,"
            f"pad={thumb_width}:{thumb_height}:(ow-iw)/2:(oh-ih)/2:black,"
            f"drawbox=x=0:y=0:w={thumb_width}:h=36:color=black@0.75:t=fill,"
            f"drawtext=text='{label}':x=10:y=9:fontsize=20:fontcolor=white[v{idx}]"
        )

    concat_inputs = "".join(f"[v{i}]" for i in range(len(shots)))
    filter_parts.append(
        f"{concat_inputs}concat=n={len(shots)}:v=1:a=0,"
        f"tile={columns}x{rows}:padding=8:color=black[grid]"
    )

    args.extend(["-filter_complex", ";".join(filter_parts), "-map", "[grid]", "-frames:v", "1"])

    with tempfile.TemporaryDirectory(dir=target_path.parent, prefix=".staging_sheet_") as tmp:
        staged = Path(tmp) / target_path.name
        proc = subprocess.run(
            args + [str(staged)],
            capture_output=True,
            text=True,
            timeout=60.0,
            check=False,
        )
        if proc.returncode != 0:
            raise ShotImageError(f"FFmpeg contact sheet failed: {(proc.stderr or '').strip()}")
        shutil.move(str(staged), str(target_path))

    return target_path
