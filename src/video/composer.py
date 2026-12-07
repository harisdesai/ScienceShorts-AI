"""FFmpeg-based video composition engine for ScienceShorts-AI."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.video.animations import AnimationConfig, resolve_animation
from src.video.ffmpeg_client import FFmpegClient, FFmpegError
from src.video.transitions import (
    DEFAULT_TRANSITION,
    DEFAULT_TRANSITION_DURATION,
    TransitionConfig,
    compute_compensated_visual_durations,
)

TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920
TARGET_FPS = 30
MAX_DURATION_DRIFT_SECONDS = 0.1


class VideoCompositionError(Exception):
    """Raised when manifest validation, encoding, or final verification fails."""


@dataclass(frozen=True)
class VideoResult:
    """Metadata for a composed and verified MP4 video."""

    output_path: Path
    script_id: str
    duration: float
    width: int
    height: int
    fps: float
    encoder: str
    file_size_bytes: int
    encoding_time: float
    scene_animations: tuple[str, ...] = ()
    transition: str = "cut"
    transition_duration: float = 0.0
    subtitles_applied: bool = False
    attributions: tuple[dict[str, Any], ...] = ()


def _load_json_dict(path: Path, label: str) -> dict[str, Any]:
    if not path.exists():
        raise VideoCompositionError(f"{label} not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VideoCompositionError(f"Failed to parse {label} {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise VideoCompositionError(f"{label} must be a JSON object: {path}")
    return data


def _validate_manifests(
    audio_manifest: dict[str, Any],
    image_manifest: dict[str, Any],
) -> tuple[str, list[dict[str, Any]], float]:
    audio_id = audio_manifest.get("script_id")
    image_id = image_manifest.get("script_id")
    if not isinstance(audio_id, str) or not audio_id.strip():
        raise VideoCompositionError("audio_manifest missing valid 'script_id'")
    if audio_id != image_id:
        raise VideoCompositionError(
            f"Manifest script_id mismatch: audio={audio_id!r}, image={image_id!r}"
        )

    audio_scenes = audio_manifest.get("scenes")
    image_scenes = image_manifest.get("scenes")
    if not isinstance(audio_scenes, list) or not audio_scenes:
        raise VideoCompositionError("audio_manifest has no scenes")
    if not isinstance(image_scenes, list) or not image_scenes:
        raise VideoCompositionError("image_manifest has no scenes")
    if len(audio_scenes) != len(image_scenes):
        raise VideoCompositionError(
            f"Scene count mismatch: audio={len(audio_scenes)}, image={len(image_scenes)}"
        )

    paired: list[dict[str, Any]] = []
    expected_total = 0.0

    for idx, (a_scene, i_scene) in enumerate(zip(audio_scenes, image_scenes), start=1):
        a_id = a_scene.get("scene_id")
        i_id = i_scene.get("scene_id")
        if a_id != i_id:
            raise VideoCompositionError(
                f"Scene ID mismatch at position {idx}: audio={a_id!r}, image={i_id!r}"
            )

        duration = a_scene.get("duration")
        if not isinstance(duration, (int, float)) or isinstance(duration, bool) or duration <= 0:
            raise VideoCompositionError(f"Scene {a_id} has invalid audio duration: {duration!r}")

        audio_path = Path(str(a_scene.get("audio_path", "")))
        image_path = Path(str(i_scene.get("image_path", "")))
        if not audio_path.exists():
            raise VideoCompositionError(f"Scene {a_id} audio file missing: {audio_path}")
        if not image_path.exists():
            raise VideoCompositionError(f"Scene {a_id} image file missing: {image_path}")

        expected_total += float(duration)
        paired.append(
            {
                "scene_id": a_id,
                "audio_path": audio_path,
                "image_path": image_path,
                "duration": float(duration),
            }
        )

    return audio_id.strip(), paired, round(expected_total, 3)


class VideoComposer:
    """Composes 1080x1920 30 FPS MP4 videos from audio and image manifests."""

    def __init__(
        self,
        client: FFmpegClient | None = None,
        output_root: Path | str = Path("outputs/videos"),
        width: int = TARGET_WIDTH,
        height: int = TARGET_HEIGHT,
        fps: int = TARGET_FPS,
        animation_config: AnimationConfig | None = None,
    ) -> None:
        self.client = client or FFmpegClient()
        self.output_root = Path(output_root)
        self.width = width
        self.height = height
        self.fps = fps
        self.animation_config = animation_config or AnimationConfig()

    def _resolve_scene_animations(
        self,
        paired_scenes: list[dict[str, Any]],
        *,
        script_path: Path | str | None,
        animations: list[str] | None,
        enable_animations: bool,
    ) -> list[str]:
        if not enable_animations:
            return ["static"] * len(paired_scenes)

        if animations is not None:
            if len(animations) != len(paired_scenes):
                raise VideoCompositionError(
                    f"animations length ({len(animations)}) must match scene count ({len(paired_scenes)})"
                )
            try:
                return [
                    resolve_animation(anim, scene_index=idx)
                    for idx, anim in enumerate(animations)
                ]
            except ValueError as exc:
                raise VideoCompositionError(str(exc)) from exc

        script_anims: dict[Any, str | None] = {}
        if script_path is not None:
            script_data = _load_json_dict(Path(script_path), "script")
            for scene in script_data.get("scenes", []):
                if isinstance(scene, dict) and "scene_id" in scene:
                    script_anims[scene["scene_id"]] = scene.get("animation")

        resolved: list[str] = []
        for idx, scene in enumerate(paired_scenes):
            raw_anim = script_anims.get(scene["scene_id"])
            try:
                resolved.append(resolve_animation(raw_anim, scene_index=idx))
            except ValueError as exc:
                raise VideoCompositionError(str(exc)) from exc
        return resolved

    def compose(
        self,
        audio_manifest_path: Path | str,
        image_manifest_path: Path | str,
        *,
        script_path: Path | str | None = None,
        animations: list[str] | None = None,
        enable_animations: bool = True,
        transition: str = DEFAULT_TRANSITION,
        transition_duration: float = DEFAULT_TRANSITION_DURATION,
        enable_transitions: bool = True,
        subtitles_path: Path | str | None = None,
        enable_subtitles: bool = True,
        overlays_path: Path | str | None = None,
        enable_overlays: bool = True,
        output_filename: str | None = None,
    ) -> VideoResult:
        """Compose, concatenate, and verify a final MP4 from audio and image manifests."""
        audio_manifest = _load_json_dict(Path(audio_manifest_path), "audio_manifest")
        image_manifest = _load_json_dict(Path(image_manifest_path), "image_manifest")
        script_id, paired_scenes, expected_duration = _validate_manifests(
            audio_manifest,
            image_manifest,
        )

        effective_subtitles: Path | None = None
        if enable_subtitles and subtitles_path is not None:
            candidate = Path(subtitles_path)
            if not candidate.exists() or not candidate.is_file():
                raise VideoCompositionError(f"Subtitles file not found: {candidate}")
            effective_subtitles = candidate

        effective_overlays: Path | None = None
        if enable_overlays and overlays_path is not None:
            ov_candidate = Path(overlays_path)
            if not ov_candidate.exists() or not ov_candidate.is_file():
                raise VideoCompositionError(f"Overlays file not found: {ov_candidate}")
            effective_overlays = ov_candidate

        scene_animations = self._resolve_scene_animations(
            paired_scenes,
            script_path=script_path,
            animations=animations,
            enable_animations=enable_animations,
        )

        audio_durations = [scene["duration"] for scene in paired_scenes]
        use_transitions = enable_transitions and transition != "cut" and len(paired_scenes) >= 2
        if use_transitions:
            try:
                t_cfg = TransitionConfig(transition=transition, duration=transition_duration)
                visual_durations = compute_compensated_visual_durations(audio_durations, t_cfg)
            except ValueError as exc:
                raise VideoCompositionError(str(exc)) from exc
            effective_transition = t_cfg.transition
            effective_transition_dur = t_cfg.duration
        else:
            t_cfg = TransitionConfig(transition="cut", duration=0.0)
            visual_durations = audio_durations
            effective_transition = "cut"
            effective_transition_dur = 0.0

        try:
            self.client.check_availability()
            encoder = self.client.select_video_encoder()
        except FFmpegError as exc:
            raise VideoCompositionError(f"FFmpeg preflight check failed: {exc}") from exc

        self.output_root.mkdir(parents=True, exist_ok=True)
        final_dir = self.output_root / script_id
        target_name = output_filename or f"{script_id}.mp4"
        final_path = final_dir / target_name

        start = time.perf_counter()
        with tempfile.TemporaryDirectory(
            dir=self.output_root,
            prefix=f".staging_{script_id}_",
        ) as tmp:
            staging_dir = Path(tmp)
            segment_paths: list[Path] = []

            try:
                if use_transitions:
                    for scene, anim, vis_dur in zip(paired_scenes, scene_animations, visual_durations):
                        seg_path = staging_dir / f"scene_{int(scene['scene_id']):02d}_v.mp4"
                        self.client.render_visual_segment(
                            image_path=scene["image_path"],
                            output_path=seg_path,
                            duration=vis_dur,
                            width=self.width,
                            height=self.height,
                            fps=self.fps,
                            video_encoder=encoder,
                            animation=anim,
                            animation_config=self.animation_config,
                        )
                        segment_paths.append(seg_path)

                    staged_output = staging_dir / target_name
                    self.client.compose_with_transitions(
                        segment_paths,
                        [scene["audio_path"] for scene in paired_scenes],
                        staged_output,
                        audio_durations=audio_durations,
                        transition_config=t_cfg,
                        fps=self.fps,
                        video_encoder=encoder,
                        subtitles_path=effective_subtitles,
                    )
                else:
                    for scene, anim in zip(paired_scenes, scene_animations):
                        seg_path = staging_dir / f"scene_{int(scene['scene_id']):02d}.mp4"
                        self.client.render_scene_segment(
                            image_path=scene["image_path"],
                            audio_path=scene["audio_path"],
                            output_path=seg_path,
                            duration=scene["duration"],
                            width=self.width,
                            height=self.height,
                            fps=self.fps,
                            video_encoder=encoder,
                            animation=anim,
                            animation_config=self.animation_config,
                        )
                        segment_paths.append(seg_path)

                    staged_output = staging_dir / target_name
                    concat_list = staging_dir / "concat_list.txt"
                    self.client.concat_segments(
                        segment_paths,
                        staged_output,
                        concat_list,
                        subtitles_path=effective_subtitles,
                        video_encoder=encoder,
                    )
                probe = self.client.probe_video(staged_output)
            except FFmpegError as exc:
                raise VideoCompositionError(f"Video composition failed: {exc}") from exc

            self._verify_probe(probe, expected_duration)
            elapsed = round(time.perf_counter() - start, 3)

            final_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staged_output), str(final_path))

        file_size = final_path.stat().st_size
        return VideoResult(
            output_path=final_path,
            script_id=script_id,
            duration=probe["duration"],
            width=probe["width"],
            height=probe["height"],
            fps=probe["fps"],
            encoder=encoder,
            file_size_bytes=file_size,
            encoding_time=elapsed,
            scene_animations=tuple(scene_animations),
            transition=effective_transition,
            transition_duration=effective_transition_dur,
            subtitles_applied=effective_subtitles is not None,
        )

    def compose_multishot(
        self,
        audio_manifest_path: Path | str,
        shot_manifest_path: Path | str,
        shot_image_manifest_path: Path | str,
        *,
        transition: str = DEFAULT_TRANSITION,
        transition_duration: float = DEFAULT_TRANSITION_DURATION,
        enable_transitions: bool = True,
        subtitles_path: Path | str | None = None,
        enable_subtitles: bool = True,
        overlays_path: Path | str | None = None,
        enable_overlays: bool = True,
        output_filename: str | None = None,
    ) -> VideoResult:
        """Compose a 1080x1920 30 FPS MP4 from multi-shot manifests while keeping narration continuous."""
        audio_manifest = _load_json_dict(Path(audio_manifest_path), "audio_manifest")
        shot_manifest = _load_json_dict(Path(shot_manifest_path), "shot_manifest")
        shot_image_manifest = _load_json_dict(Path(shot_image_manifest_path), "shot_image_manifest")

        script_id = str(audio_manifest.get("script_id", "")).strip()
        if not script_id:
            raise VideoCompositionError("audio_manifest missing valid 'script_id'")
        if shot_manifest.get("script_id") != script_id or shot_image_manifest.get("script_id") != script_id:
            raise VideoCompositionError("Manifest script_id mismatch across audio/shot/image manifests")

        audio_scenes = audio_manifest.get("scenes") or []
        plan_shots = shot_manifest.get("shots") or []
        img_shots = shot_image_manifest.get("shots") or []
        if not audio_scenes or not plan_shots or not img_shots:
            raise VideoCompositionError("Manifests must contain non-empty scenes and shots")
        if len(plan_shots) != len(img_shots):
            raise VideoCompositionError(
                f"Shot count mismatch: shot_manifest={len(plan_shots)}, shot_image_manifest={len(img_shots)}"
            )

        effective_subtitles: Path | None = None
        if enable_subtitles and subtitles_path is not None:
            candidate = Path(subtitles_path)
            if not candidate.exists() or not candidate.is_file():
                raise VideoCompositionError(f"Subtitles file not found: {candidate}")
            effective_subtitles = candidate

        effective_overlays: Path | None = None
        if enable_overlays and overlays_path is not None:
            ov_candidate = Path(overlays_path)
            if not ov_candidate.exists() or not ov_candidate.is_file():
                raise VideoCompositionError(f"Overlays file not found: {ov_candidate}")
            effective_overlays = ov_candidate

        audio_paths: list[Path] = []
        scene_audio_durations: list[float] = []
        audio_dur_by_scene: dict[Any, float] = {}
        for a_scene in audio_scenes:
            a_path = Path(str(a_scene.get("audio_path", "")))
            if not a_path.exists():
                raise VideoCompositionError(f"Scene {a_scene.get('scene_id')} audio missing: {a_path}")
            dur = float(a_scene.get("duration", 0.0))
            if dur <= 0:
                raise VideoCompositionError(f"Scene {a_scene.get('scene_id')} invalid audio duration: {dur}")
            audio_paths.append(a_path)
            scene_audio_durations.append(dur)
            audio_dur_by_scene[a_scene.get("scene_id")] = dur

        expected_total_duration = round(sum(scene_audio_durations), 3)

        supported_exts = {".png", ".jpg", ".jpeg", ".webp"}
        paired_shots: list[dict[str, Any]] = []
        attributions: list[dict[str, Any]] = []
        shot_dur_sums_by_scene: dict[Any, float] = {}

        for idx, (p_shot, i_shot) in enumerate(zip(plan_shots, img_shots), start=1):
            p_id = p_shot.get("shot_id")
            i_id = i_shot.get("shot_id")
            if p_id != idx or i_id != idx:
                raise VideoCompositionError(
                    f"Shot ID order mismatch at index {idx}: plan={p_id!r}, image={i_id!r}"
                )
            sid = p_shot.get("scene_id")
            if sid not in audio_dur_by_scene:
                raise VideoCompositionError(f"Shot {idx} references unknown scene_id {sid!r}")

            img_path = Path(str(i_shot.get("image_path", "")))
            if not img_path.exists() or img_path.suffix.lower() not in supported_exts:
                raise VideoCompositionError(f"Shot {idx} image missing or unsupported: {img_path}")

            dur = float(p_shot.get("duration", 0.0))
            if dur <= 0:
                raise VideoCompositionError(f"Shot {idx} has invalid duration: {dur}")

            shot_dur_sums_by_scene[sid] = round(shot_dur_sums_by_scene.get(sid, 0.0) + dur, 3)

            try:
                anim = resolve_animation(p_shot.get("camera_movement"), scene_index=idx - 1)
            except ValueError as exc:
                raise VideoCompositionError(str(exc)) from exc

            fit_mode = str(i_shot.get("fit_mode") or p_shot.get("fit_mode") or "crop")
            paired_shots.append(
                {
                    "shot_id": idx,
                    "scene_id": sid,
                    "duration": dur,
                    "image_path": img_path,
                    "animation": anim,
                    "fit_mode": fit_mode,
                }
            )
            if i_shot.get("source_type") in ("remote_image", "local_image"):
                attributions.append(
                    {
                        "shot_id": idx,
                        "source_type": i_shot.get("source_type"),
                        "source_url": i_shot.get("source_url", ""),
                        "credit": i_shot.get("credit", ""),
                        "attribution": i_shot.get("attribution", ""),
                        "license": i_shot.get("license", ""),
                    }
                )

        for sid, a_dur in audio_dur_by_scene.items():
            s_sum = shot_dur_sums_by_scene.get(sid, 0.0)
            if abs(s_sum - a_dur) > 0.02:
                raise VideoCompositionError(
                    f"Scene {sid} shot duration sum ({s_sum:.3f}s) does not match audio ({a_dur:.3f}s)"
                )

        use_transitions = enable_transitions and transition != "cut" and len(audio_scenes) >= 2
        if use_transitions:
            try:
                t_cfg = TransitionConfig(transition=transition, duration=transition_duration)
            except ValueError as exc:
                raise VideoCompositionError(str(exc)) from exc
            effective_transition = t_cfg.transition
            effective_transition_dur = t_cfg.duration
        else:
            t_cfg = TransitionConfig(transition="cut", duration=0.0)
            effective_transition = "cut"
            effective_transition_dur = 0.0

        try:
            self.client.check_availability()
            encoder = self.client.select_video_encoder()
        except FFmpegError as exc:
            raise VideoCompositionError(f"FFmpeg preflight check failed: {exc}") from exc

        self.output_root.mkdir(parents=True, exist_ok=True)
        final_dir = self.output_root / script_id
        target_name = output_filename or f"{script_id}_multishot.mp4"
        final_path = final_dir / target_name

        start = time.perf_counter()
        with tempfile.TemporaryDirectory(
            dir=self.output_root,
            prefix=f".staging_multi_{script_id}_",
        ) as tmp:
            staging_dir = Path(tmp)
            shot_segments: list[Path] = []
            try:
                for i, shot in enumerate(paired_shots):
                    is_scene_boundary = (
                        use_transitions
                        and i + 1 < len(paired_shots)
                        and shot["scene_id"] != paired_shots[i + 1]["scene_id"]
                    )
                    vis_dur = round(
                        shot["duration"] + (effective_transition_dur if is_scene_boundary else 0.0),
                        3,
                    )
                    seg_path = staging_dir / f"shot_{shot['shot_id']:02d}_v.mp4"
                    self.client.render_visual_segment(
                        image_path=shot["image_path"],
                        output_path=seg_path,
                        duration=vis_dur,
                        width=self.width,
                        height=self.height,
                        fps=self.fps,
                        video_encoder=encoder,
                        animation=shot["animation"],
                        animation_config=self.animation_config,
                        fit_mode=shot["fit_mode"],
                    )
                    shot_segments.append(seg_path)

                staged_output = staging_dir / target_name
                self.client.compose_multishot_with_transitions(
                    shot_segments,
                    audio_paths,
                    staged_output,
                    shot_scene_ids=[s["scene_id"] for s in paired_shots],
                    scene_audio_durations=scene_audio_durations,
                    transition_config=t_cfg,
                    fps=self.fps,
                    video_encoder=encoder,
                    subtitles_path=effective_subtitles,
                    overlays_path=effective_overlays,
                )
                probe = self.client.probe_video(staged_output)
            except FFmpegError as exc:
                raise VideoCompositionError(f"Multi-shot video composition failed: {exc}") from exc

            self._verify_probe(probe, expected_total_duration)
            elapsed = round(time.perf_counter() - start, 3)

            final_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staged_output), str(final_path))

        return VideoResult(
            output_path=final_path,
            script_id=script_id,
            duration=probe["duration"],
            width=probe["width"],
            height=probe["height"],
            fps=probe["fps"],
            encoder=encoder,
            file_size_bytes=final_path.stat().st_size,
            encoding_time=elapsed,
            scene_animations=tuple(s["animation"] for s in paired_shots),
            transition=effective_transition,
            transition_duration=effective_transition_dur,
            subtitles_applied=effective_subtitles is not None,
            attributions=tuple(attributions),
        )

    def _verify_probe(self, probe: dict[str, Any], expected_duration: float) -> None:
        if probe.get("width") != self.width or probe.get("height") != self.height:
            raise VideoCompositionError(
                f"Unexpected resolution {probe.get('width')}x{probe.get('height')}, "
                f"expected {self.width}x{self.height}"
            )
        if abs(float(probe.get("fps", 0.0)) - self.fps) > 0.1:
            raise VideoCompositionError(
                f"Unexpected frame rate {probe.get('fps')}, expected {self.fps}"
            )
        if probe.get("video_codec") != "h264":
            raise VideoCompositionError(
                f"Unexpected video codec {probe.get('video_codec')!r}, expected 'h264'"
            )
        if probe.get("audio_codec") != "aac":
            raise VideoCompositionError(
                f"Unexpected audio codec {probe.get('audio_codec')!r}, expected 'aac'"
            )
        if probe.get("pix_fmt") != "yuv420p":
            raise VideoCompositionError(
                f"Unexpected pixel format {probe.get('pix_fmt')!r}, expected 'yuv420p'"
            )
        drift = abs(float(probe.get("duration", 0.0)) - expected_duration)
        if drift > MAX_DURATION_DRIFT_SECONDS:
            raise VideoCompositionError(
                f"Duration mismatch ({drift:.3f}s) exceeds {MAX_DURATION_DRIFT_SECONDS}s "
                f"(probed={probe.get('duration')}s, expected={expected_duration}s)"
            )


def compose_video(
    audio_manifest_path: Path | str,
    image_manifest_path: Path | str,
    *,
    output_root: Path | str = Path("outputs/videos"),
    client: FFmpegClient | None = None,
) -> VideoResult:
    """Convenience wrapper around VideoComposer.compose."""
    return VideoComposer(client=client, output_root=output_root).compose(
        audio_manifest_path,
        image_manifest_path,
    )
