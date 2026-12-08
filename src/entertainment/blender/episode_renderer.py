"""Render validated Glitchverse episode JSON in Blender using EEVEE and FFmpeg."""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.entertainment.episode_schema import (  # noqa: E402
    ALLOWED_ACTIONS,
    ALLOWED_CAMERA_FUNCTIONS,
    ALLOWED_CHARACTERS,
    ALLOWED_ENVIRONMENT_EFFECTS,
    Episode,
    EpisodeValidationError,
    episode_to_dict,
    validate_episode,
)
from src.video.ffmpeg_client import FFmpegClient  # noqa: E402

try:  # Allow offline unit tests to import mapping/timeline logic without Blender
    import bpy  # type: ignore
except ImportError:  # pragma: no cover - exercised outside Blender
    bpy = None  # type: ignore


class EpisodeRenderError(RuntimeError):
    """Raised when episode rendering, instruction mapping, or encoding fails."""


@dataclass(frozen=True)
class ActionStep:
    character: str
    action: str
    start_frame: int
    duration: int
    intensity: float


@dataclass(frozen=True)
class EffectStep:
    effect: str
    start_frame: int
    end_frame: int
    duration: int
    target: str | None


@dataclass(frozen=True)
class CameraStep:
    function: str
    target_characters: tuple[str, ...]
    params: dict[str, Any]
    start_frame: int
    end_frame: int


@dataclass(frozen=True)
class SceneRenderPlan:
    scene_id: str
    start_frame: int
    end_frame: int
    camera: CameraStep
    actions: tuple[ActionStep, ...]
    effects: tuple[EffectStep, ...]


@dataclass(frozen=True)
class EpisodeRenderPlan:
    title: str
    fps: int
    total_frames: int
    duration_seconds: float
    scenes: tuple[SceneRenderPlan, ...]


def load_and_validate_episode(episode_source: Episode | dict[str, Any] | Path | str) -> Episode:
    """Load an episode from path/dict/Episode and validate it strictly."""
    if isinstance(episode_source, Episode):
        return validate_episode(episode_to_dict(episode_source))
    if isinstance(episode_source, (Path, str)):
        path = Path(episode_source)
        if not path.exists():
            raise EpisodeRenderError(f"Episode JSON file not found: {path}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EpisodeRenderError(f"Failed to load episode JSON '{path}': {exc}") from exc
        return validate_episode(raw)
    if isinstance(episode_source, dict):
        return validate_episode(episode_source)
    raise EpisodeRenderError(f"Unsupported episode source type: {type(episode_source).__name__}")


def seconds_to_frame(seconds: float, fps: int = 24) -> int:
    """Convert timeline seconds to a 1-based Blender frame index."""
    if fps <= 0:
        raise ValueError("fps must be positive.")
    return 1 + int(round(seconds * fps))


def time_range_to_frames(start_sec: float, end_sec: float, fps: int = 24) -> tuple[int, int]:
    """Convert [start_sec, end_sec] into (start_frame, duration_frames)."""
    start_frame = seconds_to_frame(start_sec, fps=fps)
    end_frame = seconds_to_frame(end_sec, fps=fps)
    duration = max(1, end_frame - start_frame)
    return start_frame, duration


def build_render_plan(episode: Episode, *, fps: int = 24) -> EpisodeRenderPlan:
    """Map validated episode instructions into frame-accurate steps with allowlist checks."""
    if fps <= 0:
        raise ValueError("fps must be positive.")

    total_frames = max(1, int(round(episode.total_duration_sec * fps)))
    scene_plans: list[SceneRenderPlan] = []
    per_char_last_end: dict[str, int] = {}

    for scene in episode.scenes:
        s_start = seconds_to_frame(scene.start_sec, fps=fps)
        s_end = min(total_frames, seconds_to_frame(scene.end_sec, fps=fps))
        if s_end <= s_start:
            s_end = s_start + 1

        cam_fn = scene.camera.function
        if cam_fn not in ALLOWED_CAMERA_FUNCTIONS:
            raise EpisodeRenderError(f"Unsupported camera instruction: {cam_fn!r}")
        for target_char in scene.camera.target_characters:
            if target_char not in ALLOWED_CHARACTERS:
                raise EpisodeRenderError(f"Unsupported camera target character: {target_char!r}")
        cam_step = CameraStep(
            function=cam_fn,
            target_characters=scene.camera.target_characters,
            params=dict(scene.camera.params),
            start_frame=s_start,
            end_frame=s_end,
        )

        action_steps: list[ActionStep] = []
        for act in scene.actions:
            if act.character not in ALLOWED_CHARACTERS:
                raise EpisodeRenderError(f"Unsupported character: {act.character!r}")
            if act.action not in ALLOWED_ACTIONS:
                raise EpisodeRenderError(f"Unsupported action: {act.action!r}")
            a_start, a_dur = time_range_to_frames(act.start_sec, act.end_sec, fps=fps)
            a_start = max(s_start, a_start)
            a_end = min(s_end, a_start + a_dur)
            if a_end <= a_start:
                continue

            prev_end = per_char_last_end.get(act.character, 0)
            if a_start < prev_end:
                raise EpisodeRenderError(
                    f"Conflicting animation keyframes for {act.character} in '{scene.scene_id}': "
                    f"frame {a_start} overlaps previous action ending at {prev_end}."
                )
            per_char_last_end[act.character] = a_end
            action_steps.append(
                ActionStep(
                    character=act.character,
                    action=act.action,
                    start_frame=a_start,
                    duration=max(2, a_end - a_start),
                    intensity=act.intensity,
                )
            )

        effect_steps: list[EffectStep] = []
        for eff in scene.environment_effects:
            if eff.effect not in ALLOWED_ENVIRONMENT_EFFECTS:
                raise EpisodeRenderError(f"Unsupported environment effect: {eff.effect!r}")
            e_start, e_dur = time_range_to_frames(eff.start_sec, eff.end_sec, fps=fps)
            e_end = min(total_frames, e_start + e_dur)
            effect_steps.append(
                EffectStep(
                    effect=eff.effect,
                    start_frame=e_start,
                    end_frame=max(e_start + 1, e_end),
                    duration=max(1, e_end - e_start),
                    target=eff.target,
                )
            )

        scene_plans.append(
            SceneRenderPlan(
                scene_id=scene.scene_id,
                start_frame=s_start,
                end_frame=s_end,
                camera=cam_step,
                actions=tuple(action_steps),
                effects=tuple(effect_steps),
            )
        )

    return EpisodeRenderPlan(
        title=episode.title,
        fps=fps,
        total_frames=total_frames,
        duration_seconds=episode.total_duration_sec,
        scenes=tuple(scene_plans),
    )


def _apply_gravity_off(
    characters: dict[str, Any],
    room: dict[str, Any],
    step: EffectStep,
) -> None:
    """Float characters and props dramatically in zero-G and switch screen to GRAVITY OFF."""
    from src.entertainment.blender import environment

    environment.animate_gravity_panel(
        room["console"],
        start_frame=step.start_frame,
        duration=min(24, step.duration),
    )
    environment.animate_screen_state(
        room.get("screen"),
        "GRAVITY OFF",
        start_frame=step.start_frame,
        end_frame=step.end_frame,
    )
    mid = step.start_frame + max(2, step.duration // 3)
    peak_2 = step.start_frame + max(4, (step.duration * 2) // 3)
    for idx, char_obj in enumerate(characters.values()):
        base_z = char_obj.location.z
        base_rot_x = char_obj.rotation_euler.x
        base_rot_y = char_obj.rotation_euler.y
        lift = 0.82 + (idx % 3) * 0.24
        tilt_x = math.radians(16.0 if idx % 2 == 0 else -14.0)
        tilt_y = math.radians(-18.0 if idx % 2 == 0 else 18.0)

        char_obj.keyframe_insert(data_path="location", frame=step.start_frame)
        char_obj.keyframe_insert(data_path="rotation_euler", frame=step.start_frame)

        char_obj.location.z = base_z + lift
        char_obj.rotation_euler.x = base_rot_x + tilt_x
        char_obj.rotation_euler.y = base_rot_y + tilt_y
        char_obj.keyframe_insert(data_path="location", frame=mid)
        char_obj.keyframe_insert(data_path="rotation_euler", frame=mid)

        char_obj.location.z = base_z + lift * 1.15
        char_obj.rotation_euler.x = base_rot_x - tilt_x * 0.85
        char_obj.rotation_euler.y = base_rot_y - tilt_y * 0.85
        char_obj.keyframe_insert(data_path="location", frame=peak_2)
        char_obj.keyframe_insert(data_path="rotation_euler", frame=peak_2)

        char_obj.location.z = base_z + lift * 0.95
        char_obj.rotation_euler.x = base_rot_x + tilt_x * 0.5
        char_obj.rotation_euler.y = base_rot_y + tilt_y * 0.5
        char_obj.keyframe_insert(data_path="location", frame=step.end_frame)
        char_obj.keyframe_insert(data_path="rotation_euler", frame=step.end_frame)

    for idx, prop_obj in enumerate(room.get("props", [])):
        base_loc = prop_obj.location.copy()
        base_rot = prop_obj.rotation_euler.copy()
        p_lift = 0.70 + (idx % 2) * 0.35
        prop_obj.keyframe_insert(data_path="location", frame=step.start_frame)
        prop_obj.keyframe_insert(data_path="rotation_euler", frame=step.start_frame)
        prop_obj.location = (base_loc.x, base_loc.y - 0.12, base_loc.z + p_lift)
        prop_obj.rotation_euler = (
            base_rot.x + math.radians(24.0 if idx % 2 == 0 else -20.0),
            base_rot.y + math.radians(-22.0),
            base_rot.z + math.radians(25.0),
        )
        prop_obj.keyframe_insert(data_path="location", frame=mid)
        prop_obj.keyframe_insert(data_path="rotation_euler", frame=mid)
        prop_obj.location = (base_loc.x, base_loc.y - 0.08, base_loc.z + p_lift * 1.12)
        prop_obj.rotation_euler = (
            base_rot.x - math.radians(18.0),
            base_rot.y + math.radians(20.0),
            base_rot.z - math.radians(15.0),
        )
        prop_obj.keyframe_insert(data_path="location", frame=step.end_frame)
        prop_obj.keyframe_insert(data_path="rotation_euler", frame=step.end_frame)


def _apply_gravity_restore(
    characters: dict[str, Any],
    room: dict[str, Any],
    step: EffectStep,
    *,
    heavy_overload: bool = False,
) -> None:
    """Snap characters and props to Z=0 with exaggerated squash-and-stretch landing."""
    from src.entertainment.blender import environment

    if heavy_overload:
        environment.animate_screen_state(
            room.get("screen"),
            "GRAVITY 500%",
            start_frame=step.start_frame,
            end_frame=step.end_frame,
        )
        environment.animate_gravity_panel(
            room["console"],
            start_frame=step.start_frame,
            duration=min(18, step.duration),
            lever_angle_deg=-55.0,
            dial_spin_deg=360.0,
        )
    else:
        environment.animate_screen_state(
            room.get("screen"),
            "REALITY OS",
            start_frame=step.start_frame,
        )

    impact = min(step.end_frame - 2, step.start_frame + max(4, step.duration // 6))
    rebound = min(step.end_frame - 1, impact + 4)
    settle = step.end_frame
    final_scale = (1.12, 1.12, 0.84) if heavy_overload else (1.0, 1.0, 1.0)

    for char_obj in characters.values():
        char_obj.keyframe_insert(data_path="location", frame=step.start_frame)
        char_obj.keyframe_insert(data_path="rotation_euler", frame=step.start_frame)
        char_obj.keyframe_insert(data_path="scale", frame=step.start_frame)

        char_obj.location.z = 0.0
        char_obj.rotation_euler.x = 0.0
        char_obj.rotation_euler.y = 0.0
        char_obj.scale = (1.26, 1.26, 0.70) if heavy_overload else (1.20, 1.20, 0.76)
        char_obj.keyframe_insert(data_path="location", frame=impact)
        char_obj.keyframe_insert(data_path="rotation_euler", frame=impact)
        char_obj.keyframe_insert(data_path="scale", frame=impact)

        char_obj.location.z = 0.05 if heavy_overload else 0.08
        char_obj.scale = (0.93, 0.93, 1.08)
        char_obj.keyframe_insert(data_path="location", frame=rebound)
        char_obj.keyframe_insert(data_path="scale", frame=rebound)

        char_obj.location.z = 0.0
        char_obj.scale = final_scale
        char_obj.keyframe_insert(data_path="location", frame=settle)
        char_obj.keyframe_insert(data_path="scale", frame=settle)

    for prop_obj in room.get("props", []):
        prop_obj.keyframe_insert(data_path="location", frame=step.start_frame)
        prop_obj.keyframe_insert(data_path="rotation_euler", frame=step.start_frame)
        prop_obj.location.z = 0.17 if "DataCube" in prop_obj.name else 0.90
        prop_obj.rotation_euler = (0.0, 0.0, 0.0)
        prop_obj.keyframe_insert(data_path="location", frame=impact)
        prop_obj.keyframe_insert(data_path="rotation_euler", frame=impact)


def _apply_warning_flash(room: dict[str, Any], step: EffectStep) -> None:
    for warn in room.get("warnings", []):
        for child in warn.children_recursive:
            for mat in getattr(child.data, "materials", []):
                bsdf = mat.node_tree.nodes.get("Principled BSDF") if mat and mat.use_nodes else None
                if bsdf is not None and "Emission Strength" in bsdf.inputs:
                    strength_input = bsdf.inputs["Emission Strength"]
                    base = float(strength_input.default_value)
                    for idx, f in enumerate(range(step.start_frame, step.end_frame + 1, 6)):
                        strength_input.default_value = 8.0 if idx % 2 == 0 else base
                        strength_input.keyframe_insert(data_path="default_value", frame=f)
                    strength_input.default_value = base
                    strength_input.keyframe_insert(data_path="default_value", frame=step.end_frame)


def _apply_screen_glitch(room: dict[str, Any], step: EffectStep) -> None:
    screen = room.get("screen")
    if screen is None:
        return
    base_loc = screen.location.copy()
    for idx, f in enumerate(range(step.start_frame, step.end_frame, 4)):
        dx = 0.06 if idx % 2 == 0 else -0.06
        dz = 0.04 if idx % 3 == 0 else -0.03
        screen.location = (base_loc.x + dx, base_loc.y, base_loc.z + dz)
        screen.keyframe_insert(data_path="location", frame=f)
    screen.location = base_loc
    screen.keyframe_insert(data_path="location", frame=step.end_frame)


def _apply_lighting_alert(room: dict[str, Any], step: EffectStep) -> None:
    for light_obj in room.get("lights", []):
        if "Rim" in light_obj.name and getattr(light_obj, "data", None) is not None:
            base_energy = float(light_obj.data.energy)
            for idx, f in enumerate(range(step.start_frame, step.end_frame, 8)):
                light_obj.data.energy = base_energy * (2.2 if idx % 2 == 0 else 0.7)
                light_obj.data.keyframe_insert(data_path="energy", frame=f)
            light_obj.data.energy = base_energy
            light_obj.data.keyframe_insert(data_path="energy", frame=step.end_frame)


def _apply_environment_effect(
    characters: dict[str, Any],
    room: dict[str, Any],
    step: EffectStep,
) -> None:
    from src.entertainment.blender import environment

    if step.effect == "gravity_off":
        _apply_gravity_off(characters, room, step)
    elif step.effect == "gravity_restore":
        _apply_gravity_restore(characters, room, step, heavy_overload=False)
    elif step.effect == "gravity_500":
        _apply_gravity_restore(characters, room, step, heavy_overload=True)
    elif step.effect == "gravity_panel_activate":
        environment.animate_gravity_panel(
            room["console"],
            start_frame=step.start_frame,
            duration=step.duration,
        )
    elif step.effect == "warning_flash":
        _apply_warning_flash(room, step)
    elif step.effect == "warning_bob":
        environment.animate_warning_indicators(
            room.get("warnings", []),
            start_frame=step.start_frame,
            duration=step.duration,
        )
    elif step.effect == "screen_glitch":
        _apply_screen_glitch(room, step)
    elif step.effect == "lighting_alert":
        _apply_lighting_alert(room, step)
    else:
        raise EpisodeRenderError(f"Unsupported environment effect: {step.effect!r}")


def _apply_camera_step(
    cam_obj: Any,
    step: CameraStep,
    characters: dict[str, Any],
    room: dict[str, Any],
    *,
    is_cut: bool,
) -> None:
    from src.entertainment.blender import camera

    if is_cut and step.start_frame > 1:
        # Hold previous camera pose with CONSTANT interpolation up to start_frame - 1
        cut_hold = step.start_frame - 1
        cam_obj.keyframe_insert(data_path="location", frame=cut_hold)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=cut_hold)
        cam_obj.data.keyframe_insert(data_path="lens", frame=cut_hold)
        for owner in (cam_obj, cam_obj.data):
            anim = getattr(owner, "animation_data", None)
            action = getattr(anim, "action", None) if anim else None
            for fcurve in getattr(action, "fcurves", []):
                for kp in fcurve.keyframe_points:
                    if int(round(kp.co.x)) == cut_hold:
                        kp.interpolation = "CONSTANT"

    targets = [characters[name] for name in step.target_characters]
    fn = step.function
    params = step.params

    if fn == "wide_establishing_shot":
        subjects = (targets or list(characters.values())) + [room["screen"], room["console"]["console_root"]]
        camera.wide_establishing_shot(
            cam_obj,
            subjects,
            frame=step.start_frame,
            lens=float(params.get("lens", 28.0)),
            pitch_deg=float(params.get("pitch_deg", -12.0)),
        )
    elif fn == "character_closeup_shot":
        camera.character_closeup_shot(
            cam_obj,
            targets[0],
            frame=step.start_frame,
            lens=float(params.get("lens", 48.0)),
            yaw_deg=float(params.get("yaw_deg", -8.0)),
        )
    elif fn == "two_character_dialogue_shot":
        camera.two_character_dialogue_shot(
            cam_obj,
            targets[0],
            targets[1],
            frame=step.start_frame,
            lens=float(params.get("lens", 38.0)),
            yaw_deg=float(params.get("yaw_deg", 0.0)),
        )
    elif fn == "dramatic_zoom":
        focus = targets or list(characters.values())
        camera.frame_subjects_vertical(
            cam_obj,
            focus,
            lens=float(params.get("start_lens", 30.0)),
            margin_x=0.22,
            top_safe=0.18,
            bottom_safe=0.26,
            min_distance=3.8,
            frame=step.start_frame,
        )
        camera.dramatic_zoom(
            cam_obj,
            start_frame=step.start_frame,
            end_frame=step.end_frame,
            start_lens=float(params.get("start_lens", 30.0)),
            end_lens=float(params.get("end_lens", 46.0)),
            dolly_forward=float(params.get("dolly_forward", 0.15)),
        )
    elif fn == "camera_shake":
        focus = targets or list(characters.values())
        camera.frame_subjects_vertical(
            cam_obj,
            focus,
            lens=float(params.get("lens", 30.0)),
            margin_x=0.20,
            top_safe=0.14,
            bottom_safe=0.24,
            frame=step.start_frame,
        )
        camera.camera_shake(
            cam_obj,
            start_frame=step.start_frame,
            duration=max(2, step.end_frame - step.start_frame),
            intensity=float(params.get("intensity", 0.06)),
        )
    elif fn == "smooth_tracking":
        camera.smooth_tracking(
            cam_obj,
            targets[0],
            start_frame=step.start_frame,
            end_frame=step.end_frame,
        )
    else:
        raise EpisodeRenderError(f"Unsupported camera function: {fn!r}")


def _encode_frames_with_ffmpeg(
    frames_dir: Path,
    output_mp4: Path,
    *,
    fps: int,
    ffmpeg_client: FFmpegClient | None = None,
) -> tuple[str, float]:
    client = ffmpeg_client or FFmpegClient()
    client.check_availability()
    encoder = client.select_video_encoder()

    staged_mp4 = frames_dir / output_mp4.name
    cmd = [
        client.ffmpeg_bin,
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frames_dir / "frame_%04d.png"),
        "-c:v",
        encoder,
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(staged_mp4),
    ]
    t0 = time.perf_counter()
    client._run(cmd, timeout=180.0)
    shutil.move(str(staged_mp4), str(output_mp4))
    return encoder, round(time.perf_counter() - t0, 3)


def render_episode(
    episode_source: Episode | dict[str, Any] | Path | str,
    *,
    output_path: Path | str = Path("outputs/testing/glitchverse/gravity_episode_preview.mp4"),
    fps: int = 24,
    resolution: tuple[int, int] = (540, 960),
    samples: int = 16,
    ffmpeg_client: FFmpegClient | None = None,
) -> dict[str, Any]:
    """Validate an episode JSON, build the Blender scene, render via EEVEE, and encode MP4."""
    if bpy is None:
        raise EpisodeRenderError("Blender 'bpy' module is required to execute render_episode().")

    from src.entertainment.blender import animations, camera, environment
    from src.entertainment.blender.characters import error404, fridge, intern, laggy

    character_factories = {
        "Fridge.exe": fridge.create_fridge_character,
        "Laggy": laggy.create_laggy_character,
        "Error404": error404.create_error404_character,
        "Intern": intern.create_intern_character,
    }

    episode = load_and_validate_episode(episode_source)
    plan = build_render_plan(episode, fps=fps)

    resolved_out = Path(output_path).resolve()
    resolved_out.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    animations._BASE_POSE_CACHE.clear()

    room = environment.create_control_room()
    characters = {name: factory(name=name) for name, factory in character_factories.items()}
    environment.place_characters(
        list(characters.values()),
        center_y=-0.25,
        spacing=1.02,
        arc_depth=0.18,
        center_gap=0.65,
    )
    cam_obj = camera.create_camera()

    scene = bpy.context.scene
    scene.render.fps = plan.fps
    scene.frame_start = 1
    scene.frame_end = plan.total_frames

    # Apply actions, environment effects, and camera cuts sequentially
    for idx, scene_plan in enumerate(plan.scenes):
        for act_step in scene_plan.actions:
            action_fn = animations.ACTIONS.get(act_step.action)
            if action_fn is None:
                raise EpisodeRenderError(f"Unsupported animation action: {act_step.action!r}")
            action_fn(
                characters[act_step.character],
                act_step.start_frame,
                act_step.duration,
                act_step.intensity,
            )

        for eff_step in scene_plan.effects:
            _apply_environment_effect(characters, room, eff_step)

        _apply_camera_step(
            cam_obj,
            scene_plan.camera,
            characters,
            room,
            is_cut=(idx > 0),
        )

    with tempfile.TemporaryDirectory(dir=resolved_out.parent, prefix=".frames_ep_") as tmp_dir:
        frames_dir = Path(tmp_dir)
        environment.configure_render_output(
            scene,
            output_path=frames_dir / "frame_",
            samples=samples,
            resolution=resolution,
        )
        t_render = time.perf_counter()
        bpy.ops.render.render(animation=True)
        render_elapsed = round(time.perf_counter() - t_render, 3)

        encoder, encode_elapsed = _encode_frames_with_ffmpeg(
            frames_dir,
            resolved_out,
            fps=plan.fps,
            ffmpeg_client=ffmpeg_client,
        )

    metadata = {
        "title": plan.title,
        "output_path": str(resolved_out),
        "fps": plan.fps,
        "resolution": [int(resolution[0]), int(resolution[1])],
        "samples": samples,
        "engine": scene.render.engine,
        "video_encoder": encoder,
        "duration_seconds": plan.duration_seconds,
        "total_frames": plan.total_frames,
        "render_time_seconds": render_elapsed,
        "encode_time_seconds": encode_elapsed,
        "total_time_seconds": round(render_elapsed + encode_elapsed, 3),
        "scenes": [asdict(s) for s in plan.scenes],
    }
    metadata_path = resolved_out.with_name(f"{resolved_out.stem}_metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    metadata["metadata_path"] = str(metadata_path)
    return metadata


if __name__ == "__main__":
    from src.entertainment.story_director import get_gravity_episode_fixture

    result = render_episode(get_gravity_episode_fixture())
    print(f"EPISODE_RENDER_RESULT={json.dumps(result)}")
