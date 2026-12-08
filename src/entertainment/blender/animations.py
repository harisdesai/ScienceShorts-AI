"""Reusable procedural character animations for Fridge.exe using Blender's bpy API."""

from __future__ import annotations

import math
from typing import Callable

import bpy
from mathutils import Euler, Vector

_BASE_POSE_CACHE: dict[tuple[str, str], tuple[Vector, Euler, Vector]] = {}


def _find_part(character: bpy.types.Object, suffix: str) -> bpy.types.Object | None:
    target_name = f"{character.name}_{suffix}"
    if target_name in bpy.data.objects:
        return bpy.data.objects[target_name]
    for child in character.children_recursive:
        if child.name == target_name or child.name.endswith(f"_{suffix}"):
            return child
    return None


def _get_base_pose(character: bpy.types.Object, obj: bpy.types.Object) -> tuple[Vector, Euler, Vector]:
    key = (character.name, obj.name)
    if key not in _BASE_POSE_CACHE:
        _BASE_POSE_CACHE[key] = (
            obj.location.copy(),
            obj.rotation_euler.copy(),
            obj.scale.copy(),
        )
    loc, rot, scl = _BASE_POSE_CACHE[key]
    return loc.copy(), rot.copy(), scl.copy()


def _key_offset(
    character: bpy.types.Object,
    obj: bpy.types.Object | None,
    frame: int,
    *,
    d_loc: tuple[float, float, float] | None = None,
    d_rot: tuple[float, float, float] | None = None,
    scale_mul: tuple[float, float, float] | None = None,
) -> None:
    if obj is None:
        return
    base_loc, base_rot, base_scl = _get_base_pose(character, obj)
    if d_loc is not None:
        obj.location = (
            base_loc.x + d_loc[0],
            base_loc.y + d_loc[1],
            base_loc.z + d_loc[2],
        )
        obj.keyframe_insert(data_path="location", frame=frame)
    if d_rot is not None:
        obj.rotation_euler = (
            base_rot.x + d_rot[0],
            base_rot.y + d_rot[1],
            base_rot.z + d_rot[2],
        )
        obj.keyframe_insert(data_path="rotation_euler", frame=frame)
    if scale_mul is not None:
        obj.scale = (
            base_scl.x * scale_mul[0],
            base_scl.y * scale_mul[1],
            base_scl.z * scale_mul[2],
        )
        obj.keyframe_insert(data_path="scale", frame=frame)


def _restore_parts_at_boundaries(
    character: bpy.types.Object,
    parts: list[bpy.types.Object | None],
    frames: tuple[int, ...],
    *,
    use_loc: bool = True,
    use_rot: bool = True,
    use_scale: bool = True,
) -> None:
    for obj in parts:
        if obj is None:
            continue
        for f in frames:
            _key_offset(
                character,
                obj,
                f,
                d_loc=(0.0, 0.0, 0.0) if use_loc else None,
                d_rot=(0.0, 0.0, 0.0) if use_rot else None,
                scale_mul=(1.0, 1.0, 1.0) if use_scale else None,
            )


def animate_idle(
    character: bpy.types.Object,
    start_frame: int,
    duration: int,
    intensity: float = 1.0,
) -> None:
    """Subtle breathing body motion and periodic blinking."""
    if duration <= 1:
        return
    end_frame = start_frame + duration
    body = _find_part(character, "Body")
    eye_l = _find_part(character, "Eye_L")
    eye_r = _find_part(character, "Eye_R")

    _restore_parts_at_boundaries(character, [body], (start_frame, end_frame), use_rot=False)
    _restore_parts_at_boundaries(
        character, [eye_l, eye_r], (start_frame, end_frame), use_loc=False, use_rot=False
    )

    step = max(2, duration // 4)
    for idx, f in enumerate(range(start_frame + step, end_frame, step)):
        sign = 1.0 if idx % 2 == 0 else -1.0
        _key_offset(
            character,
            body,
            f,
            d_loc=(0.0, 0.0, 0.025 * intensity * sign),
            scale_mul=(1.0 - 0.015 * intensity * sign, 1.0, 1.0 + 0.02 * intensity * sign),
        )

    # Blink near middle of idle window
    blink_mid = start_frame + duration // 2
    if start_frame + 2 < blink_mid < end_frame - 2:
        for eye in (eye_l, eye_r):
            _key_offset(character, eye, blink_mid - 2, scale_mul=(1.0, 1.0, 1.0))
            _key_offset(character, eye, blink_mid, scale_mul=(1.0, 1.0, 0.08))
            _key_offset(character, eye, blink_mid + 2, scale_mul=(1.0, 1.0, 1.0))


def animate_walk(
    character: bpy.types.Object,
    start_frame: int,
    duration: int,
    intensity: float = 1.0,
) -> None:
    """Coordinated opposite arm/leg swing with rhythmic body bounce."""
    if duration <= 1:
        return
    end_frame = start_frame + duration
    body = _find_part(character, "Body")
    hip_l = _find_part(character, "Hip_L")
    hip_r = _find_part(character, "Hip_R")
    sh_l = _find_part(character, "Shoulder_L")
    sh_r = _find_part(character, "Shoulder_R")

    _restore_parts_at_boundaries(
        character, [body, hip_l, hip_r, sh_l, sh_r], (start_frame, end_frame), use_scale=False
    )

    swing = math.radians(32.0 * intensity)
    tilt = math.radians(4.5 * intensity)
    step = max(3, duration // 6)
    for idx, f in enumerate(range(start_frame + step, end_frame, step)):
        phase = 1.0 if idx % 2 == 0 else -1.0
        _key_offset(character, hip_l, f, d_rot=(swing * phase, 0.0, 0.0))
        _key_offset(character, hip_r, f, d_rot=(-swing * phase, 0.0, 0.0))
        _key_offset(character, sh_l, f, d_rot=(-swing * 0.85 * phase, 0.0, 0.0))
        _key_offset(character, sh_r, f, d_rot=(swing * 0.85 * phase, 0.0, 0.0))
        _key_offset(
            character,
            body,
            f,
            d_loc=(0.0, 0.0, 0.045 * intensity),
            d_rot=(0.0, tilt * phase, 0.0),
        )


def animate_jump(
    character: bpy.types.Object,
    start_frame: int,
    duration: int,
    intensity: float = 1.0,
) -> None:
    """Anticipation squash, explosive takeoff stretch, apex, and landing squash."""
    if duration < 6:
        return
    end_frame = start_frame + duration
    body = _find_part(character, "Body")
    sh_l = _find_part(character, "Shoulder_L")
    sh_r = _find_part(character, "Shoulder_R")

    _restore_parts_at_boundaries(
        character, [character, body, sh_l, sh_r], (start_frame, end_frame)
    )

    f_antic = start_frame + max(2, int(duration * 0.20))
    f_takeoff = start_frame + max(4, int(duration * 0.34))
    f_apex = start_frame + max(6, int(duration * 0.56))
    f_land = start_frame + max(8, int(duration * 0.80))
    f_squash = start_frame + max(9, int(duration * 0.88))

    # Anticipation crouch
    _key_offset(
        character,
        body,
        f_antic,
        d_loc=(0.0, 0.0, -0.14 * intensity),
        scale_mul=(1.0 + 0.14 * intensity, 1.0 + 0.14 * intensity, 1.0 - 0.16 * intensity),
    )
    _key_offset(character, sh_l, f_antic, d_rot=(math.radians(25.0 * intensity), 0.0, 0.0))
    _key_offset(character, sh_r, f_antic, d_rot=(math.radians(25.0 * intensity), 0.0, 0.0))

    # Takeoff stretch
    _key_offset(character, character, f_takeoff, d_loc=(0.0, 0.0, 0.25 * intensity))
    _key_offset(
        character,
        body,
        f_takeoff,
        d_loc=(0.0, 0.0, 0.06 * intensity),
        scale_mul=(1.0 - 0.10 * intensity, 1.0 - 0.10 * intensity, 1.0 + 0.18 * intensity),
    )
    _key_offset(character, sh_l, f_takeoff, d_rot=(math.radians(-65.0 * intensity), 0.0, 0.0))
    _key_offset(character, sh_r, f_takeoff, d_rot=(math.radians(-65.0 * intensity), 0.0, 0.0))

    # Apex
    _key_offset(character, character, f_apex, d_loc=(0.0, 0.0, 0.65 * intensity))
    _key_offset(character, body, f_apex, d_loc=(0.0, 0.0, 0.0), scale_mul=(1.0, 1.0, 1.0))

    # Landing contact + squash
    _key_offset(character, character, f_land, d_loc=(0.0, 0.0, 0.0))
    _key_offset(
        character,
        body,
        f_squash,
        d_loc=(0.0, 0.0, -0.15 * intensity),
        scale_mul=(1.0 + 0.16 * intensity, 1.0 + 0.16 * intensity, 1.0 - 0.18 * intensity),
    )
    _key_offset(character, sh_l, f_squash, d_rot=(math.radians(15.0 * intensity), 0.0, 0.0))
    _key_offset(character, sh_r, f_squash, d_rot=(math.radians(15.0 * intensity), 0.0, 0.0))


def animate_talk(
    character: bpy.types.Object,
    start_frame: int,
    duration: int,
    intensity: float = 1.0,
) -> None:
    """Procedural mouth chatter and animated hand gestures."""
    if duration <= 1:
        return
    end_frame = start_frame + duration
    mouth = _find_part(character, "Mouth")
    sh_l = _find_part(character, "Shoulder_L")
    sh_r = _find_part(character, "Shoulder_R")
    body = _find_part(character, "Body")

    _restore_parts_at_boundaries(
        character, [mouth, sh_l, sh_r, body], (start_frame, end_frame)
    )

    step = max(2, duration // 10)
    for idx, f in enumerate(range(start_frame + step, end_frame, step)):
        open_amt = 1.0 + (0.95 * intensity if idx % 2 == 0 else -0.25 * intensity)
        _key_offset(
            character,
            mouth,
            f,
            scale_mul=(1.0, 1.0, max(0.3, open_amt)),
            d_loc=(0.0, 0.0, -0.012 * intensity if idx % 2 == 0 else 0.0),
        )
        gesture = math.radians((22.0 if idx % 3 == 0 else -14.0) * intensity)
        _key_offset(character, sh_r, f, d_rot=(gesture, 0.0, math.radians(-12.0 * intensity)))
        _key_offset(character, sh_l, f, d_rot=(-gesture * 0.6, 0.0, math.radians(10.0 * intensity)))
        _key_offset(
            character,
            body,
            f,
            d_rot=(math.radians(3.0 * intensity if idx % 2 == 0 else -2.0 * intensity), 0.0, 0.0),
        )


def animate_shock(
    character: bpy.types.Object,
    start_frame: int,
    duration: int,
    intensity: float = 1.0,
) -> None:
    """Exaggerated wide eyes, raised eyebrows, and startled lean-back reaction."""
    if duration < 4:
        return
    end_frame = start_frame + duration
    body = _find_part(character, "Body")
    eye_l = _find_part(character, "Eye_L")
    eye_r = _find_part(character, "Eye_R")
    brow_l = _find_part(character, "Eyebrow_L")
    brow_r = _find_part(character, "Eyebrow_R")
    sh_l = _find_part(character, "Shoulder_L")
    sh_r = _find_part(character, "Shoulder_R")

    _restore_parts_at_boundaries(
        character,
        [body, eye_l, eye_r, brow_l, brow_r, sh_l, sh_r],
        (start_frame, end_frame),
    )

    f_hit = start_frame + max(2, int(duration * 0.22))
    f_hold = start_frame + max(4, int(duration * 0.72))

    for f in (f_hit, f_hold):
        _key_offset(
            character,
            body,
            f,
            d_loc=(0.0, 0.08 * intensity, 0.06 * intensity),
            d_rot=(math.radians(-12.0 * intensity), 0.0, 0.0),
            scale_mul=(1.0 - 0.06 * intensity, 1.0, 1.0 + 0.09 * intensity),
        )
        _key_offset(character, eye_l, f, scale_mul=(1.0 + 0.40 * intensity, 1.0, 1.0 + 0.45 * intensity))
        _key_offset(character, eye_r, f, scale_mul=(1.0 + 0.45 * intensity, 1.0, 1.0 + 0.55 * intensity))
        _key_offset(character, brow_l, f, d_loc=(0.0, 0.0, 0.09 * intensity), d_rot=(0.0, math.radians(-18.0), 0.0))
        _key_offset(character, brow_r, f, d_loc=(0.0, 0.0, 0.11 * intensity), d_rot=(0.0, math.radians(18.0), 0.0))
        _key_offset(character, sh_l, f, d_rot=(math.radians(-70.0 * intensity), 0.0, math.radians(25.0 * intensity)))
        _key_offset(character, sh_r, f, d_rot=(math.radians(-70.0 * intensity), 0.0, math.radians(-25.0 * intensity)))


def animate_panic(
    character: bpy.types.Object,
    start_frame: int,
    duration: int,
    intensity: float = 1.0,
) -> None:
    """Rapid flailing arm gestures and high-frequency body shaking."""
    if duration <= 1:
        return
    end_frame = start_frame + duration
    body = _find_part(character, "Body")
    sh_l = _find_part(character, "Shoulder_L")
    sh_r = _find_part(character, "Shoulder_R")
    brow_l = _find_part(character, "Eyebrow_L")
    brow_r = _find_part(character, "Eyebrow_R")

    _restore_parts_at_boundaries(
        character, [body, sh_l, sh_r, brow_l, brow_r], (start_frame, end_frame), use_scale=False
    )

    step = max(2, duration // 12)
    for idx, f in enumerate(range(start_frame + step, end_frame, step)):
        s = 1.0 if idx % 2 == 0 else -1.0
        _key_offset(
            character,
            body,
            f,
            d_loc=(0.045 * intensity * s, 0.0, 0.03 * intensity * abs(s)),
            d_rot=(0.0, math.radians(7.0 * intensity * s), math.radians(8.0 * intensity * s)),
        )
        _key_offset(
            character,
            sh_l,
            f,
            d_rot=(math.radians(-85.0 * intensity), math.radians(30.0 * s * intensity), math.radians(35.0 * intensity)),
        )
        _key_offset(
            character,
            sh_r,
            f,
            d_rot=(math.radians(-85.0 * intensity), math.radians(-30.0 * s * intensity), math.radians(-35.0 * intensity)),
        )
        _key_offset(character, brow_l, f, d_loc=(0.0, 0.0, 0.05 * intensity * (1 if idx % 2 == 0 else 0)))
        _key_offset(character, brow_r, f, d_loc=(0.0, 0.0, 0.05 * intensity * (0 if idx % 2 == 0 else 1)))


ACTIONS: dict[str, Callable[[bpy.types.Object, int, int, float], None]] = {
    "idle": animate_idle,
    "walk": animate_walk,
    "jump": animate_jump,
    "talk": animate_talk,
    "shock": animate_shock,
    "panic": animate_panic,
}
