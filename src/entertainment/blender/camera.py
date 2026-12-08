"""Reusable procedural camera and vertical 9:16 framing utilities for Glitchverse."""

from __future__ import annotations

import math
from typing import Sequence

import bpy
from mathutils import Vector

from src.entertainment.blender.characters.fridge import _ensure_collection, _link_object


def create_camera(
    name: str = "Glitchverse_Camera",
    *,
    lens: float = 36.0,
    sensor_width: float = 36.0,
    collection: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Create (or reuse) a camera configured for vertical 9:16 framing and set it active."""
    col = collection or _ensure_collection("Camera")
    if name in bpy.data.objects and bpy.data.objects[name].type == "CAMERA":
        cam_obj = bpy.data.objects[name]
    else:
        cam_data = bpy.data.cameras.new(name)
        cam_obj = bpy.data.objects.new(name, cam_data)
        _link_object(cam_obj, col)

    cam_obj.data.lens = float(lens)
    cam_obj.data.sensor_width = float(sensor_width)
    cam_obj.data.clip_start = 0.05
    cam_obj.data.clip_end = 100.0
    bpy.context.scene.camera = cam_obj
    return cam_obj


def _aim_camera_at(
    camera: bpy.types.Object,
    target: Vector,
    *,
    roll_deg: float = 0.0,
) -> None:
    direction = target - camera.location
    if direction.length < 1e-6:
        return
    rot_quat = direction.to_track_quat("-Z", "Y")
    euler = rot_quat.to_euler("XYZ")
    euler.rotate_axis("Z", math.radians(roll_deg))
    camera.rotation_euler = euler


def _key_camera(camera: bpy.types.Object, frame: int | None) -> None:
    if frame is None:
        return
    camera.keyframe_insert(data_path="location", frame=frame)
    camera.keyframe_insert(data_path="rotation_euler", frame=frame)
    camera.data.keyframe_insert(data_path="lens", frame=frame)


def compute_subjects_bounds(
    subjects: Sequence[bpy.types.Object],
) -> tuple[Vector, Vector, Vector, Vector]:
    """Compute world-space (min, max, center, size) across subjects and their meshes."""
    bpy.context.view_layer.update()
    pts: list[Vector] = []
    for root in subjects:
        objs = [root, *root.children_recursive]
        for obj in objs:
            if obj.type in {"MESH", "FONT"}:
                for corner in obj.bound_box:
                    pts.append(obj.matrix_world @ Vector(corner))
        if not pts:
            pts.append(root.matrix_world.translation.copy())

    min_v = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    max_v = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    center = (min_v + max_v) * 0.5
    size = max_v - min_v
    return min_v, max_v, center, size


def frame_subjects_vertical(
    camera: bpy.types.Object,
    subjects: Sequence[bpy.types.Object],
    *,
    lens: float = 36.0,
    margin_x: float = 0.14,
    top_safe: float = 0.12,
    bottom_safe: float = 0.22,
    yaw_deg: float = 0.0,
    pitch_deg: float = -3.0,
    min_distance: float = 2.0,
    frame: int | None = None,
) -> tuple[Vector, Vector]:
    """Automatically frame subjects for vertical 9:16 video with caption-safe margins."""
    scene = bpy.context.scene
    res_x = max(1, scene.render.resolution_x or 1080)
    res_y = max(1, scene.render.resolution_y or 1920)
    aspect = res_x / res_y  # 0.5625 for 9:16

    camera.data.lens = float(lens)
    sensor_w = float(camera.data.sensor_width)
    # In vertical 9:16, sensor_fit defaults to AUTO (vertical sensor_width applies to height when res_y > res_x)
    if res_y >= res_x:
        vfov = 2.0 * math.atan(sensor_w / (2.0 * lens))
        hfov = 2.0 * math.atan(math.tan(vfov * 0.5) * aspect)
    else:
        hfov = 2.0 * math.atan(sensor_w / (2.0 * lens))
        vfov = 2.0 * math.atan(math.tan(hfov * 0.5) / aspect)

    min_v, max_v, center, size = compute_subjects_bounds(subjects)

    usable_w_frac = max(0.2, 1.0 - 2.0 * margin_x)
    usable_h_frac = max(0.2, 1.0 - top_safe - bottom_safe)

    half_w = max(size.x * 0.5, 0.35)
    half_h = max(size.z * 0.5, 0.45)
    dist_x = half_w / (usable_w_frac * math.tan(hfov * 0.5))
    dist_z = half_h / (usable_h_frac * math.tan(vfov * 0.5))
    distance = max(min_distance, dist_x, dist_z) + size.y * 0.5

    # Shift aim point slightly lower in Z so subjects sit above the bottom caption safe margin
    visible_h = 2.0 * distance * math.tan(vfov * 0.5)
    caption_bias_z = (bottom_safe - top_safe) * 0.5 * visible_h
    aim_target = Vector((center.x, center.y, center.z - caption_bias_z))

    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    offset = Vector((
        math.sin(yaw) * math.cos(pitch) * distance,
        -math.cos(yaw) * math.cos(pitch) * distance,
        -math.sin(pitch) * distance,
    ))
    camera.location = aim_target + offset
    _aim_camera_at(camera, aim_target)
    _key_camera(camera, frame)
    return camera.location.copy(), aim_target


def wide_establishing_shot(
    camera: bpy.types.Object,
    subjects: Sequence[bpy.types.Object],
    *,
    frame: int | None = None,
    lens: float = 30.0,
    margin_x: float = 0.12,
    top_safe: float = 0.14,
    bottom_safe: float = 0.22,
    yaw_deg: float = 0.0,
    pitch_deg: float = -4.0,
) -> tuple[Vector, Vector]:
    """Frame a wide establishing shot showing all subjects and the control room."""
    return frame_subjects_vertical(
        camera,
        subjects,
        lens=lens,
        margin_x=margin_x,
        top_safe=top_safe,
        bottom_safe=bottom_safe,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        min_distance=5.2,
        frame=frame,
    )


def character_closeup_shot(
    camera: bpy.types.Object,
    character: bpy.types.Object,
    *,
    frame: int | None = None,
    lens: float = 44.0,
    yaw_deg: float = -8.0,
    bottom_safe: float = 0.26,
) -> tuple[Vector, Vector]:
    """Frame a single character close-up focused on their upper body and face."""
    min_v, max_v, center, size = compute_subjects_bounds([character])
    focus_z = min_v.z + size.z * 0.56
    camera.data.lens = float(lens)
    distance = max(2.8, size.z * 1.95)

    yaw = math.radians(yaw_deg)
    aim_target = Vector((center.x, center.y, focus_z - size.z * (bottom_safe * 0.42)))
    camera.location = aim_target + Vector((math.sin(yaw) * distance, -math.cos(yaw) * distance, 0.10))
    _aim_camera_at(camera, aim_target)
    _key_camera(camera, frame)
    return camera.location.copy(), aim_target


def two_character_dialogue_shot(
    camera: bpy.types.Object,
    char_a: bpy.types.Object,
    char_b: bpy.types.Object,
    *,
    frame: int | None = None,
    lens: float = 36.0,
    yaw_deg: float = 0.0,
    bottom_safe: float = 0.25,
) -> tuple[Vector, Vector]:
    """Frame two characters cleanly for dialogue with caption-safe margins."""
    return frame_subjects_vertical(
        camera,
        [char_a, char_b],
        lens=lens,
        margin_x=0.20,
        top_safe=0.16,
        bottom_safe=bottom_safe,
        yaw_deg=yaw_deg,
        pitch_deg=-5.0,
        min_distance=3.8,
        frame=frame,
    )


def dramatic_zoom(
    camera: bpy.types.Object,
    *,
    start_frame: int = 1,
    end_frame: int = 24,
    start_lens: float | None = None,
    end_lens: float = 58.0,
    dolly_forward: float = 0.35,
) -> None:
    """Keyframe a dramatic focal-length zoom and optional dolly over a frame range."""
    end_f = max(start_frame + 1, end_frame)
    base_lens = float(start_lens if start_lens is not None else camera.data.lens)
    base_loc = camera.location.copy()
    forward = camera.matrix_world.to_quaternion() @ Vector((0.0, 0.0, -1.0))

    camera.data.lens = base_lens
    camera.location = base_loc
    _key_camera(camera, start_frame)

    camera.data.lens = float(end_lens)
    camera.location = base_loc + forward * dolly_forward
    _key_camera(camera, end_f)


def camera_shake(
    camera: bpy.types.Object,
    *,
    start_frame: int = 1,
    duration: int = 24,
    intensity: float = 0.06,
    rot_deg: float = 1.2,
    step: int = 2,
) -> None:
    """Add decaying procedural camera shake keyframes and restore base pose at the end."""
    end_frame = start_frame + max(2, duration)
    base_loc = camera.location.copy()
    base_rot = camera.rotation_euler.copy()

    camera.keyframe_insert(data_path="location", frame=start_frame)
    camera.keyframe_insert(data_path="rotation_euler", frame=start_frame)

    for idx, f in enumerate(range(start_frame + step, end_frame, max(1, step))):
        t = (f - start_frame) / max(1, end_frame - start_frame)
        decay = 1.0 - t
        dx = math.sin(idx * 2.3) * intensity * decay
        dz = math.cos(idx * 3.1) * intensity * 0.8 * decay
        droll = math.radians(math.sin(idx * 2.7) * rot_deg * decay)
        camera.location = (base_loc.x + dx, base_loc.y, base_loc.z + dz)
        camera.rotation_euler = (base_rot.x, base_rot.y + droll, base_rot.z)
        camera.keyframe_insert(data_path="location", frame=f)
        camera.keyframe_insert(data_path="rotation_euler", frame=f)

    camera.location = base_loc
    camera.rotation_euler = base_rot
    camera.keyframe_insert(data_path="location", frame=end_frame)
    camera.keyframe_insert(data_path="rotation_euler", frame=end_frame)


def smooth_tracking(
    camera: bpy.types.Object,
    target: bpy.types.Object,
    *,
    start_frame: int = 1,
    end_frame: int = 60,
    offset: tuple[float, float, float] = (0.0, -4.4, 1.15),
    look_at_z_offset: float = 0.65,
    step: int = 6,
) -> None:
    """Keyframe smooth camera tracking following a target object over a frame range."""
    scene = bpy.context.scene
    end_f = max(start_frame + 1, end_frame)
    frames = list(range(start_frame, end_f, max(1, step)))
    if frames[-1] != end_f:
        frames.append(end_f)

    off_vec = Vector(offset)
    for f in frames:
        scene.frame_set(f)
        target_pos = target.matrix_world.translation.copy()
        aim = Vector((target_pos.x, target_pos.y, target_pos.z + look_at_z_offset))
        camera.location = target_pos + off_vec
        _aim_camera_at(camera, aim)
        _key_camera(camera, f)
