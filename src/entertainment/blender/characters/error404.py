"""Procedural stylized low-poly purple cube robot 'Error404' for Blender."""

from __future__ import annotations

import math

import bpy

from src.entertainment.blender.characters.fridge import (
    _create_capsule_limb,
    _create_material,
    _create_rounded_box,
    _create_sphere_part,
    _ensure_collection,
    _link_object,
    _parent_keep_local,
)


def create_error404_character(
    name: str = "Error404",
    *,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    collection: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Create the frustrated purple cube robot 'Error404' with digital glitch details."""
    char_col = collection or _ensure_collection(name)

    mat_purple = _create_material("Error404_RoyalPurple", (0.42, 0.16, 0.78, 1.0), roughness=0.26, metallic=0.18)
    mat_dark = _create_material("Error404_Obsidian", (0.05, 0.04, 0.10, 1.0), roughness=0.32)
    mat_magenta = _create_material(
        "Error404_GlitchMagenta",
        (1.00, 0.15, 0.68, 1.0),
        roughness=0.15,
        emission_color=(1.00, 0.15, 0.68, 1.0),
        emission_strength=2.2,
    )
    mat_cyan = _create_material(
        "Error404_GlitchCyan",
        (0.05, 0.90, 1.00, 1.0),
        roughness=0.15,
        emission_color=(0.05, 0.90, 1.00, 1.0),
        emission_strength=1.8,
    )
    mat_white = _create_material("Error404_White", (0.94, 0.95, 1.0, 1.0), roughness=0.25)

    root = bpy.data.objects.new(name, None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.30
    root.location = location
    _link_object(root, char_col)

    # Rounded Cube Robot Body
    body = _create_rounded_box(
        f"{name}_Body",
        size=(1.04, 0.96, 1.06),
        bevel_width=0.075,
        bevel_segments=4,
        location=(0.0, 0.0, 1.02),
        material=mat_purple,
        collection=char_col,
    )
    _parent_keep_local(body, root)

    # Visor screen on front (-Y)
    visor = _create_rounded_box(
        f"{name}_Visor",
        size=(0.86, 0.08, 0.56),
        bevel_width=0.025,
        bevel_segments=3,
        location=(0.0, -0.47, 0.12),
        material=mat_dark,
        collection=char_col,
    )
    _parent_keep_local(visor, body)

    # "404" chest badge
    badge_curve = bpy.data.curves.new(name=f"{name}_404Curve", type="FONT")
    badge_curve.body = "404"
    badge_curve.align_x = "CENTER"
    badge_curve.align_y = "CENTER"
    badge_curve.size = 0.14
    badge_curve.extrude = 0.01
    badge = bpy.data.objects.new(f"{name}_404Text", badge_curve)
    badge.location = (0.0, -0.495, -0.32)
    badge.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    badge.data.materials.append(mat_magenta)
    _link_object(badge, char_col)
    _parent_keep_local(badge, body)

    # Crooked glitch antennas + floating digital glitch cubes
    for side, sign, rot_y in (("L", -1.0, -14.0), ("R", 1.0, 26.0)):
        ant = _create_capsule_limb(
            f"{name}_Antenna_{side}",
            radius=0.032,
            length=0.28,
            location=(sign * 0.28, 0.0, 0.62),
            rotation_euler=(0.0, math.radians(rot_y), 0.0),
            material=mat_dark,
            collection=char_col,
        )
        _parent_keep_local(ant, body)
        tip = _create_rounded_box(
            f"{name}_AntennaTip_{side}",
            size=(0.09, 0.09, 0.09),
            bevel_width=0.015,
            bevel_segments=2,
            location=(0.0, 0.0, 0.15),
            material=mat_magenta if side == "L" else mat_cyan,
            collection=char_col,
        )
        _parent_keep_local(tip, ant)

    for idx, (gx, gy, gz, gsize, gmat) in enumerate(
        (
            (-0.62, -0.15, 0.42, (0.12, 0.12, 0.12), mat_cyan),
            (0.64, -0.05, 0.24, (0.14, 0.10, 0.08), mat_magenta),
            (-0.58, 0.20, -0.18, (0.10, 0.10, 0.10), mat_magenta),
        ),
        start=1,
    ):
        px = _create_rounded_box(
            f"{name}_GlitchPixel_{idx}",
            size=gsize,
            bevel_width=0.012,
            bevel_segments=2,
            location=(gx, gy, gz),
            material=gmat,
            collection=char_col,
        )
        _parent_keep_local(px, body)

    # Face Rig
    face_root = bpy.data.objects.new(f"{name}_Face", None)
    face_root.empty_display_type = "PLAIN_AXES"
    face_root.empty_display_size = 0.10
    face_root.location = (0.0, -0.05, 0.0)
    _link_object(face_root, char_col)
    _parent_keep_local(face_root, visor)

    # Frustrated asymmetrical glowing eyes & sharp V-furrowed eyebrows
    for side, sx, rad, brow_deg, emat in (
        ("L", -0.18, 0.10, -24.0, mat_magenta),
        ("R", 0.18, 0.085, 24.0, mat_cyan),
    ):
        eye = _create_sphere_part(
            f"{name}_Eye_{side}",
            radius=rad,
            scale=(1.0, 0.45, 0.90 if side == "L" else 0.72),
            location=(sx, 0.0, 0.04),
            material=mat_white,
            collection=char_col,
        )
        _parent_keep_local(eye, face_root)

        iris = _create_sphere_part(
            f"{name}_Iris_{side}",
            radius=rad * 0.58,
            scale=(0.9, 0.35, 1.0),
            location=(0.0, -0.025, 0.0),
            material=emat,
            collection=char_col,
        )
        _parent_keep_local(iris, eye)

        pupil = _create_sphere_part(
            f"{name}_Pupil_{side}",
            radius=rad * 0.26,
            scale=(0.9, 0.30, 1.0),
            location=(0.0, -0.010, 0.0),
            material=mat_dark,
            collection=char_col,
        )
        _parent_keep_local(pupil, iris)

        brow = _create_rounded_box(
            f"{name}_Eyebrow_{side}",
            size=(0.22, 0.045, 0.05),
            bevel_width=0.012,
            bevel_segments=2,
            location=(sx, -0.015, 0.16),
            material=mat_magenta,
            collection=char_col,
        )
        brow.rotation_euler = (0.0, math.radians(brow_deg), 0.0)
        _parent_keep_local(brow, face_root)

    # Frustrated zig-zag mouth
    mouth_root = bpy.data.objects.new(f"{name}_Mouth", None)
    mouth_root.empty_display_type = "PLAIN_AXES"
    mouth_root.empty_display_size = 0.08
    mouth_root.location = (0.0, -0.015, -0.14)
    _link_object(mouth_root, char_col)
    _parent_keep_local(mouth_root, face_root)

    for idx, (mx, mz, tilt) in enumerate(
        ((-0.11, -0.012, 26.0), (0.0, 0.012, -26.0), (0.11, -0.012, 26.0)),
        start=1,
    ):
        seg = _create_rounded_box(
            f"{name}_MouthSeg_{idx}",
            size=(0.12, 0.04, 0.036),
            bevel_width=0.01,
            bevel_segments=2,
            location=(mx, 0.0, mz),
            material=mat_cyan,
            collection=char_col,
        )
        seg.rotation_euler = (0.0, math.radians(tilt), 0.0)
        _parent_keep_local(seg, mouth_root)

    # Arms
    for side, sign in (("L", -1.0), ("R", 1.0)):
        shoulder = bpy.data.objects.new(f"{name}_Shoulder_{side}", None)
        shoulder.empty_display_type = "PLAIN_AXES"
        shoulder.empty_display_size = 0.10
        shoulder.location = (sign * 0.56, 0.0, -0.06)
        _link_object(shoulder, char_col)
        _parent_keep_local(shoulder, body)

        arm = _create_capsule_limb(
            f"{name}_Arm_{side}",
            radius=0.075,
            length=0.40,
            location=(sign * 0.14, -0.03, -0.15),
            rotation_euler=(math.radians(-12.0), math.radians(sign * -32.0), 0.0),
            material=mat_dark,
            collection=char_col,
        )
        _parent_keep_local(arm, shoulder)

        hand = _create_rounded_box(
            f"{name}_Hand_{side}",
            size=(0.18, 0.18, 0.18),
            bevel_width=0.04,
            bevel_segments=3,
            location=(0.0, 0.0, -0.22),
            material=mat_purple,
            collection=char_col,
        )
        _parent_keep_local(hand, arm)

    # Legs & Feet resting on Z=0
    for side, sign in (("L", -1.0), ("R", 1.0)):
        hip = bpy.data.objects.new(f"{name}_Hip_{side}", None)
        hip.empty_display_type = "PLAIN_AXES"
        hip.empty_display_size = 0.10
        hip.location = (sign * 0.26, 0.0, 0.44)
        _link_object(hip, char_col)
        _parent_keep_local(hip, root)

        leg = _create_capsule_limb(
            f"{name}_Leg_{side}",
            radius=0.09,
            length=0.36,
            location=(0.0, 0.0, -0.15),
            material=mat_dark,
            collection=char_col,
        )
        _parent_keep_local(leg, hip)

        foot = _create_rounded_box(
            f"{name}_Foot_{side}",
            size=(0.24, 0.38, 0.14),
            bevel_width=0.035,
            bevel_segments=3,
            location=(0.0, -0.06, -0.21),
            material=mat_purple,
            collection=char_col,
        )
        _parent_keep_local(foot, leg)

    return root
