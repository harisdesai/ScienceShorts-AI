"""Procedural stylized low-poly orange computer mouse character 'Intern' for Blender."""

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


def create_intern_character(
    name: str = "Intern",
    *,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    collection: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Create the nervous orange computer mouse character 'Intern' with Fridge.exe-compatible rig."""
    char_col = collection or _ensure_collection(name)

    mat_orange = _create_material("Intern_Tangerine", (1.00, 0.42, 0.08, 1.0), roughness=0.28)
    mat_cream = _create_material("Intern_CreamWhite", (0.98, 0.95, 0.90, 1.0), roughness=0.26)
    mat_charcoal = _create_material("Intern_Charcoal", (0.07, 0.08, 0.12, 1.0), roughness=0.32)
    mat_teal = _create_material(
        "Intern_TealIris",
        (0.15, 0.80, 0.78, 1.0),
        roughness=0.18,
        emission_color=(0.15, 0.80, 0.78, 1.0),
        emission_strength=0.9,
    )

    root = bpy.data.objects.new(name, None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.30
    root.location = location
    _link_object(root, char_col)

    # Tapered/pebble-shaped upright computer mouse body
    body = _create_sphere_part(
        f"{name}_Body",
        radius=0.52,
        scale=(0.88, 0.76, 1.25),
        location=(0.0, 0.0, 0.98),
        material=mat_orange,
        collection=char_col,
    )
    _parent_keep_local(body, root)

    # Left and Right Mouse Click Plates on top-front
    for side, sign in (("L", -1.0), ("R", 1.0)):
        btn = _create_rounded_box(
            f"{name}_ClickPlate_{side}",
            size=(0.28, 0.14, 0.38),
            bevel_width=0.03,
            bevel_segments=3,
            location=(sign * 0.17, -0.28, 0.34),
            rotation_euler=(math.radians(-18.0), 0.0, 0.0),
            material=mat_cream,
            collection=char_col,
        ) if False else _create_rounded_box(
            f"{name}_ClickPlate_{side}",
            size=(0.28, 0.14, 0.36),
            bevel_width=0.03,
            bevel_segments=3,
            location=(sign * 0.17, -0.28, 0.34),
            material=mat_cream,
            collection=char_col,
        )
        btn.rotation_euler = (math.radians(-18.0), 0.0, 0.0)
        _parent_keep_local(btn, body)

    # Central Scroll Wheel
    wheel = _create_rounded_box(
        f"{name}_ScrollWheel",
        size=(0.08, 0.14, 0.22),
        bevel_width=0.025,
        bevel_segments=3,
        location=(0.0, -0.35, 0.38),
        material=mat_charcoal,
        collection=char_col,
    )
    wheel.rotation_euler = (math.radians(-16.0), 0.0, 0.0)
    _parent_keep_local(wheel, body)

    # Mouse cord tail at the back (+Y)
    tail = _create_capsule_limb(
        f"{name}_CableTail",
        radius=0.035,
        length=0.45,
        location=(0.0, 0.42, -0.22),
        rotation_euler=(math.radians(55.0), 0.0, math.radians(15.0)),
        material=mat_charcoal,
        collection=char_col,
    )
    _parent_keep_local(tail, body)

    # Face Rig
    face_root = bpy.data.objects.new(f"{name}_Face", None)
    face_root.empty_display_type = "PLAIN_AXES"
    face_root.empty_display_size = 0.10
    face_root.location = (0.0, -0.39, 0.02)
    _link_object(face_root, char_col)
    _parent_keep_local(face_root, body)

    # Wide nervous eyes & worried high-arched eyebrows
    for side, sx, brow_deg in (("L", -0.15, -22.0), ("R", 0.15, 22.0)):
        eye = _create_sphere_part(
            f"{name}_Eye_{side}",
            radius=0.105,
            scale=(0.95, 0.50, 1.15),
            location=(sx, 0.0, 0.05),
            material=mat_cream,
            collection=char_col,
        )
        _parent_keep_local(eye, face_root)

        iris = _create_sphere_part(
            f"{name}_Iris_{side}",
            radius=0.052,
            scale=(0.90, 0.35, 1.0),
            location=(0.015, -0.034, 0.01),
            material=mat_teal,
            collection=char_col,
        )
        _parent_keep_local(iris, eye)

        pupil = _create_sphere_part(
            f"{name}_Pupil_{side}",
            radius=0.028,
            scale=(0.90, 0.30, 1.0),
            location=(0.0, -0.012, 0.0),
            material=mat_charcoal,
            collection=char_col,
        )
        _parent_keep_local(pupil, iris)

        brow = _create_rounded_box(
            f"{name}_Eyebrow_{side}",
            size=(0.16, 0.04, 0.036),
            bevel_width=0.01,
            bevel_segments=2,
            location=(sx, -0.02, 0.19),
            material=mat_charcoal,
            collection=char_col,
        )
        brow.rotation_euler = (0.0, math.radians(brow_deg), 0.0)
        _parent_keep_local(brow, face_root)

    # Nervous small "o" / tense mouth
    mouth = _create_sphere_part(
        f"{name}_Mouth",
        radius=0.052,
        scale=(0.85, 0.40, 1.05),
        location=(0.0, -0.018, -0.13),
        material=mat_charcoal,
        collection=char_col,
    )
    _parent_keep_local(mouth, face_root)

    # Short Cartoon Arms
    for side, sign in (("L", -1.0), ("R", 1.0)):
        shoulder = bpy.data.objects.new(f"{name}_Shoulder_{side}", None)
        shoulder.empty_display_type = "PLAIN_AXES"
        shoulder.empty_display_size = 0.10
        shoulder.location = (sign * 0.44, -0.02, -0.04)
        _link_object(shoulder, char_col)
        _parent_keep_local(shoulder, body)

        arm = _create_capsule_limb(
            f"{name}_Arm_{side}",
            radius=0.068,
            length=0.36,
            location=(sign * 0.12, -0.04, -0.14),
            rotation_euler=(math.radians(-18.0), math.radians(sign * -26.0), 0.0),
            material=mat_orange,
            collection=char_col,
        )
        _parent_keep_local(arm, shoulder)

        hand = _create_sphere_part(
            f"{name}_Hand_{side}",
            radius=0.10,
            scale=(1.05, 0.95, 1.0),
            location=(0.0, 0.0, -0.20),
            material=mat_cream,
            collection=char_col,
        )
        _parent_keep_local(hand, arm)

    # Short Cartoon Legs & Feet resting on Z=0
    for side, sign in (("L", -1.0), ("R", 1.0)):
        hip = bpy.data.objects.new(f"{name}_Hip_{side}", None)
        hip.empty_display_type = "PLAIN_AXES"
        hip.empty_display_size = 0.10
        hip.location = (sign * 0.21, 0.0, 0.40)
        _link_object(hip, char_col)
        _parent_keep_local(hip, root)

        leg = _create_capsule_limb(
            f"{name}_Leg_{side}",
            radius=0.08,
            length=0.32,
            location=(0.0, 0.0, -0.14),
            material=mat_orange,
            collection=char_col,
        )
        _parent_keep_local(leg, hip)

        foot = _create_rounded_box(
            f"{name}_Foot_{side}",
            size=(0.22, 0.34, 0.13),
            bevel_width=0.032,
            bevel_segments=3,
            location=(0.0, -0.06, -0.19),
            material=mat_cream,
            collection=char_col,
        )
        _parent_keep_local(foot, leg)

    return root
