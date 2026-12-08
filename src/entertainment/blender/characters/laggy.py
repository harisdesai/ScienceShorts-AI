"""Procedural stylized low-poly alarm clock character 'Laggy' for Blender."""

from __future__ import annotations

import math

import bmesh
import bpy
from mathutils import Vector

from src.entertainment.blender.characters.fridge import (
    _create_capsule_limb,
    _create_material,
    _create_rounded_box,
    _create_sphere_part,
    _ensure_collection,
    _link_object,
    _parent_keep_local,
)


def _create_cylinder_part(
    name: str,
    *,
    radius: float,
    depth: float,
    location: tuple[float, float, float],
    rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    material: bpy.types.Material | None = None,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=20,
        radius1=radius,
        radius2=radius,
        depth=depth,
    )
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True

    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation_euler
    bev = obj.modifiers.new(name="Bevel", type="BEVEL")
    bev.width = min(0.035, radius * 0.12)
    bev.segments = 3
    bev.use_clamp_overlap = True
    if material is not None:
        obj.data.materials.append(material)
    _link_object(obj, collection)
    return obj


def create_laggy_character(
    name: str = "Laggy",
    *,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    collection: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Create the sleepy yellow alarm clock character 'Laggy' with Fridge.exe-compatible rig."""
    char_col = collection or _ensure_collection(name)

    mat_yellow = _create_material("Laggy_WarmYellow", (1.00, 0.80, 0.14, 1.0), roughness=0.28)
    mat_gold = _create_material("Laggy_BrassGold", (0.95, 0.64, 0.08, 1.0), roughness=0.22, metallic=0.35)
    mat_charcoal = _create_material("Laggy_Charcoal", (0.08, 0.09, 0.14, 1.0), roughness=0.35)
    mat_cream = _create_material("Laggy_Cream", (0.98, 0.96, 0.88, 1.0), roughness=0.25)
    mat_amber = _create_material(
        "Laggy_AmberGlow",
        (1.00, 0.72, 0.18, 1.0),
        roughness=0.20,
        emission_color=(1.00, 0.72, 0.18, 1.0),
        emission_strength=1.2,
    )

    root = bpy.data.objects.new(name, None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.30
    root.location = location
    _link_object(root, char_col)

    # Squat round alarm clock body
    body = _create_cylinder_part(
        f"{name}_Body",
        radius=0.58,
        depth=0.52,
        location=(0.0, 0.0, 0.94),
        rotation_euler=(math.radians(90.0), 0.0, 0.0),
        material=mat_yellow,
        collection=char_col,
    )
    _parent_keep_local(body, root)

    # Dark clock dial face on front (-Y in local body is -Z after 90 deg X rotation;
    # keep face rig on Body using body-local coordinates: local +Z is world -Y!)
    dial = _create_cylinder_part(
        f"{name}_Dial",
        radius=0.47,
        depth=0.06,
        location=(0.0, 0.0, 0.26),
        material=mat_charcoal,
        collection=char_col,
    )
    _parent_keep_local(dial, body)

    # Twin alarm bells on top (world +Z = body local +Y)
    for side, sign, tilt in (("L", -1.0, 32.0), ("R", 1.0, -32.0)):
        bell = _create_sphere_part(
            f"{name}_Bell_{side}",
            radius=0.19,
            scale=(1.0, 0.65, 1.0),
            location=(sign * 0.42, 0.56, 0.0),
            rotation_euler=(0.0, 0.0, math.radians(tilt)),
            material=mat_gold,
            collection=char_col,
        )
        _parent_keep_local(bell, body)

    hammer = _create_capsule_limb(
        f"{name}_Hammer",
        radius=0.04,
        length=0.22,
        location=(0.0, 0.62, 0.0),
        rotation_euler=(0.0, 0.0, math.radians(8.0)),
        material=mat_gold,
        collection=char_col,
    )
    _parent_keep_local(hammer, body)

    # Face Rig (body is rotated +90 deg on X, so local +Y is up, local -Z is front)
    face_root = bpy.data.objects.new(f"{name}_Face", None)
    face_root.empty_display_type = "PLAIN_AXES"
    face_root.empty_display_size = 0.10
    face_root.location = (0.0, 0.02, 0.30)
    face_root.rotation_euler = (math.radians(-90.0), 0.0, 0.0)
    _link_object(face_root, char_col)
    _parent_keep_local(face_root, body)

    # Sleepy asymmetrical eyes (L droopy/half-shut, R wider confused)
    eye_specs = (
        ("L", -0.17, 0.11, (1.0, 0.45, 0.55), (-0.01, -0.028, -0.01), 0.14, 18.0),
        ("R", 0.17, 0.125, (0.95, 0.45, 0.95), (0.015, -0.032, 0.015), 0.19, -14.0),
    )
    for side, sx, rad, escale, p_off, brow_z, brow_deg in eye_specs:
        eye = _create_sphere_part(
            f"{name}_Eye_{side}",
            radius=rad,
            scale=escale,
            location=(sx, 0.0, 0.05),
            material=mat_cream,
            collection=char_col,
        )
        _parent_keep_local(eye, face_root)

        iris = _create_sphere_part(
            f"{name}_Iris_{side}",
            radius=rad * 0.52,
            scale=(0.90, 0.35, 1.0),
            location=(p_off[0], -0.030, p_off[2]),
            material=mat_amber,
            collection=char_col,
        )
        _parent_keep_local(iris, eye)

        pupil = _create_sphere_part(
            f"{name}_Pupil_{side}",
            radius=rad * 0.28,
            scale=(0.85, 0.30, 1.0),
            location=(0.0, -0.012, 0.0),
            material=mat_charcoal,
            collection=char_col,
        )
        _parent_keep_local(pupil, iris)

        brow = _create_rounded_box(
            f"{name}_Eyebrow_{side}",
            size=(0.20, 0.045, 0.045),
            bevel_width=0.012,
            bevel_segments=2,
            location=(sx, -0.015, brow_z),
            material=mat_yellow,
            collection=char_col,
        )
        brow.rotation_euler = (0.0, math.radians(brow_deg), 0.0)
        _parent_keep_local(brow, face_root)

    # Confused wavy/crooked mouth
    mouth_root = bpy.data.objects.new(f"{name}_Mouth", None)
    mouth_root.empty_display_type = "PLAIN_AXES"
    mouth_root.empty_display_size = 0.08
    mouth_root.location = (0.0, -0.015, -0.16)
    _link_object(mouth_root, char_col)
    _parent_keep_local(mouth_root, face_root)

    for idx, (mx, mz, tilt) in enumerate(
        ((-0.09, -0.01, -18.0), (0.0, 0.01, 16.0), (0.09, -0.01, -14.0)),
        start=1,
    ):
        seg = _create_rounded_box(
            f"{name}_MouthSeg_{idx}",
            size=(0.11, 0.04, 0.036),
            bevel_width=0.01,
            bevel_segments=2,
            location=(mx, 0.0, mz),
            material=mat_yellow,
            collection=char_col,
        )
        seg.rotation_euler = (0.0, math.radians(tilt), 0.0)
        _parent_keep_local(seg, mouth_root)

    # Short Cartoon Arms (parented to Body, rotated back -90 X so arm space is upright)
    for side, sign in (("L", -1.0), ("R", 1.0)):
        shoulder = bpy.data.objects.new(f"{name}_Shoulder_{side}", None)
        shoulder.empty_display_type = "PLAIN_AXES"
        shoulder.empty_display_size = 0.10
        shoulder.location = (sign * 0.56, -0.02, 0.0)
        shoulder.rotation_euler = (math.radians(-90.0), 0.0, 0.0)
        _link_object(shoulder, char_col)
        _parent_keep_local(shoulder, body)

        arm = _create_capsule_limb(
            f"{name}_Arm_{side}",
            radius=0.075,
            length=0.38,
            location=(sign * 0.14, -0.02, -0.14),
            rotation_euler=(math.radians(-10.0), math.radians(sign * -30.0), 0.0),
            material=mat_gold,
            collection=char_col,
        )
        _parent_keep_local(arm, shoulder)

        hand = _create_sphere_part(
            f"{name}_Hand_{side}",
            radius=0.11,
            scale=(1.05, 0.95, 1.0),
            location=(0.0, 0.0, -0.21),
            material=mat_cream,
            collection=char_col,
        )
        _parent_keep_local(hand, arm)

    # Short Cartoon Legs & Feet resting on Z=0
    for side, sign in (("L", -1.0), ("R", 1.0)):
        hip = bpy.data.objects.new(f"{name}_Hip_{side}", None)
        hip.empty_display_type = "PLAIN_AXES"
        hip.empty_display_size = 0.10
        hip.location = (sign * 0.24, 0.0, 0.40)
        _link_object(hip, char_col)
        _parent_keep_local(hip, root)

        leg = _create_capsule_limb(
            f"{name}_Leg_{side}",
            radius=0.09,
            length=0.32,
            location=(0.0, 0.0, -0.14),
            material=mat_gold,
            collection=char_col,
        )
        _parent_keep_local(leg, hip)

        foot = _create_rounded_box(
            f"{name}_Foot_{side}",
            size=(0.24, 0.36, 0.14),
            bevel_width=0.035,
            bevel_segments=3,
            location=(0.0, -0.06, -0.19),
            material=mat_charcoal,
            collection=char_col,
        )
        _parent_keep_local(foot, leg)

    return root
