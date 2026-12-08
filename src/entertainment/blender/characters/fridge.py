"""Procedural stylized low-poly refrigerator character 'Fridge.exe' for Blender."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Vector


def _ensure_collection(name: str, parent: bpy.types.Collection | None = None) -> bpy.types.Collection:
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    target_parent = parent or bpy.context.scene.collection
    target_parent.children.link(col)
    return col


def _link_object(obj: bpy.types.Object, collection: bpy.types.Collection) -> None:
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    collection.objects.link(obj)


def _create_material(
    name: str,
    color: tuple[float, float, float, float],
    *,
    roughness: float = 0.35,
    metallic: float = 0.0,
    emission_color: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    if name in bpy.data.materials:
        mat = bpy.data.materials[name]
    else:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        if emission_color is not None and "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = emission_color
            bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def _create_rounded_box(
    name: str,
    size: tuple[float, float, float],
    *,
    bevel_width: float = 0.06,
    bevel_segments: int = 2,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    material: bpy.types.Material | None = None,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    bm.to_mesh(mesh)
    bm.free()

    for poly in mesh.polygons:
        poly.use_smooth = True

    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    if bevel_width > 0.0:
        bev = obj.modifiers.new(name="Bevel", type="BEVEL")
        bev.width = bevel_width
        bev.segments = max(3, bevel_segments)
        bev.profile = 0.5
        bev.use_clamp_overlap = True
    if material is not None:
        obj.data.materials.append(material)
    _link_object(obj, collection)
    return obj


def _create_capsule_limb(
    name: str,
    *,
    radius: float,
    length: float,
    location: tuple[float, float, float],
    rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    material: bpy.types.Material | None = None,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=radius)
    half_len = max(0.0, (length - 2.0 * radius) * 0.5)
    for v in bm.verts:
        if v.co.z > 0:
            v.co.z += half_len
        elif v.co.z < 0:
            v.co.z -= half_len
    bm.to_mesh(mesh)
    bm.free()

    for poly in mesh.polygons:
        poly.use_smooth = True

    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation_euler
    if material is not None:
        obj.data.materials.append(material)
    _link_object(obj, collection)
    return obj


def _create_sphere_part(
    name: str,
    *,
    radius: float,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    location: tuple[float, float, float],
    rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    material: bpy.types.Material | None = None,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=14, v_segments=10, radius=radius)
    bmesh.ops.scale(bm, vec=Vector(scale), verts=bm.verts)
    bm.to_mesh(mesh)
    bm.free()

    for poly in mesh.polygons:
        poly.use_smooth = True

    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation_euler
    if material is not None:
        obj.data.materials.append(material)
    _link_object(obj, collection)
    return obj


def _parent_keep_local(child: bpy.types.Object, parent: bpy.types.Object) -> None:
    child.parent = parent


def create_fridge_character(
    name: str = "Fridge.exe",
    *,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    collection: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Create the stylized low-poly Fridge.exe character with an animation-ready hierarchy."""
    char_col = collection or _ensure_collection(name)

    # Distinctive frost-white, deep navy, and electric cyan palette
    mat_white = _create_material("Fridge_FrostWhite", (0.93, 0.96, 1.00, 1.0), roughness=0.25)
    mat_navy = _create_material("Fridge_DeepNavy", (0.04, 0.08, 0.20, 1.0), roughness=0.28, metallic=0.10)
    mat_slate = _create_material("Fridge_DarkSlate", (0.02, 0.04, 0.10, 1.0), roughness=0.35)
    mat_cyan = _create_material(
        "Fridge_ElectricCyan",
        (0.02, 0.88, 1.00, 1.0),
        roughness=0.18,
        emission_color=(0.04, 0.92, 1.00, 1.0),
        emission_strength=2.2,
    )
    mat_pupil = _create_material("Fridge_Pupil", (0.01, 0.02, 0.06, 1.0), roughness=0.10)

    # Root empty at ground level (Z = 0)
    root = bpy.data.objects.new(name, None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.35
    root.location = location
    _link_object(root, char_col)

    # Main rounded refrigerator body (elevated above short legs)
    body_center_z = 1.30
    body = _create_rounded_box(
        f"{name}_Body",
        size=(1.12, 0.92, 1.72),
        bevel_width=0.07,
        bevel_segments=4,
        location=(0.0, 0.0, body_center_z),
        material=mat_white,
        collection=char_col,
    )
    _parent_keep_local(body, root)

    # Separate Upper Freezer Door (deep navy with electric cyan handle)
    freezer_door = _create_rounded_box(
        f"{name}_FreezerDoor",
        size=(1.02, 0.11, 0.58),
        bevel_width=0.028,
        bevel_segments=3,
        location=(0.0, -0.49, 0.51),
        material=mat_navy,
        collection=char_col,
    )
    _parent_keep_local(freezer_door, body)

    freezer_handle = _create_rounded_box(
        f"{name}_FreezerHandle",
        size=(0.065, 0.055, 0.28),
        bevel_width=0.018,
        bevel_segments=3,
        location=(0.40, -0.07, 0.0),
        material=mat_cyan,
        collection=char_col,
    )
    _parent_keep_local(freezer_handle, freezer_door)

    # Separate Lower Main Fridge Door
    main_door = _create_rounded_box(
        f"{name}_MainDoor",
        size=(1.02, 0.11, 0.96),
        bevel_width=0.028,
        bevel_segments=3,
        location=(0.0, -0.49, -0.30),
        material=mat_navy,
        collection=char_col,
    )
    _parent_keep_local(main_door, body)

    main_handle = _create_rounded_box(
        f"{name}_MainHandle",
        size=(0.065, 0.055, 0.44),
        bevel_width=0.018,
        bevel_segments=3,
        location=(0.40, -0.07, 0.12),
        material=mat_cyan,
        collection=char_col,
    )
    _parent_keep_local(main_handle, main_door)

    # Digital "ADMIN" display badge on Main Door
    display_bezel = _create_rounded_box(
        f"{name}_AdminDisplay",
        size=(0.44, 0.04, 0.15),
        bevel_width=0.012,
        bevel_segments=2,
        location=(-0.12, -0.055, 0.30),
        material=mat_slate,
        collection=char_col,
    )
    _parent_keep_local(display_bezel, main_door)

    admin_curve = bpy.data.curves.new(name=f"{name}_AdminTextCurve", type="FONT")
    admin_curve.body = "ADMIN"
    admin_curve.align_x = "CENTER"
    admin_curve.align_y = "CENTER"
    admin_curve.size = 0.095
    admin_curve.extrude = 0.008
    admin_text = bpy.data.objects.new(f"{name}_AdminText", admin_curve)
    admin_text.location = (0.0, -0.024, 0.0)
    admin_text.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    admin_text.data.materials.append(mat_cyan)
    _link_object(admin_text, char_col)
    _parent_keep_local(admin_text, display_bezel)

    # Face Rig Empty on Freezer Door
    face_root = bpy.data.objects.new(f"{name}_Face", None)
    face_root.empty_display_type = "PLAIN_AXES"
    face_root.empty_display_size = 0.12
    face_root.location = (-0.04, -0.06, 0.0)
    _link_object(face_root, char_col)
    _parent_keep_local(face_root, freezer_door)

    # Oversized Asymmetrical Eyes & Expressive Chaotic/Smug Eyebrows
    eye_specs = (
        ("L", -0.19, 0.135, (0.92, 0.45, 1.15), (0.020, -0.032, 0.012), 0.21, 14.0),
        ("R", 0.18, 0.112, (0.95, 0.45, 0.85), (0.018, -0.028, 0.006), 0.15, 20.0),
    )
    for side, sx, rad, escale, pupil_off, brow_z, brow_deg in eye_specs:
        eye = _create_sphere_part(
            f"{name}_Eye_{side}",
            radius=rad,
            scale=escale,
            location=(sx, 0.0, 0.055 if side == "L" else 0.035),
            material=mat_white,
            collection=char_col,
        )
        _parent_keep_local(eye, face_root)

        iris = _create_sphere_part(
            f"{name}_Iris_{side}",
            radius=rad * 0.58,
            scale=(0.90, 0.35, 1.05),
            location=(pupil_off[0] * 0.6, -0.036, pupil_off[2] * 0.5),
            material=mat_cyan,
            collection=char_col,
        )
        _parent_keep_local(iris, eye)

        pupil = _create_sphere_part(
            f"{name}_Pupil_{side}",
            radius=rad * 0.32,
            scale=(0.85, 0.30, 1.00),
            location=(pupil_off[0] * 0.35, -0.014, pupil_off[2] * 0.35),
            material=mat_pupil,
            collection=char_col,
        )
        _parent_keep_local(pupil, iris)

        brow = _create_rounded_box(
            f"{name}_Eyebrow_{side}",
            size=(0.22, 0.05, 0.052),
            bevel_width=0.015,
            bevel_segments=2,
            location=(sx, -0.02, brow_z),
            material=mat_cyan if side == "L" else mat_white,
            collection=char_col,
        )
        brow.rotation_euler = (0.0, math.radians(brow_deg), 0.0)
        _parent_keep_local(brow, face_root)

    # Smug, Chaotic Asymmetric Smirk Mouth
    mouth_root = bpy.data.objects.new(f"{name}_Mouth", None)
    mouth_root.empty_display_type = "PLAIN_AXES"
    mouth_root.empty_display_size = 0.08
    mouth_root.location = (0.01, -0.018, -0.14)
    _link_object(mouth_root, char_col)
    _parent_keep_local(mouth_root, face_root)

    for idx, (mx, mz, seg_len, tilt) in enumerate(
        (
            (-0.13, 0.004, 0.13, 6.0),
            (0.0, 0.008, 0.15, -10.0),
            (0.13, 0.044, 0.14, -34.0),
        ),
        start=1,
    ):
        seg = _create_rounded_box(
            f"{name}_MouthSeg_{idx}",
            size=(seg_len, 0.045, 0.042),
            bevel_width=0.012,
            bevel_segments=2,
            location=(mx, 0.0, mz),
            material=mat_cyan,
            collection=char_col,
        )
        seg.rotation_euler = (0.0, math.radians(tilt), 0.0)
        _parent_keep_local(seg, mouth_root)

    # Short Cartoon Arms with expressive chunky cartoon hands (shoulder -> arm -> hand + thumb)
    for side, sign in (("L", -1.0), ("R", 1.0)):
        shoulder = bpy.data.objects.new(f"{name}_Shoulder_{side}", None)
        shoulder.empty_display_type = "PLAIN_AXES"
        shoulder.empty_display_size = 0.12
        shoulder.location = (sign * 0.58, -0.02, 0.06)
        _link_object(shoulder, char_col)
        _parent_keep_local(shoulder, body)

        arm = _create_capsule_limb(
            f"{name}_Arm_{side}",
            radius=0.085,
            length=0.44,
            location=(sign * 0.16, -0.04, -0.15),
            rotation_euler=(
                math.radians(-22.0 if side == "R" else -8.0),
                math.radians(sign * (-42.0 if side == "R" else -28.0)),
                0.0,
            ),
            material=mat_navy,
            collection=char_col,
        )
        _parent_keep_local(arm, shoulder)

        hand = _create_sphere_part(
            f"{name}_Hand_{side}",
            radius=0.135,
            scale=(1.10, 0.95, 1.05),
            location=(0.0, 0.0, -0.25),
            material=mat_white,
            collection=char_col,
        )
        _parent_keep_local(hand, arm)

        thumb = _create_capsule_limb(
            f"{name}_Thumb_{side}",
            radius=0.048,
            length=0.14,
            location=(-sign * 0.10, -0.06, 0.04),
            rotation_euler=(math.radians(-20.0), math.radians(-sign * 45.0), 0.0),
            material=mat_cyan,
            collection=char_col,
        )
        _parent_keep_local(thumb, hand)

    # Short Cartoon Legs & Chunky Cartoon Feet resting on Z=0
    for side, sign in (("L", -1.0), ("R", 1.0)):
        hip = bpy.data.objects.new(f"{name}_Hip_{side}", None)
        hip.empty_display_type = "PLAIN_AXES"
        hip.empty_display_size = 0.12
        hip.location = (sign * 0.30, 0.0, 0.44)
        _link_object(hip, char_col)
        _parent_keep_local(hip, root)

        leg = _create_capsule_limb(
            f"{name}_Leg_{side}",
            radius=0.105,
            length=0.36,
            location=(0.0, 0.0, -0.15),
            material=mat_navy,
            collection=char_col,
        )
        _parent_keep_local(leg, hip)

        foot = _create_rounded_box(
            f"{name}_Foot_{side}",
            size=(0.28, 0.42, 0.15),
            bevel_width=0.04,
            bevel_segments=3,
            location=(0.0, -0.08, -0.21),
            material=mat_navy,
            collection=char_col,
        )
        _parent_keep_local(foot, leg)

        sole = _create_rounded_box(
            f"{name}_FootSole_{side}",
            size=(0.30, 0.44, 0.05),
            bevel_width=0.015,
            bevel_segments=2,
            location=(0.0, 0.0, -0.06),
            material=mat_cyan,
            collection=char_col,
        )
        _parent_keep_local(sole, foot)

    return root


def _configure_eevee(scene: bpy.types.Scene, *, samples: int = 16) -> str:
    available = {item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items}
    engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in available else "BLENDER_EEVEE"
    scene.render.engine = engine
    if hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = int(samples)
    return engine


def setup_preview_scene(
    *,
    output_path: Path | str = Path("outputs/testing/glitchverse/fridge_exe_preview.png"),
    samples: int = 16,
) -> tuple[bpy.types.Scene, bpy.types.Object, Path]:
    """Reset scene, spawn Fridge.exe, and configure vertical 1080x1920 studio preview."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # World background: deep stylized cool slate-blue
    world = bpy.data.worlds.new("Glitchverse_World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.04, 0.08, 0.16, 1.0)
        bg.inputs["Strength"].default_value = 0.8

    # Character
    fridge = create_fridge_character("Fridge.exe")
    fridge.rotation_euler = (0.0, 0.0, math.radians(-16.0))

    # Ground plane
    env_col = _ensure_collection("Environment")
    mat_ground = _create_material("Preview_Ground", (0.07, 0.11, 0.20, 1.0), roughness=0.42)
    mesh = bpy.data.meshes.new("Ground_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=4, y_segments=4, size=8.0)
    bm.to_mesh(mesh)
    bm.free()
    ground = bpy.data.objects.new("Preview_Ground", mesh)
    ground.data.materials.append(mat_ground)
    _link_object(ground, env_col)

    # High-contrast 3-point lighting for crisp shadows and cyan rim highlights
    for l_name, l_type, energy, color, loc, rot_deg, size in (
        ("Key_Light", "AREA", 360.0, (1.0, 0.98, 0.95), (2.6, -3.2, 3.8), (52.0, 0.0, 38.0), 1.4),
        ("Fill_Light", "AREA", 85.0, (0.55, 0.78, 1.0), (-3.0, -2.6, 2.0), (70.0, 0.0, -48.0), 3.0),
        ("Rim_Light", "AREA", 280.0, (0.10, 0.90, 1.0), (-1.6, 2.8, 3.0), (-56.0, 0.0, 152.0), 1.8),
    ):
        light_data = bpy.data.lights.new(name=l_name, type=l_type)
        light_data.energy = energy
        light_data.color = color
        if hasattr(light_data, "size"):
            light_data.size = size
        light_obj = bpy.data.objects.new(name=l_name, object_data=light_data)
        light_obj.location = loc
        light_obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        _link_object(light_obj, env_col)

    # Vertical 9:16 Camera (1080x1920)
    cam_data = bpy.data.cameras.new("Preview_Camera")
    cam_data.lens = 42.0
    cam_obj = bpy.data.objects.new("Preview_Camera", cam_data)
    cam_obj.location = (0.0, -4.4, 1.15)
    cam_obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    _link_object(cam_obj, env_col)
    scene.camera = cam_obj

    resolved_out = Path(output_path).resolve()
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    _configure_eevee(scene, samples=samples)
    scene.render.resolution_x = 1080
    scene.render.resolution_y = 1920
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(resolved_out)
    return scene, fridge, resolved_out


def render_preview(
    *,
    output_path: Path | str = Path("outputs/testing/glitchverse/fridge_exe_v2.png"),
    samples: int = 16,
) -> dict[str, Any]:
    """Build preview scene and render a 1080x1920 PNG via EEVEE."""
    scene, _fridge, resolved_out = setup_preview_scene(
        output_path=output_path,
        samples=samples,
    )
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "output_path": str(resolved_out),
        "engine": scene.render.engine,
        "samples": samples,
        "resolution": [scene.render.resolution_x, scene.render.resolution_y],
        "render_time_seconds": elapsed,
    }


if __name__ == "__main__":
    result = render_preview()
    print(f"PREVIEW_RESULT={result}")
