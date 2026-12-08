"""Procedural stylized Reality Control Room environment for Glitchverse."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import bmesh
import bpy

from src.entertainment.blender.characters.fridge import (
    _configure_eevee,
    _create_material,
    _create_rounded_box,
    _ensure_collection,
    _link_object,
    _parent_keep_local,
)


def _create_cylinder(
    name: str,
    *,
    radius: float,
    depth: float,
    vertices: int = 16,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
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
        segments=vertices,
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
    if material is not None:
        obj.data.materials.append(material)
    _link_object(obj, collection)
    return obj


def _create_text_object(
    name: str,
    text: str,
    *,
    size: float = 0.25,
    extrude: float = 0.015,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation_euler: tuple[float, float, float] = (math.radians(90.0), 0.0, 0.0),
    material: bpy.types.Material | None = None,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    curve = bpy.data.curves.new(name=f"{name}_Curve", type="FONT")
    curve.body = text
    curve.align_x = "CENTER"
    curve.align_y = "CENTER"
    curve.size = size
    curve.extrude = extrude
    obj = bpy.data.objects.new(name, curve)
    obj.location = location
    obj.rotation_euler = rotation_euler
    if material is not None:
        obj.data.materials.append(material)
    _link_object(obj, collection)
    return obj


def _build_materials() -> dict[str, bpy.types.Material]:
    return {
        "wall": _create_material("Env_Wall_DarkNavy", (0.025, 0.045, 0.11, 1.0), roughness=0.65),
        "floor": _create_material("Env_Floor_DarkNavy", (0.03, 0.055, 0.125, 1.0), roughness=0.35, metallic=0.1),
        "trim": _create_material("Env_Trim_Navy", (0.06, 0.10, 0.22, 1.0), roughness=0.4, metallic=0.25),
        "console": _create_material("Env_Console_Slate", (0.08, 0.12, 0.24, 1.0), roughness=0.38, metallic=0.2),
        "screen_bg": _create_material("Env_Screen_BG", (0.015, 0.025, 0.06, 1.0), roughness=0.2),
        "cyan": _create_material(
            "Env_Glow_Cyan",
            (0.08, 0.90, 1.0, 1.0),
            roughness=0.2,
            emission_color=(0.08, 0.90, 1.0, 1.0),
            emission_strength=3.2,
        ),
        "purple": _create_material(
            "Env_Glow_Purple",
            (0.62, 0.22, 1.0, 1.0),
            roughness=0.2,
            emission_color=(0.62, 0.22, 1.0, 1.0),
            emission_strength=2.8,
        ),
        "warning": _create_material(
            "Env_Glow_Warning",
            (1.0, 0.55, 0.08, 1.0),
            roughness=0.2,
            emission_color=(1.0, 0.48, 0.05, 1.0),
            emission_strength=3.5,
        ),
        "button_red": _create_material(
            "Env_Button_Red",
            (0.95, 0.16, 0.28, 1.0),
            roughness=0.25,
            emission_color=(0.95, 0.16, 0.28, 1.0),
            emission_strength=1.6,
        ),
        "metal": _create_material("Env_Metal_Light", (0.65, 0.75, 0.88, 1.0), roughness=0.25, metallic=0.7),
    }


def create_warning_indicator(
    name: str = "Warning_Indicator",
    *,
    location: tuple[float, float, float] = (0.0, 2.2, 2.7),
    scale: float = 1.0,
    label: str = "!",
    accent_color: tuple[float, float, float, float] = (1.0, 0.50, 0.08, 1.0),
    collection: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Create a reusable floating holographic warning indicator."""
    col = collection or _ensure_collection("Environment")
    mat_frame = _create_material(
        f"{name}_FrameMat",
        accent_color,
        roughness=0.2,
        emission_color=accent_color,
        emission_strength=3.2,
    )
    mat_bg = _create_material(f"{name}_BgMat", (0.03, 0.05, 0.12, 1.0), roughness=0.25)

    root = bpy.data.objects.new(name, None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.12
    root.location = location
    root.scale = (scale, scale, scale)
    _link_object(root, col)

    panel = _create_rounded_box(
        f"{name}_Panel",
        size=(0.46, 0.04, 0.46),
        bevel_width=0.04,
        bevel_segments=2,
        material=mat_bg,
        collection=col,
    )
    panel.rotation_euler = (0.0, math.radians(45.0), 0.0)
    _parent_keep_local(panel, root)

    border = _create_rounded_box(
        f"{name}_Border",
        size=(0.50, 0.025, 0.50),
        bevel_width=0.04,
        bevel_segments=2,
        location=(0.0, 0.008, 0.0),
        material=mat_frame,
        collection=col,
    )
    border.rotation_euler = (0.0, math.radians(45.0), 0.0)
    _parent_keep_local(border, root)

    glyph = _create_text_object(
        f"{name}_Glyph",
        label,
        size=0.30,
        extrude=0.012,
        location=(0.0, -0.025, -0.02),
        material=mat_frame,
        collection=col,
    )
    _parent_keep_local(glyph, root)
    return root


def animate_screen_state(
    screen: bpy.types.Object | None,
    state: str,
    *,
    start_frame: int,
    end_frame: int | None = None,
) -> None:
    """Switch Reality OS screen display state ('REALITY OS', 'GRAVITY OFF', 'GRAVITY 500%')."""
    if screen is None:
        return
    state_map = {
        "REALITY OS": f"{screen.name}_Title",
        "GRAVITY OFF": f"{screen.name}_State_GRAVITY_OFF",
        "GRAVITY 500%": f"{screen.name}_State_GRAVITY_500",
    }
    if state not in state_map:
        return

    for key, obj_name in state_map.items():
        obj = bpy.data.objects.get(obj_name)
        if obj is None:
            continue
        hidden = key != state
        obj.hide_render = hidden
        obj.hide_viewport = hidden
        obj.keyframe_insert(data_path="hide_render", frame=start_frame)
        obj.keyframe_insert(data_path="hide_viewport", frame=start_frame)
        if end_frame is not None and end_frame > start_frame and state != "GRAVITY 500%":
            default_hidden = key != "REALITY OS"
            obj.hide_render = default_hidden
            obj.hide_viewport = default_hidden
            obj.keyframe_insert(data_path="hide_render", frame=end_frame)
            obj.keyframe_insert(data_path="hide_viewport", frame=end_frame)


def create_server_pillar(
    name: str = "Server_Pillar",
    *,
    location: tuple[float, float, float] = (-2.8, 2.5, 0.0),
    height: float = 2.6,
    accent: str = "cyan",
    collection: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Create a reusable stylized server/data pillar prop."""
    col = collection or _ensure_collection("Environment")
    mats = _build_materials()
    glow_mat = mats["purple"] if accent == "purple" else mats["cyan"]

    root = bpy.data.objects.new(name, None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.15
    root.location = location
    _link_object(root, col)

    body = _create_rounded_box(
        f"{name}_Body",
        size=(0.62, 0.56, height),
        bevel_width=0.05,
        bevel_segments=2,
        location=(0.0, 0.0, height * 0.5),
        material=mats["trim"],
        collection=col,
    )
    _parent_keep_local(body, root)

    for idx, z_frac in enumerate((0.25, 0.50, 0.75, 0.88), start=1):
        strip = _create_rounded_box(
            f"{name}_Strip_{idx}",
            size=(0.42, 0.04, 0.05),
            bevel_width=0.01,
            bevel_segments=2,
            location=(0.0, -0.27, height * z_frac),
            material=glow_mat,
            collection=col,
        )
        _parent_keep_local(strip, root)

    return root


def animate_screen_state(
    screen: bpy.types.Object | None,
    state: str,
    *,
    start_frame: int,
    end_frame: int | None = None,
) -> None:
    """Switch Reality OS screen display state ('REALITY OS', 'GRAVITY OFF', 'GRAVITY 500%')."""
    if screen is None:
        return
    state_map = {
        "REALITY OS": f"{screen.name}_Title",
        "GRAVITY OFF": f"{screen.name}_State_GRAVITY_OFF",
        "GRAVITY 500%": f"{screen.name}_State_GRAVITY_500",
    }
    if state not in state_map:
        return

    for key, obj_name in state_map.items():
        obj = bpy.data.objects.get(obj_name)
        if obj is None:
            continue
        hidden = key != state
        obj.hide_render = hidden
        obj.hide_viewport = hidden
        obj.keyframe_insert(data_path="hide_render", frame=start_frame)
        obj.keyframe_insert(data_path="hide_viewport", frame=start_frame)
        if end_frame is not None and end_frame > start_frame and state != "GRAVITY 500%":
            default_hidden = key != "REALITY OS"
            obj.hide_render = default_hidden
            obj.hide_viewport = default_hidden
            obj.keyframe_insert(data_path="hide_render", frame=end_frame)
            obj.keyframe_insert(data_path="hide_viewport", frame=end_frame)


def create_control_console(
    name: str = "Control_Console",
    *,
    location: tuple[float, float, float] = (0.0, 1.85, 0.0),
    collection: bpy.types.Collection | None = None,
) -> dict[str, bpy.types.Object]:
    """Create the central control console and gravity control panel with animatable controls."""
    col = collection or _ensure_collection("Environment")
    mats = _build_materials()

    root = bpy.data.objects.new(name, None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.15
    root.location = location
    _link_object(root, col)

    base = _create_rounded_box(
        f"{name}_Base",
        size=(2.7, 0.76, 0.78),
        bevel_width=0.06,
        bevel_segments=2,
        location=(0.0, 0.0, 0.39),
        material=mats["console"],
        collection=col,
    )
    _parent_keep_local(base, root)

    trim_strip = _create_rounded_box(
        f"{name}_FrontGlow",
        size=(2.45, 0.04, 0.05),
        bevel_width=0.01,
        bevel_segments=2,
        location=(0.0, -0.37, 0.62),
        material=mats["cyan"],
        collection=col,
    )
    _parent_keep_local(trim_strip, root)

    desk = _create_rounded_box(
        f"{name}_Desk",
        size=(2.82, 0.88, 0.12),
        bevel_width=0.04,
        bevel_segments=2,
        location=(0.0, -0.02, 0.80),
        material=mats["trim"],
        collection=col,
    )
    desk.rotation_euler = (math.radians(12.0), 0.0, 0.0)
    _parent_keep_local(desk, root)

    # Row of glowing buttons on the left side of the console
    for idx in range(5):
        bx = -1.05 + idx * 0.18
        btn_mat = mats["button_red"] if idx == 0 else (mats["cyan"] if idx % 2 else mats["purple"])
        btn = _create_rounded_box(
            f"{name}_Button_{idx + 1}",
            size=(0.11, 0.11, 0.05),
            bevel_width=0.015,
            bevel_segments=2,
            location=(bx, -0.18, 0.07),
            material=btn_mat,
            collection=col,
        )
        _parent_keep_local(btn, desk)

    # Central main levers
    levers: list[bpy.types.Object] = []
    for idx, lx in enumerate((-0.18, 0.04), start=1):
        pivot = bpy.data.objects.new(f"{name}_LeverPivot_{idx}", None)
        pivot.empty_display_type = "PLAIN_AXES"
        pivot.empty_display_size = 0.06
        pivot.location = (lx, 0.06, 0.06)
        _link_object(pivot, col)
        _parent_keep_local(pivot, desk)

        shaft = _create_cylinder(
            f"{name}_LeverShaft_{idx}",
            radius=0.02,
            depth=0.22,
            location=(0.0, 0.0, 0.11),
            material=mats["metal"],
            collection=col,
        )
        _parent_keep_local(shaft, pivot)

        knob = _create_rounded_box(
            f"{name}_LeverKnob_{idx}",
            size=(0.09, 0.05, 0.05),
            bevel_width=0.015,
            bevel_segments=2,
            location=(0.0, 0.0, 0.22),
            material=mats["cyan"] if idx == 1 else mats["purple"],
            collection=col,
        )
        _parent_keep_local(knob, pivot)
        levers.append(pivot)

    # Dedicated Gravity Control Panel on the right wing of the console
    grav_panel = _create_rounded_box(
        "Gravity_Control_Panel",
        size=(0.92, 0.62, 0.06),
        bevel_width=0.02,
        bevel_segments=2,
        location=(0.82, 0.0, 0.06),
        material=mats["screen_bg"],
        collection=col,
    )
    _parent_keep_local(grav_panel, desk)

    grav_label = _create_text_object(
        "Gravity_Panel_Label",
        "GRAVITY",
        size=0.085,
        extrude=0.008,
        location=(0.0, 0.20, 0.035),
        rotation_euler=(0.0, 0.0, 0.0),
        material=mats["cyan"],
        collection=col,
    )
    _parent_keep_local(grav_label, grav_panel)

    grav_lever = bpy.data.objects.new("Gravity_Lever_Pivot", None)
    grav_lever.empty_display_type = "PLAIN_AXES"
    grav_lever.empty_display_size = 0.06
    grav_lever.location = (-0.24, -0.04, 0.03)
    _link_object(grav_lever, col)
    _parent_keep_local(grav_lever, grav_panel)

    grav_shaft = _create_cylinder(
        "Gravity_Lever_Shaft",
        radius=0.022,
        depth=0.24,
        location=(0.0, 0.0, 0.12),
        material=mats["metal"],
        collection=col,
    )
    _parent_keep_local(grav_shaft, grav_lever)

    grav_knob = _create_rounded_box(
        "Gravity_Lever_Knob",
        size=(0.11, 0.06, 0.06),
        bevel_width=0.015,
        bevel_segments=2,
        location=(0.0, 0.0, 0.24),
        material=mats["warning"],
        collection=col,
    )
    _parent_keep_local(grav_knob, grav_lever)

    grav_dial = _create_cylinder(
        "Gravity_Dial",
        radius=0.09,
        depth=0.05,
        location=(0.05, -0.06, 0.05),
        material=mats["purple"],
        collection=col,
    )
    _parent_keep_local(grav_dial, grav_panel)

    grav_slider = _create_rounded_box(
        "Gravity_Slider",
        size=(0.08, 0.08, 0.05),
        bevel_width=0.012,
        bevel_segments=2,
        location=(0.28, -0.04, 0.05),
        material=mats["cyan"],
        collection=col,
    )
    _parent_keep_local(grav_slider, grav_panel)

    return {
        "console_root": root,
        "gravity_panel": grav_panel,
        "gravity_lever": grav_lever,
        "gravity_dial": grav_dial,
        "gravity_slider": grav_slider,
        "lever_1": levers[0],
        "lever_2": levers[1],
    }


def create_reality_screen(
    name: str = "Reality_OS_Screen",
    *,
    location: tuple[float, float, float] = (0.0, 3.45, 3.05),
    title: str = "REALITY OS",
    collection: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Create the large digital wall screen displaying 'REALITY OS'."""
    col = collection or _ensure_collection("Environment")
    mats = _build_materials()

    root = bpy.data.objects.new(name, None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.15
    root.location = location
    _link_object(root, col)

    frame = _create_rounded_box(
        f"{name}_Frame",
        size=(4.1, 0.16, 1.75),
        bevel_width=0.05,
        bevel_segments=2,
        material=mats["cyan"],
        collection=col,
    )
    _parent_keep_local(frame, root)

    backing = _create_rounded_box(
        f"{name}_Backing",
        size=(3.88, 0.18, 1.54),
        bevel_width=0.03,
        bevel_segments=2,
        location=(0.0, -0.01, 0.0),
        material=mats["screen_bg"],
        collection=col,
    )
    _parent_keep_local(backing, root)

    text_obj = _create_text_object(
        f"{name}_Title",
        title,
        size=0.46,
        extrude=0.02,
        location=(0.0, -0.11, 0.16),
        material=mats["cyan"],
        collection=col,
    )
    _parent_keep_local(text_obj, root)

    text_grav_off = _create_text_object(
        f"{name}_State_GRAVITY_OFF",
        "GRAVITY OFF",
        size=0.44,
        extrude=0.022,
        location=(0.0, -0.115, 0.16),
        material=mats["warning"],
        collection=col,
    )
    text_grav_off.hide_render = True
    text_grav_off.hide_viewport = True
    _parent_keep_local(text_grav_off, root)

    text_grav_500 = _create_text_object(
        f"{name}_State_GRAVITY_500",
        "GRAVITY 500%",
        size=0.42,
        extrude=0.024,
        location=(0.0, -0.115, 0.16),
        material=mats["button_red"],
        collection=col,
    )
    text_grav_500.hide_render = True
    text_grav_500.hide_viewport = True
    _parent_keep_local(text_grav_500, root)

    sub_bar = _create_rounded_box(
        f"{name}_StatusBar",
        size=(2.8, 0.04, 0.10),
        bevel_width=0.01,
        bevel_segments=2,
        location=(0.0, -0.11, -0.34),
        material=mats["purple"],
        collection=col,
    )
    _parent_keep_local(sub_bar, root)

    return root


def animate_screen_state(
    screen: bpy.types.Object | None,
    state: str,
    *,
    start_frame: int,
    end_frame: int | None = None,
) -> None:
    """Switch Reality OS screen display state ('REALITY OS', 'GRAVITY OFF', 'GRAVITY 500%')."""
    if screen is None:
        return
    state_map = {
        "REALITY OS": f"{screen.name}_Title",
        "GRAVITY OFF": f"{screen.name}_State_GRAVITY_OFF",
        "GRAVITY 500%": f"{screen.name}_State_GRAVITY_500",
    }
    if state not in state_map:
        return

    for key, obj_name in state_map.items():
        obj = bpy.data.objects.get(obj_name)
        if obj is None:
            continue
        hidden = key != state
        obj.hide_render = hidden
        obj.hide_viewport = hidden
        obj.keyframe_insert(data_path="hide_render", frame=start_frame)
        obj.keyframe_insert(data_path="hide_viewport", frame=start_frame)
        if end_frame is not None and end_frame > start_frame and state != "GRAVITY 500%":
            default_hidden = key != "REALITY OS"
            obj.hide_render = default_hidden
            obj.hide_viewport = default_hidden
            obj.keyframe_insert(data_path="hide_render", frame=end_frame)
            obj.keyframe_insert(data_path="hide_viewport", frame=end_frame)


def get_character_slots(
    count: int,
    *,
    center_y: float = 0.0,
    spacing: float = 0.96,
    arc_depth: float = 0.14,
    center_gap: float = 0.0,
) -> list[tuple[tuple[float, float, float], float]]:
    """Compute non-overlapping floor slots and subtle inward yaw angles (degrees)."""
    if count <= 0:
        return []
    if count == 1:
        return [((0.0, center_y, 0.0), 0.0)]

    half = (count - 1) * 0.5
    slots: list[tuple[tuple[float, float, float], float]] = []
    for idx in range(count):
        offset = idx - half
        gap_shift = (0.5 * center_gap) if offset > 0 else (-0.5 * center_gap if offset < 0 else 0.0)
        x = round(offset * spacing + gap_shift, 3)
        norm = offset / max(half, 1.0)
        y = round(center_y + abs(norm) * arc_depth, 3)
        yaw_deg = round(norm * 8.0, 2)
        slots.append(((x, y, 0.0), yaw_deg))
    return slots


def place_characters(
    characters: Sequence[bpy.types.Object],
    *,
    center_y: float = 0.0,
    spacing: float = 0.96,
    arc_depth: float = 0.14,
    center_gap: float = 0.0,
) -> list[tuple[float, float, float]]:
    """Place character roots cleanly in front of the console without overlap."""
    slots = get_character_slots(
        len(characters),
        center_y=center_y,
        spacing=spacing,
        arc_depth=arc_depth,
        center_gap=center_gap,
    )
    placed: list[tuple[float, float, float]] = []
    for char_obj, (loc, yaw_deg) in zip(characters, slots):
        char_obj.location = loc
        char_obj.rotation_euler = (0.0, 0.0, math.radians(yaw_deg))
        placed.append(loc)
    return placed


def animate_gravity_panel(
    controls: dict[str, bpy.types.Object],
    *,
    start_frame: int = 1,
    duration: int = 48,
    lever_angle_deg: float = -35.0,
    dial_spin_deg: float = 180.0,
    slider_shift_y: float = 0.14,
) -> None:
    """Animate the gravity control lever, dial, and slider over a frame range."""
    end_frame = start_frame + max(2, duration)
    mid_frame = start_frame + max(1, duration // 2)

    lever = controls.get("gravity_lever")
    if lever is not None:
        base_x = lever.rotation_euler.x
        lever.keyframe_insert(data_path="rotation_euler", frame=start_frame)
        lever.rotation_euler.x = base_x + math.radians(lever_angle_deg)
        lever.keyframe_insert(data_path="rotation_euler", frame=mid_frame)
        lever.rotation_euler.x = base_x
        lever.keyframe_insert(data_path="rotation_euler", frame=end_frame)

    dial = controls.get("gravity_dial")
    if dial is not None:
        base_z = dial.rotation_euler.z
        dial.keyframe_insert(data_path="rotation_euler", frame=start_frame)
        dial.rotation_euler.z = base_z + math.radians(dial_spin_deg)
        dial.keyframe_insert(data_path="rotation_euler", frame=end_frame)

    slider = controls.get("gravity_slider")
    if slider is not None:
        base_y = slider.location.y
        slider.keyframe_insert(data_path="location", frame=start_frame)
        slider.location.y = base_y + slider_shift_y
        slider.keyframe_insert(data_path="location", frame=mid_frame)
        slider.location.y = base_y
        slider.keyframe_insert(data_path="location", frame=end_frame)


def animate_warning_indicators(
    indicators: Sequence[bpy.types.Object],
    *,
    start_frame: int = 1,
    duration: int = 60,
    bob_height: float = 0.08,
) -> None:
    """Add gentle vertical bobbing keyframes to floating warning indicators."""
    end_frame = start_frame + max(2, duration)
    mid_frame = start_frame + max(1, duration // 2)
    for idx, obj in enumerate(indicators):
        sign = 1.0 if idx % 2 == 0 else -1.0
        base_z = obj.location.z
        obj.keyframe_insert(data_path="location", frame=start_frame)
        obj.location.z = base_z + sign * bob_height
        obj.keyframe_insert(data_path="location", frame=mid_frame)
        obj.location.z = base_z
        obj.keyframe_insert(data_path="location", frame=end_frame)


def create_control_room(
    *,
    name: str = "Reality_Control_Room",
    screen_title: str = "REALITY OS",
    cyan_energy: float = 280.0,
    purple_energy: float = 260.0,
    key_energy: float = 340.0,
    collection: bpy.types.Collection | None = None,
) -> dict[str, Any]:
    """Build the stylized Reality Control Room with lighting, console, screen, and props."""
    col = collection or _ensure_collection("Environment")
    mats = _build_materials()

    scene = bpy.context.scene
    if scene.world is None:
        world = bpy.data.worlds.new("Glitchverse_ControlRoom_World")
        scene.world = world
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.02, 0.04, 0.10, 1.0)
        bg.inputs["Strength"].default_value = 0.7

    root = bpy.data.objects.new(name, None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.2
    _link_object(root, col)

    # Floor & raised circular stage pad
    floor = _create_rounded_box(
        f"{name}_Floor",
        size=(14.0, 12.0, 0.2),
        bevel_width=0.0,
        location=(0.0, 0.5, -0.1),
        material=mats["floor"],
        collection=col,
    )
    _parent_keep_local(floor, root)

    stage_ring = _create_cylinder(
        f"{name}_Stage_Ring",
        radius=2.55,
        depth=0.03,
        vertices=32,
        location=(0.0, 0.2, 0.0),
        material=mats["trim"],
        collection=col,
    )
    _parent_keep_local(stage_ring, root)

    # Dark navy back and side walls
    back_wall = _create_rounded_box(
        f"{name}_BackWall",
        size=(12.0, 0.3, 7.0),
        bevel_width=0.0,
        location=(0.0, 3.7, 3.4),
        material=mats["wall"],
        collection=col,
    )
    _parent_keep_local(back_wall, root)

    for side, sx, yaw in (("L", -4.8, -18.0), ("R", 4.8, 18.0)):
        side_wall = _create_rounded_box(
            f"{name}_SideWall_{side}",
            size=(0.3, 10.0, 7.0),
            bevel_width=0.0,
            location=(sx, 0.5, 3.4),
            material=mats["wall"],
            collection=col,
        )
        side_wall.rotation_euler = (0.0, 0.0, math.radians(yaw))
        _parent_keep_local(side_wall, root)

    # Back-wall accent strips
    for side, sx, mat_key in (("L", -2.55, "cyan"), ("R", 2.55, "purple")):
        strip = _create_rounded_box(
            f"{name}_WallStrip_{side}",
            size=(0.08, 0.08, 5.4),
            bevel_width=0.02,
            bevel_segments=2,
            location=(sx, 3.52, 2.7),
            material=mats[mat_key],
            collection=col,
        )
        _parent_keep_local(strip, root)

    screen = create_reality_screen(title=screen_title, collection=col)
    _parent_keep_local(screen, root)

    console_parts = create_control_console(collection=col)
    _parent_keep_local(console_parts["console_root"], root)

    # Reusable server pillars flanking the rear corners
    pillar_l = create_server_pillar("Server_Pillar_L", location=(-3.0, 2.65, 0.0), accent="cyan", collection=col)
    pillar_r = create_server_pillar("Server_Pillar_R", location=(3.0, 2.65, 0.0), accent="purple", collection=col)
    _parent_keep_local(pillar_l, root)
    _parent_keep_local(pillar_r, root)

    # Floating warning indicators
    warn_l = create_warning_indicator(
        "Warning_Indicator_L",
        location=(-2.05, 2.25, 2.55),
        scale=0.85,
        label="!",
        accent_color=(0.08, 0.90, 1.0, 1.0),
        collection=col,
    )
    warn_r = create_warning_indicator(
        "Warning_Indicator_R",
        location=(2.05, 2.25, 2.55),
        scale=0.85,
        label="!",
        accent_color=(1.0, 0.50, 0.08, 1.0),
        collection=col,
    )
    _parent_keep_local(warn_l, root)
    _parent_keep_local(warn_r, root)

    # Reusable floating/movable control-room props
    prop_crate_l = _create_rounded_box(
        "Prop_DataCube_L",
        size=(0.34, 0.34, 0.34),
        bevel_width=0.04,
        bevel_segments=2,
        location=(-2.35, 0.65, 0.17),
        material=mats["cyan"],
        collection=col,
    )
    prop_crate_r = _create_rounded_box(
        "Prop_DataCube_R",
        size=(0.30, 0.30, 0.30),
        bevel_width=0.04,
        bevel_segments=2,
        location=(2.35, 0.65, 0.15),
        material=mats["purple"],
        collection=col,
    )
    prop_tablet = _create_rounded_box(
        "Prop_HoloTablet",
        size=(0.36, 0.24, 0.05),
        bevel_width=0.015,
        bevel_segments=2,
        location=(-0.55, 1.48, 0.90),
        material=mats["warning"],
        collection=col,
    )
    for p_obj in (prop_crate_l, prop_crate_r, prop_tablet):
        _parent_keep_local(p_obj, root)

    # Cyan & purple stylized lighting + clean key light on characters
    lights: list[bpy.types.Object] = []
    for l_name, energy, color, loc, rot_deg, size in (
        ("Room_Key_Light", key_energy, (0.95, 0.98, 1.0), (1.8, -3.8, 3.8), (52.0, 0.0, 22.0), 1.8),
        ("Room_Cyan_Rim", cyan_energy, (0.10, 0.92, 1.0), (-2.8, 1.8, 3.2), (-48.0, 0.0, 130.0), 2.0),
        ("Room_Purple_Rim", purple_energy, (0.68, 0.25, 1.0), (2.8, 1.8, 3.2), (-48.0, 0.0, -130.0), 2.0),
        ("Room_Fill_Light", 90.0, (0.45, 0.72, 1.0), (-2.5, -3.5, 2.0), (72.0, 0.0, -35.0), 3.0),
    ):
        light_data = bpy.data.lights.new(name=l_name, type="AREA")
        light_data.energy = energy
        light_data.color = color
        light_data.size = size
        light_obj = bpy.data.objects.new(l_name, light_data)
        light_obj.location = loc
        light_obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        _link_object(light_obj, col)
        _parent_keep_local(light_obj, root)
        lights.append(light_obj)

    return {
        "root": root,
        "screen": screen,
        "console": console_parts,
        "warnings": [warn_l, warn_r],
        "pillars": [pillar_l, pillar_r],
        "props": [prop_crate_l, prop_crate_r, prop_tablet],
        "lights": lights,
    }


def configure_render_output(
    scene: bpy.types.Scene,
    *,
    output_path: Path | str,
    samples: int = 16,
    resolution: tuple[int, int] = (1080, 1920),
) -> Path:
    """Configure EEVEE render settings and vertical output path."""
    resolved = Path(output_path).resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    _configure_eevee(scene, samples=samples)
    scene.render.resolution_x = int(resolution[0])
    scene.render.resolution_y = int(resolution[1])
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(resolved)
    return resolved


def render_control_room_preview(
    *,
    output_path: Path | str = Path("outputs/testing/glitchverse/control_room_preview.png"),
    samples: int = 16,
) -> dict[str, Any]:
    """Build the Reality Control Room with all four characters and render a 1080x1920 preview."""
    import time
    from src.entertainment.blender import camera
    from src.entertainment.blender.characters import error404, fridge, intern, laggy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    room = create_control_room()
    chars = [
        fridge.create_fridge_character(),
        laggy.create_laggy_character(),
        error404.create_error404_character(),
        intern.create_intern_character(),
    ]
    place_characters(chars, center_y=-0.25, spacing=1.02, arc_depth=0.18, center_gap=0.65)
    cam = camera.create_camera()
    resolved_out = configure_render_output(
        bpy.context.scene,
        output_path=output_path,
        samples=samples,
        resolution=(1080, 1920),
    )
    camera.wide_establishing_shot(
        cam,
        chars + [room["screen"], room["console"]["console_root"]],
        lens=28.0,
        margin_x=0.10,
        top_safe=0.10,
        bottom_safe=0.22,
        pitch_deg=-12.0,
    )
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "output_path": str(resolved_out),
        "engine": bpy.context.scene.render.engine,
        "samples": samples,
        "resolution": [1080, 1920],
        "render_time_seconds": elapsed,
    }


if __name__ == "__main__":
    print(f"CONTROL_ROOM_PREVIEW={render_control_room_preview()}")
