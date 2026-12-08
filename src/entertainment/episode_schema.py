"""Schema, allowlists, and strict validation for Glitchverse episodes."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

ALLOWED_CHARACTERS: tuple[str, ...] = ("Fridge.exe", "Laggy", "Error404", "Intern")
ALLOWED_ACTIONS: tuple[str, ...] = ("idle", "walk", "jump", "talk", "shock", "panic")
ALLOWED_CAMERA_FUNCTIONS: tuple[str, ...] = (
    "wide_establishing_shot",
    "character_closeup_shot",
    "two_character_dialogue_shot",
    "dramatic_zoom",
    "camera_shake",
    "smooth_tracking",
)
ALLOWED_ENVIRONMENT_EFFECTS: tuple[str, ...] = (
    "gravity_off",
    "gravity_restore",
    "gravity_500",
    "gravity_panel_activate",
    "warning_flash",
    "warning_bob",
    "screen_glitch",
    "lighting_alert",
)

CHARACTER_PERSONALITIES: dict[str, str] = {
    "Fridge.exe": "Smug, chaotic self-appointed ADMIN who escalates disasters while acting superior.",
    "Intern": "Nervous, overly polite orange mouse who accidentally breaks Reality OS while trying to help.",
    "Error404": "Frustrated, glitchy purple cube robot who tries technical fixes that fail with error codes.",
    "Laggy": "Sleepy, oblivious yellow alarm clock who processes and reacts to events ~5 seconds late.",
}

MIN_EPISODE_DURATION_SEC = 20.0
MAX_EPISODE_DURATION_SEC = 40.0
MIN_SCENES = 3
MAX_SCENES = 8
MIN_DIALOGUE_DURATION_SEC = 0.6
MAX_DIALOGUE_WORDS_PER_SEC = 4.5
TIME_EPSILON = 1e-3

_CODE_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(__import__|exec|eval|compile|globals|locals|open|setattr|getattr)\s*\(", re.I),
    re.compile(r"\b(import\s+[a-zA-Z_]|from\s+[a-zA-Z_][\w.]*\s+import)\b"),
    re.compile(r"\b(bpy|os|sys|subprocess|shutil|pathlib)\s*\."),
    re.compile(r"\blambda\s+[a-zA-Z_*]"),
    re.compile(r"(`|\$\{|;\s*[a-zA-Z_])"),
)

_GENERIC_NARRATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(in a world where|today we will learn|let'?s explore|did you know|narrator:)\b", re.I),
)

_CAMERA_REQUIRED_TARGETS: dict[str, tuple[int, int]] = {
    "wide_establishing_shot": (0, 4),
    "character_closeup_shot": (1, 1),
    "two_character_dialogue_shot": (2, 2),
    "dramatic_zoom": (0, 4),
    "camera_shake": (0, 4),
    "smooth_tracking": (1, 1),
}

_ALLOWED_CAMERA_PARAM_KEYS = frozenset(
    {"lens", "start_lens", "end_lens", "intensity", "yaw_deg", "pitch_deg", "dolly_forward"}
)


class EpisodeValidationError(ValueError):
    """Raised when an episode payload violates schema, timing, safety, or content rules."""


@dataclass(frozen=True)
class CameraInstruction:
    function: str
    target_characters: tuple[str, ...] = ()
    params: dict[str, float | int | str | bool] = field(default_factory=dict)


@dataclass(frozen=True)
class DialogueLine:
    speaker: str
    text: str
    start_sec: float
    end_sec: float


@dataclass(frozen=True)
class CharacterAction:
    character: str
    action: str
    start_sec: float
    end_sec: float
    intensity: float = 1.0


@dataclass(frozen=True)
class EnvironmentEffect:
    effect: str
    start_sec: float
    end_sec: float
    target: str | None = None


@dataclass(frozen=True)
class Scene:
    scene_id: str
    start_sec: float
    end_sec: float
    camera: CameraInstruction
    dialogue: tuple[DialogueLine, ...]
    actions: tuple[CharacterAction, ...]
    environment_effects: tuple[EnvironmentEffect, ...] = ()


@dataclass(frozen=True)
class Episode:
    title: str
    opening_hook: str
    total_duration_sec: float
    scenes: tuple[Scene, ...]
    comedic_payoff: str


EPISODE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["title", "opening_hook", "total_duration_sec", "scenes", "comedic_payoff"],
    "properties": {
        "title": {"type": "string"},
        "opening_hook": {"type": "string"},
        "total_duration_sec": {"type": "number"},
        "comedic_payoff": {"type": "string"},
        "scenes": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["scene_id", "start_sec", "end_sec", "camera", "dialogue", "actions"],
                "properties": {
                    "scene_id": {"type": "string"},
                    "start_sec": {"type": "number"},
                    "end_sec": {"type": "number"},
                    "camera": {
                        "type": "object",
                        "required": ["function", "target_characters"],
                        "properties": {
                            "function": {"type": "string", "enum": list(ALLOWED_CAMERA_FUNCTIONS)},
                            "target_characters": {
                                "type": "array",
                                "items": {"type": "string", "enum": list(ALLOWED_CHARACTERS)},
                            },
                            "params": {"type": "object"},
                        },
                    },
                    "dialogue": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["speaker", "text", "start_sec", "end_sec"],
                            "properties": {
                                "speaker": {"type": "string", "enum": list(ALLOWED_CHARACTERS)},
                                "text": {"type": "string"},
                                "start_sec": {"type": "number"},
                                "end_sec": {"type": "number"},
                            },
                        },
                    },
                    "actions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["character", "action", "start_sec", "end_sec"],
                            "properties": {
                                "character": {"type": "string", "enum": list(ALLOWED_CHARACTERS)},
                                "action": {"type": "string", "enum": list(ALLOWED_ACTIONS)},
                                "start_sec": {"type": "number"},
                                "end_sec": {"type": "number"},
                                "intensity": {"type": "number"},
                            },
                        },
                    },
                    "environment_effects": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["effect", "start_sec", "end_sec"],
                            "properties": {
                                "effect": {"type": "string", "enum": list(ALLOWED_ENVIRONMENT_EFFECTS)},
                                "start_sec": {"type": "number"},
                                "end_sec": {"type": "number"},
                                "target": {"type": "string"},
                            },
                        },
                    },
                },
            },
        },
    },
}


def _scan_for_unsafe_code(value: Any, path: str = "root") -> None:
    if isinstance(value, str):
        for pat in _CODE_INJECTION_PATTERNS:
            if pat.search(value):
                raise EpisodeValidationError(f"Unsafe code-like instruction rejected at '{path}': {value!r}")
    elif isinstance(value, dict):
        for k, v in value.items():
            _scan_for_unsafe_code(str(k), f"{path}.{k}")
            _scan_for_unsafe_code(v, f"{path}.{k}")
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _scan_for_unsafe_code(item, f"{path}[{idx}]")


def _require_nonempty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EpisodeValidationError(f"'{field_name}' must be a non-empty string.")
    text = value.strip()
    for pat in _GENERIC_NARRATION_PATTERNS:
        if pat.search(text):
            raise EpisodeValidationError(f"Generic narration rejected in '{field_name}': {text!r}")
    return text


def _require_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EpisodeValidationError(f"'{field_name}' must be a number.")
    return float(value)


def _validate_camera(raw_cam: Any, scene_id: str) -> CameraInstruction:
    if not isinstance(raw_cam, dict):
        raise EpisodeValidationError(f"Scene '{scene_id}' camera must be an object.")
    fn = raw_cam.get("function")
    if fn not in ALLOWED_CAMERA_FUNCTIONS:
        raise EpisodeValidationError(f"Scene '{scene_id}' uses unsupported camera function: {fn!r}")

    raw_targets = raw_cam.get("target_characters", [])
    if not isinstance(raw_targets, list):
        raise EpisodeValidationError(f"Scene '{scene_id}' camera.target_characters must be a list.")
    targets: list[str] = []
    for t in raw_targets:
        if t not in ALLOWED_CHARACTERS:
            raise EpisodeValidationError(f"Scene '{scene_id}' camera references unknown character: {t!r}")
        targets.append(t)

    min_t, max_t = _CAMERA_REQUIRED_TARGETS[fn]
    if not (min_t <= len(targets) <= max_t):
        raise EpisodeValidationError(
            f"Scene '{scene_id}' camera '{fn}' requires {min_t}..{max_t} target_characters, got {len(targets)}."
        )

    raw_params = raw_cam.get("params") or {}
    if not isinstance(raw_params, dict):
        raise EpisodeValidationError(f"Scene '{scene_id}' camera.params must be an object.")
    clean_params: dict[str, float | int | str | bool] = {}
    for k, v in raw_params.items():
        if k not in _ALLOWED_CAMERA_PARAM_KEYS:
            raise EpisodeValidationError(f"Scene '{scene_id}' unsupported camera param '{k}'.")
        if not isinstance(v, (int, float, str, bool)):
            raise EpisodeValidationError(f"Scene '{scene_id}' camera param '{k}' must be a scalar.")
        clean_params[k] = v

    return CameraInstruction(function=fn, target_characters=tuple(targets), params=clean_params)


def validate_episode(data: Any) -> Episode:
    """Validate raw episode dictionary against schema, timing, safety, and comedy rules."""
    if not isinstance(data, dict):
        raise EpisodeValidationError("Episode payload must be a JSON object.")

    _scan_for_unsafe_code(data)

    title = _require_nonempty_str(data.get("title"), "title")
    opening_hook = _require_nonempty_str(data.get("opening_hook"), "opening_hook")
    comedic_payoff = _require_nonempty_str(data.get("comedic_payoff"), "comedic_payoff")
    total_duration = _require_float(data.get("total_duration_sec"), "total_duration_sec")

    if not (MIN_EPISODE_DURATION_SEC <= total_duration <= MAX_EPISODE_DURATION_SEC):
        raise EpisodeValidationError(
            f"total_duration_sec must be between {MIN_EPISODE_DURATION_SEC} and {MAX_EPISODE_DURATION_SEC}, "
            f"got {total_duration}."
        )

    raw_scenes = data.get("scenes")
    if not isinstance(raw_scenes, list) or not (MIN_SCENES <= len(raw_scenes) <= MAX_SCENES):
        count = len(raw_scenes) if isinstance(raw_scenes, list) else type(raw_scenes).__name__
        raise EpisodeValidationError(f"scenes must contain {MIN_SCENES}..{MAX_SCENES} items, got {count}.")

    scenes: list[Scene] = []
    seen_dialogue_texts: set[str] = set()
    prev_end = 0.0

    for idx, raw_scene in enumerate(raw_scenes):
        if not isinstance(raw_scene, dict):
            raise EpisodeValidationError(f"Scene at index {idx} must be an object.")
        scene_id = _require_nonempty_str(raw_scene.get("scene_id"), f"scenes[{idx}].scene_id")
        s_start = _require_float(raw_scene.get("start_sec"), f"{scene_id}.start_sec")
        s_end = _require_float(raw_scene.get("end_sec"), f"{scene_id}.end_sec")

        if s_end <= s_start:
            raise EpisodeValidationError(f"Scene '{scene_id}' end_sec ({s_end}) must exceed start_sec ({s_start}).")
        if abs(s_start - prev_end) > TIME_EPSILON:
            raise EpisodeValidationError(
                f"Scene '{scene_id}' start_sec ({s_start}) must be contiguous with previous end ({prev_end})."
            )
        prev_end = s_end

        cam = _validate_camera(raw_scene.get("camera"), scene_id)

        # Dialogue validation
        raw_dialogue = raw_scene.get("dialogue", [])
        if not isinstance(raw_dialogue, list):
            raise EpisodeValidationError(f"Scene '{scene_id}' dialogue must be a list.")
        dialogue_lines: list[DialogueLine] = []
        last_line_end = s_start
        for d_idx, raw_line in enumerate(raw_dialogue):
            if not isinstance(raw_line, dict):
                raise EpisodeValidationError(f"Scene '{scene_id}' dialogue[{d_idx}] must be an object.")
            speaker = raw_line.get("speaker")
            if speaker not in ALLOWED_CHARACTERS:
                raise EpisodeValidationError(f"Scene '{scene_id}' unknown speaker: {speaker!r}")
            text = _require_nonempty_str(raw_line.get("text"), f"{scene_id}.dialogue[{d_idx}].text")
            d_start = _require_float(raw_line.get("start_sec"), f"{scene_id}.dialogue[{d_idx}].start_sec")
            d_end = _require_float(raw_line.get("end_sec"), f"{scene_id}.dialogue[{d_idx}].end_sec")
            d_dur = d_end - d_start

            if d_start < s_start - TIME_EPSILON or d_end > s_end + TIME_EPSILON:
                raise EpisodeValidationError(
                    f"Scene '{scene_id}' dialogue[{d_idx}] ({d_start}..{d_end}) exceeds scene bounds ({s_start}..{s_end})."
                )
            if d_dur < MIN_DIALOGUE_DURATION_SEC:
                raise EpisodeValidationError(
                    f"Scene '{scene_id}' dialogue[{d_idx}] duration {d_dur:.2f}s is shorter than {MIN_DIALOGUE_DURATION_SEC}s."
                )
            if d_start < last_line_end - TIME_EPSILON:
                raise EpisodeValidationError(
                    f"Scene '{scene_id}' dialogue[{d_idx}] overlaps previous dialogue line."
                )
            word_count = len(text.split())
            if word_count / max(d_dur, 0.1) > MAX_DIALOGUE_WORDS_PER_SEC:
                raise EpisodeValidationError(
                    f"Scene '{scene_id}' dialogue[{d_idx}] has too many words ({word_count}) for {d_dur:.2f}s."
                )
            norm_text = re.sub(r"\W+", " ", text.lower()).strip()
            if norm_text in seen_dialogue_texts:
                raise EpisodeValidationError(f"Repetitive dialogue detected: {text!r}")
            seen_dialogue_texts.add(norm_text)

            last_line_end = d_end
            dialogue_lines.append(DialogueLine(speaker=speaker, text=text, start_sec=d_start, end_sec=d_end))

        # Action validation & conflict detection
        raw_actions = raw_scene.get("actions", [])
        if not isinstance(raw_actions, list) or not raw_actions:
            raise EpisodeValidationError(f"Scene '{scene_id}' must include at least one character action.")
        actions: list[CharacterAction] = []
        per_char_intervals: dict[str, list[tuple[float, float, str]]] = {}
        for a_idx, raw_act in enumerate(raw_actions):
            if not isinstance(raw_act, dict):
                raise EpisodeValidationError(f"Scene '{scene_id}' actions[{a_idx}] must be an object.")
            char = raw_act.get("character")
            act = raw_act.get("action")
            if char not in ALLOWED_CHARACTERS:
                raise EpisodeValidationError(f"Scene '{scene_id}' unknown character in actions: {char!r}")
            if act not in ALLOWED_ACTIONS:
                raise EpisodeValidationError(f"Scene '{scene_id}' unsupported action: {act!r}")

            a_start = _require_float(raw_act.get("start_sec"), f"{scene_id}.actions[{a_idx}].start_sec")
            a_end = _require_float(raw_act.get("end_sec"), f"{scene_id}.actions[{a_idx}].end_sec")
            intensity = _require_float(raw_act.get("intensity", 1.0), f"{scene_id}.actions[{a_idx}].intensity")

            if a_end <= a_start:
                raise EpisodeValidationError(f"Scene '{scene_id}' action '{act}' end_sec must exceed start_sec.")
            if a_start < s_start - TIME_EPSILON or a_end > s_end + TIME_EPSILON:
                raise EpisodeValidationError(
                    f"Scene '{scene_id}' action '{act}' ({a_start}..{a_end}) exceeds scene bounds ({s_start}..{s_end})."
                )
            if not (0.1 <= intensity <= 2.5):
                raise EpisodeValidationError(
                    f"Scene '{scene_id}' action '{act}' intensity {intensity} out of range [0.1, 2.5]."
                )

            for prev_s, prev_e, prev_act in per_char_intervals.get(char, []):
                if a_start < prev_e - TIME_EPSILON and a_end > prev_s + TIME_EPSILON:
                    raise EpisodeValidationError(
                        f"Scene '{scene_id}' conflicting overlapping actions for {char}: '{prev_act}' and '{act}'."
                    )
            per_char_intervals.setdefault(char, []).append((a_start, a_end, act))
            actions.append(
                CharacterAction(
                    character=char,
                    action=act,
                    start_sec=a_start,
                    end_sec=a_end,
                    intensity=intensity,
                )
            )

        # Environment effects validation
        raw_effects = raw_scene.get("environment_effects", [])
        if not isinstance(raw_effects, list):
            raise EpisodeValidationError(f"Scene '{scene_id}' environment_effects must be a list.")
        effects: list[EnvironmentEffect] = []
        for e_idx, raw_eff in enumerate(raw_effects):
            if not isinstance(raw_eff, dict):
                raise EpisodeValidationError(f"Scene '{scene_id}' environment_effects[{e_idx}] must be an object.")
            eff_name = raw_eff.get("effect")
            if eff_name not in ALLOWED_ENVIRONMENT_EFFECTS:
                raise EpisodeValidationError(f"Scene '{scene_id}' unsupported environment effect: {eff_name!r}")
            e_start = _require_float(raw_eff.get("start_sec"), f"{scene_id}.effects[{e_idx}].start_sec")
            e_end = _require_float(raw_eff.get("end_sec"), f"{scene_id}.effects[{e_idx}].end_sec")
            if e_end <= e_start:
                raise EpisodeValidationError(f"Scene '{scene_id}' effect '{eff_name}' end_sec must exceed start_sec.")
            if e_start < s_start - TIME_EPSILON or e_end > s_end + TIME_EPSILON:
                raise EpisodeValidationError(
                    f"Scene '{scene_id}' effect '{eff_name}' exceeds scene bounds ({s_start}..{s_end})."
                )
            target = raw_eff.get("target")
            if target is not None and not isinstance(target, str):
                raise EpisodeValidationError(f"Scene '{scene_id}' effect target must be a string or null.")
            effects.append(EnvironmentEffect(effect=eff_name, start_sec=e_start, end_sec=e_end, target=target))

        scenes.append(
            Scene(
                scene_id=scene_id,
                start_sec=s_start,
                end_sec=s_end,
                camera=cam,
                dialogue=tuple(dialogue_lines),
                actions=tuple(actions),
                environment_effects=tuple(effects),
            )
        )

    if abs(prev_end - total_duration) > TIME_EPSILON:
        raise EpisodeValidationError(
            f"Final scene end_sec ({prev_end}) does not match total_duration_sec ({total_duration})."
        )

    return Episode(
        title=title,
        opening_hook=opening_hook,
        total_duration_sec=total_duration,
        scenes=tuple(scenes),
        comedic_payoff=comedic_payoff,
    )


def episode_to_dict(episode: Episode) -> dict[str, Any]:
    """Serialize a validated Episode dataclass tree into plain JSON-compatible dicts."""
    return asdict(episode)
