"""LLM-driven Story Director for Glitchverse animated shorts."""

from __future__ import annotations

from typing import Any, Literal

from src.entertainment.episode_schema import (
    ALLOWED_ACTIONS,
    ALLOWED_CAMERA_FUNCTIONS,
    ALLOWED_CHARACTERS,
    ALLOWED_ENVIRONMENT_EFFECTS,
    CHARACTER_PERSONALITIES,
    EPISODE_JSON_SCHEMA,
    Episode,
    EpisodeValidationError,
    MAX_EPISODE_DURATION_SEC,
    MIN_EPISODE_DURATION_SEC,
    validate_episode,
)
from src.llm.gemini_client import GeminiClient, GeminiError
from src.llm.ollama_client import OllamaClient, OllamaError

ProviderName = Literal["ollama", "gemini"]


class StoryDirectorError(RuntimeError):
    """Raised when the story director cannot produce a valid episode within bounded retries."""


def _build_system_prompt() -> str:
    cast_lines = "\n".join(f"- {name}: {desc}" for name, desc in CHARACTER_PERSONALITIES.items())
    return (
        "You are the Story Director for 'Glitchverse', an absurd 3D animated workplace comedy set inside "
        "the Reality Control Room.\n\n"
        f"CAST PERSONALITIES:\n{cast_lines}\n\n"
        f"ALLOWED CHARACTERS: {', '.join(ALLOWED_CHARACTERS)}\n"
        f"ALLOWED ACTIONS: {', '.join(ALLOWED_ACTIONS)}\n"
        f"ALLOWED CAMERA FUNCTIONS: {', '.join(ALLOWED_CAMERA_FUNCTIONS)}\n"
        f"ALLOWED ENVIRONMENT EFFECTS: {', '.join(ALLOWED_ENVIRONMENT_EFFECTS)}\n\n"
        "RULES:\n"
        f"- Total duration MUST be {MIN_EPISODE_DURATION_SEC:.0f} to {MAX_EPISODE_DURATION_SEC:.0f} seconds.\n"
        "- Scenes must be contiguous starting at 0.0 and ending at total_duration_sec.\n"
        "- Never overlap two actions for the same character at the same time.\n"
        "- Keep dialogue snappy, spoken in-character, non-repetitive, and free of generic narrator exposition.\n"
        "- Build absurd escalation and end with an unexpected comedic payoff.\n"
        "- Output valid JSON matching the schema only; never emit code or unsupported instructions."
    )


def _build_episode_prompt(premise: str, *, previous_error: str | None = None) -> str:
    prompt = (
        f"Write a 20-40 second Glitchverse comedy episode based on this premise:\n"
        f"PREMISE: {premise.strip()}\n\n"
        "Ensure clear opening hook, escalating chaos in the Reality Control Room, "
        "and a sharp comedic payoff at the end."
    )
    if previous_error:
        prompt += (
            f"\n\nYour previous draft failed validation with this error:\n{previous_error}\n"
            "Fix that exact issue while keeping all timing, actions, and references valid."
        )
    return prompt


class StoryDirector:
    """Generates and validates structured Glitchverse episodes using Ollama (default) or Gemini."""

    def __init__(
        self,
        *,
        provider: ProviderName = "ollama",
        ollama_client: OllamaClient | None = None,
        gemini_client: GeminiClient | None = None,
        max_retries: int = 2,
    ) -> None:
        if provider not in ("ollama", "gemini"):
            raise ValueError(f"Unsupported provider: {provider!r}")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")

        self.provider: ProviderName = provider
        self.ollama_client = ollama_client or OllamaClient()
        self.gemini_client = gemini_client
        self.max_retries = max_retries

    def _call_provider(
        self,
        *,
        provider: ProviderName,
        prompt: str,
        system: str,
        model: str | None = None,
    ) -> dict[str, Any]:
        if provider == "ollama":
            return self.ollama_client.generate_json(
                prompt,
                EPISODE_JSON_SCHEMA,
                system=system,
                model=model,
            )

        if self.gemini_client is None:
            self.gemini_client = GeminiClient()
        result = self.gemini_client.generate_json(
            prompt,
            EPISODE_JSON_SCHEMA,
            system=system,
            model=model,
            feature="glitchverse_story_director",
        )
        if not isinstance(result.parsed_json, dict):
            raise StoryDirectorError("Gemini returned empty or non-object parsed_json.")
        return result.parsed_json

    def direct_episode(
        self,
        premise: str,
        *,
        provider: ProviderName | None = None,
        model: str | None = None,
    ) -> Episode:
        """Generate, validate, and return an Episode using bounded retries."""
        if not premise or not premise.strip():
            raise ValueError("premise must be a non-empty string.")

        active_provider: ProviderName = provider or self.provider
        if active_provider not in ("ollama", "gemini"):
            raise ValueError(f"Unsupported provider: {active_provider!r}")

        system = _build_system_prompt()
        last_error: str | None = None

        for _attempt in range(self.max_retries + 1):
            prompt = _build_episode_prompt(premise, previous_error=last_error)
            try:
                raw_payload = self._call_provider(
                    provider=active_provider,
                    prompt=prompt,
                    system=system,
                    model=model,
                )
                return validate_episode(raw_payload)
            except (EpisodeValidationError, OllamaError, GeminiError, StoryDirectorError) as exc:
                last_error = str(exc)

        raise StoryDirectorError(
            f"Failed to generate a valid episode after {self.max_retries + 1} attempts: {last_error}"
        )


def get_gravity_episode_fixture() -> dict[str, Any]:
    """Deterministic fixture for 'Someone Uninstalled Gravity' with 2-4s cuts and GRAVITY 500% payoff."""
    return {
        "title": "Someone Uninstalled Gravity",
        "opening_hook": "Intern clicks one glowing cleanup button and physics immediately files for resignation.",
        "total_duration_sec": 28.0,
        "comedic_payoff": "Laggy finally panics late, slams snooze, and triggers GRAVITY 500%—flattening everyone to the floor.",
        "scenes": [
            {
                "scene_id": "scene_1_hook",
                "start_sec": 0.0,
                "end_sec": 4.0,
                "camera": {
                    "function": "character_closeup_shot",
                    "target_characters": ["Intern"],
                    "params": {"lens": 42.0},
                },
                "dialogue": [
                    {
                        "speaker": "Intern",
                        "text": "I cleared unused apps. What was Gravity Service?",
                        "start_sec": 0.3,
                        "end_sec": 3.95,
                    }
                ],
                "actions": [
                    {"character": "Intern", "action": "talk", "start_sec": 0.3, "end_sec": 3.95, "intensity": 1.1},
                    {"character": "Laggy", "action": "idle", "start_sec": 0.0, "end_sec": 4.0, "intensity": 0.7},
                ],
                "environment_effects": [
                    {
                        "effect": "gravity_panel_activate",
                        "start_sec": 0.8,
                        "end_sec": 1.8,
                        "target": "Gravity_Control_Panel",
                    },
                    {
                        "effect": "gravity_off",
                        "start_sec": 1.5,
                        "end_sec": 4.0,
                        "target": "Reality_Control_Room",
                    },
                ],
            },
            {
                "scene_id": "scene_2_liftoff",
                "start_sec": 4.0,
                "end_sec": 6.5,
                "camera": {
                    "function": "wide_establishing_shot",
                    "target_characters": ["Intern", "Fridge.exe", "Error404", "Laggy"],
                    "params": {"lens": 28.0},
                },
                "dialogue": [],
                "actions": [
                    {"character": "Intern", "action": "shock", "start_sec": 4.0, "end_sec": 6.4, "intensity": 1.4},
                    {"character": "Fridge.exe", "action": "shock", "start_sec": 4.2, "end_sec": 6.4, "intensity": 1.2},
                    {"character": "Error404", "action": "panic", "start_sec": 4.3, "end_sec": 6.4, "intensity": 1.1},
                ],
                "environment_effects": [
                    {
                        "effect": "gravity_off",
                        "start_sec": 4.0,
                        "end_sec": 6.5,
                        "target": "Reality_Control_Room",
                    },
                    {
                        "effect": "warning_flash",
                        "start_sec": 4.0,
                        "end_sec": 6.5,
                        "target": "Warning_Indicator_L",
                    },
                ],
            },
            {
                "scene_id": "scene_3_laggy_late",
                "start_sec": 6.5,
                "end_sec": 9.7,
                "camera": {
                    "function": "character_closeup_shot",
                    "target_characters": ["Laggy"],
                    "params": {"lens": 42.0},
                },
                "dialogue": [
                    {
                        "speaker": "Laggy",
                        "text": "Wait... am I floating?",
                        "start_sec": 6.5,
                        "end_sec": 9.5,
                    }
                ],
                "actions": [
                    {"character": "Laggy", "action": "shock", "start_sec": 6.5, "end_sec": 9.5, "intensity": 1.4},
                    {"character": "Intern", "action": "panic", "start_sec": 6.5, "end_sec": 9.6, "intensity": 1.3},
                ],
                "environment_effects": [
                    {
                        "effect": "gravity_off",
                        "start_sec": 6.5,
                        "end_sec": 9.7,
                        "target": "Reality_Control_Room",
                    },
                    {
                        "effect": "warning_bob",
                        "start_sec": 6.5,
                        "end_sec": 9.7,
                        "target": "Warning_Indicator_R",
                    },
                ],
            },
            {
                "scene_id": "scene_4_admin_chaos",
                "start_sec": 9.7,
                "end_sec": 14.0,
                "camera": {
                    "function": "two_character_dialogue_shot",
                    "target_characters": ["Fridge.exe", "Laggy"],
                    "params": {"lens": 36.0},
                },
                "dialogue": [
                    {
                        "speaker": "Fridge.exe",
                        "text": "Relax, I'm ADMIN. Watch me overclock the fan.",
                        "start_sec": 9.8,
                        "end_sec": 13.8,
                    }
                ],
                "actions": [
                    {"character": "Fridge.exe", "action": "talk", "start_sec": 9.8, "end_sec": 13.8, "intensity": 1.3},
                    {"character": "Laggy", "action": "idle", "start_sec": 9.8, "end_sec": 13.8, "intensity": 0.9},
                ],
                "environment_effects": [
                    {
                        "effect": "gravity_off",
                        "start_sec": 9.7,
                        "end_sec": 14.0,
                        "target": "Reality_Control_Room",
                    },
                    {
                        "effect": "lighting_alert",
                        "start_sec": 9.7,
                        "end_sec": 14.0,
                        "target": "Room_Purple_Rim",
                    },
                ],
            },
            {
                "scene_id": "scene_5_error404",
                "start_sec": 14.0,
                "end_sec": 18.0,
                "camera": {
                    "function": "character_closeup_shot",
                    "target_characters": ["Error404"],
                    "params": {"lens": 42.0},
                },
                "dialogue": [
                    {
                        "speaker": "Error404",
                        "text": "Error 404: floor not found.",
                        "start_sec": 14.2,
                        "end_sec": 17.8,
                    }
                ],
                "actions": [
                    {"character": "Error404", "action": "talk", "start_sec": 14.2, "end_sec": 17.8, "intensity": 1.2},
                    {"character": "Fridge.exe", "action": "jump", "start_sec": 14.2, "end_sec": 17.8, "intensity": 1.1},
                ],
                "environment_effects": [
                    {
                        "effect": "gravity_off",
                        "start_sec": 14.0,
                        "end_sec": 18.0,
                        "target": "Reality_Control_Room",
                    },
                    {
                        "effect": "screen_glitch",
                        "start_sec": 14.0,
                        "end_sec": 18.0,
                        "target": "Reality_OS_Screen",
                    },
                ],
            },
            {
                "scene_id": "scene_6_glitch_zoom",
                "start_sec": 18.0,
                "end_sec": 20.5,
                "camera": {
                    "function": "dramatic_zoom",
                    "target_characters": ["Error404"],
                    "params": {"start_lens": 30.0, "end_lens": 46.0},
                },
                "dialogue": [],
                "actions": [
                    {"character": "Error404", "action": "panic", "start_sec": 18.0, "end_sec": 20.4, "intensity": 1.5},
                    {"character": "Intern", "action": "panic", "start_sec": 18.0, "end_sec": 20.4, "intensity": 1.4},
                ],
                "environment_effects": [
                    {
                        "effect": "gravity_off",
                        "start_sec": 18.0,
                        "end_sec": 20.5,
                        "target": "Reality_Control_Room",
                    },
                    {
                        "effect": "warning_flash",
                        "start_sec": 18.0,
                        "end_sec": 20.5,
                        "target": "Warning_Indicator_L",
                    },
                ],
            },
            {
                "scene_id": "scene_7_laggy_snooze",
                "start_sec": 20.5,
                "end_sec": 24.7,
                "camera": {
                    "function": "character_closeup_shot",
                    "target_characters": ["Laggy"],
                    "params": {"lens": 42.0},
                },
                "dialogue": [
                    {
                        "speaker": "Laggy",
                        "text": "Oh no! Gravity is off! Snoozing now!",
                        "start_sec": 20.6,
                        "end_sec": 24.6,
                    }
                ],
                "actions": [
                    {"character": "Laggy", "action": "jump", "start_sec": 20.6, "end_sec": 24.6, "intensity": 1.5}
                ],
                "environment_effects": [
                    {
                        "effect": "gravity_off",
                        "start_sec": 20.5,
                        "end_sec": 24.7,
                        "target": "Reality_Control_Room",
                    }
                ],
            },
            {
                "scene_id": "scene_8_500_impact",
                "start_sec": 24.7,
                "end_sec": 28.0,
                "camera": {
                    "function": "camera_shake",
                    "target_characters": ["Intern", "Fridge.exe", "Error404", "Laggy"],
                    "params": {"lens": 28.0, "intensity": 0.09},
                },
                "dialogue": [
                    {
                        "speaker": "Fridge.exe",
                        "text": "Why are we stuck to the floor?!",
                        "start_sec": 25.3,
                        "end_sec": 27.8,
                    }
                ],
                "actions": [
                    {"character": "Fridge.exe", "action": "shock", "start_sec": 25.3, "end_sec": 27.8, "intensity": 1.6},
                    {"character": "Intern", "action": "shock", "start_sec": 25.0, "end_sec": 27.8, "intensity": 1.5},
                    {"character": "Error404", "action": "shock", "start_sec": 25.0, "end_sec": 27.8, "intensity": 1.4},
                ],
                "environment_effects": [
                    {
                        "effect": "gravity_500",
                        "start_sec": 24.7,
                        "end_sec": 28.0,
                        "target": "Reality_Control_Room",
                    }
                ],
            },
        ],
    }
