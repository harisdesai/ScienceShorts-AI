"""Offline unit tests for Glitchverse episode_schema and story_director."""

from __future__ import annotations

import copy
import unittest
from unittest.mock import MagicMock

from src.entertainment.episode_schema import (
    EpisodeValidationError,
    episode_to_dict,
    validate_episode,
)
from src.entertainment.story_director import (
    StoryDirector,
    StoryDirectorError,
    get_gravity_episode_fixture,
)
from src.llm.gemini_client import GeminiResult, GeminiTokenUsage


class TestStoryDirector(unittest.TestCase):
    def test_gravity_episode_fixture_is_valid_and_on_beat(self) -> None:
        raw = get_gravity_episode_fixture()
        episode = validate_episode(raw)

        self.assertEqual(episode.title, "Someone Uninstalled Gravity")
        self.assertGreaterEqual(episode.total_duration_sec, 20.0)
        self.assertLessEqual(episode.total_duration_sec, 40.0)
        self.assertEqual(len(episode.scenes), 8)

        gravity_off_start = next(
            eff.start_sec
            for eff in episode.scenes[0].environment_effects
            if eff.effect == "gravity_off"
        )
        laggy_reaction_start = next(
            line.start_sec
            for line in episode.scenes[2].dialogue
            if line.speaker == "Laggy"
        )
        self.assertAlmostEqual(laggy_reaction_start - gravity_off_start, 5.0)
        self.assertEqual(episode_to_dict(episode)["title"], "Someone Uninstalled Gravity")

    def test_story_director_prefers_ollama_by_default(self) -> None:
        mock_ollama = MagicMock()
        mock_ollama.generate_json.return_value = get_gravity_episode_fixture()

        director = StoryDirector(ollama_client=mock_ollama)
        episode = director.direct_episode("Someone Uninstalled Gravity")

        self.assertEqual(director.provider, "ollama")
        self.assertEqual(episode.title, "Someone Uninstalled Gravity")
        mock_ollama.generate_json.assert_called_once()

    def test_story_director_supports_optional_gemini(self) -> None:
        mock_gemini = MagicMock()
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.6-flash",
            content="{}",
            usage=GeminiTokenUsage(),
            duration_seconds=0.1,
            parsed_json=get_gravity_episode_fixture(),
        )

        director = StoryDirector(provider="gemini", gemini_client=mock_gemini)
        episode = director.direct_episode("Someone Uninstalled Gravity")

        self.assertEqual(episode.title, "Someone Uninstalled Gravity")
        mock_gemini.generate_json.assert_called_once()

    def test_story_director_bounded_retries_recovers_from_invalid_draft(self) -> None:
        bad_payload = copy.deepcopy(get_gravity_episode_fixture())
        bad_payload["scenes"][0]["actions"][0]["action"] = "backflip_forever"

        mock_ollama = MagicMock()
        mock_ollama.generate_json.side_effect = [bad_payload, get_gravity_episode_fixture()]

        director = StoryDirector(ollama_client=mock_ollama, max_retries=2)
        episode = director.direct_episode("Someone Uninstalled Gravity")

        self.assertEqual(episode.title, "Someone Uninstalled Gravity")
        self.assertEqual(mock_ollama.generate_json.call_count, 2)
        retry_prompt = mock_ollama.generate_json.call_args_list[1].args[0]
        self.assertIn("unsupported action", retry_prompt)

    def test_story_director_raises_after_bounded_retries_exhausted(self) -> None:
        bad_payload = copy.deepcopy(get_gravity_episode_fixture())
        bad_payload["total_duration_sec"] = 99.0

        mock_ollama = MagicMock()
        mock_ollama.generate_json.return_value = bad_payload

        director = StoryDirector(ollama_client=mock_ollama, max_retries=1)
        with self.assertRaisesRegex(StoryDirectorError, "after 2 attempts"):
            director.direct_episode("Someone Uninstalled Gravity")

        self.assertEqual(mock_ollama.generate_json.call_count, 2)

    def test_validation_rejects_unsupported_and_unsafe_instructions(self) -> None:
        cases = [
            (lambda d: d["scenes"][0]["actions"][0].update({"character": "Bob"}), "unknown character"),
            (lambda d: d["scenes"][0]["actions"][0].update({"action": "fly"}), "unsupported action"),
            (lambda d: d["scenes"][0]["camera"].update({"function": "drone_orbit"}), "unsupported camera"),
            (
                lambda d: d["scenes"][0]["environment_effects"][0].update({"effect": "nuke_room"}),
                "unsupported environment effect",
            ),
            (
                lambda d: d["scenes"][0]["dialogue"][0].update({"text": "import os; os.system('calc')"}),
                "Unsafe code-like",
            ),
            (
                lambda d: d["scenes"][0]["dialogue"][0].update({"text": "In a world where gravity fails..."}),
                "Generic narration",
            ),
        ]
        for mutator, expected_msg in cases:
            with self.subTest(expected_msg=expected_msg):
                payload = copy.deepcopy(get_gravity_episode_fixture())
                mutator(payload)
                with self.assertRaisesRegex(EpisodeValidationError, expected_msg):
                    validate_episode(payload)

    def test_validation_rejects_conflicting_character_actions(self) -> None:
        payload = copy.deepcopy(get_gravity_episode_fixture())
        payload["scenes"][0]["actions"].append(
            {"character": "Intern", "action": "panic", "start_sec": 2.0, "end_sec": 3.5, "intensity": 1.0}
        )

        with self.assertRaisesRegex(EpisodeValidationError, "conflicting overlapping actions"):
            validate_episode(payload)

    def test_validation_rejects_repetitive_dialogue_and_bad_duration(self) -> None:
        payload = copy.deepcopy(get_gravity_episode_fixture())
        # Scene 1 has 1 dialogue line; Scene 2 has none; Scene 3 has Laggy
        payload["scenes"][2]["dialogue"][0]["text"] = payload["scenes"][0]["dialogue"][0]["text"]

        with self.assertRaisesRegex(EpisodeValidationError, "Repetitive dialogue"):
            validate_episode(payload)

        short_dialogue = copy.deepcopy(get_gravity_episode_fixture())
        short_dialogue["scenes"][0]["dialogue"][0]["end_sec"] = 0.8
        with self.assertRaisesRegex(EpisodeValidationError, "shorter than"):
            validate_episode(short_dialogue)


if __name__ == "__main__":
    unittest.main()
