"""Focused regression tests for script generation repetition, truncation, and retries."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm.ollama_client import OllamaClient, OllamaResponseError  # noqa: E402
from src.scripts.generator import (  # noqa: E402
    DEFAULT_VISUAL_STYLE,
    LLM_SCRIPT_SCHEMA,
    ScriptGenerator,
    ScriptValidationError,
    _has_excessive_repetition,
)


def _valid_raw_script() -> dict:
    return {
        "title": "What If Jupiter Disappeared?",
        "description": "Exploring Jupiter's gravitational shield.",
        "hashtags": ["#Shorts", "#Science", "#Space", "#Astronomy"],
        "scenes": [
            {
                "narration": f"Jupiter's massive gravity shapes asteroid orbits in our solar system during scene {i} of this science explainer.",
                "fact_ids": ["F1"],
                "image_prompt": f"{DEFAULT_VISUAL_STYLE}, gas giant Jupiter orbiting distant sun with glowing asteroid belt scene {i}",
            }
            for i in range(1, 7)
        ],
    }


class TestScriptGeneratorAndOllamaClient(unittest.TestCase):
    def test_ollama_client_rejects_truncated_response_and_truncates_error_raw(self) -> None:
        client = OllamaClient()
        long_raw = '{"title": "' + ("looping phrase " * 80)

        with patch.object(
            client,
            "_request",
            return_value={"response": long_raw, "done_reason": "length"},
        ):
            with self.assertRaises(OllamaResponseError) as ctx:
                client.generate_json("prompt", LLM_SCRIPT_SCHEMA)
        msg = str(ctx.exception)
        self.assertIn("truncated", msg.lower())
        # Raw payload embedded in error is truncated to <= 300 chars
        self.assertLess(len(msg), 420)

        with patch.object(
            client,
            "_request",
            return_value={"response": long_raw, "done_reason": "stop"},
        ):
            with self.assertRaises(OllamaResponseError) as ctx2:
                client.generate_json("prompt", LLM_SCRIPT_SCHEMA)
        self.assertLess(len(str(ctx2.exception)), 450)

    def test_repetition_detector_and_retry_up_to_twice_with_options(self) -> None:
        self.assertTrue(
            _has_excessive_repetition(
                "glowing dust ring glowing dust ring glowing dust ring glowing dust ring"
            )
        )
        self.assertFalse(
            _has_excessive_repetition(
                "cinematic dark space scene of Saturn rings backlit by a distant sun"
            )
        )

        repetitive_raw = _valid_raw_script()
        repetitive_raw["scenes"][0]["image_prompt"] = (
            f"{DEFAULT_VISUAL_STYLE}, swirling cosmic dust swirling cosmic dust swirling cosmic dust swirling cosmic dust"
        )
        valid_raw = _valid_raw_script()

        mock_client = MagicMock()
        mock_client.generate_json.side_effect = [
            OllamaResponseError("Model output truncated"),
            repetitive_raw,
            valid_raw,
        ]

        with tempfile.TemporaryDirectory() as tmp:
            gen = ScriptGenerator(
                client=mock_client,
                model="qwen2.5:3b",
                output_dir=Path(tmp) / "scripts",
            )
            with patch("src.scripts.generator.gc.collect") as mock_gc:
                script, validation, saved_path = gen.generate(
                    "Jupiter",
                    ["Jupiter's gravity deflects many comets and asteroids."],
                    save=True,
                )

            self.assertEqual(mock_client.generate_json.call_count, 3)
            self.assertEqual(mock_gc.call_count, 3)
            self.assertIsNotNone(saved_path)
            self.assertTrue(saved_path.exists())
            self.assertEqual(len(script["scenes"]), 6)
            self.assertGreater(validation["total_words"], 0)

            first_call_kwargs = mock_client.generate_json.call_args_list[0].kwargs
            self.assertEqual(first_call_kwargs["schema"], LLM_SCRIPT_SCHEMA)
            self.assertEqual(
                first_call_kwargs["options"],
                {
                    "temperature": 0.4,
                    "repeat_penalty": 1.2,
                    "repeat_last_n": 128,
                    "num_predict": 1200,
                },
            )
            third_prompt = mock_client.generate_json.call_args_list[2].kwargs["prompt"]
            self.assertIn("stricter rules", third_prompt)

    def test_exhausting_two_retries_raises_validation_error(self) -> None:
        bad_raw = _valid_raw_script()
        bad_raw["scenes"][0]["image_prompt"] = (
            f"{DEFAULT_VISUAL_STYLE}, repeated phrase here repeated phrase here repeated phrase here"
        )
        mock_client = MagicMock()
        mock_client.generate_json.return_value = bad_raw

        gen = ScriptGenerator(client=mock_client, model="qwen2.5:3b")
        with self.assertRaises(ScriptValidationError):
            gen.generate(
                "Jupiter",
                ["Jupiter's gravity deflects many comets and asteroids."],
                save=False,
            )
        self.assertEqual(mock_client.generate_json.call_count, 3)


if __name__ == "__main__":
    unittest.main()
