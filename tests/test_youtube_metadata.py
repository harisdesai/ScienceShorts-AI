"""Unit tests for YouTube Shorts metadata generation, validation, and fallback."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm.gemini_client import GeminiError, GeminiResult, GeminiTokenUsage  # noqa: E402
from src.llm.ollama_client import OllamaError  # noqa: E402
from src.youtube import (  # noqa: E402
    YouTubeMetadataError,
    edit_youtube_metadata,
    generate_youtube_metadata,
    validate_youtube_metadata,
)


def _write_script(root: Path, *, approved: bool = True) -> Path:
    path = root / "approved_script.json"
    payload = {
        "title": "What If Earth Stopped Spinning?",
        "hook": "What if Earth suddenly stopped spinning for five seconds?",
        "verified_facts": [
            {"fact_id": "F1", "text": "Earth rotates at about 1,670 km/h at the equator."},
            {"fact_id": "F2", "text": "The atmosphere carries angular momentum with the planet."},
        ],
        "scenes": [
            {
                "scene_id": 1,
                "narration": "What if Earth stopped spinning? Everything at the equator moves at 1,670 kilometers per hour.",
            },
            {
                "scene_id": 2,
                "narration": "Even a brief pause would unleash supersonic winds across the planet.",
            },
        ],
        "hashtags": ["#Science", "#Earth"],
        "review": {"status": "approved" if approved else "pending_review"},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


class TestYouTubeMetadata(unittest.TestCase):
    def test_requires_approved_script_and_never_modifies_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            unapproved = _write_script(Path(tmp), approved=False)
            with self.assertRaises(YouTubeMetadataError):
                generate_youtube_metadata(unapproved, ollama_client=MagicMock())

    def test_generates_metadata_with_attributions_and_hypothetical_distinction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script_path = _write_script(Path(tmp), approved=True)
            original_text = script_path.read_text(encoding="utf-8")

            mock_ollama = MagicMock()
            mock_ollama.generate_json.return_value = {
                "title": "What If Earth Stopped Spinning for 5 Seconds?",
                "description": "A look at Earth's equatorial speed and momentum.",
                "tags": ["earth", "physics", "earth", "rotation"],
                "hashtags": ["Physics", "#Astronomy", "#Physics"],
            }
            attributions = [
                {
                    "shot_id": 1,
                    "credit": "NASA / Earth Observatory",
                    "license": "Public Domain",
                    "source_url": "https://images.nasa.gov/details/1",
                }
            ]

            meta = generate_youtube_metadata(
                script_path,
                attributions=attributions,
                ollama_client=mock_ollama,
            )

            self.assertFalse(meta.used_fallback)
            self.assertLessEqual(len(meta.title), 70)
            self.assertIn("#Shorts", meta.hashtags)
            self.assertIn("NASA / Earth Observatory", meta.description)
            self.assertIn("Public Domain", meta.description)
            self.assertIn("hypothetical", meta.description.lower())
            self.assertEqual(meta.tags, ("earth", "physics", "rotation", "Shorts", "Astronomy"))
            self.assertEqual(script_path.read_text(encoding="utf-8"), original_text)

    def test_deterministic_fallback_on_ollama_error_or_invalid_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script_path = _write_script(Path(tmp), approved=True)
            mock_ollama = MagicMock()
            mock_ollama.generate_json.side_effect = OllamaError("connection refused")

            meta = generate_youtube_metadata(
                script_path,
                attributions=[{"credit": "ESA", "license": "CC BY 4.0"}],
                ollama_client=mock_ollama,
            )
            self.assertTrue(meta.used_fallback)
            self.assertLessEqual(len(meta.title), 70)
            self.assertIn("#Shorts", meta.hashtags)
            self.assertIn("ESA", meta.description)
            self.assertIn("Verified Science Facts", meta.description)

            # Empty/invalid JSON fields also fall back cleanly
            mock_ollama.generate_json.side_effect = None
            mock_ollama.generate_json.return_value = {"title": "", "description": ""}
            meta2 = generate_youtube_metadata(script_path, ollama_client=mock_ollama)
            self.assertTrue(meta2.used_fallback)

    def test_manual_editing_and_youtube_limit_validation(self) -> None:
        base = validate_youtube_metadata(
            title="Initial Title",
            description="Initial description",
            tags=["science", "space"],
            hashtags=["#Shorts", "#Science"],
        )
        edited = edit_youtube_metadata(
            base,
            title="Updated Curiosity Title",
            tags=["physics", "space"],
        )
        self.assertEqual(edited.title, "Updated Curiosity Title")
        self.assertEqual(edited.tags, ("physics", "space"))

        with self.assertRaises(YouTubeMetadataError):
            edit_youtube_metadata(base, title="x" * 101)
        with self.assertRaises(YouTubeMetadataError):
            edit_youtube_metadata(base, description="x" * 5001)
        with self.assertRaises(YouTubeMetadataError):
            edit_youtube_metadata(base, title="   ")

    def test_gemini_metadata_success_preserves_attributions_and_skips_ollama(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script_path = _write_script(Path(tmp), approved=True)
            mock_gemini = MagicMock()
            mock_gemini.generate_json.return_value = GeminiResult(
                model="gemini-3.6-flash",
                content="{}",
                usage=GeminiTokenUsage(prompt_tokens=150, completion_tokens=60, total_tokens=210),
                duration_seconds=0.72,
                parsed_json={
                    "title": "What If Earth Stopped Spinning for 5 Seconds?",
                    "description": "Exploring inertia and equatorial speed in a 5-second thought experiment.",
                    "tags": ["earth", "inertia", "physics"],
                    "hashtags": ["#Physics", "#Astronomy"],
                },
            )
            mock_ollama = MagicMock()
            attributions = [
                {
                    "credit": "NASA / Earth Observatory",
                    "license": "Public Domain",
                    "source_url": "https://images.nasa.gov/details/1",
                }
            ]

            meta = generate_youtube_metadata(
                script_path,
                attributions=attributions,
                ollama_client=mock_ollama,
                gemini_client=mock_gemini,
            )

            mock_gemini.generate_json.assert_called_once()
            mock_ollama.generate_json.assert_not_called()
            self.assertFalse(meta.used_fallback)
            self.assertEqual(meta.engine, "gemini")
            self.assertEqual(meta.model, "gemini-3.6-flash")
            self.assertEqual(meta.token_usage["total_tokens"], 210)
            self.assertEqual(meta.duration_seconds, 0.72)
            self.assertIn("NASA / Earth Observatory", meta.description)
            self.assertIn("Public Domain", meta.description)
            self.assertIn("https://images.nasa.gov/details/1", meta.description)
            self.assertIn("hypothetical", meta.description.lower())

            as_dict = meta.to_dict()
            self.assertEqual(as_dict["generation_metadata"]["engine"], "gemini")
            edited = edit_youtube_metadata(meta, title="Edited Curiosity Title")
            self.assertEqual(edited.engine, "gemini")
            self.assertEqual(edited.model, "gemini-3.6-flash")

    def test_gemini_fallback_chain_to_ollama_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script_path = _write_script(Path(tmp), approved=True)

            # Gemini malformed response -> falls back to Ollama
            mock_gemini = MagicMock()
            mock_gemini.generate_json.return_value = GeminiResult(
                model="gemini-3.6-flash",
                content="{}",
                usage=GeminiTokenUsage(20, 5, 25),
                duration_seconds=0.2,
                parsed_json={"title": "", "description": ""},
            )
            mock_ollama = MagicMock()
            mock_ollama.model = "qwen2.5:3b"
            mock_ollama.generate_json.return_value = {
                "title": "What If Earth Stopped Spinning?",
                "description": "How inertia would keep the atmosphere moving.",
                "tags": ["earth", "physics"],
                "hashtags": ["#Physics"],
            }

            meta = generate_youtube_metadata(
                script_path,
                attributions=[{"credit": "ESA", "license": "CC BY 4.0"}],
                ollama_client=mock_ollama,
                gemini_client=mock_gemini,
            )
            self.assertTrue(meta.used_fallback)
            self.assertEqual(meta.engine, "ollama")
            self.assertIn("gemini:", meta.fallback_reason)
            self.assertIn("ESA", meta.description)

            # Gemini API error + Ollama error -> deterministic fallback
            mock_gemini.generate_json.side_effect = GeminiError("503 unavailable")
            mock_ollama.generate_json.side_effect = OllamaError("connection refused")
            det = generate_youtube_metadata(
                script_path,
                attributions=[{"credit": "ESA", "license": "CC BY 4.0"}],
                ollama_client=mock_ollama,
                gemini_client=mock_gemini,
            )
            self.assertTrue(det.used_fallback)
            self.assertEqual(det.engine, "deterministic")
            self.assertIn("gemini:", det.fallback_reason)
            self.assertIn("ollama:", det.fallback_reason)
            self.assertIn("ESA", det.description)

    def test_unapproved_script_blocks_gemini_and_ollama(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            unapproved = _write_script(Path(tmp), approved=False)
            mock_gemini = MagicMock()
            mock_ollama = MagicMock()
            with self.assertRaises(YouTubeMetadataError):
                generate_youtube_metadata(
                    unapproved,
                    ollama_client=mock_ollama,
                    gemini_client=mock_gemini,
                )
            mock_gemini.generate_json.assert_not_called()
            mock_ollama.generate_json.assert_not_called()


if __name__ == "__main__":
    unittest.main()
