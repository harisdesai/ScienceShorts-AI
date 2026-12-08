"""Mocked unit tests for src/scripts/enhanced_generator.py."""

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
from src.scripts.enhanced_generator import (  # noqa: E402
    ApprovalRequiredError,
    EnhancedScriptError,
    EnhancedScriptGenerator,
    InsufficientEvidenceError,
)
from src.scripts.generator import DEFAULT_VISUAL_STYLE, ScriptValidationError  # noqa: E402


def _approved_verification_report() -> dict:
    return {
        "topic": "What if Earth stopped rotating for 5 seconds?",
        "status": "verified_pending_human_approval",
        "verified": True,
        "missing_essential_evidence": [],
        "claims": [
            {
                "fact_id": "F1",
                "original_claim": "At the equator, Earth spins eastward at about 465 meters per second.",
                "classification": "established_fact",
                "verification_status": "supported",
                "source_ids": ["wikipedia:201"],
                "supporting_quotes": [
                    "At the equator, Earth rotates eastward at about 465 meters per second."
                ],
                "conditions_or_limitations": "Applies at the equator.",
                "verified": True,
            },
            {
                "fact_id": "F2",
                "original_claim": "Unanchored objects and air would keep moving eastward at supersonic speed.",
                "classification": "hypothetical_inference",
                "verification_status": "supported",
                "source_ids": ["wikipedia:201", "openalex:W77"],
                "supporting_quotes": [
                    "The atmosphere rotates with the planet due to friction and inertia."
                ],
                "conditions_or_limitations": "Assumes solid Earth stops instantaneously.",
                "verified": True,
            },
        ],
    }


def _valid_raw_script() -> dict:
    style = DEFAULT_VISUAL_STYLE
    return {
        "title": "If Earth Stopped Spinning for 5 Seconds",
        "description": "What inertia would do to Earth's surface and atmosphere in five seconds.",
        "hashtags": ["#ScienceShorts", "#Physics", "#Earth", "#Space"],
        "scenes": [
            {
                "narration": "Right now, Earth spins eastward at 465 meters per second at the equator beneath your feet.",
                "image_prompt": f"Glowing Earth rotating rapidly in dark space seen from orbit, {style}",
                "fact_ids": ["F1"],
            },
            {
                "narration": "If the solid planet halted for five seconds, the atmosphere would not stop moving with it.",
                "image_prompt": f"Dramatic cross section of Earth crust and rushing blue atmosphere, {style}",
                "fact_ids": ["F2"],
            },
            {
                "narration": "Inertia would keep unanchored oceans and air surging eastward across continents at terrifying speed.",
                "image_prompt": f"Massive supersonic wind currents sweeping across coastal cities from above, {style}",
                "fact_ids": ["F2"],
            },
            {
                "narration": "Near the equator, those relative winds would roar past 465 meters per second, faster than sound.",
                "image_prompt": f"Shockwave ripples tearing across tropical ocean and clouds at dusk, {style}",
                "fact_ids": ["F1", "F2"],
            },
            {
                "narration": "Even during five brief seconds, extreme shear winds would batter everything resting on the ground.",
                "image_prompt": f"Swirling global storm fronts seen from low Earth orbit at sunrise, {style}",
                "fact_ids": ["F2"],
            },
            {
                "narration": "You never feel that 465 meter per second race because the ground and air move together.",
                "image_prompt": f"Calm sunlit blue Earth spinning smoothly in deep space, {style}",
                "fact_ids": ["F1"],
            },
        ],
    }


class TestEnhancedScriptGenerator(unittest.TestCase):
    def test_successful_generation_preserves_traceability_and_review_workflow(self) -> None:
        mock_gemini = MagicMock()
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.6-flash",
            content="{}",
            usage=GeminiTokenUsage(prompt_tokens=300, completion_tokens=220, total_tokens=520),
            duration_seconds=1.4,
            parsed_json=_valid_raw_script(),
        )
        mock_ollama = MagicMock()

        with tempfile.TemporaryDirectory() as tmp:
            gen = EnhancedScriptGenerator(
                gemini_client=mock_gemini,
                ollama_client=mock_ollama,
                output_dir=Path(tmp) / "scripts",
            )
            script, validation, saved_path = gen.generate(
                _approved_verification_report(),
                save=True,
            )

            self.assertIsNotNone(saved_path)
            self.assertTrue(saved_path.exists())
            self.assertEqual(script["review"]["status"], "pending_review")
            self.assertEqual(validation["scene_count"], 6)
            self.assertEqual(script["verified_facts"][0]["fact_id"], "F1")
            self.assertEqual(script["verified_facts"][0]["source_ids"], ["wikipedia:201"])
            self.assertEqual(script["generation_metadata"]["engine"], "gemini")
            self.assertEqual(script["generation_metadata"]["model"], "gemini-3.6-flash")
            self.assertEqual(script["generation_metadata"]["token_usage"]["total_tokens"], 520)
            self.assertFalse(script["generation_metadata"]["fallback_used"])
            mock_ollama.generate_json.assert_not_called()

            saved_data = json.loads(saved_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_data["generation_metadata"]["engine"], "gemini")

    def test_blocks_generation_when_essential_evidence_missing_and_never_calls_fallback(self) -> None:
        mock_gemini = MagicMock()
        mock_ollama = MagicMock()
        report = _approved_verification_report()
        report["status"] = "insufficient_evidence"
        report["missing_essential_evidence"] = ["centrifugal gravity effect"]

        gen = EnhancedScriptGenerator(gemini_client=mock_gemini, ollama_client=mock_ollama)
        with self.assertRaises(InsufficientEvidenceError):
            gen.generate(report, save=False)

        mock_gemini.generate_json.assert_not_called()
        mock_ollama.generate_json.assert_not_called()

    def test_blocks_generation_when_human_approval_absent(self) -> None:
        mock_gemini = MagicMock()
        mock_ollama = MagicMock()
        report = _approved_verification_report()
        report["verified"] = False
        for claim in report["claims"]:
            claim["verified"] = False

        gen = EnhancedScriptGenerator(gemini_client=mock_gemini, ollama_client=mock_ollama)
        with self.assertRaises(ApprovalRequiredError):
            gen.generate(report, save=False)

        mock_gemini.generate_json.assert_not_called()
        mock_ollama.generate_json.assert_not_called()

    def test_rejects_invalid_fact_references(self) -> None:
        bad_raw = _valid_raw_script()
        bad_raw["scenes"][0]["fact_ids"] = ["F99"]

        mock_gemini = MagicMock()
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.6-flash",
            content="{}",
            usage=GeminiTokenUsage(100, 100, 200),
            duration_seconds=0.8,
            parsed_json=bad_raw,
        )

        gen = EnhancedScriptGenerator(
            gemini_client=mock_gemini,
            allow_ollama_fallback=False,
        )
        with self.assertRaises(ScriptValidationError):
            gen.generate(_approved_verification_report(), save=False)

    def test_rejects_malformed_or_generic_intro_response(self) -> None:
        generic_raw = _valid_raw_script()
        generic_raw["scenes"][0]["narration"] = (
            "In this video we explore how Earth spins at 465 meters per second."
        )

        mock_gemini = MagicMock()
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.6-flash",
            content="{}",
            usage=GeminiTokenUsage(100, 100, 200),
            duration_seconds=0.8,
            parsed_json=generic_raw,
        )

        gen = EnhancedScriptGenerator(
            gemini_client=mock_gemini,
            allow_ollama_fallback=False,
        )
        with self.assertRaises(ScriptValidationError):
            gen.generate(_approved_verification_report(), save=False)

        # Malformed non-object parsed_json
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.6-flash",
            content="not json",
            usage=GeminiTokenUsage(10, 0, 10),
            duration_seconds=0.2,
            parsed_json=None,
        )
        with self.assertRaises(ScriptValidationError):
            gen.generate(_approved_verification_report(), save=False)

    def test_falls_back_to_ollama_with_same_evidence_and_validation(self) -> None:
        mock_gemini = MagicMock()
        mock_gemini.generate_json.side_effect = GeminiError("503 service unavailable")

        mock_ollama = MagicMock()
        mock_ollama.default_model = "qwen2.5:7b"
        mock_ollama.generate_json.return_value = _valid_raw_script()

        gen = EnhancedScriptGenerator(
            gemini_client=mock_gemini,
            ollama_client=mock_ollama,
            allow_ollama_fallback=True,
        )
        script, validation, _ = gen.generate(_approved_verification_report(), save=False)

        self.assertEqual(validation["scene_count"], 6)
        self.assertEqual(script["generation_metadata"]["engine"], "ollama")
        self.assertEqual(script["generation_metadata"]["model"], "qwen2.5:7b")
        self.assertTrue(script["generation_metadata"]["fallback_used"])
        self.assertIn("503", script["generation_metadata"]["fallback_reason"])

        # Ollama fallback must also fail if validation fails.
        bad_raw = _valid_raw_script()
        bad_raw["scenes"][0]["fact_ids"] = ["UNKNOWN"]
        mock_ollama.generate_json.return_value = bad_raw
        with self.assertRaises(EnhancedScriptError):
            gen.generate(_approved_verification_report(), save=False)

    def test_rejects_partially_supported_claim_unless_corrected_version_approved(self) -> None:
        mock_gemini = MagicMock()
        mock_ollama = MagicMock()

        report = {
            "topic": "What if Earth stopped rotating for 5 seconds?",
            "status": "verified_pending_human_approval",
            "verified": True,
            "missing_essential_evidence": [],
            "claims": [
                {
                    "fact_id": "F1",
                    "original_claim": "Earth spins at 900 m/s.",
                    "corrected_claim": "At the equator, Earth spins eastward at about 465 meters per second.",
                    "corrected_claim_verified": False,
                    "classification": "established_fact",
                    "verification_status": "partially_supported",
                    "source_ids": ["wikipedia:201"],
                    "supporting_quotes": [
                        "At the equator, Earth rotates eastward at about 465 meters per second."
                    ],
                    "verified": True,
                }
            ],
        }

        gen = EnhancedScriptGenerator(gemini_client=mock_gemini, ollama_client=mock_ollama)
        with self.assertRaises(ApprovalRequiredError):
            gen.generate(report, human_approved=True, save=False)

        mock_gemini.generate_json.assert_not_called()
        mock_ollama.generate_json.assert_not_called()

        # Once corrected_claim_verified=True, the corrected claim is accepted.
        report["claims"][0]["corrected_claim_verified"] = True
        raw_f1_only = _valid_raw_script()
        for scene in raw_f1_only["scenes"]:
            scene["fact_ids"] = ["F1"]
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.6-flash",
            content="{}",
            usage=GeminiTokenUsage(120, 90, 210),
            duration_seconds=0.9,
            parsed_json=raw_f1_only,
        )
        script, validation, _ = gen.generate(report, human_approved=True, save=False)
        self.assertEqual(validation["scene_count"], 6)
        self.assertEqual(
            script["verified_facts"][0]["text"],
            "At the equator, Earth spins eastward at about 465 meters per second.",
        )

    def test_supported_claim_with_approved_revision_uses_corrected_text_and_preserves_provenance(self) -> None:
        mock_gemini = MagicMock()
        raw_f1_only = _valid_raw_script()
        for scene in raw_f1_only["scenes"]:
            scene["fact_ids"] = ["F1"]
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.6-flash",
            content="{}",
            usage=GeminiTokenUsage(120, 90, 210),
            duration_seconds=0.8,
            parsed_json=raw_f1_only,
        )
        mock_ollama = MagicMock()

        report = {
            "topic": "What if Earth stopped rotating for 5 seconds?",
            "status": "verified_pending_human_approval",
            "verified": True,
            "human_approved": True,
            "missing_essential_evidence": [],
            "claims": [
                {
                    "fact_id": "F1",
                    "original_claim": "Earth spins eastward at 465 m/s.",
                    "corrected_claim": "At the equator, Earth spins eastward at about 465 m/s relative to its axis.",
                    "corrected_claim_verified": True,
                    "classification": "established_fact",
                    "verification_status": "supported",
                    "source_ids": ["wikipedia:201"],
                    "supporting_quotes": [
                        "At the equator, Earth rotates eastward at about 465 meters per second."
                    ],
                    "conditions_or_limitations": "Applies at the equator.",
                    "human_approval": {
                        "decision": "approved_as_revised",
                        "limitations": "Assumes standard equatorial radius.",
                    },
                    "verified": True,
                }
            ],
        }

        gen = EnhancedScriptGenerator(gemini_client=mock_gemini, ollama_client=mock_ollama)
        script, _, _ = gen.generate(report, save=False)

        fact = script["verified_facts"][0]
        self.assertEqual(
            fact["text"],
            "At the equator, Earth spins eastward at about 465 m/s relative to its axis.",
        )
        self.assertEqual(fact["original_claim"], "Earth spins eastward at 465 m/s.")
        self.assertEqual(fact["verification_status"], "supported")
        self.assertEqual(fact["source_ids"], ["wikipedia:201"])
        self.assertIn("Applies at the equator.", fact["conditions_or_limitations"])
        self.assertIn("Assumes standard equatorial radius.", fact["conditions_or_limitations"])

    def test_revision_without_explicit_approval_is_rejected_without_fallback_to_original(self) -> None:
        mock_gemini = MagicMock()
        mock_ollama = MagicMock()
        report = _approved_verification_report()
        report["claims"] = [
            {
                "fact_id": "F1",
                "original_claim": "Earth spins at 465 m/s.",
                "corrected_claim": "At the equator, Earth spins at 465 m/s.",
                "corrected_claim_verified": False,
                "classification": "established_fact",
                "verification_status": "supported",
                "source_ids": ["wikipedia:201"],
                "supporting_quotes": ["At the equator, Earth rotates eastward at about 465 meters per second."],
                "human_approval": {"decision": "approved_as_revised"},
                "verified": True,
            }
        ]

        gen = EnhancedScriptGenerator(gemini_client=mock_gemini, ollama_client=mock_ollama)
        with self.assertRaises(ApprovalRequiredError):
            gen.generate(report, save=False)

        mock_gemini.generate_json.assert_not_called()
        mock_ollama.generate_json.assert_not_called()

    def test_approved_revision_with_missing_corrected_text_is_rejected(self) -> None:
        mock_gemini = MagicMock()
        mock_ollama = MagicMock()
        report = _approved_verification_report()
        report["claims"] = [
            {
                "fact_id": "F1",
                "original_claim": "Earth spins at 465 m/s.",
                "corrected_claim": "",
                "corrected_claim_verified": True,
                "classification": "established_fact",
                "verification_status": "supported",
                "source_ids": ["wikipedia:201"],
                "supporting_quotes": ["At the equator, Earth rotates eastward at about 465 meters per second."],
                "verified": True,
            }
        ]

        gen = EnhancedScriptGenerator(gemini_client=mock_gemini, ollama_client=mock_ollama)
        with self.assertRaises(ApprovalRequiredError):
            gen.generate(report, save=False)

        mock_gemini.generate_json.assert_not_called()
        mock_ollama.generate_json.assert_not_called()

    def test_excluded_claim_is_omitted_and_blocked_when_explicitly_requested(self) -> None:
        mock_gemini = MagicMock()
        raw_f1_only = _valid_raw_script()
        for scene in raw_f1_only["scenes"]:
            scene["fact_ids"] = ["F1"]
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.6-flash",
            content="{}",
            usage=GeminiTokenUsage(100, 80, 180),
            duration_seconds=0.7,
            parsed_json=raw_f1_only,
        )
        mock_ollama = MagicMock()

        report = _approved_verification_report()
        report["human_review"] = {"excluded_fact_ids": ["F2"]}
        report["claims"][1]["verified"] = False
        report["claims"][1]["human_approval"] = {"decision": "excluded_as_irrelevant"}

        gen = EnhancedScriptGenerator(gemini_client=mock_gemini, ollama_client=mock_ollama)
        script, _, _ = gen.generate(report, save=False)
        self.assertEqual([f["fact_id"] for f in script["verified_facts"]], ["F1"])

        with self.assertRaises(InsufficientEvidenceError):
            gen.generate(report, approved_fact_ids=["F1", "F2"], save=False)

    def test_rejects_definition_based_hooks_and_passes_identical_instructions_to_fallback(self) -> None:
        definition_hooks = (
            "Sound intensity is defined as the power carried by sound waves per unit area.",
            "Acoustic waves are types of mechanical waves that propagate through matter.",
            "Gravity refers to the attraction between objects that have mass.",
        )

        for bad_hook in definition_hooks:
            bad_raw = _valid_raw_script()
            bad_raw["scenes"][0]["narration"] = bad_hook
            mock_gemini = MagicMock()
            mock_gemini.generate_json.return_value = GeminiResult(
                model="gemini-3.6-flash",
                content="{}",
                usage=GeminiTokenUsage(100, 80, 180),
                duration_seconds=0.6,
                parsed_json=bad_raw,
            )
            gen = EnhancedScriptGenerator(
                gemini_client=mock_gemini,
                allow_ollama_fallback=False,
            )
            with self.assertRaises(ScriptValidationError):
                gen.generate(_approved_verification_report(), save=False)

        # Verify Gemini and Ollama fallback receive the same conversational/limitations instructions.
        mock_gemini = MagicMock()
        mock_gemini.generate_json.side_effect = GeminiError("503 unavailable")
        mock_ollama = MagicMock()
        mock_ollama.default_model = "qwen2.5:7b"
        mock_ollama.generate_json.return_value = _valid_raw_script()

        gen = EnhancedScriptGenerator(
            gemini_client=mock_gemini,
            ollama_client=mock_ollama,
            allow_ollama_fallback=True,
        )
        gen.generate(_approved_verification_report(), save=False)

        gemini_prompt = mock_gemini.generate_json.call_args.kwargs["prompt"]
        ollama_prompt = mock_ollama.generate_json.call_args.kwargs["prompt"]
        gemini_system = mock_gemini.generate_json.call_args.kwargs["system"]
        ollama_system = mock_ollama.generate_json.call_args.kwargs["system"]

        self.assertEqual(gemini_system, ollama_system)
        self.assertIn("Applies at the equator.", gemini_prompt)
        self.assertIn("Applies at the equator.", ollama_prompt)
        self.assertIn("NOT a textbook definition", gemini_prompt)
        self.assertIn("NOT a textbook definition", ollama_prompt)


if __name__ == "__main__":
    unittest.main()
