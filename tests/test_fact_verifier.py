"""Mocked unit tests for src/research/fact_verifier.py."""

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
from src.research.fact_verifier import FactVerificationError, FactVerifier  # noqa: E402


def _research_report() -> dict:
    return {
        "topic": "What if Earth stopped rotating for 5 seconds?",
        "evidence_candidates": [
            {
                "source_id": "wikipedia:201",
                "title": "Earth's rotation",
                "content_kind": "excerpt",
                "excerpt": (
                    "At the equator, Earth rotates eastward at about 465 meters per second. "
                    "The atmosphere rotates with the planet due to friction and inertia."
                ),
            },
            {
                "source_id": "openalex:W77",
                "title": "Atmospheric Angular Momentum",
                "content_kind": "abstract",
                "excerpt": (
                    "Sudden changes in surface boundary velocity generate extreme shear winds "
                    "in numerical fluid simulations."
                ),
            },
        ],
    }


def _evidence_report() -> dict:
    return {
        "topic": "What if Earth stopped rotating for 5 seconds?",
        "facts": [
            {
                "fact_id": "F1",
                "claim": "Earth's equator rotates eastward at roughly 465 m/s.",
                "source_ids": ["wikipedia:201"],
                "supporting_quotes": [
                    "At the equator, Earth rotates eastward at about 465 meters per second."
                ],
                "classification": "established_fact",
                "conditions_or_limitations": "Applies at the equator.",
                "verified": False,
            },
            {
                "fact_id": "F2",
                "claim": "Sudden velocity changes produce extreme shear winds in fluid simulations.",
                "source_ids": ["openalex:W77"],
                "supporting_quotes": [
                    "Sudden changes in surface boundary velocity generate extreme shear winds"
                ],
                "classification": "research_finding",
                "conditions_or_limitations": "Based on numerical simulations.",
                "verified": False,
            },
            {
                "fact_id": "F3",
                "claim": "Unanchored objects at the equator would continue moving eastward at 900 m/s.",
                "source_ids": ["wikipedia:201"],
                "supporting_quotes": [
                    "At the equator, Earth rotates eastward at about 465 meters per second."
                ],
                "classification": "hypothetical_inference",
                "conditions_or_limitations": "Assumes instantaneous halt of solid Earth.",
                "verified": False,
            },
            {
                "fact_id": "F4",
                "claim": "The atmosphere never moves with the planet.",
                "source_ids": ["wikipedia:201"],
                "supporting_quotes": [
                    "The atmosphere rotates with the planet due to friction and inertia."
                ],
                "classification": "established_fact",
                "conditions_or_limitations": "",
                "verified": False,
            },
        ],
    }


class TestFactVerifier(unittest.TestCase):
    def test_verifies_all_classifications_preserves_provenance_and_never_auto_approves(self) -> None:
        mock_gemini = MagicMock()
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.6-flash",
            content="{}",
            usage=GeminiTokenUsage(prompt_tokens=200, completion_tokens=120, total_tokens=320),
            duration_seconds=1.1,
            parsed_json={
                "assessments": [
                    {
                        "fact_id": "F1",
                        "verification_status": "supported",
                        "quotation_support": "Exact match in wikipedia:201.",
                        "scientific_accuracy": "Accurate.",
                        "relevance": "Directly relevant.",
                        "logical_consistency": "Consistent.",
                        "numerical_accuracy": "465 m/s matches excerpt.",
                        "limitations_check": "Equatorial caveat preserved.",
                        "unsupported_causal_claim": False,
                        "unjustified_numerical_claim": False,
                        "assumption_consistent": True,
                        "corrected_claim": "",
                        "reasoning_summary": "Directly supported by equatorial rotation speed.",
                    },
                    {
                        "fact_id": "F2",
                        "verification_status": "partially_supported",
                        "quotation_support": "Matches simulation abstract.",
                        "scientific_accuracy": "Accurate within simulation scope.",
                        "relevance": "Relevant to atmospheric response.",
                        "logical_consistency": "Consistent.",
                        "numerical_accuracy": "No unsupported numbers.",
                        "limitations_check": "Simulation caveat noted.",
                        "unsupported_causal_claim": False,
                        "unjustified_numerical_claim": False,
                        "assumption_consistent": True,
                        "corrected_claim": "Surface boundary velocity changes generate extreme shear winds in simulations.",
                        "reasoning_summary": "Supported as a simulation finding.",
                    },
                    {
                        "fact_id": "F3",
                        "verification_status": "unsupported",
                        "quotation_support": "Quote states 465 m/s, not 900 m/s.",
                        "scientific_accuracy": "Numerical error.",
                        "relevance": "Relevant.",
                        "logical_consistency": "Contradicts inertial speed.",
                        "numerical_accuracy": "900 m/s is unjustified.",
                        "limitations_check": "Assumption noted.",
                        "unsupported_causal_claim": False,
                        "unjustified_numerical_claim": True,
                        "assumption_consistent": False,
                        "corrected_claim": "Unanchored objects at the equator would retain roughly 465 m/s eastward speed.",
                        "reasoning_summary": "900 m/s is unsupported by the 465 m/s source excerpt.",
                    },
                    {
                        "fact_id": "F4",
                        "verification_status": "contradictory",
                        "quotation_support": "Excerpt explicitly states the opposite.",
                        "scientific_accuracy": "False.",
                        "relevance": "Relevant.",
                        "logical_consistency": "Contradicts source.",
                        "numerical_accuracy": "N/A",
                        "limitations_check": "None.",
                        "unsupported_causal_claim": False,
                        "unjustified_numerical_claim": False,
                        "assumption_consistent": True,
                        "corrected_claim": "The atmosphere rotates with the planet due to friction and inertia.",
                        "reasoning_summary": "Directly contradicted by wikipedia:201.",
                    },
                ],
                "covered_required_evidence": ["equatorial rotational speed"],
                "missing_essential_evidence": [],
            },
        )

        with tempfile.TemporaryDirectory() as tmp:
            verifier = FactVerifier(gemini_client=mock_gemini, output_dir=Path(tmp) / "research")
            out = verifier.verify(
                _evidence_report(),
                _research_report(),
                required_evidence=["equatorial rotational speed"],
                scenario_assumptions=["Solid Earth stops rotating instantaneously for 5 seconds."],
                save=True,
            )

            self.assertEqual(out["status"], "verified_pending_human_approval")
            self.assertFalse(out["verified"])
            self.assertTrue(out["human_approval_required"])
            self.assertEqual(out["model"], "gemini-3.6-flash")
            self.assertEqual(out["token_usage"]["total_tokens"], 320)
            self.assertEqual(out["duration_seconds"], 1.1)
            self.assertEqual(out["summary"]["supported"], 1)
            self.assertEqual(out["summary"]["partially_supported"], 1)
            self.assertEqual(out["summary"]["unsupported"], 1)
            self.assertEqual(out["summary"]["contradictory"], 1)
            self.assertEqual(len(out["established_facts"]), 2)
            self.assertEqual(len(out["research_findings"]), 1)
            self.assertEqual(len(out["hypothetical_inferences"]), 1)
            self.assertTrue(all(c["verified"] is False for c in out["claims"]))
            self.assertEqual(out["claims"][0]["source_ids"], ["wikipedia:201"])
            self.assertEqual(
                out["claims"][0]["original_claim"],
                "Earth's equator rotates eastward at roughly 465 m/s.",
            )
            self.assertTrue(Path(out["report_path"]).exists())
            saved = json.loads(Path(out["report_path"]).read_text(encoding="utf-8"))
            self.assertFalse(saved["verified"])

    def test_downgrades_unsupported_causal_or_numerical_and_quote_mismatch(self) -> None:
        mock_gemini = MagicMock()
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.6-flash",
            content="{}",
            usage=GeminiTokenUsage(50, 30, 80),
            duration_seconds=0.5,
            parsed_json={
                "assessments": [
                    {
                        "fact_id": "F1",
                        "verification_status": "supported",
                        "unsupported_causal_claim": True,
                        "unjustified_numerical_claim": False,
                        "assumption_consistent": True,
                        "reasoning_summary": "Causal leap not backed by excerpt.",
                    },
                    {
                        "fact_id": "F2",
                        "verification_status": "supported",
                        "unsupported_causal_claim": False,
                        "unjustified_numerical_claim": False,
                        "assumption_consistent": True,
                        "reasoning_summary": "Looks fine to LLM.",
                    },
                ],
                "covered_required_evidence": [],
                "missing_essential_evidence": ["centrifugal gravity change"],
            },
        )
        evidence = {
            "topic": "Earth rotation halt",
            "facts": [
                {
                    "fact_id": "F1",
                    "claim": "Rotation causes earthquakes.",
                    "source_ids": ["wikipedia:201"],
                    "supporting_quotes": [
                        "At the equator, Earth rotates eastward at about 465 meters per second."
                    ],
                    "classification": "established_fact",
                },
                {
                    "fact_id": "F2",
                    "claim": "Fabricated quote claim.",
                    "source_ids": ["wikipedia:201"],
                    "supporting_quotes": ["This quote does not exist anywhere in the source."],
                    "classification": "established_fact",
                },
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            verifier = FactVerifier(gemini_client=mock_gemini, output_dir=Path(tmp) / "research")
            out = verifier.verify(
                evidence,
                _research_report(),
                required_evidence=["centrifugal gravity change"],
                save=False,
            )

        self.assertEqual(out["claims"][0]["verification_status"], "partially_supported")
        self.assertEqual(out["claims"][1]["verification_status"], "unsupported")
        self.assertEqual(out["status"], "insufficient_evidence")
        self.assertEqual(out["missing_essential_evidence"], ["centrifugal gravity change"])

    def test_handles_gemini_failure_safely_and_raises_when_requested(self) -> None:
        mock_gemini = MagicMock()
        mock_gemini.generate_json.side_effect = GeminiError("503 unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            verifier = FactVerifier(gemini_client=mock_gemini, output_dir=Path(tmp) / "research")
            out = verifier.verify(_evidence_report(), _research_report(), save=False)
            self.assertEqual(out["status"], "insufficient_evidence")
            self.assertFalse(out["verified"])
            self.assertTrue(all(c["verified"] is False for c in out["claims"]))
            self.assertTrue(all(c["verification_status"] == "unsupported" for c in out["claims"]))
            self.assertIn("Insufficient evidence", out["error"])

            with self.assertRaises(FactVerificationError):
                verifier.verify(
                    _evidence_report(),
                    _research_report(),
                    save=False,
                    raise_on_error=True,
                )

    def test_empty_facts_returns_insufficient_evidence_without_gemini_call(self) -> None:
        mock_gemini = MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            verifier = FactVerifier(gemini_client=mock_gemini, output_dir=Path(tmp) / "research")
            out = verifier.verify(
                {"topic": "Test", "facts": []},
                _research_report(),
                required_evidence=["core principle"],
                save=False,
            )

        mock_gemini.generate_json.assert_not_called()
        self.assertEqual(out["status"], "insufficient_evidence")
        self.assertFalse(out["verified"])
        self.assertEqual(out["missing_essential_evidence"], ["core principle"])

    def test_required_evidence_partitioned_exactly_once_and_unclassified_defaults_missing(self) -> None:
        mock_gemini = MagicMock()
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.6-flash",
            content="{}",
            usage=GeminiTokenUsage(40, 25, 65),
            duration_seconds=0.4,
            parsed_json={
                "assessments": [
                    {
                        "fact_id": "F1",
                        "verification_status": "supported",
                        "reasoning_summary": "Supported.",
                    }
                ],
                # "req A" is covered, "req B" is in BOTH (conflict -> missing),
                # "req C" is omitted (unclassified -> missing), "invented" is ignored.
                "covered_required_evidence": ["req A", "req A", "req B", "invented"],
                "missing_essential_evidence": ["req B", "invented"],
            },
        )
        evidence = {
            "topic": "Earth rotation halt",
            "facts": [_evidence_report()["facts"][0]],
        }
        with tempfile.TemporaryDirectory() as tmp:
            verifier = FactVerifier(gemini_client=mock_gemini, output_dir=Path(tmp) / "research")
            out = verifier.verify(
                evidence,
                _research_report(),
                required_evidence=["req A", "req B", "req C", "req A"],
                save=False,
            )

        self.assertEqual(out["required_evidence"], ["req A", "req B", "req C"])
        self.assertEqual(out["covered_required_evidence"], ["req A"])
        self.assertEqual(out["missing_essential_evidence"], ["req B", "req C"])
        self.assertEqual(out["status"], "insufficient_evidence")

    def test_hypothetical_closed_system_assumption_violation_and_partial_claims_stay_unverified(self) -> None:
        mock_gemini = MagicMock()
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.6-flash",
            content="{}",
            usage=GeminiTokenUsage(60, 40, 100),
            duration_seconds=0.6,
            parsed_json={
                "assessments": [
                    {
                        "fact_id": "F1",
                        "verification_status": "partially_supported",
                        "corrected_claim": "At the equator, Earth rotates eastward at roughly 465 m/s.",
                        "reasoning_summary": "Minor wording adjustment supported by excerpt.",
                    },
                    {
                        "fact_id": "F3",
                        "verification_status": "supported",
                        "assumption_consistent": False,
                        "corrected_claim": "External intervention alters solid-Earth angular momentum while un-intervened atmosphere retains inertia.",
                        "reasoning_summary": "Treats externally halted planet as closed conserved system.",
                    },
                ],
                "covered_required_evidence": ["equatorial speed"],
                "missing_essential_evidence": [],
            },
        )
        evidence = {
            "topic": "What if Earth stopped rotating for 5 seconds?",
            "facts": [
                _evidence_report()["facts"][0],
                _evidence_report()["facts"][2],
            ],
        }
        assumptions = ["An external intervention instantaneously halts solid-Earth rotation."]
        req_ev = ["equatorial speed"]

        with tempfile.TemporaryDirectory() as tmp:
            verifier = FactVerifier(gemini_client=mock_gemini, output_dir=Path(tmp) / "research")
            out = verifier.verify(
                evidence,
                _research_report(),
                required_evidence=req_ev,
                scenario_assumptions=assumptions,
                save=True,
            )
            saved = json.loads(Path(out["report_path"]).read_text(encoding="utf-8"))

        # Only partially_supported claims exist -> cannot be verified_pending_human_approval.
        self.assertEqual(out["status"], "insufficient_evidence")
        self.assertFalse(out["verified"])
        self.assertEqual(out["claims"][0]["verification_status"], "partially_supported")
        self.assertEqual(out["claims"][1]["verification_status"], "partially_supported")
        self.assertFalse(out["claims"][1]["checks"]["assumption_consistent"])
        self.assertTrue(all(c["verified"] is False for c in out["claims"]))
        self.assertTrue(all(c["corrected_claim_verified"] is False for c in out["claims"]))
        self.assertEqual(saved["scenario_assumptions"], assumptions)
        self.assertEqual(saved["required_evidence"], req_ev)


if __name__ == "__main__":
    unittest.main()
