"""Mocked unit tests for src/research/query_planner.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm.gemini_client import GeminiError, GeminiResult, GeminiTokenUsage  # noqa: E402
from src.research.query_planner import MAX_PLANNED_QUERIES, QueryPlanner  # noqa: E402


class TestQueryPlanner(unittest.TestCase):
    def test_valid_planning_records_principles_usage_and_limits(self) -> None:
        mock_gemini = MagicMock()
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.6-flash",
            content="{}",
            usage=GeminiTokenUsage(prompt_tokens=60, completion_tokens=40, total_tokens=100),
            duration_seconds=0.45,
            parsed_json={
                "scenario_assumptions": ["Earth's solid crust stops rotating instantaneously"],
                "scientific_principles": [
                    "Conservation of angular momentum",
                    "Equatorial rotational velocity",
                    "Centrifugal force",
                ],
                "required_evidence": ["Earth equatorial speed ~1,670 km/h"],
                "knowledge_gaps": ["No physical mechanism can stop Earth instantaneously"],
                "queries": [
                    "Earth rotational velocity equator",
                    "atmospheric momentum inertia",
                    "Earth rotational velocity equator",  # duplicate
                    "centrifugal force Earth gravity",
                    "conservation of angular momentum Earth",
                    "extra query beyond limit",
                ],
            },
        )

        planner = QueryPlanner(gemini_client=mock_gemini)
        plan = planner.plan("What if Earth stopped spinning?")

        self.assertFalse(plan["used_fallback"])
        self.assertEqual(plan["model"], "gemini-3.6-flash")
        self.assertEqual(plan["token_usage"]["total_tokens"], 100)
        self.assertEqual(plan["duration_seconds"], 0.45)
        self.assertLessEqual(len(plan["queries"]), MAX_PLANNED_QUERIES)
        self.assertEqual(
            plan["queries"],
            [
                "Earth rotational velocity equator",
                "atmospheric momentum inertia",
                "centrifugal force Earth gravity",
                "conservation of angular momentum Earth",
            ],
        )
        self.assertEqual(len(plan["scenario_assumptions"]), 1)
        self.assertEqual(len(plan["scientific_principles"]), 3)
        self.assertEqual(len(plan["required_evidence"]), 1)
        self.assertEqual(len(plan["knowledge_gaps"]), 1)

    def test_malformed_or_empty_queries_falls_back_deterministically(self) -> None:
        mock_gemini = MagicMock()
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.6-flash",
            content="{}",
            usage=GeminiTokenUsage(20, 5, 25),
            duration_seconds=0.2,
            parsed_json={"queries": ["", "  "]},
        )

        planner = QueryPlanner(gemini_client=mock_gemini)
        plan = planner.plan("What if Earth stopped rotating?")

        self.assertTrue(plan["used_fallback"])
        self.assertEqual(plan["model"], "gemini-3.6-flash")
        self.assertEqual(plan["token_usage"]["total_tokens"], 25)
        self.assertGreaterEqual(len(plan["queries"]), 1)
        self.assertLessEqual(len(plan["queries"]), MAX_PLANNED_QUERIES)

    def test_gemini_unavailable_triggers_deterministic_fallback(self) -> None:
        mock_gemini = MagicMock()
        mock_gemini.generate_json.side_effect = GeminiError("503 service unavailable")

        planner = QueryPlanner(gemini_client=mock_gemini, max_queries=3)
        plan = planner.plan("What if the Sun suddenly disappeared?")

        self.assertTrue(plan["used_fallback"])
        self.assertEqual(len(plan["queries"]), 3)
        self.assertIn("503 service unavailable", plan["error"])
        self.assertTrue(any("Sun" in q for q in plan["queries"]))

    def test_empty_topic_raises_value_error(self) -> None:
        planner = QueryPlanner(gemini_client=MagicMock())
        with self.assertRaises(ValueError):
            planner.plan("   ")

    def test_covers_uncovered_required_evidence_within_four_query_limit(self) -> None:
        mock_gemini = MagicMock()
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.6-flash",
            content="{}",
            usage=GeminiTokenUsage(20, 20, 40),
            duration_seconds=0.3,
            parsed_json={
                "scenario_assumptions": ["Magnetic field vanishes"],
                "scientific_principles": ["Solar wind deflection"],
                "required_evidence": [
                    "Solar wind atmospheric stripping",
                    "Cosmic radiation shielding",
                ],
                "knowledge_gaps": ["Exact stripping timescale"],
                "queries": ["magnetosphere solar wind"],
            },
        )
        planner = QueryPlanner(gemini_client=mock_gemini, max_queries=4)
        plan = planner.plan("What if Earth lost its magnetic field?")
        self.assertLessEqual(len(plan["queries"]), 4)
        joined = " ".join(plan["queries"]).lower()
        self.assertIn("cosmic", joined)

    def test_limits_essential_evidence_separates_optional_and_excludes_fictional_mechanisms(self) -> None:
        mock_gemini = MagicMock()
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.6-flash",
            content="{}",
            usage=GeminiTokenUsage(40, 30, 70),
            duration_seconds=0.35,
            parsed_json={
                "scenario_assumptions": ["Earth's solid crust stops rotating for 5 seconds"],
                "scientific_principles": ["Inertia", "Equatorial rotational velocity"],
                "required_evidence": [
                    "Empirical evidence of instantaneous planetary halt",
                    "Earth equatorial rotational speed",
                    "Numerical fluid simulation of global boundary shear",
                    "Atmospheric inertia and wind shear",
                    "Centrifugal effect at the equator",
                    "Long-term tectonic rebound stress",
                ],
                "optional_evidence": ["Ocean tidal sloshing"],
                "knowledge_gaps": [],
                "queries": [
                    "Earth rotation speed equator",
                    "atmosphere inertia wind",
                ],
            },
        )

        planner = QueryPlanner(gemini_client=mock_gemini, max_queries=4)
        plan = planner.plan("What if Earth stopped rotating for 5 seconds?")

        self.assertLessEqual(len(plan["required_evidence"]), 2)
        self.assertEqual(
            plan["required_evidence"],
            [
                "Earth equatorial rotational speed",
                "Atmospheric inertia and wind shear",
            ],
        )
        self.assertIn("Centrifugal effect at the equator", plan["optional_evidence"])
        self.assertIn("Ocean tidal sloshing", plan["optional_evidence"])
        self.assertIn(
            "Numerical fluid simulation of global boundary shear",
            plan["optional_evidence"],
        )
        self.assertIn("Long-term tectonic rebound stress", plan["optional_evidence"])
        self.assertTrue(
            any("Fictional premise excluded" in g for g in plan["knowledge_gaps"])
        )
        self.assertLessEqual(len(plan["queries"]), MAX_PLANNED_QUERIES)

    def test_reconciles_contradictory_scenario_assumptions(self) -> None:
        mock_gemini = MagicMock()
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.6-flash",
            content="{}",
            usage=GeminiTokenUsage(30, 20, 50),
            duration_seconds=0.25,
            parsed_json={
                "scenario_assumptions": [
                    "An external intervention instantaneously stops Earth's solid crust",
                    "No external force acts on Earth during the halt",
                    "The atmosphere continues moving due to inertia",
                ],
                "scientific_principles": ["Inertia"],
                "required_evidence": ["Earth equatorial rotational speed"],
                "knowledge_gaps": [],
                "queries": ["Earth rotation speed"],
            },
        )

        planner = QueryPlanner(gemini_client=mock_gemini)
        plan = planner.plan("What if Earth stopped rotating?")

        self.assertEqual(len(plan["scenario_assumptions"]), 2)
        self.assertNotIn(
            "No external force acts on Earth during the halt",
            plan["scenario_assumptions"],
        )
        self.assertTrue(
            any("Removed contradictory scenario assumption" in g for g in plan["knowledge_gaps"])
        )

    def test_sanitizes_speculative_queries_and_covers_all_required_evidence_within_budget(self) -> None:
        mock_gemini = MagicMock()
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.5-flash-lite",
            content="{}",
            usage=GeminiTokenUsage(257, 241, 498),
            duration_seconds=1.0,
            parsed_json={
                "scenario_assumptions": ["Surface gravity instantaneously doubles to 2g"],
                "scientific_principles": ["Universal gravitation", "Hydrostatic pressure"],
                "required_evidence": [
                    "Gravitational force on structural loads and materials",
                    "Hydrostatic pressure in human blood circulation",
                ],
                "knowledge_gaps": ["No physical mechanism can double Earth mass"],
                "queries": [
                    "effects of doubled gravity on structures",
                    "gravity structural load mechanics",
                    "compressive strength building materials",
                    "material stress gravitational weight",
                ],
            },
        )

        planner = QueryPlanner(gemini_client=mock_gemini, max_queries=4)
        plan = planner.plan("What if Earth's gravity suddenly doubled?")

        self.assertLessEqual(len(plan["queries"]), MAX_PLANNED_QUERIES)
        joined = " ".join(plan["queries"]).lower()
        self.assertNotIn("effects of doubled", joined)
        self.assertIn("hydrostatic", joined)
        self.assertIn("circulation", joined)

    def test_caps_essential_evidence_at_two_and_demotes_supplementary_comparisons_for_45s_short(self) -> None:
        mock_gemini = MagicMock()
        mock_gemini.generate_json.return_value = GeminiResult(
            model="gemini-3.6-flash",
            content="{}",
            usage=GeminiTokenUsage(45, 35, 80),
            duration_seconds=0.3,
            parsed_json={
                "scenario_assumptions": ["Surface gravity doubles instantaneously"],
                "scientific_principles": ["Universal gravitation", "Hydrostatic pressure"],
                "required_evidence": [
                    "Numerical comparison of animal bone thickness across species",
                    "Hydrostatic pressure in fluid columns under gravity",
                    "Surface gravitational acceleration and weight",
                    "Case study of centrifuge tolerance in pilots",
                ],
                "optional_evidence": ["Atmospheric scale height variation"],
                "knowledge_gaps": ["No physical mechanism can double Earth mass"],
                "queries": ["hydrostatic pressure gravity", "surface gravity weight"],
            },
        )

        planner = QueryPlanner(gemini_client=mock_gemini, max_queries=4)
        plan = planner.plan("What if Earth's gravity suddenly doubled?")

        self.assertEqual(len(plan["required_evidence"]), 2)
        self.assertEqual(
            plan["required_evidence"],
            [
                "Hydrostatic pressure in fluid columns under gravity",
                "Surface gravitational acceleration and weight",
            ],
        )
        self.assertIn(
            "Numerical comparison of animal bone thickness across species",
            plan["optional_evidence"],
        )
        self.assertIn(
            "Case study of centrifuge tolerance in pilots",
            plan["optional_evidence"],
        )


if __name__ == "__main__":
    unittest.main()
