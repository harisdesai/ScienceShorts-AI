"""Mocked unit tests for src/research/orchestrator.py."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.research.models import ResearchClientError, ResearchSource  # noqa: E402
from src.research.orchestrator import (  # noqa: E402
    ResearchOrchestrator,
    compute_relevance_score,
    deduplicate_sources,
)


def _src(
    source_id: str,
    title: str,
    *,
    url: str = "",
    doi: str = "",
    excerpt: str = "",
    source_type: str = "openalex",
    content_kind: str = "abstract",
    cited_by_count: int | None = None,
) -> ResearchSource:
    return ResearchSource(
        source_id=source_id,
        title=title,
        url=url or f"https://example.org/{source_id}",
        publisher="Test Journal" if source_type == "openalex" else "Wikipedia",
        excerpt=excerpt,
        publication_date="2025-01-01",
        retrieved_at="2026-12-08T00:00:00+00:00",
        source_type=source_type,
        content_kind=content_kind if excerpt else "metadata_only",
        doi=doi,
        cited_by_count=cited_by_count,
    )


class TestResearchOrchestrator(unittest.TestCase):
    def test_deduplication_by_doi_url_and_source_id_prefers_excerpt(self) -> None:
        meta_only = _src(
            "oa:1",
            "Atmosphere Loss",
            url="https://example.org/paper/",
            doi="https://doi.org/10.1000/ABC",
            excerpt="",
        )
        with_abstract = _src(
            "oa:2",
            "Atmosphere Loss",
            url="https://example.org/paper",
            doi="10.1000/abc",
            excerpt="Atmospheric pressure maintains liquid water.",
        )
        same_id = _src(
            "oa:2",
            "Atmosphere Loss Duplicate",
            url="https://other.org/paper",
            excerpt="Duplicate",
        )
        deduped = deduplicate_sources([meta_only, with_abstract, same_id])
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0].excerpt, "Atmospheric pressure maintains liquid water.")

    def test_aggregation_ranking_separation_and_partial_provider_failure(self) -> None:
        wiki = MagicMock()
        wiki.search.side_effect = ResearchClientError("Wikipedia 503")

        oa = MagicMock()
        oa.search.return_value = [
            _src(
                "oa:meta",
                "Unrelated Metadata",
                excerpt="",
                content_kind="metadata_only",
            ),
            _src(
                "oa:low",
                "Planetary Science",
                excerpt="General planetary overview.",
                cited_by_count=5,
            ),
            _src(
                "oa:high",
                "Neutron Star Density and Gravity",
                excerpt="Neutron stars pack massive gravity into tiny radii.",
                cited_by_count=20,
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            orch = ResearchOrchestrator(
                wikipedia_client=wiki,
                openalex_client=oa,
                output_dir=Path(tmp) / "research",
                max_queries=2,
                max_sources=5,
            )
            report = orch.research(
                "Neutron star gravity",
                queries=["neutron star density", "extra ignored", "ignored 2"],
            )

            # Query count bounded to max_queries=2
            self.assertEqual(len(report["queries"]), 2)
            # Partial failure recorded without aborting
            self.assertEqual(len(report["provider_errors"]), 2)
            self.assertEqual(report["provider_errors"][0]["provider"], "wikipedia")

            # Evidence candidates separated from metadata_only and ranked highest first
            ev = report["evidence_candidates"]
            self.assertEqual(len(ev), 2)
            self.assertEqual(ev[0]["source_id"], "oa:high")
            self.assertFalse(ev[0]["verified"])
            self.assertEqual(len(report["metadata_only_sources"]), 1)
            self.assertEqual(report["metadata_only_sources"][0]["source_id"], "oa:meta")

            # Report saved atomically on disk
            report_path = Path(report["report_path"])
            self.assertTrue(report_path.exists())
            saved = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["total_sources"], 3)

    def test_cache_hit_and_expiration(self) -> None:
        wiki = MagicMock()
        wiki.search.return_value = [
            _src(
                "wikipedia:1",
                "Solar Wind",
                source_type="wikipedia",
                content_kind="excerpt",
                excerpt="Solar wind is a stream of charged particles.",
            )
        ]
        oa = MagicMock()
        oa.search.return_value = []

        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "research"
            orch = ResearchOrchestrator(
                wikipedia_client=wiki,
                openalex_client=oa,
                output_dir=res_dir,
                cache_ttl_seconds=60.0,
            )
            r1 = orch.research("Solar wind")
            self.assertFalse(r1["from_cache"])
            self.assertEqual(wiki.search.call_count, 1)

            r2 = orch.research("Solar wind")
            self.assertTrue(r2["from_cache"])
            self.assertEqual(wiki.search.call_count, 1)

            # Expire cache file mtime
            cache_file = next((res_dir / "cache").glob("*.json"))
            old_ts = time.time() - 120.0
            os.utime(cache_file, (old_ts, old_ts))

            r3 = orch.research("Solar wind")
            self.assertFalse(r3["from_cache"])
            self.assertEqual(wiki.search.call_count, 2)

    def test_relevance_score_empty_keywords(self) -> None:
        s = _src("oa:1", "Title", excerpt="Body")
        self.assertEqual(compute_relevance_score(s, set()), 0.0)

    def test_balances_wikipedia_and_openalex_and_ranks_by_required_evidence(self) -> None:
        wiki = MagicMock()
        wiki.search.return_value = [
            _src(
                "wikipedia:1",
                "Boiling Point and Pressure",
                source_type="wikipedia",
                content_kind="excerpt",
                excerpt="Lower pressure reduces boiling point of water.",
            )
        ]
        oa = MagicMock()
        oa.search.return_value = [
            _src(
                f"oa:{i}",
                f"Specialized Paper {i}",
                excerpt="Narrow specialized finding.",
                cited_by_count=100 + i,
            )
            for i in range(5)
        ]

        with tempfile.TemporaryDirectory() as tmp:
            orch = ResearchOrchestrator(
                wikipedia_client=wiki,
                openalex_client=oa,
                output_dir=Path(tmp) / "research",
                max_sources=4,
            )
            report = orch.research(
                "Vacuum boiling",
                required_evidence=["boiling point of water at low pressure"],
            )
            ev = report["evidence_candidates"]
            self.assertEqual(len(ev), 4)
            types_present = {item["source_type"] for item in ev}
            self.assertEqual(types_present, {"wikipedia", "openalex"})
            self.assertEqual(ev[0]["source_id"], "wikipedia:1")

    def test_requirement_aware_allocation_prevents_monopolization_and_skips_irrelevant_matches(self) -> None:
        wiki = MagicMock()
        wiki.search.return_value = [
            _src("wikipedia:atm1", "Scale height", excerpt="Atmospheric scale height and gravity formula."),
            _src("wikipedia:atm2", "Atmosphere of Earth", excerpt="Atmospheric pressure and gravity near surface."),
            _src("wikipedia:atm3", "Atmospheric wave", excerpt="Atmospheric gravity waves in air."),
            _src("wikipedia:bio1", "Human musculoskeletal system", source_type="wikipedia", excerpt="Musculoskeletal load and cardiovascular circulation under gravity."),
        ]
        oa = MagicMock()
        oa.search.return_value = [
            _src("oa:atm4", "Atmospheric pressure and gravity", source_type="openalex", excerpt="Atmospheric pressure depends on gravity.", cited_by_count=500),
            _src("oa:bio2", "Human Locomotion under Altered Gravity", source_type="openalex", excerpt="Biomechanical and musculoskeletal locomotion under altered gravity.", cited_by_count=20),
        ]

        req_bio = "Gravitational load on human musculoskeletal and cardiovascular systems"
        req_atm = "Atmospheric pressure increase due to surface gravity"
        req_uncovered = "Quantum chromodynamics quark confinement"

        with tempfile.TemporaryDirectory() as tmp:
            orch = ResearchOrchestrator(
                wikipedia_client=wiki,
                openalex_client=oa,
                output_dir=Path(tmp) / "research",
                max_sources=4,
            )
            report = orch.research(
                "Altered surface gravity",
                queries=["gravity atmosphere", "gravity locomotion"],
                required_evidence=[req_atm, req_bio, req_uncovered],
            )

        selected_ids = [s["source_id"] for s in report["evidence_candidates"]]
        self.assertEqual(len(selected_ids), 4)
        self.assertEqual(len(set(selected_ids)), 4)
        self.assertTrue(any(sid in selected_ids for sid in ("wikipedia:bio1", "oa:bio2")))
        self.assertEqual(report["requirements_without_relevant_sources"], [req_uncovered])
        self.assertEqual(report["selected_sources_by_requirement"][req_uncovered], [])
        self.assertTrue(report["selected_sources_by_requirement"][req_bio])

    def test_preserves_per_query_candidates_against_single_subtopic_dominance(self) -> None:
        wiki = MagicMock()
        oa = MagicMock()

        # Query 1 returns 1 bio source; Query 2 returns 5 atmospheric sources with high global overlap.
        def _wiki_search(q: str, **kwargs):
            if "musculoskeletal" in q:
                return [_src("wikipedia:bio_q1", "Human musculoskeletal system", excerpt="Bone density and muscle mass respond to load.")]
            return [
                _src(f"wikipedia:atm_{i}", f"Atmosphere topic {i}", excerpt="Atmospheric pressure and gravity in air.")
                for i in range(4)
            ]

        wiki.search.side_effect = _wiki_search
        oa.search.return_value = [
            _src("oa:atm_oa", "Atmospheric pressure and gravity", source_type="openalex", excerpt="Atmospheric pressure and gravity.", cited_by_count=200)
        ]

        with tempfile.TemporaryDirectory() as tmp:
            orch = ResearchOrchestrator(
                wikipedia_client=wiki,
                openalex_client=oa,
                output_dir=Path(tmp) / "research",
                max_sources=4,
            )
            report = orch.research(
                "Altered gravity",
                queries=["musculoskeletal bone", "atmospheric pressure gravity"],
                required_evidence=["Atmospheric pressure increase"],
            )

        selected_ids = [s["source_id"] for s in report["evidence_candidates"]]
        self.assertIn("wikipedia:bio_q1", selected_ids)


if __name__ == "__main__":
    unittest.main()
