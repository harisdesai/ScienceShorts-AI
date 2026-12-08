"""Mocked regression tests for src/research/review.py and pipeline evidence approval."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.config import PipelineConfig  # noqa: E402
from src.pipeline.orchestrator import PipelineError, PipelineOrchestrator  # noqa: E402
from src.pipeline.state import INTELLIGENT_PRE_STAGES, PipelineState, load_state, save_state  # noqa: E402
from src.research.review import (  # noqa: E402
    EvidenceReviewError,
    approve_evidence,
    has_valid_evidence_approval,
    reject_evidence,
)


def _write_verification_fixture(
    root: Path,
    *,
    status: str = "verified_pending_human_approval",
    missing: list[str] | None = None,
) -> tuple[Path, Path]:
    research_dir = root / "outputs" / "research"
    research_dir.mkdir(parents=True, exist_ok=True)
    ver_path = research_dir / "fact_verification_test.json"
    ver_payload = {
        "topic": "What if sound traveled in space?",
        "status": status,
        "verified": False,
        "human_approval_required": True,
        "required_evidence": [
            "Mechanism of pressure wave propagation",
            "Inverse-square decay of sound intensity",
        ],
        "missing_essential_evidence": missing or [],
        "claims": [
            {
                "fact_id": "F1",
                "original_claim": "Acoustic waves propagate through matter by particle displacement.",
                "classification": "established_fact",
                "verification_status": "supported",
                "source_ids": ["wikipedia:1"],
                "supporting_quotes": ["Acoustic waves propagate through matter."],
                "conditions_or_limitations": "",
                "corrected_claim": "",
                "corrected_claim_verified": False,
                "verified": False,
            },
            {
                "fact_id": "F2",
                "original_claim": "Sound intensity decays as 1/r^2.",
                "classification": "established_fact",
                "verification_status": "partially_supported",
                "source_ids": ["openalex:W1"],
                "supporting_quotes": ["Sound intensity decays as 1/r^2 from a point source."],
                "conditions_or_limitations": "Point source only.",
                "corrected_claim": "For an ideal point source, sound intensity decays as 1/r^2.",
                "corrected_claim_verified": False,
                "verified": False,
            },
            {
                "fact_id": "F3",
                "original_claim": "Acoustic waves attenuate in porous rock.",
                "classification": "research_finding",
                "verification_status": "supported",
                "source_ids": ["openalex:W2"],
                "supporting_quotes": ["Porous rock increases attenuation."],
                "conditions_or_limitations": "",
                "corrected_claim": "",
                "corrected_claim_verified": False,
                "verified": False,
            },
        ],
    }
    ver_path.write_text(json.dumps(ver_payload, indent=2), encoding="utf-8")

    cfg = PipelineConfig(
        outputs_root=root / "outputs",
        pipeline_mode="intelligent",
        tts_speed=1.15,
    )
    state_path = root / "outputs" / "pipeline" / "job_rev_1" / "pipeline_state.json"
    state = PipelineState(
        job_id="job_rev_1",
        topic="What if sound traveled in space?",
        pipeline_mode="intelligent",
        status="pending_evidence_approval",
        verification_report_path=str(ver_path),
        config_snapshot=cfg.to_dict(),
    )
    for pre in INTELLIGENT_PRE_STAGES:
        state.stages[pre]["status"] = "completed"
        state.stages[pre]["output_path"] = str(ver_path)
    save_state(state, state_path)
    return state_path, ver_path


class TestEvidenceReview(unittest.TestCase):
    def test_approve_revise_exclude_binds_hashes_and_preserves_original_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_path, ver_path = _write_verification_fixture(root)
            orig_bytes = ver_path.read_bytes()

            state = approve_evidence(
                state_path,
                decisions={
                    "F1": {"decision": "approve"},
                    "F2": {
                        "decision": "revise",
                        "revised_claim": "For an ideal point source, sound intensity decreases with distance squared.",
                        "limitations": "Assumes negligible absorption.",
                    },
                    "F3": {"decision": "exclude", "reason": "Irrelevant porous rock study"},
                },
                notes="Reviewed and approved.",
            )

            self.assertEqual(ver_path.read_bytes(), orig_bytes)
            self.assertEqual(state.evidence_review["status"], "approved")
            self.assertTrue(state.evidence_review["approved_hash"])
            self.assertTrue(state.evidence_review["original_report_hash"])
            self.assertTrue(Path(state.reviewed_evidence_path).exists())
            self.assertTrue(has_valid_evidence_approval(state))

            reviewed = json.loads(Path(state.reviewed_evidence_path).read_text(encoding="utf-8"))
            self.assertTrue(reviewed["verified"])
            self.assertEqual(reviewed["human_review"]["excluded_fact_ids"], ["F3"])
            self.assertTrue(reviewed["claims"][1]["corrected_claim_verified"])
            self.assertEqual(
                reviewed["claims"][1]["human_approval"]["limitations"],
                "Assumes negligible absorption.",
            )

    def test_requires_explicit_revision_and_blocks_missing_revised_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path, _ = _write_verification_fixture(Path(tmp))

            # Missing decision for partially_supported F2
            with self.assertRaises(EvidenceReviewError):
                approve_evidence(state_path, decisions={"F1": {"decision": "approve"}})

            # Empty revised_claim
            with self.assertRaises(EvidenceReviewError):
                approve_evidence(
                    state_path,
                    decisions={
                        "F1": {"decision": "approve"},
                        "F2": {"decision": "revise", "revised_claim": "   "},
                    },
                )

    def test_blocks_insufficient_evidence_and_essential_claim_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_state, _ = _write_verification_fixture(
                root / "insuff",
                status="insufficient_evidence",
                missing=["Mechanism of pressure wave propagation"],
            )
            with self.assertRaises(EvidenceReviewError):
                approve_evidence(bad_state, decisions={"F1": {"decision": "approve"}})

            state_path, _ = _write_verification_fixture(root / "cov")
            with self.assertRaises(EvidenceReviewError):
                approve_evidence(
                    state_path,
                    decisions={
                        "F1": {"decision": "exclude", "reason": "Test exclude essential"},
                        "F2": {
                            "decision": "revise",
                            "revised_claim": "Point source sound intensity decays as 1/r^2.",
                        },
                        "F3": {"decision": "approve"},
                    },
                )

    def test_reject_evidence_and_downstream_invalidation_on_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path, _ = _write_verification_fixture(Path(tmp))
            approve_evidence(
                state_path,
                decisions={
                    "F1": {"decision": "approve"},
                    "F2": {"decision": "revise", "revised_claim": "Point source 1/r^2 decay."},
                    "F3": {"decision": "exclude"},
                },
            )
            state = load_state(state_path)
            state.stages["script"]["status"] = "completed"
            state.stages["audio"]["status"] = "completed"
            save_state(state, state_path)

            # Re-approving with changed revision invalidates script and downstream stages
            updated = approve_evidence(
                state_path,
                decisions={
                    "F1": {"decision": "approve"},
                    "F2": {"decision": "revise", "revised_claim": "Updated point source 1/r^2 decay."},
                    "F3": {"decision": "exclude"},
                },
            )
            self.assertEqual(updated.stages["script"]["status"], "invalidated")
            self.assertEqual(updated.stages["audio"]["status"], "invalidated")
            self.assertEqual(updated.evidence_review["status"], "approved")

            # Rejecting clears approval and sets evidence_rejected
            rejected = reject_evidence(state_path, reason="Need stronger source quotes")
            self.assertEqual(rejected.status, "evidence_rejected")
            self.assertEqual(rejected.evidence_review["status"], "rejected")
            self.assertFalse(has_valid_evidence_approval(rejected))

    def test_tampering_or_missing_files_invalidates_approval_and_resume_restores_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_path, ver_path = _write_verification_fixture(root)
            state = approve_evidence(
                state_path,
                decisions={
                    "F1": {"decision": "approve"},
                    "F2": {"decision": "revise", "revised_claim": "Point source 1/r^2 decay."},
                    "F3": {"decision": "exclude"},
                },
            )
            rev_path = Path(state.reviewed_evidence_path)

            # Tamper with reviewed evidence JSON -> hash mismatch detected
            rev_path.write_text(rev_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            self.assertFalse(has_valid_evidence_approval(load_state(state_path)))

            orch = PipelineOrchestrator()
            with self.assertRaises(PipelineError):
                orch.resume(state_path)
            # Restored config snapshot from state
            self.assertEqual(orch.config.tts_speed, 1.15)
            self.assertEqual(orch.config.pipeline_mode, "intelligent")
            reloaded = load_state(state_path)
            self.assertEqual(reloaded.evidence_review["status"], "pending_review")

            # Missing original verification report fails approval & validity check
            ver_path.unlink()
            self.assertFalse(has_valid_evidence_approval(reloaded))
            with self.assertRaises(EvidenceReviewError):
                approve_evidence(state_path)

    def test_multiple_claims_for_requirement_and_fail_closed_ambiguous_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_path, ver_path = _write_verification_fixture(root / "multi")
            ver_data = json.loads(ver_path.read_text(encoding="utf-8"))
            # Add F4 also supporting pressure wave propagation
            ver_data["claims"].append(
                {
                    "fact_id": "F4",
                    "original_claim": "Pressure waves propagate through a physical medium.",
                    "classification": "established_fact",
                    "verification_status": "supported",
                    "source_ids": ["wikipedia:2"],
                    "supporting_quotes": ["Pressure waves propagate through matter."],
                    "conditions_or_limitations": "",
                    "corrected_claim": "",
                    "corrected_claim_verified": False,
                    "verified": False,
                }
            )
            ver_path.write_text(json.dumps(ver_data, indent=2), encoding="utf-8")

            # Excluding F1 succeeds because F4 still covers pressure wave propagation
            state = approve_evidence(
                state_path,
                decisions={
                    "F1": {"decision": "exclude", "reason": "Redundant with F4"},
                    "F2": {"decision": "revise", "revised_claim": "Point source sound intensity decays as 1/r^2."},
                    "F3": {"decision": "exclude", "reason": "Irrelevant"},
                    "F4": {"decision": "approve"},
                },
            )
            self.assertTrue(has_valid_evidence_approval(state))

            # Ambiguous/uncovered requirement fails closed when F3 is excluded and no approved claim covers it
            state_path2, ver_path2 = _write_verification_fixture(root / "ambig")
            ver_data2 = json.loads(ver_path2.read_text(encoding="utf-8"))
            ver_data2["required_evidence"].append("Thermodynamic speed of sound formula")
            ver_path2.write_text(json.dumps(ver_data2, indent=2), encoding="utf-8")

            with self.assertRaises(EvidenceReviewError):
                approve_evidence(
                    state_path2,
                    decisions={
                        "F1": {"decision": "approve"},
                        "F2": {"decision": "revise", "revised_claim": "Point source sound intensity decays as 1/r^2."},
                        "F3": {"decision": "exclude", "reason": "Irrelevant"},
                    },
                )

    def test_dashboard_evidence_review_routing_and_revision_verification_helper(self) -> None:
        import dashboard

        self.assertIn("Evidence Review", dashboard.PAGES)
        self.assertEqual(
            dashboard.REVIEW_ROUTE_BY_STATUS["pending_evidence_approval"],
            ("Evidence Review", "selected_evidence_job_id"),
        )

        claims = [
            {"fact_id": "F1", "conditions_or_limitations": "Eq only."},
            {"fact_id": "F2", "conditions_or_limitations": ""},
            {"fact_id": "F3", "conditions_or_limitations": ""},
        ]
        # Missing explicit verification checkbox on Revise -> error returned
        _, errs = dashboard._build_evidence_decisions_from_ui(
            claims,
            job_id="j1",
            session_state={
                "ev_dec_j1_F1": "Approve",
                "ev_dec_j1_F2": "Revise",
                "ev_rev_text_j1_F2": "Revised claim text.",
                "ev_rev_ack_j1_F2": False,
                "ev_dec_j1_F3": "Exclude",
                "ev_exc_reason_j1_F3": "Off-topic",
            },
        )
        self.assertTrue(any("Explicit human verification" in e for e in errs))

        # Checked verification + non-empty revised claim -> valid decisions dict
        decisions, errs2 = dashboard._build_evidence_decisions_from_ui(
            claims,
            job_id="j1",
            session_state={
                "ev_dec_j1_F1": "Approve",
                "ev_dec_j1_F2": "Revise",
                "ev_rev_text_j1_F2": "Revised claim text.",
                "ev_rev_lim_j1_F2": "Point source only.",
                "ev_rev_ack_j1_F2": True,
                "ev_dec_j1_F3": "Exclude",
                "ev_exc_reason_j1_F3": "Off-topic",
            },
        )
        self.assertEqual(errs2, [])
        self.assertEqual(decisions["F1"]["decision"], "approve")
        self.assertEqual(decisions["F2"]["decision"], "revise")
        self.assertEqual(decisions["F2"]["limitations"], "Point source only.")
        self.assertEqual(decisions["F3"]["decision"], "exclude")

    def test_cannot_approve_stale_verification_report_after_upstream_invalidation_even_when_files_remain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path, ver_path = _write_verification_fixture(Path(tmp))
            state = load_state(state_path)
            state.invalidate_from("research")
            save_state(state, state_path)

            # Historical verification file still exists on disk, but state path is cleared
            self.assertTrue(ver_path.exists())
            reloaded = load_state(state_path)
            self.assertEqual(reloaded.verification_report_path, "")
            self.assertFalse(has_valid_evidence_approval(reloaded))

            # Even if verification_report_path is manually pointed back to the stale file,
            # approval is blocked because research/verification stages are invalidated.
            reloaded.verification_report_path = str(ver_path)
            save_state(reloaded, state_path)
            with self.assertRaises(EvidenceReviewError):
                approve_evidence(
                    state_path,
                    decisions={
                        "F1": {"decision": "approve"},
                        "F2": {"decision": "revise", "revised_claim": "Point source 1/r^2 decay."},
                        "F3": {"decision": "exclude"},
                    },
                )
            self.assertFalse(has_valid_evidence_approval(load_state(state_path)))


if __name__ == "__main__":
    unittest.main()
