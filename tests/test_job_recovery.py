"""Focused regression tests for Job History recovery helpers."""

from __future__ import annotations

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import PipelineError, PipelineState, load_state, save_state  # noqa: E402
from src.scripts.review import review_script_file  # noqa: E402
from src.storage import JobStore  # noqa: E402


def _import_dashboard():
    with patch.dict(sys.modules, {"streamlit": MagicMock()}):
        if "dashboard" in sys.modules:
            return importlib.reload(sys.modules["dashboard"])
        return importlib.import_module("dashboard")


class TestJobRecovery(unittest.TestCase):
    def test_inspect_job_recovery_summary_identifies_stage_error_and_routes(self) -> None:
        dashboard = _import_dashboard()
        state = PipelineState(
            job_id="job_rec_1",
            topic="Failed Audio",
            status="failed",
        )
        state.stages["script"]["status"] = "completed"
        state.stages["audio"]["status"] = "failed"
        state.stages["audio"]["error"] = "TTS timeout"

        summary = dashboard._inspect_job_recovery_summary(state)
        self.assertEqual(summary["current_stage"], "audio")
        self.assertEqual(summary["error_detail"], "TTS timeout")
        self.assertFalse(summary["is_interrupted"])
        self.assertIsNone(summary["review_route"])

        interrupted = PipelineState(job_id="job_int", topic="Interrupted", status="running")
        interrupted.stages["script"]["status"] = "completed"
        interrupted.stages["images"]["status"] = "running"
        int_summary = dashboard._inspect_job_recovery_summary(interrupted)
        self.assertTrue(int_summary["is_interrupted"])
        self.assertEqual(int_summary["current_stage"], "images")

        paused = PipelineState(job_id="job_p", topic="Paused", status="paused_for_review")
        self.assertEqual(
            dashboard._inspect_job_recovery_summary(paused)["review_route"],
            ("Transcription Review", "selected_transcription_job_id"),
        )

    def test_restart_from_stage_preserves_upstream_and_syncs_sqlite(self) -> None:
        dashboard = _import_dashboard()
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            state_path = outputs_root / "pipeline" / "job_rec_2" / "pipeline_state.json"
            store = JobStore(outputs_root / "database" / "jobs.db")

            state = PipelineState(
                job_id="job_rec_2",
                topic="Saturn Rings",
                status="pending_video_review",
                visual_review={
                    "status": "approved",
                    "notes": "Good shots",
                    "rejection_reason": "",
                    "approved_hash": "abc123",
                },
                video_review={
                    "status": "rejected",
                    "notes": "",
                    "rejection_reason": "Bad captions",
                    "approved_hash": "",
                },
            )
            for s in ("script", "audio", "shot_plan", "images", "transcription", "captions", "overlays", "video", "audio_mix"):
                state.stages[s]["status"] = "completed"
            save_state(state, state_path)
            store.sync_from_state(state, state_path=state_path)

            # Restarting from captions preserves visual_review and upstream stages
            restarted_cap, sync_err = dashboard._restart_job_from_stage(
                state_path, "captions", store=store
            )
            self.assertIsNone(sync_err)
            self.assertEqual(restarted_cap.status, "pending_visual_review")
            self.assertEqual(restarted_cap.visual_review["status"], "approved")
            self.assertEqual(restarted_cap.video_review["status"], "pending_review")
            self.assertEqual(restarted_cap.stages["images"]["status"], "completed")
            self.assertEqual(restarted_cap.stages["captions"]["status"], "invalidated")
            self.assertEqual(restarted_cap.stages["video"]["status"], "invalidated")
            self.assertEqual(restarted_cap.stages["audio_mix"]["status"], "invalidated")
            self.assertEqual(store.get_job("job_rec_2")["status"], "pending_visual_review")

            # Restarting from audio invalidates visuals and resets visual_review while keeping script
            restarted_aud, sync_err_2 = dashboard._restart_job_from_stage(
                state_path, "audio", store=store
            )
            self.assertIsNone(sync_err_2)
            self.assertEqual(restarted_aud.status, "pending_script_approval")
            self.assertEqual(restarted_aud.visual_review["status"], "pending_review")
            self.assertEqual(restarted_aud.stages["script"]["status"], "completed")
            self.assertEqual(restarted_aud.stages["audio"]["status"], "invalidated")
            self.assertEqual(store.get_job("job_rec_2")["status"], "pending_script_approval")

    def test_reopen_rejected_script_visuals_and_video(self) -> None:
        dashboard = _import_dashboard()
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            store = JobStore(outputs_root / "database" / "jobs.db")

            # 1. Rejected script
            script_path = outputs_root / "scripts" / "s1.json"
            script_path.parent.mkdir(parents=True, exist_ok=True)
            script_path.write_text(
                json.dumps(
                    {
                        "title": "Test",
                        "review": {
                            "status": "rejected",
                            "notes": "",
                            "rejection_reason": "Needs stronger hook",
                        },
                    }
                ),
                encoding="utf-8",
            )
            sp1 = outputs_root / "pipeline" / "job_rs" / "pipeline_state.json"
            save_state(
                PipelineState(
                    job_id="job_rs",
                    topic="Rejected Script",
                    status="rejected",
                    script_path=str(script_path),
                ),
                sp1,
            )
            st1, route1, err1 = dashboard._reopen_rejected_job(sp1, store=store)
            self.assertIsNone(err1)
            self.assertEqual(route1, "Script Review")
            self.assertEqual(st1.status, "pending_script_approval")
            self.assertEqual(
                json.loads(script_path.read_text(encoding="utf-8"))["review"]["status"],
                "pending_review",
            )

            # 2. Rejected visuals
            sp2 = outputs_root / "pipeline" / "job_rv" / "pipeline_state.json"
            save_state(
                PipelineState(
                    job_id="job_rv",
                    topic="Rejected Visuals",
                    status="pending_visual_review",
                    visual_review={
                        "status": "rejected",
                        "notes": "",
                        "rejection_reason": "Blurry shot 4",
                        "approved_hash": "",
                    },
                ),
                sp2,
            )
            st2, route2, err2 = dashboard._reopen_rejected_job(sp2, store=store)
            self.assertIsNone(err2)
            self.assertEqual(route2, "Visual Review")
            self.assertEqual(st2.visual_review["status"], "pending_review")

            # 3. Rejected video
            sp3 = outputs_root / "pipeline" / "job_rvid" / "pipeline_state.json"
            save_state(
                PipelineState(
                    job_id="job_rvid",
                    topic="Rejected Video",
                    status="rejected",
                    video_review={
                        "status": "rejected",
                        "notes": "",
                        "rejection_reason": "Audio too loud",
                        "approved_hash": "",
                    },
                ),
                sp3,
            )
            st3, route3, err3 = dashboard._reopen_rejected_job(sp3, store=store)
            self.assertIsNone(err3)
            self.assertEqual(route3, "Video Review")
            self.assertEqual(st3.status, "pending_video_review")
            self.assertEqual(st3.video_review["status"], "pending_review")
            self.assertEqual(store.get_job("job_rvid")["status"], "pending_video_review")

    def test_retry_failed_stage_requires_existing_script_and_calls_resume(self) -> None:
        dashboard = _import_dashboard()
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            store = JobStore(outputs_root / "database" / "jobs.db")
            sp = outputs_root / "pipeline" / "job_retry" / "pipeline_state.json"
            save_state(
                PipelineState(
                    job_id="job_retry",
                    topic="Missing Script",
                    status="failed",
                    script_path=str(outputs_root / "scripts" / "missing.json"),
                ),
                sp,
            )

            with self.assertRaises(PipelineError):
                dashboard._retry_failed_stage(sp, store=store)

            valid_script = outputs_root / "scripts" / "valid.json"
            valid_script.parent.mkdir(parents=True, exist_ok=True)
            valid_script.write_text(json.dumps({"title": "Valid"}), encoding="utf-8")
            st = load_state(sp)
            st.script_path = str(valid_script)
            save_state(st, sp)

            stub_orch = MagicMock()
            stub_orch.resume.return_value = st
            res = dashboard._retry_failed_stage(sp, store=store, orchestrator=stub_orch)
            stub_orch.resume.assert_called_once_with(sp)
            self.assertEqual(res.job_id, "job_retry")


if __name__ == "__main__":
    unittest.main()
