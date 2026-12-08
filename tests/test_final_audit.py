"""Focused regression tests for final integration audit fixes."""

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

from src.pipeline import (  # noqa: E402
    PipelineConfig,
    PipelineError,
    PipelineOrchestrator,
    PipelineState,
    load_state,
    save_state,
)
from src.storage import JobStore  # noqa: E402


def _import_dashboard():
    with patch.dict(sys.modules, {"streamlit": MagicMock()}):
        if "dashboard" in sys.modules:
            return importlib.reload(sys.modules["dashboard"])
        return importlib.import_module("dashboard")


class TestFinalIntegrationAudit(unittest.TestCase):
    def test_invalidate_clears_final_video_reference_preserving_file(self) -> None:
        dashboard = _import_dashboard()
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            store = JobStore(outputs_root / "database" / "jobs.db")
            state_path = outputs_root / "pipeline" / "job_clear" / "pipeline_state.json"

            final_mp4 = outputs_root / "videos" / "job_clear" / "final.mp4"
            final_mp4.parent.mkdir(parents=True, exist_ok=True)
            final_mp4.write_bytes(b"MP4_BYTES")

            state = PipelineState(
                job_id="job_clear",
                topic="Clear Video Ref",
                status="pending_video_review",
                final_video_path=str(final_mp4),
            )
            for s in ("script", "audio", "shot_plan", "images", "transcription", "captions", "overlays", "video", "audio_mix"):
                state.stages[s]["status"] = "completed"
            save_state(state, state_path)
            store.sync_from_state(state, state_path=state_path)

            updated, sync_err = dashboard._restart_job_from_stage(
                state_path, "captions", store=store
            )
            self.assertIsNone(sync_err)
            self.assertEqual(updated.final_video_path, "")
            self.assertEqual(load_state(state_path).final_video_path, "")
            self.assertEqual(store.get_job("job_clear")["final_video_path"], "")
            self.assertTrue(final_mp4.exists())

    def test_restart_from_script_resets_script_approval(self) -> None:
        dashboard = _import_dashboard()
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            store = JobStore(outputs_root / "database" / "jobs.db")
            script_path = outputs_root / "scripts" / "s_restart.json"
            script_path.parent.mkdir(parents=True, exist_ok=True)
            script_path.write_text(
                json.dumps(
                    {
                        "title": "Approved Script",
                        "review": {"status": "approved", "notes": "OK", "rejection_reason": ""},
                        "scenes": [{"scene_id": 1, "narration": "Test"}],
                    }
                ),
                encoding="utf-8",
            )

            state_path = outputs_root / "pipeline" / "job_script_rst" / "pipeline_state.json"
            state = PipelineState(
                job_id="job_script_rst",
                topic="Script Restart",
                status="pending_visual_review",
                script_path=str(script_path),
            )
            state.stages["script"]["status"] = "completed"
            state.stages["audio"]["status"] = "completed"
            save_state(state, state_path)
            store.sync_from_state(state, state_path=state_path)

            restarted, sync_err = dashboard._restart_job_from_stage(
                state_path, "script", store=store
            )
            self.assertIsNone(sync_err)
            self.assertEqual(restarted.status, "pending_script_approval")
            script_data = json.loads(script_path.read_text(encoding="utf-8"))
            self.assertEqual(script_data["review"]["status"], "pending_review")

            orch = PipelineOrchestrator(
                config=PipelineConfig(outputs_root=outputs_root),
                job_store=store,
            )
            with self.assertRaises(PipelineError) as ctx:
                orch.resume(state_path)
            self.assertIn("is not approved", str(ctx.exception))

    def test_single_shot_regeneration_uses_job_config_snapshot(self) -> None:
        dashboard = _import_dashboard()
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            img_dir = outputs_root / "images" / "test_shot"
            shots_dir = img_dir / "shots"
            shots_dir.mkdir(parents=True, exist_ok=True)
            shot_png = shots_dir / "shot_01.png"
            shot_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

            shot_manifest_path = img_dir / "shot_manifest.json"
            shot_manifest_path.write_text(
                json.dumps(
                    {
                        "script_id": "test_shot",
                        "shots": [{"shot_id": 1, "scene_id": 1, "image_prompt": "old", "duration": 3.0}],
                    }
                ),
                encoding="utf-8",
            )
            img_manifest_path = img_dir / "shot_image_manifest.json"
            img_manifest_path.write_text(
                json.dumps(
                    {
                        "script_id": "test_shot",
                        "shots": [{"shot_id": 1, "image_path": str(shot_png), "source_type": "ai_generated"}],
                    }
                ),
                encoding="utf-8",
            )

            job_cfg = PipelineConfig(
                outputs_root=outputs_root,
                image_checkpoint="custom-sd15.safetensors",
                image_width=448,
                image_height=768,
                image_steps=18,
                image_cfg=6.5,
                image_sampler="euler",
                image_scheduler="normal",
            )

            captured_generators = []

            def fake_gen(manifest_path, **kwargs):
                captured_generators.append(kwargs.get("generator"))
                return {"shots": []}

            with (
                patch.object(dashboard, "generate_shot_images", side_effect=fake_gen),
                patch.object(dashboard, "build_contact_sheet", return_value=img_dir / "shots_contact_sheet.png"),
            ):
                dashboard._replace_shot_hybrid(
                    shot_manifest_path,
                    img_manifest_path,
                    shot_id=1,
                    source_type="ai_generated",
                    fit_mode="crop",
                    prompt="new prompt",
                    seed_override=42,
                    job_config=job_cfg,
                )

            self.assertEqual(len(captured_generators), 1)
            gen = captured_generators[0]
            self.assertEqual(gen.checkpoint, "custom-sd15.safetensors")
            self.assertEqual((gen.width, gen.height), (448, 768))
            self.assertEqual(gen.steps, 18)
            self.assertEqual(gen.cfg, 6.5)
            self.assertEqual(gen.sampler_name, "euler")
            self.assertEqual(gen.scheduler, "normal")

    def test_pipeline_execution_lock_prevents_concurrent_runs(self) -> None:
        dashboard = _import_dashboard()
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            with dashboard._pipeline_execution_lock(outputs_root, job_id="job_a", gpu_required=True):
                with self.assertRaises(PipelineError):
                    with dashboard._pipeline_execution_lock(outputs_root, job_id="job_b", gpu_required=True):
                        pass
            # Released cleanly afterward
            with dashboard._pipeline_execution_lock(outputs_root, job_id="job_b", gpu_required=True):
                pass

    def test_legacy_resume_isolated_from_production_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            state_path = outputs_root / "pipeline" / "legacy_iso" / "pipeline_state.json"
            script_path = outputs_root / "scripts" / "legacy.json"
            script_path.parent.mkdir(parents=True, exist_ok=True)
            script_path.write_text(
                json.dumps({"review": {"status": "pending_review"}, "scenes": []}),
                encoding="utf-8",
            )
            save_state(
                PipelineState(
                    job_id="legacy_iso",
                    topic="Legacy Isolation",
                    script_path=str(script_path),
                ),
                state_path,
            )
            orch = PipelineOrchestrator(config=None)
            with self.assertRaises(PipelineError):
                orch.resume(state_path)
            self.assertEqual(
                orch.job_store.db_path,
                outputs_root / "database" / "jobs.db",
            )

    def test_stale_video_never_ready_after_restart_rebuild_or_legacy_invalidation(self) -> None:
        dashboard = _import_dashboard()
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            pipeline_dir = outputs_root / "pipeline"
            store = JobStore(outputs_root / "database" / "jobs.db")
            state_path = pipeline_dir / "earth_rings_test" / "pipeline_state.json"

            final_mp4 = outputs_root / "videos" / "earth_rings" / "final.mp4"
            final_mp4.parent.mkdir(parents=True, exist_ok=True)
            final_mp4.write_bytes(b"MP4_BYTES")

            state = PipelineState(
                job_id="earth_rings_test",
                topic="What if Earth had rings like Saturn?",
                status="pending_video_review",
                final_video_path=str(final_mp4),
            )
            for s in ("script", "audio", "shot_plan", "images", "transcription", "captions", "overlays", "video", "audio_mix"):
                state.stages[s]["status"] = "completed"
            save_state(state, state_path)
            store.sync_from_state(state, state_path=state_path)
            self.assertTrue(dashboard._is_job_video_ready(store.get_job("earth_rings_test")))

            # Restart from script -> JSON, SQLite, rebuild, and Overview readiness all clear
            dashboard._restart_job_from_stage(state_path, "script", store=store)
            store.rebuild_from_directory(pipeline_dir)
            rebuilt_row = store.get_job("earth_rings_test")
            assert rebuilt_row is not None
            self.assertEqual(rebuilt_row["final_video_path"], "")
            self.assertFalse(dashboard._is_job_video_ready(rebuilt_row))
            self.assertTrue(final_mp4.exists())

            # Legacy invalidated JSON with non-empty final_video_path must still be rejected as not ready
            raw = json.loads(state_path.read_text(encoding="utf-8"))
            raw["final_video_path"] = str(final_mp4)
            state_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

            self.assertEqual(load_state(state_path).final_video_path, "")
            store.sync_from_state(state_path)
            self.assertEqual(store.get_job("earth_rings_test")["final_video_path"], "")
            self.assertFalse(
                dashboard._is_job_video_ready(
                    {
                        "job_id": "earth_rings_test",
                        "final_video_path": str(final_mp4),
                        "state_path": str(state_path),
                    }
                )
            )

    def test_lock_protects_live_pid_cleans_dead_pid_and_releases_on_error(self) -> None:
        import os

        dashboard = _import_dashboard()
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            locks_dir = outputs_root / ".locks"

            # 1. Exception inside lock releases both GPU and job locks
            with self.assertRaises(RuntimeError):
                with dashboard._pipeline_execution_lock(
                    outputs_root, job_id="job_err", gpu_required=True
                ):
                    raise RuntimeError("boom")
            self.assertFalse((locks_dir / "gpu_pipeline.lock").exists())
            self.assertFalse((locks_dir / "job_job_err.lock").exists())

            # 2. Mutating the same job during execution is blocked; mutating another job is allowed
            with dashboard._pipeline_execution_lock(
                outputs_root, job_id="job_a", gpu_required=True
            ):
                with self.assertRaises(PipelineError):
                    with dashboard._pipeline_execution_lock(
                        outputs_root, job_id="job_a", gpu_required=False
                    ):
                        pass
                with dashboard._pipeline_execution_lock(
                    outputs_root, job_id="job_b", gpu_required=False
                ):
                    pass

            # 3. Live PID lock is NEVER stolen even when stale_seconds=0.0
            with dashboard._pipeline_execution_lock(
                outputs_root, job_id="job_live", gpu_required=True
            ):
                with patch.object(dashboard, "_is_pid_alive", return_value=True):
                    with self.assertRaises(PipelineError):
                        with dashboard._pipeline_execution_lock(
                            outputs_root,
                            job_id="job_live",
                            gpu_required=False,
                            stale_seconds=0.0,
                        ):
                            pass

            # 4. Dead PID lock from an interrupted process is cleaned up automatically
            dead_lock = locks_dir / "job_job_dead.lock"
            dead_lock.write_text(
                json.dumps({"pid": 999999, "job_id": "job_dead", "ts": 1.0}),
                encoding="utf-8",
            )
            with patch.object(dashboard, "_is_pid_alive", return_value=False):
                with dashboard._pipeline_execution_lock(
                    outputs_root, job_id="job_dead", gpu_required=False
                ):
                    self.assertTrue(dead_lock.exists())
                    meta = json.loads(dead_lock.read_text(encoding="utf-8"))
                    self.assertEqual(meta["pid"], os.getpid())
            self.assertFalse(dead_lock.exists())

    def test_initial_script_failure_recovery_uses_saved_topic_and_facts(self) -> None:
        from tests.test_pipeline import _StubScriptGenerator

        dashboard = _import_dashboard()
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            store = JobStore(outputs_root / "database" / "jobs.db")
            cfg = PipelineConfig(outputs_root=outputs_root, ollama_model="qwen2.5:3b")

            failing_gen = MagicMock()
            failing_gen.generate.side_effect = RuntimeError("truncated JSON")

            orch_fail = PipelineOrchestrator(
                config=cfg,
                script_generator=failing_gen,
                job_store=store,
            )
            with self.assertRaises(PipelineError):
                orch_fail.start(
                    "Neutron Stars",
                    ["A teaspoon of neutron star matter weighs billions of tons."],
                    job_id="job_script_fail",
                )

            state_path = orch_fail.state_path_for("job_script_fail")
            failed_state = load_state(state_path)
            self.assertEqual(failed_state.status, "failed")
            self.assertEqual(failed_state.script_path, "")
            self.assertEqual(
                failed_state.facts,
                ["A teaspoon of neutron star matter weighs billions of tons."],
            )

            # Retry regenerates script using saved topic/facts, preserves job_id, stops at pending_script_approval
            stub_gen = _StubScriptGenerator(outputs_root / "scripts")
            orch_retry = PipelineOrchestrator(
                config=None,
                script_generator=stub_gen,  # type: ignore[arg-type]
                job_store=store,
            )
            recovered = dashboard._retry_failed_stage(
                state_path, store=store, orchestrator=orch_retry
            )
            self.assertEqual(recovered.job_id, "job_script_fail")
            self.assertEqual(recovered.status, "pending_script_approval")
            self.assertEqual(recovered.stages["script"]["status"], "completed")
            self.assertTrue(Path(recovered.script_path).is_file())

            # Empty script_path with no saved facts raises clear PipelineError (never PermissionError '.')
            legacy_sp = outputs_root / "pipeline" / "legacy_empty" / "pipeline_state.json"
            save_state(
                PipelineState(
                    job_id="legacy_empty",
                    topic="Legacy Empty",
                    status="failed",
                    script_path="",
                ),
                legacy_sp,
            )
            with self.assertRaises(PipelineError):
                dashboard._retry_failed_stage(legacy_sp, store=store)


if __name__ == "__main__":
    unittest.main()
