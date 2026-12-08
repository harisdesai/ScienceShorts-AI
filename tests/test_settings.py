"""Focused regression tests for Settings, config validation, and per-job config snapshots."""

from __future__ import annotations

import importlib
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.audio_config import AudioMixConfig  # noqa: E402
from src.pipeline import PipelineConfig, PipelineOrchestrator, PipelineState, load_state, save_state  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    load_settings,
    reset_settings,
    save_settings,
    validate_pipeline_config,
)
from src.scripts.review import review_script_file  # noqa: E402
from src.storage import JobStore  # noqa: E402
from tests.test_pipeline import _StubAudioMixer, _StubScriptGenerator, _StubVideoComposer  # noqa: E402


def _import_dashboard():
    with patch.dict(sys.modules, {"streamlit": MagicMock()}):
        if "dashboard" in sys.modules:
            return importlib.reload(sys.modules["dashboard"])
        return importlib.import_module("dashboard")


class TestSettingsAndJobSnapshots(unittest.TestCase):
    def test_save_load_and_reset_settings_atomic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = Path(tmp) / "config" / "settings.json"
            self.assertEqual(load_settings(settings_path), PipelineConfig())

            custom = PipelineConfig(
                ollama_model="qwen3:4b",
                tts_voice="af_heart",
                tts_speed=1.15,
                image_steps=20,
                image_cfg=6.5,
                video_fps=24,
                audio_mix_config=AudioMixConfig(music_volume=0.22, duck_ratio=3.0),
            )
            save_settings(custom, settings_path)
            loaded = load_settings(settings_path)
            self.assertEqual(loaded.ollama_model, "qwen3:4b")
            self.assertEqual(loaded.tts_voice, "af_heart")
            self.assertEqual(loaded.tts_speed, 1.15)
            self.assertEqual(loaded.image_steps, 20)
            self.assertEqual(loaded.video_fps, 24)
            self.assertEqual(loaded.audio_mix_config.music_volume, 0.22)

            reset_cfg = reset_settings(settings_path)
            self.assertEqual(reset_cfg, PipelineConfig())
            self.assertEqual(load_settings(settings_path), PipelineConfig())

    def test_validate_pipeline_config_hardware_constraints(self) -> None:
        validate_pipeline_config(PipelineConfig())

        with self.assertRaises(ValueError):
            validate_pipeline_config(PipelineConfig(image_width=1024))
        with self.assertRaises(ValueError):
            validate_pipeline_config(PipelineConfig(image_height=513))
        with self.assertRaises(ValueError):
            validate_pipeline_config(PipelineConfig(image_steps=80))
        with self.assertRaises(ValueError):
            validate_pipeline_config(PipelineConfig(tts_speed=3.0))
        with self.assertRaises(ValueError):
            validate_pipeline_config(PipelineConfig(video_fps=120))

    def test_per_job_snapshot_preserved_across_resume_and_legacy_fallback(self) -> None:
        dashboard = _import_dashboard()
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            settings_path = outputs_root / "config" / "settings.json"

            job_cfg = PipelineConfig(
                outputs_root=outputs_root,
                ollama_model="qwen3:4b",
                tts_voice="af_heart",
                tts_speed=1.1,
                require_visual_review=False,
                enable_subtitles=False,
                enable_overlays=False,
                enable_sfx=False,
            )
            seen_tts: list[tuple[str, float]] = []

            def fake_audio(script_path, **kwargs):
                seen_tts.append((kwargs["voice"], kwargs["speed"]))
                out = outputs_root / "audio" / "moon_test" / "audio_manifest.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                wav = out.parent / "scene_01.wav"
                wav.write_bytes(b"RIFF")
                out.write_text(
                    json.dumps(
                        {
                            "script_id": "moon_test",
                            "scenes": [{"scene_id": 1, "audio_path": str(wav)}],
                        }
                    ),
                    encoding="utf-8",
                )
                return {"manifest_path": str(out)}

            def fake_plan(script_path, audio_manifest_path, **kwargs):
                out = outputs_root / "images" / "moon_test" / "shot_manifest.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(
                    json.dumps(
                        {
                            "script_id": "moon_test",
                            "shots": [{"shot_id": 1, "scene_id": 1, "duration": 3.0}],
                        }
                    ),
                    encoding="utf-8",
                )
                return {"manifest_path": str(out)}

            def fake_shot_images(shot_manifest_path, **kwargs):
                out = outputs_root / "images" / "moon_test" / "shot_image_manifest.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                img = out.parent / "shot_01.png"
                img.write_bytes(b"PNG")
                out.write_text(
                    json.dumps(
                        {
                            "script_id": "moon_test",
                            "shots": [{"shot_id": 1, "image_path": str(img), "needs_replacement": False}],
                        }
                    ),
                    encoding="utf-8",
                )
                return {"manifest_path": str(out)}

            def fake_transcribe(audio_manifest_path, **kwargs):
                out = outputs_root / "subtitles" / "moon_test" / "transcription_manifest.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(
                    json.dumps({"script_id": "moon_test", "needs_review": False, "mismatched_scenes": [], "scenes": []}),
                    encoding="utf-8",
                )
                return {"manifest_path": str(out)}

            orch_start = PipelineOrchestrator(
                config=job_cfg,
                script_generator=_StubScriptGenerator(outputs_root / "scripts"),  # type: ignore[arg-type]
            )
            state = orch_start.start("Moon", ["Tides shrink."], job_id="job_snap")
            state_path = orch_start.state_path_for("job_snap")
            review_script_file(state.script_path, "approved", notes="OK")

            # Change global settings AFTER job creation
            save_settings(
                replace(job_cfg, tts_voice="bm_george", tts_speed=0.85),
                settings_path,
            )

            # Resuming without explicit config must use the job's saved snapshot and isolated JobStore
            orch_resume = PipelineOrchestrator(
                config=None,
                video_composer=_StubVideoComposer(),  # type: ignore[arg-type]
                audio_mixer=_StubAudioMixer(),  # type: ignore[arg-type]
                scene_audio_fn=fake_audio,
                shot_planner_fn=fake_plan,
                shot_images_fn=fake_shot_images,
                transcribe_scenes_fn=fake_transcribe,
            )
            orch_resume.resume(state_path)
            self.assertEqual(
                orch_resume.job_store.db_path,
                outputs_root / "database" / "jobs.db",
            )
            self.assertEqual(seen_tts, [("af_heart", 1.1)])
            resolved_cfg = dashboard._resolve_job_config(state_path)
            self.assertEqual(resolved_cfg.tts_voice, "af_heart")

            # Legacy job without config_snapshot falls back safely to defaults
            legacy_path = outputs_root / "pipeline" / "legacy_job" / "pipeline_state.json"
            save_state(PipelineState(job_id="legacy_job", topic="Legacy"), legacy_path)
            raw = json.loads(legacy_path.read_text(encoding="utf-8"))
            raw.pop("config_snapshot", None)
            legacy_path.write_text(json.dumps(raw), encoding="utf-8")
            self.assertEqual(load_state(legacy_path).config_snapshot, {})
            legacy_cfg = dashboard._resolve_job_config(legacy_path)
            self.assertEqual(legacy_cfg.outputs_root, outputs_root)

    def test_ass_hex_color_roundtrip(self) -> None:
        dashboard = _import_dashboard()
        self.assertEqual(dashboard._ass_to_hex("&H0000FFFF"), "#FFFF00")
        self.assertEqual(dashboard._hex_to_ass("#FFFF00"), "&H0000FFFF")

    def test_intelligent_config_roundtrip_validation_and_legacy_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings_path = Path(tmp) / "settings.json"
            cfg = PipelineConfig(
                pipeline_mode="intelligent",
                gemini_usage_db_path=Path(tmp) / "gemini_usage.db",
                gemini_model_limits={
                    "gemini-3.6-flash": {"rpm": 10, "rpd": 250, "tpm": 200000},
                },
                gemini_quota_reset_timezone="America/Los_Angeles",
            )
            save_settings(cfg, settings_path)
            loaded = load_settings(settings_path)
            self.assertEqual(loaded.pipeline_mode, "intelligent")
            self.assertEqual(loaded.gemini_usage_db_path, Path(tmp) / "gemini_usage.db")
            self.assertEqual(
                loaded.gemini_model_limits,
                {"gemini-3.6-flash": {"rpm": 10, "rpd": 250, "tpm": 200000}},
            )
            self.assertEqual(loaded.gemini_quota_reset_timezone, "America/Los_Angeles")

            # Legacy settings dict without new fields defaults safely
            legacy_cfg = PipelineConfig.from_dict({"ollama_model": "qwen2.5:3b"})
            self.assertEqual(legacy_cfg.pipeline_mode, "legacy")
            self.assertIsNone(legacy_cfg.gemini_usage_db_path)
            self.assertEqual(legacy_cfg.gemini_model_limits, {})
            self.assertEqual(legacy_cfg.gemini_quota_reset_timezone, "UTC")

            # Validation errors
            with self.assertRaises(ValueError):
                validate_pipeline_config(PipelineConfig(pipeline_mode="unknown"))
            with self.assertRaises(ValueError):
                validate_pipeline_config(PipelineConfig(gemini_quota_reset_timezone="Invalid/Zone"))
            with self.assertRaises(ValueError):
                validate_pipeline_config(
                    PipelineConfig(gemini_model_limits={"gemini-3.6-flash": {"rpm": 0}})
                )

    def test_dashboard_gemini_settings_and_usage_helpers(self) -> None:
        import os
        from unittest.mock import patch
        from src.llm.gemini_usage import GeminiUsageStore

        dashboard = _import_dashboard()
        self.assertIn("Gemini Usage", dashboard.PAGES)

        # Key availability check never leaks the API key
        secret_key = "AIzaDashboardSecretKey123456789012345"
        with patch.dict(os.environ, {"GEMINI_API_KEY": secret_key}):
            ok, msg = dashboard._check_gemini_api_key_status()
            self.assertTrue(ok)
            self.assertNotIn(secret_key, msg)

        # Disabled by default when UI inputs are 0
        self.assertEqual(
            dashboard._build_gemini_model_limits(
                {"gemini-3.6-flash": {"rpm": 0, "rpd": 0, "tpm": 0}}
            ),
            {},
        )
        limits = dashboard._build_gemini_model_limits(
            {"gemini-3.6-flash": {"rpm": 10, "rpd": 200, "tpm": 0}}
        )
        self.assertEqual(limits, {"gemini-3.6-flash": {"rpm": 10, "rpd": 200, "tpm": None}})

        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            cfg = PipelineConfig(
                outputs_root=outputs_root,
                gemini_usage_db_path=outputs_root / "database" / "gemini_usage.db",
                gemini_model_limits=limits,
                gemini_quota_reset_timezone="America/Los_Angeles",
            )
            # Missing DB handled gracefully
            snap_missing, err_missing = dashboard._load_gemini_usage_snapshot(cfg)
            self.assertIsNone(snap_missing)
            self.assertIsNone(err_missing)

            # Existing DB returns summary and remaining quota
            store = GeminiUsageStore(db_path=cfg.gemini_usage_db_path)
            att_id = store.reserve_attempt(
                model="gemini-3.6-flash",
                feature="query_planning",
                job_id="j1",
                estimated_tokens=500,
            )
            store.finalize_attempt(
                att_id,
                status="success",
                http_status=200,
                latency_ms=120.0,
                prompt_tokens=100,
                completion_tokens=50,
                thinking_tokens=10,
                total_tokens=160,
            )
            snap, err = dashboard._load_gemini_usage_snapshot(cfg)
            self.assertIsNone(err)
            self.assertEqual(snap["daily"]["requests"], 1)
            self.assertEqual(snap["daily"]["thinking_tokens"], 10)

            quota_rows = dashboard._compute_remaining_quota(snap, cfg.gemini_model_limits)
            self.assertEqual(quota_rows[0]["rpm_remaining"], 9)
            self.assertEqual(quota_rows[0]["rpd_remaining"], 199)

    def test_intelligent_job_recovery_restart_and_selective_quota_update(self) -> None:
        from src.pipeline.orchestrator import PipelineError
        from src.pipeline.state import INTELLIGENT_PRE_STAGES

        dashboard = _import_dashboard()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outputs_root = root / "outputs"
            research_dir = outputs_root / "research"
            research_dir.mkdir(parents=True, exist_ok=True)
            hist_report = research_dir / "historical_report.json"
            hist_report.write_text('{"preserved": true}', encoding="utf-8")

            settings_path = root / "settings.json"
            save_settings(
                PipelineConfig(
                    outputs_root=outputs_root,
                    tts_speed=0.85,
                    gemini_model_limits={"gemini-3.6-flash": {"rpm": 5, "rpd": 100, "tpm": 50000}},
                    gemini_quota_reset_timezone="America/Los_Angeles",
                ),
                settings_path,
            )

            job_cfg = PipelineConfig(outputs_root=outputs_root, pipeline_mode="intelligent", tts_speed=1.25)
            state_path = outputs_root / "pipeline" / "job_rec_1" / "pipeline_state.json"
            state = PipelineState(
                job_id="job_rec_1",
                topic="What if Earth's gravity suddenly doubled?",
                pipeline_mode="intelligent",
                status="failed",
                verification_report_path=str(hist_report),
                reviewed_evidence_path=str(hist_report),
                evidence_review={
                    "status": "approved",
                    "notes": "Old approval",
                    "rejection_reason": "",
                    "approved_hash": "stale_hash",
                    "original_report_hash": "stale_orig",
                },
                config_snapshot=job_cfg.to_dict(),
            )
            for pre in INTELLIGENT_PRE_STAGES:
                state.stages[pre]["status"] = "completed"
                state.stages[pre]["output_path"] = str(hist_report)
            state.stages["script"]["status"] = "completed"
            save_state(state, state_path)

            # Selective quota update changes ONLY gemini_model_limits and gemini_quota_reset_timezone
            updated, sync_err = dashboard._apply_current_gemini_quota_settings(
                state_path, settings_path=settings_path
            )
            self.assertIsNone(sync_err)
            self.assertEqual(updated.job_id, "job_rec_1")
            self.assertEqual(updated.config_snapshot["tts_speed"], 1.25)
            self.assertEqual(
                updated.config_snapshot["gemini_model_limits"],
                {"gemini-3.6-flash": {"rpm": 5, "rpd": 100, "tpm": 50000}},
            )
            self.assertEqual(
                updated.config_snapshot["gemini_quota_reset_timezone"],
                "America/Los_Angeles",
            )

            # Restart from query_planning invalidates downstream, clears stale approval, uses pending_research
            restarted, sync_err2 = dashboard._restart_job_from_stage(
                state_path, "query_planning"
            )
            self.assertIsNone(sync_err2)
            self.assertIn("pending_research", dashboard.KNOWN_STATUSES)
            self.assertEqual(
                dashboard.REVIEW_ROUTE_BY_STATUS["pending_research"],
                ("Evidence Review", "selected_evidence_job_id"),
            )
            self.assertEqual(restarted.status, "pending_research")
            self.assertEqual(restarted.evidence_review["status"], "pending_review")
            self.assertEqual(restarted.evidence_review["approved_hash"], "")
            self.assertEqual(restarted.reviewed_evidence_path, "")
            self.assertEqual(restarted.verification_report_path, "")
            self.assertEqual(restarted.stages["query_planning"]["status"], "invalidated")
            self.assertEqual(restarted.stages["verification"]["status"], "invalidated")
            self.assertEqual(restarted.stages["script"]["status"], "invalidated")
            self.assertTrue(hist_report.exists())

            rec_summary = dashboard._inspect_job_recovery_summary(restarted)
            self.assertEqual(rec_summary["current_stage"], "query_planning")
            self.assertFalse(rec_summary["is_interrupted"])
            timing_rows, _ = dashboard._compute_stage_timings(restarted)
            self.assertEqual(timing_rows[0]["Stage"], "query_planning")

            # Legacy job rejects intelligent pre-stage restart
            leg_path = outputs_root / "pipeline" / "job_leg_rec" / "pipeline_state.json"
            save_state(PipelineState(job_id="job_leg_rec", topic="Legacy"), leg_path)
            with self.assertRaises(PipelineError):
                dashboard._restart_job_from_stage(leg_path, "query_planning")
            with self.assertRaises(PipelineError):
                dashboard._apply_current_gemini_quota_settings(
                    leg_path, settings_path=settings_path
                )


if __name__ == "__main__":
    unittest.main()
