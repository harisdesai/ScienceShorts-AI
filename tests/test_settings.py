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


if __name__ == "__main__":
    unittest.main()
