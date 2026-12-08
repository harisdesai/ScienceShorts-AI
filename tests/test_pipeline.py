"""Deterministic unit tests for the centralized PipelineOrchestrator."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.mixer import AudioMixResult  # noqa: E402
from src.pipeline import (  # noqa: E402
    PipelineConfig,
    PipelineError,
    PipelineOrchestrator,
    approve_video,
    approve_visuals,
    load_state,
    reject_video,
    reject_visuals,
)
from src.scripts.review import edit_script_file, review_script_file  # noqa: E402
from src.storage import JobStore, JobStoreError  # noqa: E402
from src.video.composer import VideoResult  # noqa: E402


def _make_script_payload() -> dict:
    from src.scripts.generator import DEFAULT_VISUAL_STYLE

    return {
        "title": "Test Moon Short",
        "hook": "Imagine Earth without the Moon.",
        "target_duration": 45,
        "verified_facts": [{"fact_id": "F1", "text": "Tides shrink."}],
        "scenes": [
            {
                "scene_id": idx,
                "estimated_duration": 7.5,
                "narration": f"Imagine Earth without the Moon in scene {idx}, ocean tides would shrink dramatically across Earth.",
                "fact_ids": ["F1"],
                "image_prompt": f"{DEFAULT_VISUAL_STYLE}, dramatic dark ocean scene {idx}",
                "animation": "slow_zoom_in",
            }
            for idx in range(1, 7)
        ],
        "description": "Test description",
        "hashtags": ["#Science", "#Moon", "#Space"],
        "review": {"status": "pending_review", "notes": "", "rejection_reason": ""},
    }


class _StubScriptGenerator:
    def __init__(self, scripts_dir: Path) -> None:
        self.scripts_dir = scripts_dir
        self.calls = 0

    def generate(self, topic: str, facts: list[str], *, save: bool = True):
        self.calls += 1
        self.scripts_dir.mkdir(parents=True, exist_ok=True)
        path = self.scripts_dir / "moon_test.json"
        payload = _make_script_payload()
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload, {"scene_count": 1}, path


class _StubVideoComposer:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    def compose(self, audio_manifest_path, image_manifest_path, **kwargs) -> VideoResult:
        self.calls += 1
        if self.fail:
            raise RuntimeError("Simulated video failure")
        out = Path(kwargs.get("output_filename", "composed.mp4"))
        if not out.is_absolute():
            out = Path(image_manifest_path).parent.parent.parent / "videos" / "moon_test" / out.name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"COMPOSED_MP4")
        return VideoResult(
            output_path=out,
            script_id="moon_test",
            duration=10.0,
            width=1080,
            height=1920,
            fps=30.0,
            encoder="h264_nvenc",
            file_size_bytes=12,
            encoding_time=0.5,
        )

    def compose_multishot(self, audio_manifest_path, shot_manifest_path, shot_image_manifest_path, **kwargs) -> VideoResult:
        self.calls += 1
        if self.fail:
            raise RuntimeError("Simulated multishot video failure")
        out = Path(kwargs.get("output_filename", "composed.mp4"))
        if not out.is_absolute():
            out = Path(shot_image_manifest_path).parent.parent.parent / "videos" / "moon_test" / out.name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"MULTISHOT_MP4")
        return VideoResult(
            output_path=out,
            script_id="moon_test",
            duration=10.0,
            width=1080,
            height=1920,
            fps=30.0,
            encoder="h264_nvenc",
            file_size_bytes=13,
            encoding_time=0.5,
            attributions=({"shot_id": 1, "credit": "NASA"},),
        )


class _StubAudioMixer:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def mix(
        self,
        input_video_path,
        output_video_path,
        *,
        music_path=None,
        sfx_manifest_path=None,
        config=None,
    ) -> AudioMixResult:
        self.calls.append({"music_path": music_path, "sfx_manifest_path": sfx_manifest_path})
        out = Path(output_video_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"FINAL_MP4")
        return AudioMixResult(
            output_path=out,
            duration=10.0,
            duration_drift=0.0,
            integrated_lufs=-14.0,
            true_peak_dbtp=-1.0,
            music_applied=music_path is not None or sfx_manifest_path is not None,
            processing_time=0.2,
        )


class TestPipelineOrchestrator(unittest.TestCase):
    def _build_orchestrator(
        self,
        root: Path,
        *,
        video_fail: bool = False,
        mismatch: bool = False,
        enable_music: bool = False,
        music_path: Path | None = None,
    ) -> tuple[PipelineOrchestrator, dict[str, int], _StubVideoComposer, _StubAudioMixer]:
        counts = {"audio": 0, "images": 0, "transcription": 0, "captions": 0}
        order: list[str] = []

        def fake_audio(script_path, **kwargs):
            counts["audio"] += 1
            order.append("audio")
            out_dir = kwargs["output_root"] / kwargs["script_id"]
            out_dir.mkdir(parents=True, exist_ok=True)
            wav = out_dir / "scene_01.wav"
            wav.write_bytes(b"RIFF")
            m = out_dir / "audio_manifest.json"
            m.write_text(json.dumps({"script_id": kwargs["script_id"], "scenes": [{"scene_id": 1, "audio_path": str(wav), "duration": 10.0}]}), encoding="utf-8")
            return {"manifest_path": str(m)}

        def fake_images(script_path, **kwargs):
            counts["images"] += 1
            order.append("images")
            out_dir = kwargs["output_root"] / kwargs["script_id"]
            out_dir.mkdir(parents=True, exist_ok=True)
            png = out_dir / "scene_01.png"
            png.write_bytes(b"\x89PNG")
            m = out_dir / "image_manifest.json"
            m.write_text(json.dumps({"script_id": kwargs["script_id"], "scenes": [{"scene_id": 1, "image_path": str(png)}]}), encoding="utf-8")
            return {"manifest_path": str(m)}

        def fake_transcribe(audio_manifest_path, **kwargs):
            counts["transcription"] += 1
            order.append("transcription")
            out_dir = kwargs["output_root"] / "moon_test"
            out_dir.mkdir(parents=True, exist_ok=True)
            m = out_dir / "transcription_manifest.json"
            m.write_text(
                json.dumps(
                    {
                        "script_id": "moon_test",
                        "needs_review": mismatch,
                        "mismatched_scenes": [1] if mismatch else [],
                    }
                ),
                encoding="utf-8",
            )
            return {"manifest_path": str(m)}

        def fake_captions(t_manifest_path, **kwargs):
            counts["captions"] += 1
            order.append("captions")
            out_dir = kwargs["output_root"] / "moon_test"
            out_dir.mkdir(parents=True, exist_ok=True)
            ass = out_dir / "captions.ass"
            ass.write_text("[Script Info]\nDialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,Hi\n", encoding="utf-8")
            return {"output_path": str(ass)}

        composer = _StubVideoComposer(fail=video_fail)
        mixer = _StubAudioMixer()
        cfg = PipelineConfig(
            outputs_root=root / "outputs",
            use_multishot=False,
            enable_music=enable_music,
            music_path=music_path,
        )
        orch = PipelineOrchestrator(
            config=cfg,
            script_generator=_StubScriptGenerator(cfg.outputs_root / "scripts"),  # type: ignore[arg-type]
            video_composer=composer,  # type: ignore[arg-type]
            audio_mixer=mixer,  # type: ignore[arg-type]
            scene_audio_fn=fake_audio,
            scene_images_fn=fake_images,
            transcribe_scenes_fn=fake_transcribe,
            generate_captions_fn=fake_captions,
        )
        return orch, counts, composer, mixer

    def test_pauses_for_approval_then_runs_and_marks_pending_video_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            orch, counts, composer, mixer = self._build_orchestrator(root)

            state = orch.start("Moon", ["Tides shrink."], job_id="job_1")
            state_path = orch.state_path_for("job_1")
            self.assertEqual(state.status, "pending_script_approval")
            self.assertEqual(counts["audio"], 0)

            # Resume before approval must fail
            with self.assertRaises(PipelineError):
                orch.resume(state_path)

            # Approve script and resume
            review_script_file(state.script_path, "approved", notes="Verified")
            final_state = orch.resume(state_path)

            self.assertEqual(final_state.status, "pending_video_review")
            self.assertEqual(final_state.progress, 1.0)
            self.assertEqual(final_state.video_review["status"], "pending_review")
            self.assertTrue(Path(final_state.final_video_path).exists())
            self.assertEqual(counts, {"audio": 1, "images": 1, "transcription": 1, "captions": 1})
            self.assertEqual(composer.calls, 1)
            self.assertEqual(mixer.calls, [{"music_path": None, "sfx_manifest_path": None}])

            reloaded = load_state(state_path)
            self.assertEqual(reloaded.status, "pending_video_review")

    def test_resume_after_failure_reuses_completed_stages_and_invalidates_on_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            orch, counts, composer, _mixer = self._build_orchestrator(root, video_fail=True)
            state = orch.start("Moon", ["Tides shrink."], job_id="job_2")
            state_path = orch.state_path_for("job_2")
            review_script_file(state.script_path, "approved", notes="OK")

            with self.assertRaises(PipelineError):
                orch.resume(state_path)

            failed_state = load_state(state_path)
            self.assertEqual(failed_state.status, "failed")
            self.assertEqual(failed_state.stages["video"]["status"], "failed")
            self.assertEqual(failed_state.stages["captions"]["status"], "completed")

            # Fix video composer and resume: upstream stages must NOT re-run
            composer.fail = False
            resumed = orch.resume(state_path)
            self.assertEqual(resumed.status, "pending_video_review")
            self.assertEqual(counts, {"audio": 1, "images": 1, "transcription": 1, "captions": 1})
            self.assertEqual(composer.calls, 2)

            # Change image_prompt in script -> images, video, audio_mix re-run; audio/transcription/captions reused
            script_data = json.loads(Path(state.script_path).read_text(encoding="utf-8"))
            script_data["scenes"][0]["image_prompt"] = "Updated prompt, 9:16"
            Path(state.script_path).write_text(json.dumps(script_data, indent=2), encoding="utf-8")

            orch.resume(state_path)
            self.assertEqual(counts, {"audio": 1, "images": 2, "transcription": 1, "captions": 1})
            self.assertEqual(composer.calls, 3)

            # Edit narration via edit_script_file -> resets to pending_review, blocks resume until re-approved,
            # then invalidates audio -> transcription -> captions -> video -> audio_mix while reusing images
            edit_script_file(
                state.script_path,
                scene_edits={
                    1: {
                        "narration": "Imagine Earth without the Moon in scene 1, ocean tides would shrink across the entire globe.",
                    }
                },
            )
            with self.assertRaises(PipelineError):
                orch.resume(state_path)
            review_script_file(state.script_path, "approved", notes="Re-approved after narration edit")

            orch.resume(state_path)
            self.assertEqual(counts, {"audio": 2, "images": 2, "transcription": 2, "captions": 2})
            self.assertEqual(composer.calls, 4)

    def test_stops_on_unresolved_transcription_mismatch_and_supports_music(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            orch, counts, composer, _mixer = self._build_orchestrator(root, mismatch=True)
            state = orch.start("Moon", ["Tides shrink."], job_id="job_3")
            state_path = orch.state_path_for("job_3")
            review_script_file(state.script_path, "approved", notes="OK")

            with self.assertRaises(PipelineError) as ctx:
                orch.resume(state_path)
            self.assertIn("transcription mismatches", str(ctx.exception))
            self.assertEqual(load_state(state_path).status, "paused_for_review")
            self.assertEqual(counts["captions"], 0)
            self.assertEqual(composer.calls, 0)

            # Optional music passed when enabled
            music = root / "bg.wav"
            music.write_bytes(b"RIFF")
            orch_m, _c, _comp, mixer_m = self._build_orchestrator(
                root / "with_music",
                enable_music=True,
                music_path=music,
            )
            st_m = orch_m.start("Moon", ["Tides shrink."], job_id="job_m")
            review_script_file(st_m.script_path, "approved", notes="OK")
            orch_m.resume(orch_m.state_path_for("job_m"))
            self.assertEqual(mixer_m.calls, [{"music_path": music, "sfx_manifest_path": None}])

    def test_phase7a_multishot_visual_review_overlays_sfx_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            outputs_root = root / "outputs"
            ov_manifest = outputs_root / "subtitles" / "moon_test" / "overlay_manifest.json"
            ov_manifest.parent.mkdir(parents=True, exist_ok=True)
            ov_manifest.write_text('{"script_id": "moon_test", "overlays": []}', encoding="utf-8")
            sfx_manifest = outputs_root / "audio" / "moon_test" / "sfx_manifest.json"
            sfx_manifest.parent.mkdir(parents=True, exist_ok=True)
            sfx_manifest.write_text('{"script_id": "moon_test", "effects": []}', encoding="utf-8")

            counts = {"audio": 0, "shot_plan": 0, "shot_images": 0, "transcription": 0, "captions": 0, "overlays": 0}

            def fake_audio(script_path, **kwargs):
                counts["audio"] += 1
                out_dir = kwargs["output_root"] / kwargs["script_id"]
                out_dir.mkdir(parents=True, exist_ok=True)
                wav = out_dir / "scene_01.wav"
                wav.write_bytes(b"RIFF")
                m = out_dir / "audio_manifest.json"
                m.write_text(json.dumps({"script_id": kwargs["script_id"], "scenes": [{"scene_id": 1, "audio_path": str(wav), "duration": 10.0}]}), encoding="utf-8")
                return {"manifest_path": str(m)}

            def fake_plan(script_path, audio_manifest_path, **kwargs):
                counts["shot_plan"] += 1
                out_dir = kwargs["output_root"] / "moon_test"
                out_dir.mkdir(parents=True, exist_ok=True)
                m = out_dir / "shot_manifest.json"
                m.write_text(json.dumps({"script_id": "moon_test", "shots": [{"shot_id": 1, "scene_id": 1, "duration": 10.0}]}), encoding="utf-8")
                return {"manifest_path": str(m)}

            def fake_shot_images(shot_manifest_path, **kwargs):
                counts["shot_images"] += 1
                out_dir = kwargs["output_root"] / "moon_test" / "shots"
                out_dir.mkdir(parents=True, exist_ok=True)
                jpg = out_dir / "shot_01.jpg"
                jpg.write_bytes(b"JPG")
                m = out_dir.parent / "shot_image_manifest.json"
                m.write_text(json.dumps({"script_id": "moon_test", "shots": [{"shot_id": 1, "image_path": str(jpg), "needs_replacement": False}]}), encoding="utf-8")
                return {"manifest_path": str(m)}

            def fake_transcribe(audio_manifest_path, **kwargs):
                counts["transcription"] += 1
                out_dir = kwargs["output_root"] / "moon_test"
                out_dir.mkdir(parents=True, exist_ok=True)
                m = out_dir / "transcription_manifest.json"
                m.write_text(json.dumps({"script_id": "moon_test", "needs_review": False, "mismatched_scenes": []}), encoding="utf-8")
                return {"manifest_path": str(m)}

            def fake_captions(t_manifest_path, **kwargs):
                counts["captions"] += 1
                out_dir = kwargs["output_root"] / "moon_test"
                out_dir.mkdir(parents=True, exist_ok=True)
                ass = out_dir / "captions.ass"
                ass.write_text("[Script Info]\n", encoding="utf-8")
                return {"output_path": str(ass)}

            def fake_overlays(ov_path, **kwargs):
                counts["overlays"] += 1
                ass = Path(kwargs["output_path"])
                ass.write_text("[Script Info]\n", encoding="utf-8")
                return {"output_path": str(ass)}

            composer = _StubVideoComposer()
            mixer = _StubAudioMixer()
            cfg = PipelineConfig(
                outputs_root=outputs_root,
                overlay_manifest_path=ov_manifest,
                sfx_manifest_path=sfx_manifest,
            )
            self.assertTrue(cfg.use_multishot)
            self.assertTrue(cfg.require_visual_review)

            orch = PipelineOrchestrator(
                config=cfg,
                script_generator=_StubScriptGenerator(outputs_root / "scripts"),  # type: ignore[arg-type]
                video_composer=composer,  # type: ignore[arg-type]
                audio_mixer=mixer,  # type: ignore[arg-type]
                scene_audio_fn=fake_audio,
                shot_planner_fn=fake_plan,
                shot_images_fn=fake_shot_images,
                transcribe_scenes_fn=fake_transcribe,
                generate_captions_fn=fake_captions,
                generate_overlays_fn=fake_overlays,
            )

            state = orch.start("Moon", ["Tides shrink."], job_id="job_7a")
            state_path = orch.state_path_for("job_7a")
            review_script_file(state.script_path, "approved", notes="Script OK")

            # First resume pauses at pending_visual_review
            with self.assertRaises(PipelineError) as ctx:
                orch.resume(state_path)
            self.assertIn("Visual review", str(ctx.exception))
            self.assertEqual(load_state(state_path).status, "pending_visual_review")
            self.assertEqual(counts["transcription"], 0)

            # Approve visuals -> resume completes to pending_video_review
            approve_visuals(state_path, notes="All 12 shots look great")
            final_state = orch.resume(state_path)
            self.assertEqual(final_state.status, "pending_video_review")
            self.assertEqual(final_state.progress, 1.0)
            self.assertEqual(final_state.attributions, [{"shot_id": 1, "credit": "NASA"}])
            self.assertEqual(mixer.calls, [{"music_path": None, "sfx_manifest_path": sfx_manifest}])
            self.assertEqual(counts, {"audio": 1, "shot_plan": 1, "shot_images": 1, "transcription": 1, "captions": 1, "overlays": 1})

            # Approve final video
            approved = approve_video(state_path, notes="Ready for human upload")
            self.assertEqual(approved.status, "approved")

            # Editing shot_image_manifest invalidates visual approval and blocks resume
            img_m_path = Path(approved.stages["images"]["output_path"])
            img_m_data = json.loads(img_m_path.read_text(encoding="utf-8"))
            img_m_data["shots"][0]["seed"] = 999
            img_m_path.write_text(json.dumps(img_m_data), encoding="utf-8")
            with self.assertRaises(PipelineError):
                orch.resume(state_path)
            self.assertEqual(load_state(state_path).visual_review["status"], "pending_review")


class _FailingJobStore(JobStore):
    def sync_from_state(self, state, *, state_path=None):
        raise JobStoreError("simulated sqlite failure")


class TestPipelineJobStoreIntegration(unittest.TestCase):
    def test_orchestrator_and_reviews_sync_isolated_job_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            cfg = PipelineConfig(
                outputs_root=outputs_root,
                use_multishot=True,
                require_visual_review=True,
                enable_subtitles=False,
                enable_overlays=False,
                enable_sfx=False,
            )

            fail_audio = True

            def fake_audio(script_path, **kwargs):
                if fail_audio:
                    raise RuntimeError("tts failure")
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
                            "shots": [
                                {
                                    "shot_id": 1,
                                    "image_path": str(img),
                                    "needs_replacement": False,
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                return {"manifest_path": str(out)}

            def fake_transcribe(audio_manifest_path, **kwargs):
                out = outputs_root / "subtitles" / "moon_test" / "transcription_manifest.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(
                    json.dumps(
                        {
                            "script_id": "moon_test",
                            "needs_review": False,
                            "mismatched_scenes": [],
                            "scenes": [],
                        }
                    ),
                    encoding="utf-8",
                )
                return {"manifest_path": str(out)}

            orch = PipelineOrchestrator(
                config=cfg,
                script_generator=_StubScriptGenerator(outputs_root / "scripts"),  # type: ignore[arg-type]
                video_composer=_StubVideoComposer(),  # type: ignore[arg-type]
                audio_mixer=_StubAudioMixer(),  # type: ignore[arg-type]
                scene_audio_fn=fake_audio,
                shot_planner_fn=fake_plan,
                shot_images_fn=fake_shot_images,
                transcribe_scenes_fn=fake_transcribe,
            )

            state = orch.start("Moon", ["Tides shrink."], job_id="job_db_sync")
            state_path = orch.state_path_for("job_db_sync")
            expected_db = outputs_root / "database" / "jobs.db"
            self.assertTrue(expected_db.exists())

            store = JobStore(expected_db)
            row = store.get_job("job_db_sync")
            self.assertIsNotNone(row)
            assert row is not None
            self.assertEqual(row["status"], "pending_script_approval")
            self.assertEqual(row["state_path"], str(state_path))

            review_script_file(state.script_path, "approved", notes="OK")
            with self.assertRaises(PipelineError):
                orch.resume(state_path)
            failed_row = store.get_job("job_db_sync")
            assert failed_row is not None
            self.assertEqual(failed_row["status"], "failed")

            fail_audio = False
            with self.assertRaises(PipelineError):
                orch.resume(state_path)
            visual_row = store.get_job("job_db_sync")
            assert visual_row is not None
            self.assertEqual(visual_row["status"], "pending_visual_review")

            reject_visuals(state_path, rejection_reason="Retry shot 1")
            rejected_visual_row = store.get_job("job_db_sync")
            assert rejected_visual_row is not None
            self.assertEqual(rejected_visual_row["status"], "pending_visual_review")

            approve_visuals(state_path, notes="Looks good")
            final_state = orch.resume(state_path)
            pending_video_row = store.get_job("job_db_sync")
            assert pending_video_row is not None
            self.assertEqual(pending_video_row["status"], "pending_video_review")
            self.assertEqual(pending_video_row["progress"], 1.0)
            self.assertEqual(
                pending_video_row["final_video_path"], final_state.final_video_path
            )

            reject_video(state_path, rejection_reason="Needs trim")
            rejected_video_row = store.get_job("job_db_sync")
            assert rejected_video_row is not None
            self.assertEqual(rejected_video_row["status"], "rejected")

            approve_video(state_path, notes="Ready")
            approved_row = store.get_job("job_db_sync")
            assert approved_row is not None
            self.assertEqual(approved_row["status"], "approved")

    def test_job_store_failure_logs_warning_without_interrupting_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            cfg = PipelineConfig(outputs_root=outputs_root)
            failing_store = _FailingJobStore(outputs_root / "database" / "jobs.db")
            orch = PipelineOrchestrator(
                config=cfg,
                script_generator=_StubScriptGenerator(outputs_root / "scripts"),  # type: ignore[arg-type]
                job_store=failing_store,
            )

            with self.assertLogs("src.pipeline.orchestrator", level="WARNING") as logs:
                state = orch.start("Moon", ["Tides shrink."], job_id="job_warn")

            self.assertEqual(state.status, "pending_script_approval")
            state_path = orch.state_path_for("job_warn")
            self.assertTrue(state_path.exists())
            self.assertTrue(any("Failed to sync job 'job_warn'" in msg for msg in logs.output))

            final_video = outputs_root / "videos" / "job_warn" / "final.mp4"
            final_video.parent.mkdir(parents=True, exist_ok=True)
            final_video.write_bytes(b"MP4")
            persisted = load_state(state_path)
            persisted.stages["video"]["status"] = "completed"
            persisted.stages["audio_mix"]["status"] = "completed"
            persisted.final_video_path = str(final_video)
            state_path.write_text(
                json.dumps(persisted.to_dict(), indent=2), encoding="utf-8"
            )

            with self.assertLogs("src.pipeline.orchestrator", level="WARNING") as review_logs:
                approved = approve_video(state_path, notes="OK", job_store=failing_store)

            self.assertEqual(approved.status, "approved")
            self.assertEqual(load_state(state_path).status, "approved")
            self.assertTrue(
                any("Failed to sync job 'job_warn'" in msg for msg in review_logs.output)
            )

    def test_visual_approval_preserved_after_shot_manifest_sync_and_safeguard_intact(self) -> None:
        from src.pipeline.orchestrator import _sha256_json
        from src.pipeline.state import save_state

        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            cfg = PipelineConfig(
                outputs_root=outputs_root,
                use_multishot=True,
                require_visual_review=True,
                enable_subtitles=False,
                enable_overlays=False,
                enable_sfx=False,
            )
            counts = {"shot_images": 0}

            def fake_audio(script_path, **kwargs):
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
                            "shots": [
                                {
                                    "shot_id": 1,
                                    "scene_id": 1,
                                    "duration": 3.0,
                                    "image_prompt": "initial prompt",
                                    "needs_replacement": False,
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                return {"manifest_path": str(out)}

            def fake_shot_images(shot_manifest_path, **kwargs):
                counts["shot_images"] += 1
                out = outputs_root / "images" / "moon_test" / "shot_image_manifest.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                img = out.parent / "shot_01.png"
                img.write_bytes(b"PNG")
                out.write_text(
                    json.dumps(
                        {
                            "script_id": "moon_test",
                            "shots": [
                                {
                                    "shot_id": 1,
                                    "image_path": str(img),
                                    "needs_replacement": False,
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                return {"manifest_path": str(out)}

            def fake_transcribe(audio_manifest_path, **kwargs):
                out = outputs_root / "subtitles" / "moon_test" / "transcription_manifest.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(
                    json.dumps(
                        {
                            "script_id": "moon_test",
                            "needs_review": False,
                            "mismatched_scenes": [],
                            "scenes": [],
                        }
                    ),
                    encoding="utf-8",
                )
                return {"manifest_path": str(out)}

            orch = PipelineOrchestrator(
                config=cfg,
                script_generator=_StubScriptGenerator(outputs_root / "scripts"),  # type: ignore[arg-type]
                video_composer=_StubVideoComposer(),  # type: ignore[arg-type]
                audio_mixer=_StubAudioMixer(),  # type: ignore[arg-type]
                scene_audio_fn=fake_audio,
                shot_planner_fn=fake_plan,
                shot_images_fn=fake_shot_images,
                transcribe_scenes_fn=fake_transcribe,
            )

            state = orch.start("Moon", ["Tides shrink."], job_id="job_vr_sync")
            state_path = orch.state_path_for("job_vr_sync")
            review_script_file(state.script_path, "approved", notes="OK")

            with self.assertRaises(PipelineError):
                orch.resume(state_path)
            self.assertEqual(counts["shot_images"], 1)

            # Simulate shot replacement / flag update in Visual Review with synced images.input_hash
            current_state = load_state(state_path)
            shot_manifest_path = Path(current_state.stages["shot_plan"]["output_path"])
            shot_manifest = json.loads(shot_manifest_path.read_text(encoding="utf-8"))
            shot_manifest["shots"][0]["image_prompt"] = "replaced prompt"
            shot_manifest_path.write_text(json.dumps(shot_manifest), encoding="utf-8")

            current_state.stages["images"]["input_hash"] = _sha256_json(
                {"shot_manifest": shot_manifest_path.read_text(encoding="utf-8")}
            )
            save_state(current_state, state_path)

            approve_visuals(state_path, notes="Replacement verified")
            final_state = orch.resume(state_path)
            self.assertEqual(final_state.status, "pending_video_review")
            self.assertEqual(counts["shot_images"], 1)

            # Safeguard: un-synced shot_manifest mutation still invalidates visual approval
            shot_manifest["shots"][0]["image_prompt"] = "unsynced edit"
            shot_manifest_path.write_text(json.dumps(shot_manifest), encoding="utf-8")
            with self.assertRaises(PipelineError) as ctx:
                orch.resume(state_path)
            self.assertIn("Visual review approval required", str(ctx.exception))

    def test_orchestrator_transcription_review_resolution_and_stale_safeguard(self) -> None:
        from src.subtitles.scene_transcription import resolve_transcription_review

        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            cfg = PipelineConfig(
                outputs_root=outputs_root,
                use_multishot=True,
                require_visual_review=True,
                enable_subtitles=False,
                enable_overlays=False,
                enable_sfx=False,
            )

            def fake_audio(script_path, **kwargs):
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
                            "shots": [
                                {
                                    "shot_id": 1,
                                    "image_path": str(img),
                                    "needs_replacement": False,
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                return {"manifest_path": str(out)}

            def fake_transcribe_mismatch(audio_manifest_path, **kwargs):
                out = outputs_root / "subtitles" / "moon_test" / "transcription_manifest.json"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(
                    json.dumps(
                        {
                            "script_id": "moon_test",
                            "audio_manifest_path": str(audio_manifest_path),
                            "needs_review": True,
                            "mismatched_scenes": [1],
                            "scenes": [
                                {
                                    "scene_id": 1,
                                    "has_mismatch": True,
                                    "transcribed_text": "bad text",
                                    "expected_narration": "good text",
                                    "word_match_ratio": 0.5,
                                    "words": [
                                        {
                                            "word": "bad",
                                            "start": 0.0,
                                            "end": 0.4,
                                            "global_start": 0.0,
                                            "global_end": 0.4,
                                        }
                                    ],
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                return {"manifest_path": str(out)}

            orch = PipelineOrchestrator(
                config=cfg,
                script_generator=_StubScriptGenerator(outputs_root / "scripts"),  # type: ignore[arg-type]
                video_composer=_StubVideoComposer(),  # type: ignore[arg-type]
                audio_mixer=_StubAudioMixer(),  # type: ignore[arg-type]
                scene_audio_fn=fake_audio,
                shot_planner_fn=fake_plan,
                shot_images_fn=fake_shot_images,
                transcribe_scenes_fn=fake_transcribe_mismatch,
            )

            state = orch.start("Moon", ["Tides shrink."], job_id="job_tr_flow")
            state_path = orch.state_path_for("job_tr_flow")
            review_script_file(state.script_path, "approved", notes="OK")

            with self.assertRaises(PipelineError):
                orch.resume(state_path)
            approve_visuals(state_path, notes="Visuals OK")

            # Unresolved mismatch pauses at paused_for_review
            with self.assertRaises(PipelineError):
                orch.resume(state_path)
            paused = load_state(state_path)
            self.assertEqual(paused.status, "paused_for_review")
            self.assertEqual(paused.visual_review["status"], "approved")

            # Resolve mismatch and resume to pending_video_review
            t_path = Path(paused.stages["transcription"]["output_path"])
            a_path = Path(paused.stages["audio"]["output_path"])
            resolve_transcription_review(
                t_path,
                notes="Verified pronunciation",
                confirmed=True,
                audio_manifest_path=a_path,
            )
            final_state = orch.resume(state_path)
            self.assertEqual(final_state.status, "pending_video_review")
            self.assertEqual(final_state.visual_review["status"], "approved")

    def test_intelligent_state_initialization_progress_and_invalidation(self) -> None:
        from src.pipeline.state import (
            INTELLIGENT_PIPELINE_STAGES,
            INTELLIGENT_PRE_STAGES,
            PIPELINE_STAGES,
            PipelineState,
        )

        # Legacy state loading preserves 9-stage progress calculation
        legacy_dict = {
            "job_id": "legacy_1",
            "topic": "Legacy Topic",
            "stages": {"script": {"status": "completed"}},
        }
        legacy_state = PipelineState.from_dict(legacy_dict)
        self.assertEqual(legacy_state.pipeline_mode, "legacy")
        self.assertEqual(tuple(legacy_state.stages.keys()), PIPELINE_STAGES)
        legacy_state.recalculate_progress()
        self.assertEqual(legacy_state.progress, round(1 / 9, 3))

        # Intelligent mode initializes all 13 stages and calculates progress over 13
        intel = PipelineState(
            job_id="intel_1",
            topic="What if sound traveled in space?",
            pipeline_mode="intelligent",
            status="pending_evidence_approval",
            query_plan_path="outputs/research/qp.json",
            research_report_path="outputs/research/res.json",
            evidence_report_path="outputs/research/ev.json",
            verification_report_path="outputs/research/ver.json",
            reviewed_evidence_path="outputs/research/rev.json",
            evidence_review={"status": "approved", "approved_hash": "abc123", "notes": "OK", "rejection_reason": ""},
        )
        self.assertEqual(tuple(intel.stages.keys()), INTELLIGENT_PIPELINE_STAGES)
        for pre in INTELLIGENT_PRE_STAGES:
            intel.stages[pre]["status"] = "completed"
        intel.stages["script"]["status"] = "completed"
        intel.stages["audio"]["status"] = "completed"
        intel.recalculate_progress()
        self.assertEqual(intel.progress, round(6 / 13, 3))

        # Script-only invalidation preserves evidence approval and verification report path
        intel.invalidate_from("script")
        self.assertEqual(intel.stages["script"]["status"], "invalidated")
        self.assertEqual(intel.stages["audio"]["status"], "invalidated")
        self.assertEqual(intel.stages["verification"]["status"], "completed")
        self.assertEqual(intel.evidence_review["status"], "approved")
        self.assertEqual(intel.evidence_review["approved_hash"], "abc123")
        self.assertEqual(intel.reviewed_evidence_path, "outputs/research/rev.json")
        self.assertEqual(intel.verification_report_path, "outputs/research/ver.json")

        # Research invalidation resets evidence approval and clears affected downstream report paths
        intel.invalidate_from("research")
        self.assertEqual(intel.stages["research"]["status"], "invalidated")
        self.assertEqual(intel.stages["evidence_extraction"]["status"], "invalidated")
        self.assertEqual(intel.stages["verification"]["status"], "invalidated")
        self.assertEqual(intel.evidence_review["status"], "pending_review")
        self.assertEqual(intel.evidence_review["approved_hash"], "")
        self.assertEqual(intel.reviewed_evidence_path, "")
        self.assertEqual(intel.research_report_path, "")
        self.assertEqual(intel.evidence_report_path, "")
        self.assertEqual(intel.verification_report_path, "")
        self.assertEqual(intel.query_plan_path, "outputs/research/qp.json")

        # Round-trip serialization preserves intelligent fields
        roundtrip = PipelineState.from_dict(intel.to_dict())
        self.assertEqual(roundtrip.pipeline_mode, "intelligent")
        self.assertEqual(roundtrip.query_plan_path, "outputs/research/qp.json")
        self.assertEqual(roundtrip.verification_report_path, "")

    def test_intelligent_research_pipeline_execution_resume_and_usage_attribution(self) -> None:
        import types as py_types
        from unittest.mock import MagicMock
        from src.llm.gemini_client import GeminiClient

        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            cfg = PipelineConfig(
                outputs_root=outputs_root,
                pipeline_mode="intelligent",
                gemini_usage_db_path=outputs_root / "database" / "gemini_usage.db",
            )

            mock_sdk = MagicMock()
            mock_sdk.models.generate_content.side_effect = [
                # 1. QueryPlanner
                py_types.SimpleNamespace(
                    text=json.dumps(
                        {
                            "scenario_assumptions": ["Earth stops rotating for 5 seconds"],
                            "scientific_principles": ["Inertia"],
                            "required_evidence": ["Earth equatorial speed"],
                            "optional_evidence": [],
                            "knowledge_gaps": [],
                            "queries": ["Earth equatorial rotation speed"],
                        }
                    ),
                    usage_metadata=py_types.SimpleNamespace(
                        prompt_token_count=40, candidates_token_count=30, total_token_count=70
                    ),
                ),
                # 2. EvidenceExtractor
                py_types.SimpleNamespace(
                    text=json.dumps(
                        {
                            "facts": [
                                {
                                    "claim": "At the equator, Earth rotates eastward at about 465 meters per second.",
                                    "source_ids": ["wikipedia:1"],
                                    "supporting_quotes": [
                                        "At the equator, Earth rotates eastward at about 465 meters per second."
                                    ],
                                    "classification": "established_fact",
                                    "conditions_or_limitations": "Applies at equator.",
                                }
                            ]
                        }
                    ),
                    usage_metadata=py_types.SimpleNamespace(
                        prompt_token_count=80, candidates_token_count=50, total_token_count=130
                    ),
                ),
                # 3. FactVerifier
                py_types.SimpleNamespace(
                    text=json.dumps(
                        {
                            "assessments": [
                                {
                                    "fact_id": "F1",
                                    "verification_status": "supported",
                                    "reasoning_summary": "Matches source excerpt.",
                                }
                            ],
                            "covered_required_evidence": ["Earth equatorial speed"],
                            "missing_essential_evidence": [],
                        }
                    ),
                    usage_metadata=py_types.SimpleNamespace(
                        prompt_token_count=90, candidates_token_count=40, total_token_count=130
                    ),
                ),
            ]

            fake_research = MagicMock()

            def _fake_research(topic: str, queries=None, save: bool = True) -> dict:
                r_dir = outputs_root / "research"
                r_dir.mkdir(parents=True, exist_ok=True)
                r_path = r_dir / "research_report_test.json"
                payload = {
                    "topic": topic,
                    "evidence_candidates": [
                        {
                            "source_id": "wikipedia:1",
                            "title": "Earth rotation",
                            "content_kind": "excerpt",
                            "excerpt": "At the equator, Earth rotates eastward at about 465 meters per second.",
                        }
                    ],
                    "report_path": str(r_path),
                }
                r_path.write_text(json.dumps(payload), encoding="utf-8")
                return payload

            fake_research.research.side_effect = _fake_research

            def _client_factory(*, feature: str, job_id: str, usage_tracker) -> GeminiClient:
                return GeminiClient(
                    client=mock_sdk,
                    usage_tracker=usage_tracker,
                    feature=feature,
                    job_id=job_id,
                )

            stub_script_gen = MagicMock()
            orch = PipelineOrchestrator(
                config=cfg,
                script_generator=stub_script_gen,
                gemini_client_factory=_client_factory,
                research_orchestrator=fake_research,
            )

            state = orch.start("What if Earth stopped rotating?", job_id="job_intel_1")
            self.assertEqual(state.status, "pending_evidence_approval")
            self.assertTrue(Path(state.query_plan_path).exists())
            self.assertTrue(Path(state.research_report_path).exists())
            self.assertTrue(Path(state.evidence_report_path).exists())
            self.assertTrue(Path(state.verification_report_path).exists())
            stub_script_gen.generate.assert_not_called()

            # Shared GeminiUsageStore recorded all 3 features for job_intel_1
            summary = orch._get_gemini_usage_store().get_usage_summary()
            self.assertEqual(summary["daily"]["requests"], 3)
            self.assertEqual(
                set(summary["daily"]["by_feature"].keys()),
                {"query_planning", "evidence_extraction", "fact_verification"},
            )

            # Resume without approval blocks script generation and does NOT re-call APIs
            state_path = orch.state_path_for("job_intel_1")
            with self.assertRaises(PipelineError):
                orch.resume(state_path)
            self.assertEqual(mock_sdk.models.generate_content.call_count, 3)
            fake_research.research.assert_called_once()
            stub_script_gen.generate.assert_not_called()

    def test_intelligent_research_insufficient_evidence_and_api_failure_never_fallback_to_unverified_script(self) -> None:
        import types as py_types
        from unittest.mock import MagicMock
        from src.llm.gemini_client import GeminiClient

        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            cfg = PipelineConfig(
                outputs_root=outputs_root,
                pipeline_mode="intelligent",
                gemini_usage_db_path=outputs_root / "database" / "gemini_usage.db",
            )

            # Case 1: API failure during evidence_extraction
            mock_sdk = MagicMock()
            mock_sdk.models.generate_content.side_effect = [
                py_types.SimpleNamespace(
                    text=json.dumps(
                        {
                            "scenario_assumptions": ["A1"],
                            "scientific_principles": ["P1"],
                            "required_evidence": ["E1"],
                            "queries": ["Q1"],
                        }
                    ),
                    usage_metadata=py_types.SimpleNamespace(prompt_token_count=10, candidates_token_count=10, total_token_count=20),
                ),
                RuntimeError("401 unauthorized API_KEY_INVALID"),
            ]
            fake_research = MagicMock()

            def _fake_res(topic: str, queries=None, save: bool = True) -> dict:
                r_dir = outputs_root / "research"
                r_dir.mkdir(parents=True, exist_ok=True)
                p = r_dir / "res.json"
                payload = {"topic": topic, "evidence_candidates": [{"source_id": "w:1", "title": "T", "content_kind": "excerpt", "excerpt": "Text excerpt."}], "report_path": str(p)}
                p.write_text(json.dumps(payload), encoding="utf-8")
                return payload

            fake_research.research.side_effect = _fake_res
            stub_script_gen = MagicMock()

            orch = PipelineOrchestrator(
                config=cfg,
                script_generator=stub_script_gen,
                gemini_client_factory=lambda feature, job_id, usage_tracker: GeminiClient(
                    client=mock_sdk, usage_tracker=usage_tracker, feature=feature, job_id=job_id
                ),
                research_orchestrator=fake_research,
            )

            with self.assertRaises(PipelineError):
                orch.start("What if?", job_id="job_fail_api")
            failed_state = load_state(orch.state_path_for("job_fail_api"))
            self.assertEqual(failed_state.status, "failed")
            self.assertEqual(failed_state.stages["query_planning"]["status"], "completed")
            self.assertEqual(failed_state.stages["research"]["status"], "completed")
            self.assertEqual(failed_state.stages["evidence_extraction"]["status"], "failed")
            stub_script_gen.generate.assert_not_called()

            # Resume after fixing API key reuses completed query_planning & research without repeating them
            mock_sdk.models.generate_content.side_effect = [
                py_types.SimpleNamespace(
                    text=json.dumps({"facts": [{"claim": "Text excerpt claim.", "source_ids": ["w:1"], "supporting_quotes": ["Text excerpt."], "classification": "established_fact"}]}),
                    usage_metadata=py_types.SimpleNamespace(prompt_token_count=10, candidates_token_count=10, total_token_count=20),
                ),
                py_types.SimpleNamespace(
                    text=json.dumps({"assessments": [], "covered_required_evidence": [], "missing_essential_evidence": ["E1"]}),
                    usage_metadata=py_types.SimpleNamespace(prompt_token_count=10, candidates_token_count=10, total_token_count=20),
                ),
            ]
            # Verification returns insufficient_evidence -> raises PipelineError & blocks script gen
            with self.assertRaises(PipelineError):
                orch.resume(orch.state_path_for("job_fail_api"))
            self.assertEqual(fake_research.research.call_count, 1)
            stub_script_gen.generate.assert_not_called()

    def test_intelligent_enhanced_script_generation_approval_fallback_and_invalidation(self) -> None:
        import types as py_types
        from unittest.mock import MagicMock, patch
        from src.llm.gemini_client import GeminiClient
        from src.pipeline.state import PipelineState, save_state
        from src.research.review import approve_evidence
        from src.scripts.generator import DEFAULT_VISUAL_STYLE

        style = DEFAULT_VISUAL_STYLE
        valid_raw_script = {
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
                    "fact_ids": ["F1"],
                },
                {
                    "narration": "Inertia would keep unanchored oceans and air surging eastward across continents at terrifying speed.",
                    "image_prompt": f"Massive supersonic wind currents sweeping across coastal cities from above, {style}",
                    "fact_ids": ["F1"],
                },
                {
                    "narration": "Near the equator, those relative winds would roar past 465 meters per second, faster than sound.",
                    "image_prompt": f"Shockwave ripples tearing across tropical ocean and clouds at dusk, {style}",
                    "fact_ids": ["F1"],
                },
                {
                    "narration": "Even during five brief seconds, extreme shear winds would batter everything resting on the ground.",
                    "image_prompt": f"Swirling global storm fronts seen from low Earth orbit at sunrise, {style}",
                    "fact_ids": ["F1"],
                },
                {
                    "narration": "You never feel that 465 meter per second race because the ground and air move together.",
                    "image_prompt": f"Calm sunlit blue Earth spinning smoothly in deep space, {style}",
                    "fact_ids": ["F1"],
                },
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            research_dir = outputs_root / "research"
            research_dir.mkdir(parents=True, exist_ok=True)
            ver_path = research_dir / "ver_script_test.json"
            ver_path.write_text(
                json.dumps(
                    {
                        "topic": "What if Earth stopped rotating for 5 seconds?",
                        "status": "verified_pending_human_approval",
                        "verified": False,
                        "required_evidence": ["Equatorial rotational speed"],
                        "missing_essential_evidence": [],
                        "claims": [
                            {
                                "fact_id": "F1",
                                "original_claim": "Earth rotates at 465 m/s.",
                                "classification": "established_fact",
                                "verification_status": "supported",
                                "source_ids": ["wikipedia:201"],
                                "supporting_quotes": ["Earth rotates eastward at about 465 meters per second."],
                                "conditions_or_limitations": "Applies at equator.",
                                "corrected_claim": "",
                                "corrected_claim_verified": False,
                                "verified": False,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            cfg = PipelineConfig(
                outputs_root=outputs_root,
                pipeline_mode="intelligent",
                gemini_usage_db_path=outputs_root / "database" / "gemini_usage.db",
            )
            state_path = outputs_root / "pipeline" / "job_enh_1" / "pipeline_state.json"
            state = PipelineState(
                job_id="job_enh_1",
                topic="What if Earth stopped rotating for 5 seconds?",
                pipeline_mode="intelligent",
                status="pending_evidence_approval",
                verification_report_path=str(ver_path),
                config_snapshot=cfg.to_dict(),
            )
            for pre in ("query_planning", "research", "evidence_extraction", "verification"):
                state.stages[pre]["status"] = "completed"
                state.stages[pre]["output_path"] = str(ver_path)
            save_state(state, state_path)

            approve_evidence(
                state_path,
                decisions={
                    "F1": {
                        "decision": "revise",
                        "revised_claim": "At the equator, Earth rotates eastward at about 465 m/s.",
                        "limitations": "Equatorial surface only.",
                    }
                },
            )

            mock_sdk = MagicMock()
            mock_sdk.models.generate_content.return_value = py_types.SimpleNamespace(
                text=json.dumps(valid_raw_script),
                usage_metadata=py_types.SimpleNamespace(
                    prompt_token_count=150, candidates_token_count=120, total_token_count=270
                ),
            )
            orch = PipelineOrchestrator(
                config=cfg,
                gemini_client_factory=lambda feature, job_id, usage_tracker: GeminiClient(
                    client=mock_sdk, usage_tracker=usage_tracker, feature=feature, job_id=job_id
                ),
            )

            paused = orch.resume(state_path)
            self.assertEqual(paused.status, "pending_script_approval")
            self.assertTrue(Path(paused.script_path).exists())
            self.assertEqual(
                paused.stages["script"]["generation_metadata"]["engine"],
                "gemini",
            )
            script_json = json.loads(Path(paused.script_path).read_text(encoding="utf-8"))
            self.assertEqual(script_json["review"]["status"], "pending_review")
            self.assertEqual(
                script_json["verified_facts"][0]["text"],
                "At the equator, Earth rotates eastward at about 465 m/s.",
            )
            self.assertIn(
                "Equatorial surface only.",
                script_json["verified_facts"][0]["conditions_or_limitations"],
            )

            summary = orch._get_gemini_usage_store().get_usage_summary()
            self.assertEqual(summary["daily"]["by_feature"]["script_generation"]["requests"], 1)

            # Resuming again before script approval blocks without duplicate generation
            with self.assertRaises(PipelineError):
                orch.resume(state_path)
            self.assertEqual(mock_sdk.models.generate_content.call_count, 1)

            # Tampering with reviewed evidence blocks resume and resets approval
            rev_path = Path(paused.reviewed_evidence_path)
            rev_path.write_text(rev_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(PipelineError):
                orch.resume(state_path)
            self.assertEqual(mock_sdk.models.generate_content.call_count, 1)

            # Re-approving evidence invalidates script and allows Ollama fallback when Gemini fails
            approve_evidence(
                state_path,
                decisions={
                    "F1": {
                        "decision": "revise",
                        "revised_claim": "At the equator, Earth rotates eastward at ~465 m/s.",
                    }
                },
            )
            mock_sdk.models.generate_content.side_effect = RuntimeError("401 API_KEY_INVALID")
            with patch("src.scripts.enhanced_generator.OllamaClient") as mock_ollama_cls:
                mock_ollama_cls.return_value.generate_json.return_value = valid_raw_script
                fb_state = orch.resume(state_path)
                self.assertEqual(fb_state.status, "pending_script_approval")
                self.assertEqual(
                    fb_state.stages["script"]["generation_metadata"]["engine"],
                    "ollama",
                )
                self.assertTrue(
                    fb_state.stages["script"]["generation_metadata"]["fallback_used"]
                )

    def test_intelligent_shot_planning_usage_attribution_resume_and_fallback(self) -> None:
        import types as py_types
        from unittest.mock import MagicMock
        from src.llm.gemini_client import GeminiClient
        from src.pipeline.state import PipelineState, save_state
        from src.research.review import approve_evidence
        from src.visuals.shot_planner import (
            CAMERA_MOVEMENTS,
            SHOT_TYPES,
            compute_shot_count,
        )

        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            research_dir = outputs_root / "research"
            research_dir.mkdir(parents=True, exist_ok=True)
            ver_path = research_dir / "ver_shot_test.json"
            ver_path.write_text(
                json.dumps(
                    {
                        "topic": "What if Earth stopped rotating?",
                        "status": "verified_pending_human_approval",
                        "verified": False,
                        "required_evidence": ["Equatorial rotational speed"],
                        "missing_essential_evidence": [],
                        "claims": [
                            {
                                "fact_id": "F1",
                                "original_claim": "Earth rotates at 465 m/s at the equator.",
                                "classification": "established_fact",
                                "verification_status": "supported",
                                "source_ids": ["wikipedia:201"],
                                "supporting_quotes": ["Earth rotates eastward at about 465 meters per second."],
                                "conditions_or_limitations": "",
                                "corrected_claim": "",
                                "corrected_claim_verified": False,
                                "verified": False,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            script_dir = outputs_root / "scripts"
            script_dir.mkdir(parents=True, exist_ok=True)
            script_path = script_dir / "earth_shot_test.json"
            script_payload = _make_script_payload()
            script_payload["review"] = {"status": "approved", "notes": "OK", "rejection_reason": ""}
            script_path.write_text(json.dumps(script_payload, indent=2), encoding="utf-8")

            cfg = PipelineConfig(
                outputs_root=outputs_root,
                pipeline_mode="intelligent",
                gemini_usage_db_path=outputs_root / "database" / "gemini_usage.db",
            )
            state_path = outputs_root / "pipeline" / "job_shot_1" / "pipeline_state.json"
            state = PipelineState(
                job_id="job_shot_1",
                topic="What if Earth stopped rotating?",
                pipeline_mode="intelligent",
                status="pending_script_approval",
                verification_report_path=str(ver_path),
                script_path=str(script_path),
                config_snapshot=cfg.to_dict(),
            )
            for pre in ("query_planning", "research", "evidence_extraction", "verification"):
                state.stages[pre]["status"] = "completed"
                state.stages[pre]["output_path"] = str(ver_path)
            save_state(state, state_path)

            approve_evidence(state_path, decisions={"F1": {"decision": "approve"}})
            # Mark script completed with matching input hash so resume proceeds to audio & shot_plan
            loaded = load_state(state_path)
            loaded.stages["script"]["status"] = "completed"
            loaded.stages["script"]["output_path"] = str(script_path)
            from src.pipeline.orchestrator import _sha256_json

            loaded.stages["script"]["input_hash"] = _sha256_json(
                {
                    "approved_hash": loaded.evidence_review.get("approved_hash", ""),
                    "original_report_hash": loaded.evidence_review.get("original_report_hash", ""),
                    "ollama_model": cfg.ollama_model,
                }
            )
            save_state(loaded, state_path)

            def fake_audio(s_path: Path, **kwargs) -> dict:
                a_dir = outputs_root / "audio" / s_path.stem
                a_dir.mkdir(parents=True, exist_ok=True)
                scenes = []
                t = 0.0
                for i in range(1, 7):
                    wav = a_dir / f"scene_{i:02d}.wav"
                    wav.write_bytes(b"RIFF")
                    scenes.append(
                        {"scene_id": i, "audio_path": str(wav), "duration": 5.0, "start_time": t, "end_time": t + 5.0}
                    )
                    t += 5.0
                out = a_dir / "audio_manifest.json"
                out.write_text(
                    json.dumps({"script_id": s_path.stem, "total_duration": t, "scenes": scenes}),
                    encoding="utf-8",
                )
                return {"manifest_path": str(out)}

            def fake_shot_images(sm_path: Path, **kwargs) -> dict:
                sm = json.loads(sm_path.read_text(encoding="utf-8"))
                img_dir = outputs_root / "images" / sm["script_id"] / "shots"
                img_dir.mkdir(parents=True, exist_ok=True)
                shots_out = []
                for s in sm["shots"]:
                    p = img_dir / f"shot_{s['shot_id']:02d}.png"
                    p.write_bytes(b"PNG")
                    shots_out.append({**s, "image_path": str(p), "needs_replacement": False})
                out = outputs_root / "images" / sm["script_id"] / "shot_image_manifest.json"
                out.write_text(json.dumps({"shots": shots_out}), encoding="utf-8")
                return {"manifest_path": str(out)}

            # Precompute expected shot count: 6 scenes * compute_shot_count(5.0)=2 -> 12 shots
            total_expected = sum(compute_shot_count(5.0) for _ in range(6))
            gemini_shots = [
                {
                    "shot_id": idx,
                    "visual_subject": f"Earth rotation visual shot {idx}",
                    "shot_type": SHOT_TYPES[idx % len(SHOT_TYPES)],
                    "camera_movement": CAMERA_MOVEMENTS[idx % len(CAMERA_MOVEMENTS)],
                }
                for idx in range(1, total_expected + 1)
            ]
            mock_sdk = MagicMock()
            mock_sdk.models.generate_content.return_value = py_types.SimpleNamespace(
                text=json.dumps({"shots": gemini_shots}),
                usage_metadata=py_types.SimpleNamespace(
                    prompt_token_count=200, candidates_token_count=150, total_token_count=350
                ),
            )

            orch = PipelineOrchestrator(
                config=cfg,
                scene_audio_fn=fake_audio,
                shot_images_fn=fake_shot_images,
                gemini_client_factory=lambda feature, job_id, usage_tracker: GeminiClient(
                    client=mock_sdk, usage_tracker=usage_tracker, feature=feature, job_id=job_id
                ),
            )

            # Pauses at pending_visual_review after shot_plan & images
            with self.assertRaises(PipelineError):
                orch.resume(state_path)

            after_plan = load_state(state_path)
            self.assertEqual(after_plan.status, "pending_visual_review")
            self.assertEqual(after_plan.stages["shot_plan"]["status"], "completed")
            self.assertEqual(after_plan.stages["shot_plan"]["planning_metadata"]["engine"], "gemini")
            self.assertEqual(
                after_plan.stages["shot_plan"]["planning_metadata"]["token_usage"]["total_tokens"],
                350,
            )
            summary = orch._get_gemini_usage_store().get_usage_summary()
            self.assertEqual(summary["daily"]["by_feature"]["shot_planning"]["requests"], 1)

            # Resume again without approval -> does NOT re-call Gemini for shot_plan
            with self.assertRaises(PipelineError):
                orch.resume(state_path)
            self.assertEqual(mock_sdk.models.generate_content.call_count, 1)

            # Invalidate shot_plan and verify deterministic fallback when Gemini fails
            after_plan.invalidate_from("shot_plan")
            save_state(after_plan, state_path)
            mock_sdk.models.generate_content.side_effect = RuntimeError("401 API_KEY_INVALID")
            with self.assertRaises(PipelineError):
                orch.resume(state_path)
            fb_state = load_state(state_path)
            self.assertEqual(fb_state.stages["shot_plan"]["planning_metadata"]["engine"], "deterministic")
            self.assertTrue(fb_state.stages["shot_plan"]["planning_metadata"]["fallback_used"])


if __name__ == "__main__":
    unittest.main()
