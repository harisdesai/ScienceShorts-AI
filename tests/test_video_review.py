"""Focused regression tests for Video Review helpers and approval safeguards."""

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
    PipelineError,
    PipelineState,
    approve_video,
    reject_video,
    save_state,
)
from src.storage import JobStore  # noqa: E402
from src.video.ffmpeg_client import FFmpegExecutionError  # noqa: E402


def _import_dashboard():
    with patch.dict(sys.modules, {"streamlit": MagicMock()}):
        if "dashboard" in sys.modules:
            return importlib.reload(sys.modules["dashboard"])
        return importlib.import_module("dashboard")


class _StubFFmpegClient:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail

    def probe_video(self, video_path: Path | str) -> dict[str, object]:
        if self.fail:
            raise FFmpegExecutionError("moov atom not found")
        return {
            "width": 1080,
            "height": 1920,
            "fps": 30.0,
            "video_codec": "h264",
            "pix_fmt": "yuv420p",
            "audio_codec": "aac",
            "duration": 42.5,
        }


class TestVideoReview(unittest.TestCase):
    def test_probe_video_metadata_valid_missing_and_corrupt(self) -> None:
        dashboard = _import_dashboard()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            missing_meta, missing_err = dashboard._probe_video_metadata(
                root / "missing.mp4", client=_StubFFmpegClient()
            )
            self.assertIsNone(missing_meta)
            self.assertIn("not found", missing_err or "")

            empty_file = root / "empty.mp4"
            empty_file.write_bytes(b"")
            empty_meta, empty_err = dashboard._probe_video_metadata(
                empty_file, client=_StubFFmpegClient()
            )
            self.assertIsNone(empty_meta)
            self.assertIn("empty", empty_err or "")

            corrupt_file = root / "corrupt.mp4"
            corrupt_file.write_bytes(b"NOT_AN_MP4")
            corrupt_meta, corrupt_err = dashboard._probe_video_metadata(
                corrupt_file, client=_StubFFmpegClient(fail=True)
            )
            self.assertIsNone(corrupt_meta)
            self.assertIn("corrupted", corrupt_err or "")

            valid_file = root / "valid.mp4"
            valid_file.write_bytes(b"0" * (1024 * 512))
            valid_meta, valid_err = dashboard._probe_video_metadata(
                valid_file, client=_StubFFmpegClient()
            )
            self.assertIsNone(valid_err)
            assert valid_meta is not None
            self.assertEqual(valid_meta["width"], 1080)
            self.assertEqual(valid_meta["height"], 1920)
            self.assertEqual(valid_meta["fps"], 30.0)
            self.assertEqual(valid_meta["video_codec"], "h264")
            self.assertEqual(valid_meta["audio_codec"], "aac")
            self.assertEqual(valid_meta["duration"], 42.5)
            self.assertEqual(valid_meta["file_size_mb"], 0.5)

    def test_collect_external_attributions_and_stage_timings(self) -> None:
        dashboard = _import_dashboard()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_manifest = root / "shot_image_manifest.json"
            img_manifest.write_text(
                json.dumps(
                    {
                        "shots": [
                            {
                                "shot_id": 1,
                                "source_type": "remote_image",
                                "license": "Public Domain (NASA)",
                                "attribution": "NASA / JPL",
                                "source_url": "https://images.nasa.gov/details/1",
                            },
                            {
                                "shot_id": 2,
                                "source_type": "ai_generated",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            state = PipelineState(
                job_id="job_vid_1",
                topic="Saturn Rings",
                attributions=[
                    {
                        "shot_id": 1,
                        "source_type": "remote_image",
                        "license": "Public Domain (NASA)",
                        "attribution": "NASA / JPL",
                        "source_url": "https://images.nasa.gov/details/1",
                    }
                ],
            )
            state.stages["script"]["execution_time"] = 12.5
            state.stages["video"]["execution_time"] = 30.25

            attrs = dashboard._collect_external_attributions(state, img_manifest)
            self.assertEqual(len(attrs), 1)
            self.assertEqual(attrs[0]["license"], "Public Domain (NASA)")
            self.assertEqual(attrs[0]["attribution"], "NASA / JPL")

            rows, total_t = dashboard._compute_stage_timings(state)
            self.assertEqual(total_t, 42.75)
            self.assertTrue(any(r["Stage"] == "video" and r["Duration (s)"] == 30.25 for r in rows))

    def test_can_approve_video_requires_all_confirmations_and_valid_video(self) -> None:
        dashboard = _import_dashboard()
        self.assertFalse(
            dashboard._can_approve_video(
                video_valid=False,
                confirmations=(True, True, True, True, True),
            )
        )
        self.assertFalse(
            dashboard._can_approve_video(
                video_valid=True,
                confirmations=(True, True, False, True, True),
            )
        )
        self.assertTrue(
            dashboard._can_approve_video(
                video_valid=True,
                confirmations=(True, True, True, True, True),
            )
        )

    def test_approve_and_reject_video_safeguards_and_job_store_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            state_path = outputs_root / "pipeline" / "job_vid_2" / "pipeline_state.json"
            store = JobStore(outputs_root / "database" / "jobs.db")

            state = PipelineState(
                job_id="job_vid_2",
                topic="Earth Rings",
                status="pending_video_review",
                final_video_path=str(outputs_root / "videos" / "missing.mp4"),
            )
            save_state(state, state_path)
            store.sync_from_state(state, state_path=state_path)

            with self.assertRaises(PipelineError):
                approve_video(state_path, notes="Missing file", job_store=store)

            with self.assertRaises(PipelineError):
                reject_video(state_path, rejection_reason="   ", job_store=store)

            rejected = reject_video(
                state_path,
                rejection_reason="Caption overlap",
                notes="Fix scene 3",
                job_store=store,
            )
            self.assertEqual(rejected.status, "rejected")
            self.assertEqual(store.get_job("job_vid_2")["status"], "rejected")

            final_mp4 = outputs_root / "videos" / "final.mp4"
            final_mp4.parent.mkdir(parents=True, exist_ok=True)
            final_mp4.write_bytes(b"MP4DATA")
            rejected.stages["video"]["status"] = "completed"
            rejected.stages["audio_mix"]["status"] = "completed"
            rejected.final_video_path = str(final_mp4)
            rejected.status = "pending_video_review"
            save_state(rejected, state_path)

            approved = approve_video(state_path, notes="All checks passed", job_store=store)
            self.assertEqual(approved.status, "approved")
            self.assertEqual(store.get_job("job_vid_2")["status"], "approved")


if __name__ == "__main__":
    unittest.main()
