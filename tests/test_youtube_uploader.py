"""Unit tests for the resumable private-only YouTube video upload engine."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import PipelineState, save_state  # noqa: E402
from src.youtube import (  # noqa: E402
    CHUNK_SIZE_BYTES,
    EXPECTED_CHANNEL_ID,
    YouTubeAuthError,
    YouTubeChannelMismatchError,
    YouTubeClient,
    YouTubeDuplicateUploadError,
    YouTubeUncertainUploadError,
    YouTubeUploadError,
    YouTubeUploader,
)


class _FakeHttpError(Exception):
    def __init__(self, status: int, content: bytes = b"") -> None:
        super().__init__(f"HTTP {status}")
        self.resp = types.SimpleNamespace(status=status)
        self.content = content


def _fake_http_modules() -> tuple[dict[str, types.ModuleType], MagicMock]:
    apiclient_mod = types.ModuleType("googleapiclient")
    http_mod = types.ModuleType("googleapiclient.http")
    media_cls = MagicMock(name="MediaFileUpload")
    http_mod.MediaFileUpload = media_cls  # type: ignore[attr-defined]
    return {
        "googleapiclient": apiclient_mod,
        "googleapiclient.http": http_mod,
    }, media_cls


def _create_approved_job(root: Path, *, job_id: str = "job_yt_1") -> tuple[Path, Path]:
    video_path = root / "videos" / job_id / "final.mp4"
    video_path.parent.mkdir(parents=True, exist_ok=True)
    video_path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)

    state_path = root / "pipeline" / job_id / "pipeline_state.json"
    state = PipelineState(
        job_id=job_id,
        topic="Why Saturn has rings",
        status="approved",
        final_video_path=str(video_path),
        video_review={
            "status": "approved",
            "notes": "Looks good",
            "rejection_reason": "",
            "approved_hash": "hash123",
        },
    )
    for s in ("script", "audio", "shot_plan", "images", "transcription", "captions", "overlays", "video", "audio_mix"):
        state.stages[s]["status"] = "completed"
    save_state(state, state_path)
    return state_path, video_path


def _verified_client(service: MagicMock) -> YouTubeClient:
    service.channels.return_value.list.return_value.execute.return_value = {
        "items": [{"id": EXPECTED_CHANNEL_ID, "snippet": {"title": "ScienceShorts AI"}}]
    }
    return YouTubeClient(credentials=MagicMock(), service=service)


class TestYouTubeUploader(unittest.TestCase):
    def test_successful_resumable_private_upload_and_progress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path, video_path = _create_approved_job(Path(tmp))
            service = MagicMock()
            request = MagicMock()
            chunk1_status = types.SimpleNamespace(progress=lambda: 0.5)
            request.next_chunk.side_effect = [
                (chunk1_status, None),
                (None, {"id": "yt_vid_001"}),
            ]
            service.videos.return_value.insert.return_value = request

            fake_mods, media_cls = _fake_http_modules()
            progress_events: list[float] = []
            uploader = YouTubeUploader(_verified_client(service), sleep_fn=lambda _d: None)

            with patch.dict(sys.modules, fake_mods):
                result = uploader.upload_job(
                    state_path,
                    title="Why Saturn Has Rings",
                    description="Short science explainer about Saturn.",
                    tags=["science", "saturn", "science"],
                    upload_confirmed=True,
                    self_declared_made_for_kids=False,
                    progress_callback=progress_events.append,
                )

            self.assertEqual(result.video_id, "yt_vid_001")
            self.assertEqual(result.video_url, "https://www.youtube.com/watch?v=yt_vid_001")
            self.assertEqual(result.privacy_status, "private")
            self.assertEqual(progress_events, [0.5, 1.0])

            media_cls.assert_called_once_with(
                str(video_path),
                mimetype="video/mp4",
                chunksize=CHUNK_SIZE_BYTES,
                resumable=True,
            )
            insert_kwargs = service.videos.return_value.insert.call_args.kwargs
            self.assertEqual(insert_kwargs["part"], "snippet,status")
            self.assertEqual(insert_kwargs["body"]["status"]["privacyStatus"], "private")
            self.assertFalse(insert_kwargs["body"]["status"]["selfDeclaredMadeForKids"])
            self.assertEqual(insert_kwargs["body"]["snippet"]["tags"], ["science", "saturn"])

            record = json.loads((state_path.parent / "youtube_upload.json").read_text(encoding="utf-8"))
            self.assertEqual(record["status"], "completed")
            self.assertEqual(record["video_id"], "yt_vid_001")

    def test_approval_gating_and_stage_completion_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path, _ = _create_approved_job(Path(tmp))
            raw = json.loads(state_path.read_text(encoding="utf-8"))
            raw["status"] = "pending_video_review"
            state_path.write_text(json.dumps(raw), encoding="utf-8")

            uploader = YouTubeUploader(_verified_client(MagicMock()), sleep_fn=lambda _d: None)
            with self.assertRaises(YouTubeUploadError):
                uploader.upload_job(
                    state_path,
                    title="Title",
                    description="Desc",
                    upload_confirmed=True,
                    self_declared_made_for_kids=False,
                )

    def test_channel_mismatch_blocks_upload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path, _ = _create_approved_job(Path(tmp))
            service = MagicMock()
            service.channels.return_value.list.return_value.execute.return_value = {
                "items": [{"id": "UCWRONGCHANNEL", "snippet": {"title": "Wrong"}}]
            }
            uploader = YouTubeUploader(
                YouTubeClient(credentials=MagicMock(), service=service),
                sleep_fn=lambda _d: None,
            )
            with self.assertRaises(YouTubeChannelMismatchError):
                uploader.upload_job(
                    state_path,
                    title="Title",
                    description="Desc",
                    upload_confirmed=True,
                    self_declared_made_for_kids=False,
                )

    def test_validation_rejects_missing_confirmation_non_private_and_bad_mp4(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path, video_path = _create_approved_job(Path(tmp))
            uploader = YouTubeUploader(_verified_client(MagicMock()), sleep_fn=lambda _d: None)

            with self.assertRaises(YouTubeUploadError):
                uploader.upload_job(
                    state_path,
                    title="Title",
                    description="Desc",
                    upload_confirmed=False,
                    self_declared_made_for_kids=False,
                )

            with self.assertRaises(YouTubeUploadError):
                uploader.upload_job(
                    state_path,
                    title="Title",
                    description="Desc",
                    upload_confirmed=True,
                    self_declared_made_for_kids=False,
                    privacy_status="public",
                )

            video_path.write_bytes(b"NOT_AN_MP4_HEADER_BYTES")
            with self.assertRaises(YouTubeUploadError):
                uploader.upload_job(
                    state_path,
                    title="Title",
                    description="Desc",
                    upload_confirmed=True,
                    self_declared_made_for_kids=False,
                )

    def test_retries_transient_5xx_with_exponential_backoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path, _ = _create_approved_job(Path(tmp))
            service = MagicMock()
            request = MagicMock()
            request.next_chunk.side_effect = [
                _FakeHttpError(503),
                _FakeHttpError(429),
                (None, {"id": "yt_retry_ok"}),
            ]
            service.videos.return_value.insert.return_value = request

            sleeps: list[float] = []
            fake_mods, _ = _fake_http_modules()
            uploader = YouTubeUploader(
                _verified_client(service),
                max_retries=3,
                base_backoff_seconds=1.0,
                max_backoff_seconds=10.0,
                sleep_fn=sleeps.append,
            )
            with patch.dict(sys.modules, fake_mods):
                res = uploader.upload_job(
                    state_path,
                    title="Retry Test",
                    description="Desc",
                    upload_confirmed=True,
                    self_declared_made_for_kids=False,
                )

            self.assertEqual(res.video_id, "yt_retry_ok")
            self.assertEqual(sleeps, [1.0, 2.0])

    def test_quota_exhaustion_and_401_fail_without_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path, _ = _create_approved_job(Path(tmp), job_id="job_quota")
            service = MagicMock()
            request = MagicMock()
            request.next_chunk.side_effect = _FakeHttpError(
                403, b'{"error": {"errors": [{"reason": "quotaExceeded"}]}}'
            )
            service.videos.return_value.insert.return_value = request

            sleeps: list[float] = []
            fake_mods, _ = _fake_http_modules()
            uploader = YouTubeUploader(_verified_client(service), sleep_fn=sleeps.append)
            with patch.dict(sys.modules, fake_mods):
                with self.assertRaises(YouTubeUploadError):
                    uploader.upload_job(
                        state_path,
                        title="Quota Test",
                        description="Desc",
                        upload_confirmed=True,
                        self_declared_made_for_kids=False,
                    )
            self.assertEqual(sleeps, [])

            # 401 raises YouTubeAuthError
            state_path2, _ = _create_approved_job(Path(tmp), job_id="job_401")
            request.next_chunk.side_effect = _FakeHttpError(401)
            with patch.dict(sys.modules, fake_mods):
                with self.assertRaises(YouTubeAuthError):
                    uploader.upload_job(
                        state_path2,
                        title="Auth Test",
                        description="Desc",
                        upload_confirmed=True,
                        self_declared_made_for_kids=False,
                    )

    def test_duplicate_prevention_and_uncertain_completion_block_reupload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_path, _ = _create_approved_job(root, job_id="job_dup")
            service = MagicMock()
            request = MagicMock()
            request.next_chunk.side_effect = [
                _FakeHttpError(503),
                _FakeHttpError(503),
            ]
            service.videos.return_value.insert.return_value = request

            fake_mods, _ = _fake_http_modules()
            uploader = YouTubeUploader(
                _verified_client(service),
                max_retries=1,
                base_backoff_seconds=0.1,
                sleep_fn=lambda _d: None,
            )
            with patch.dict(sys.modules, fake_mods):
                with self.assertRaises(YouTubeUncertainUploadError):
                    uploader.upload_job(
                        state_path,
                        title="Uncertain Test",
                        description="Desc",
                        upload_confirmed=True,
                        self_declared_made_for_kids=False,
                    )

            record = json.loads((state_path.parent / "youtube_upload.json").read_text(encoding="utf-8"))
            self.assertEqual(record["status"], "uncertain")

            # Subsequent attempt is blocked until manually reconciled
            with patch.dict(sys.modules, fake_mods):
                with self.assertRaises(YouTubeUncertainUploadError):
                    uploader.upload_job(
                        state_path,
                        title="Uncertain Retry",
                        description="Desc",
                        upload_confirmed=True,
                        self_declared_made_for_kids=False,
                    )

            # Completed upload blocks duplicate job & identical SHA-256 file
            state_path_ok, _ = _create_approved_job(root, job_id="job_ok")
            request.next_chunk.side_effect = [(None, {"id": "yt_ok_123"})]
            with patch.dict(sys.modules, fake_mods):
                uploader.upload_job(
                    state_path_ok,
                    title="OK Test",
                    description="Desc",
                    upload_confirmed=True,
                    self_declared_made_for_kids=False,
                )
            with patch.dict(sys.modules, fake_mods):
                with self.assertRaises(YouTubeDuplicateUploadError):
                    uploader.upload_job(
                        state_path_ok,
                        title="Dup Test",
                        description="Desc",
                        upload_confirmed=True,
                        self_declared_made_for_kids=False,
                    )

    def test_transmits_synthetic_media_flag_redacts_secrets_and_locks_index(self) -> None:
        from src.youtube.uploader import _upload_lock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_path, _ = _create_approved_job(root, job_id="job_synth")
            service = MagicMock()
            request = MagicMock()
            request.next_chunk.side_effect = [(None, {"id": "yt_synth_1"})]
            service.videos.return_value.insert.return_value = request

            fake_mods, _ = _fake_http_modules()
            uploader = YouTubeUploader(_verified_client(service), sleep_fn=lambda _d: None)
            with patch.dict(sys.modules, fake_mods):
                uploader.upload_job(
                    state_path,
                    title="Synthetic Media Test",
                    description="Desc",
                    upload_confirmed=True,
                    self_declared_made_for_kids=False,
                    contains_synthetic_media=True,
                )

            insert_kwargs = service.videos.return_value.insert.call_args.kwargs
            self.assertTrue(insert_kwargs["body"]["status"]["containsSyntheticMedia"])

            # Upload errors redact bearer tokens / OAuth secrets
            state_path_err, _ = _create_approved_job(root, job_id="job_redact")
            request.next_chunk.side_effect = RuntimeError(
                "Authorization: Bearer ya29.SECRET_TOKEN client_secret=MY_SECRET"
            )
            with patch.dict(sys.modules, fake_mods):
                with self.assertRaises(YouTubeUploadError) as ctx:
                    uploader.upload_job(
                        state_path_err,
                        title="Redact Test",
                        description="Desc",
                        upload_confirmed=True,
                        self_declared_made_for_kids=False,
                    )
            self.assertNotIn("ya29.SECRET_TOKEN", str(ctx.exception))
            self.assertNotIn("MY_SECRET", str(ctx.exception))

            # Concurrent upload across different jobs is blocked by shared index lock
            idx_lock = root / "pipeline" / ".youtube_uploads_index.lock"
            with _upload_lock(root / "pipeline" / "job_a" / ".youtube_upload.lock", idx_lock):
                with self.assertRaises(YouTubeUploadError):
                    with _upload_lock(root / "pipeline" / "job_b" / ".youtube_upload.lock", idx_lock):
                        pass

    def test_verify_and_reconcile_uncertain_upload_and_safe_stale_locks(self) -> None:
        from src.youtube.uploader import _upload_lock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_path, _ = _create_approved_job(root, job_id="job_rec_yt")
            record_path = state_path.parent / "youtube_upload.json"
            record_path.write_text(
                json.dumps(
                    {
                        "status": "uncertain",
                        "job_id": "job_rec_yt",
                        "title": "Saturn Rings",
                        "privacy_status": "private",
                        "file_sha256": "deadbeef" * 8,
                    }
                ),
                encoding="utf-8",
            )

            service = MagicMock()
            client = _verified_client(service)

            # Channel mismatch on videos.list blocks reconciliation
            service.videos.return_value.list.return_value.execute.return_value = {
                "items": [
                    {
                        "id": "yt_other_1",
                        "snippet": {"channelId": "UCWRONGOWNER", "title": "Other"},
                        "status": {"privacyStatus": "private", "uploadStatus": "processed"},
                    }
                ]
            }
            uploader = YouTubeUploader(client, sleep_fn=lambda _d: None)
            with self.assertRaises(YouTubeChannelMismatchError):
                uploader.reconcile_uncertain_upload(
                    state_path, video_id="yt_other_1", human_confirmed=True
                )

            # Matching channel requires explicit human_confirmed=True
            service.videos.return_value.list.return_value.execute.return_value = {
                "items": [
                    {
                        "id": "yt_real_1",
                        "snippet": {
                            "channelId": EXPECTED_CHANNEL_ID,
                            "title": "Saturn Rings",
                            "publishedAt": "2026-12-08T00:00:00Z",
                        },
                        "status": {"privacyStatus": "private", "uploadStatus": "processed"},
                    }
                ]
            }
            with self.assertRaises(YouTubeUploadError):
                uploader.reconcile_uncertain_upload(
                    state_path, video_id="yt_real_1", human_confirmed=False
                )

            res = uploader.reconcile_uncertain_upload(
                state_path, video_id="yt_real_1", human_confirmed=True
            )
            self.assertEqual(res.video_id, "yt_real_1")
            self.assertEqual(res.privacy_status, "private")

            rec = json.loads(record_path.read_text(encoding="utf-8"))
            self.assertEqual(rec["status"], "completed")
            self.assertTrue(rec["reconciled"])
            idx = json.loads((state_path.parent.parent / "youtube_uploads_index.json").read_text(encoding="utf-8"))
            self.assertIn("deadbeef" * 8, idx)

            # Verify existing upload updates verification fields
            v_info = uploader.verify_uploaded_video(state_path)
            self.assertEqual(v_info.video_id, "yt_real_1")
            rec2 = json.loads(record_path.read_text(encoding="utf-8"))
            self.assertEqual(rec2["remote_upload_status"], "processed")

            # Live-PID lock is never removed even with stale_seconds=0.0; dead-PID lock is cleaned
            lp = root / ".test_upload.lock"
            with _upload_lock(lp):
                with patch("src.youtube.uploader._is_pid_alive", return_value=True):
                    with self.assertRaises(YouTubeUploadError):
                        with _upload_lock(lp, stale_seconds=0.0):
                            pass

            lp.write_text(json.dumps({"pid": 999999, "ts": 1.0}), encoding="utf-8")
            with patch("src.youtube.uploader._is_pid_alive", return_value=False):
                with _upload_lock(lp):
                    self.assertTrue(lp.exists())
            self.assertFalse(lp.exists())


if __name__ == "__main__":
    unittest.main()
