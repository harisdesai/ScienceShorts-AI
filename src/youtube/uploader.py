"""Resumable private-only YouTube video upload engine with duplicate and crash safety."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from src.pipeline.state import load_state
from src.youtube.auth import YouTubeAuthError
from src.youtube.client import VideoStatusInfo, YouTubeClient

CHUNK_SIZE_BYTES = 8 * 1024 * 1024  # 8 MiB
DEFAULT_CATEGORY_ID = "28"  # Science & Technology
MAX_TITLE_LENGTH = 100
MAX_DESCRIPTION_LENGTH = 5000
MAX_TAGS_TOTAL_CHARS = 500

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_QUOTA_ERROR_REASONS = frozenset(
    {"quotaExceeded", "dailyLimitExceeded", "uploadLimitExceeded"}
)


class YouTubeUploadError(RuntimeError):
    """Base error for YouTube upload validation, transfer, or state failures."""


class YouTubeDuplicateUploadError(YouTubeUploadError):
    """Raised when a job or identical video file has already been uploaded."""


class YouTubeUncertainUploadError(YouTubeUploadError):
    """Raised when a prior upload attempt ended in an uncertain state."""


@dataclass(frozen=True)
class YouTubeUploadResult:
    """Structured result returned after a successful private YouTube upload."""

    video_id: str
    video_url: str
    privacy_status: str
    uploaded_at: str
    job_id: str
    file_sha256: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".staging_yt_up_") as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        shutil.move(str(staged), str(path))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_mp4_file(video_path: Path) -> None:
    if not video_path.exists() or not video_path.is_file():
        raise YouTubeUploadError(f"Approved final video file not found: {video_path}")
    if video_path.suffix.lower() != ".mp4":
        raise YouTubeUploadError(
            f"Only .mp4 video files are supported for YouTube upload, got {video_path.suffix!r}"
        )
    if video_path.stat().st_size <= 12:
        raise YouTubeUploadError(f"Final video file is empty or too small: {video_path}")
    with video_path.open("rb") as fh:
        header = fh.read(12)
    if header[4:8] != b"ftyp":
        raise YouTubeUploadError(f"File is not a valid MP4 container: {video_path}")


def _validate_metadata(
    *,
    title: str,
    description: str,
    tags: Sequence[str],
    upload_confirmed: bool,
    self_declared_made_for_kids: bool,
    privacy_status: str,
) -> tuple[str, str, list[str]]:
    if upload_confirmed is not True:
        raise YouTubeUploadError(
            "Explicit upload confirmation (upload_confirmed=True) is required."
        )
    if not isinstance(self_declared_made_for_kids, bool):
        raise YouTubeUploadError(
            "Explicit made-for-kids designation (bool) is required."
        )
    if privacy_status != "private":
        raise YouTubeUploadError(
            f"Only 'private' visibility is permitted; got {privacy_status!r}."
        )

    clean_title = title.strip()
    if not clean_title:
        raise YouTubeUploadError("Video title must not be empty.")
    if len(clean_title) > MAX_TITLE_LENGTH:
        raise YouTubeUploadError(
            f"Video title exceeds {MAX_TITLE_LENGTH} characters ({len(clean_title)})."
        )

    clean_desc = description.strip()
    if not clean_desc:
        raise YouTubeUploadError("Video description must not be empty.")
    if len(clean_desc) > MAX_DESCRIPTION_LENGTH:
        raise YouTubeUploadError(
            f"Video description exceeds {MAX_DESCRIPTION_LENGTH} characters."
        )

    clean_tags: list[str] = []
    seen: set[str] = set()
    for raw_tag in tags:
        tag = str(raw_tag).strip()
        if tag and tag.lower() not in seen:
            seen.add(tag.lower())
            clean_tags.append(tag)
    if sum(len(t) for t in clean_tags) > MAX_TAGS_TOTAL_CHARS:
        raise YouTubeUploadError(
            f"Combined tags length exceeds {MAX_TAGS_TOTAL_CHARS} characters."
        )

    return clean_title, clean_desc, clean_tags


def _extract_http_error_info(exc: Exception) -> tuple[int | None, str]:
    resp = getattr(exc, "resp", None)
    status = getattr(resp, "status", None)
    try:
        status_int = int(status) if status is not None else None
    except (TypeError, ValueError):
        status_int = None

    reason = ""
    content = getattr(exc, "content", b"")
    if isinstance(content, (bytes, bytearray)):
        text = content.decode("utf-8", errors="ignore")
    else:
        text = str(content or "")
    for candidate in _QUOTA_ERROR_REASONS:
        if candidate in text:
            reason = candidate
            break
    return status_int, reason


def _redact_secrets(text: str) -> str:
    """Redact any bearer tokens or OAuth secret fields from error strings."""
    redacted = re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", r"\1[REDACTED]", text)
    redacted = re.sub(
        r'(?i)("?(?:access_token|refresh_token|client_secret|token)"?\s*[:=]\s*"?)[^"\s,}]+',
        r"\1[REDACTED]",
        redacted,
    )
    return redacted


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == 259
                return True
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


@contextlib.contextmanager
def _upload_lock(*lock_paths: Path, stale_seconds: float = 1800.0):
    acquired: list[Path] = []
    try:
        for lock_path in lock_paths:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            if lock_path.exists():
                should_unlink = False
                try:
                    raw = lock_path.read_text(encoding="utf-8")
                    meta = json.loads(raw) if raw.strip() else {}
                    owner_pid = meta.get("pid") if isinstance(meta, dict) else None
                    if isinstance(owner_pid, int) and owner_pid > 0:
                        if not _is_pid_alive(owner_pid):
                            should_unlink = True
                    elif (time.time() - lock_path.stat().st_mtime) > stale_seconds:
                        should_unlink = True
                except (OSError, json.JSONDecodeError, ValueError):
                    try:
                        if (time.time() - lock_path.stat().st_mtime) > stale_seconds:
                            should_unlink = True
                    except OSError:
                        pass
                if should_unlink:
                    lock_path.unlink(missing_ok=True)
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    os.write(
                        fd,
                        json.dumps({"pid": os.getpid(), "ts": time.time()}).encode("utf-8"),
                    )
                finally:
                    os.close(fd)
                acquired.append(lock_path)
            except FileExistsError as exc:
                raise YouTubeUploadError(
                    f"Another upload is already in progress ({lock_path.name})."
                ) from exc
        yield
    finally:
        for lock_path in reversed(acquired):
            lock_path.unlink(missing_ok=True)


def check_other_uploads(root: Path, sha: str, pattern: str) -> None:
    """Fail closed on any matching historical upload intent."""
    for path in root.glob(pattern):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("file_sha256") == sha:
            raise YouTubeDuplicateUploadError("Matching upload attempt exists; reconcile before retrying.")


class YouTubeUploader:
    """Uploads approved ScienceShorts-AI videos as private YouTube Shorts."""

    def __init__(
        self,
        client: YouTubeClient | None = None,
        *,
        max_retries: int = 4,
        base_backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 30.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client or YouTubeClient()
        self.max_retries = max(0, int(max_retries))
        self.base_backoff_seconds = max(0.0, float(base_backoff_seconds))
        self.max_backoff_seconds = max(0.0, float(max_backoff_seconds))
        self._sleep = sleep_fn

    def upload_job(
        self,
        state_path: Path | str,
        *,
        title: str,
        description: str,
        tags: Sequence[str] = (),
        upload_confirmed: bool,
        self_declared_made_for_kids: bool,
        contains_synthetic_media: bool = False,
        privacy_status: str = "private",
        category_id: str = DEFAULT_CATEGORY_ID,
        progress_callback: Callable[[float], None] | None = None,
    ) -> YouTubeUploadResult:
        """Validate approvals, persist upload intent, and perform resumable private upload."""
        channel = self.client.require_verified_channel()

        resolved_state_path = Path(state_path)
        if not resolved_state_path.exists():
            raise YouTubeUploadError(f"Pipeline state file not found: {resolved_state_path}")
        state = load_state(resolved_state_path)

        if state.status != "approved" or (state.video_review or {}).get("status") != "approved":
            raise YouTubeUploadError(
                f"Job '{state.job_id}' is not approved for upload (status={state.status!r})."
            )
        if (
            state.stages.get("video", {}).get("status") != "completed"
            or state.stages.get("audio_mix", {}).get("status") != "completed"
        ):
            raise YouTubeUploadError(
                f"Job '{state.job_id}' must have completed 'video' and 'audio_mix' stages."
            )

        video_path = Path(str(state.final_video_path or ""))
        _validate_mp4_file(video_path)

        clean_title, clean_desc, clean_tags = _validate_metadata(
            title=title,
            description=description,
            tags=tags,
            upload_confirmed=upload_confirmed,
            self_declared_made_for_kids=self_declared_made_for_kids,
            privacy_status=privacy_status,
        )

        if not isinstance(contains_synthetic_media, bool):
            raise YouTubeUploadError(
                "contains_synthetic_media must be a boolean."
            )

        file_sha256 = _sha256_file(video_path)
        job_dir = resolved_state_path.parent
        record_path = job_dir / "youtube_upload.json"
        index_path = job_dir.parent / "youtube_uploads_index.json"
        lock_path = job_dir / ".youtube_upload.lock"
        index_lock_path = job_dir.parent / ".youtube_uploads_index.lock"

        with _upload_lock(job_dir.parent.parent / ".shared_upload.lock", lock_path, index_lock_path):
            check_other_uploads(job_dir.parent.parent / "series", file_sha256, "*/episode_*.upload.json")
            if record_path.exists():
                existing = json.loads(record_path.read_text(encoding="utf-8"))
                ex_status = existing.get("status")
                if ex_status == "completed" and existing.get("video_id"):
                    raise YouTubeDuplicateUploadError(
                        f"Job '{state.job_id}' was already uploaded as video {existing['video_id']}."
                    )
                if ex_status in ("uncertain", "in_progress"):
                    raise YouTubeUncertainUploadError(
                        f"Job '{state.job_id}' has an {ex_status} upload record; "
                        "reconcile manually in YouTube Studio before retrying."
                    )

            if index_path.exists():
                idx_data = json.loads(index_path.read_text(encoding="utf-8"))
                if isinstance(idx_data, dict) and file_sha256 in idx_data:
                    prior = idx_data[file_sha256]
                    raise YouTubeDuplicateUploadError(
                        f"Identical video file (sha256={file_sha256[:12]}...) was already "
                        f"uploaded as video {prior.get('video_id')}."
                    )

            intent_record = {
                "status": "in_progress",
                "job_id": state.job_id,
                "channel_id": channel.channel_id,
                "file_sha256": file_sha256,
                "title": clean_title,
                "privacy_status": "private",
                "self_declared_made_for_kids": self_declared_made_for_kids,
                "contains_synthetic_media": contains_synthetic_media,
                "started_at": _utc_now_iso(),
                "updated_at": _utc_now_iso(),
            }
            _atomic_write_json(record_path, intent_record)

            response = self._execute_resumable_upload(
                video_path=video_path,
                title=clean_title,
                description=clean_desc,
                tags=clean_tags,
                category_id=category_id,
                self_declared_made_for_kids=self_declared_made_for_kids,
                contains_synthetic_media=contains_synthetic_media,
                progress_callback=progress_callback,
                record_path=record_path,
                intent_record=intent_record,
            )

            video_id = str(response.get("id") or "").strip()
            if not video_id:
                intent_record["status"] = "uncertain"
                intent_record["error"] = "YouTube API returned no video ID after transfer."
                intent_record["updated_at"] = _utc_now_iso()
                _atomic_write_json(record_path, intent_record)
                raise YouTubeUncertainUploadError(
                    "Upload transfer finished without a video ID; verify in YouTube Studio."
                )

            uploaded_at = _utc_now_iso()
            video_url = f"https://www.youtube.com/watch?v={video_id}"
            completed_record = {
                **intent_record,
                "status": "completed",
                "video_id": video_id,
                "video_url": video_url,
                "uploaded_at": uploaded_at,
                "updated_at": uploaded_at,
            }
            _atomic_write_json(record_path, completed_record)

            idx_data = (
                json.loads(index_path.read_text(encoding="utf-8"))
                if index_path.exists()
                else {}
            )
            if not isinstance(idx_data, dict):
                idx_data = {}
            idx_data[file_sha256] = {
                "job_id": state.job_id,
                "video_id": video_id,
                "video_url": video_url,
                "uploaded_at": uploaded_at,
            }
            _atomic_write_json(index_path, idx_data)

            return YouTubeUploadResult(
                video_id=video_id,
                video_url=video_url,
                privacy_status="private",
                uploaded_at=uploaded_at,
                job_id=state.job_id,
                file_sha256=file_sha256,
            )

    def _execute_resumable_upload(
        self,
        *,
        video_path: Path,
        title: str,
        description: str,
        tags: list[str],
        category_id: str,
        self_declared_made_for_kids: bool,
        contains_synthetic_media: bool,
        progress_callback: Callable[[float], None] | None,
        record_path: Path,
        intent_record: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            from googleapiclient.http import MediaFileUpload
        except ImportError as exc:
            raise YouTubeUploadError(
                "google-api-python-client is not installed."
            ) from exc

        service = self.client._get_service()
        media = MediaFileUpload(
            str(video_path),
            mimetype="video/mp4",
            chunksize=CHUNK_SIZE_BYTES,
            resumable=True,
        )
        body = {
            "snippet": {
                "title": title,
                "description": description,
                "tags": tags,
                "categoryId": category_id,
            },
            "status": {
                "privacyStatus": "private",
                "selfDeclaredMadeForKids": self_declared_made_for_kids,
                "containsSyntheticMedia": contains_synthetic_media,
            },
        }
        request = service.videos().insert(
            part="snippet,status",
            body=body,
            media_body=media,
        )

        retries = 0
        chunks_started = False
        response: dict[str, Any] | None = None

        while response is None:
            try:
                chunks_started = True
                status, response = request.next_chunk()
                if status is not None and progress_callback is not None:
                    progress_callback(float(status.progress()))
            except YouTubeAuthError:
                intent_record["status"] = "failed"
                intent_record["updated_at"] = _utc_now_iso()
                _atomic_write_json(record_path, intent_record)
                raise
            except Exception as exc:
                status_code, reason = _extract_http_error_info(exc)

                if status_code == 401:
                    intent_record["status"] = "failed"
                    intent_record["error"] = "YouTube authentication expired or unauthorized (401)."
                    intent_record["updated_at"] = _utc_now_iso()
                    _atomic_write_json(record_path, intent_record)
                    raise YouTubeAuthError(
                        "YouTube authentication failed (HTTP 401); reauthenticate and retry."
                    ) from exc

                if reason in _QUOTA_ERROR_REASONS:
                    intent_record["status"] = "failed"
                    intent_record["error"] = f"YouTube quota exceeded ({reason})."
                    intent_record["updated_at"] = _utc_now_iso()
                    _atomic_write_json(record_path, intent_record)
                    raise YouTubeUploadError(
                        f"YouTube API quota exhausted ({reason}); upload aborted."
                    ) from exc

                is_transient = (
                    status_code in _RETRYABLE_STATUS_CODES
                    or isinstance(exc, (OSError, TimeoutError, ConnectionError))
                )
                if is_transient and retries < self.max_retries:
                    delay = min(
                        self.base_backoff_seconds * (2**retries),
                        self.max_backoff_seconds,
                    )
                    retries += 1
                    self._sleep(delay)
                    continue

                if is_transient and chunks_started:
                    safe_err = _redact_secrets(str(exc))
                    intent_record["status"] = "uncertain"
                    intent_record["error"] = f"Upload outcome uncertain after retries: {safe_err}"
                    intent_record["updated_at"] = _utc_now_iso()
                    _atomic_write_json(record_path, intent_record)
                    raise YouTubeUncertainUploadError(
                        f"Upload completion is uncertain after transient failure: {safe_err}"
                    ) from exc

                safe_err = _redact_secrets(str(exc))
                intent_record["status"] = "failed"
                intent_record["error"] = f"Upload failed permanently: {safe_err}"
                intent_record["updated_at"] = _utc_now_iso()
                _atomic_write_json(record_path, intent_record)
                raise YouTubeUploadError(f"YouTube upload failed: {safe_err}") from exc

        if progress_callback is not None:
            progress_callback(1.0)
        return response

    def verify_uploaded_video(self, state_path: Path | str) -> VideoStatusInfo:
        """Verify an existing job upload record against YouTube via videos.list."""
        resolved_state_path = Path(state_path)
        job_dir = resolved_state_path.parent
        record_path = job_dir / "youtube_upload.json"
        if not record_path.exists():
            raise YouTubeUploadError(f"Upload record not found: {record_path}")

        record = json.loads(record_path.read_text(encoding="utf-8"))
        video_id = str(record.get("video_id") or "").strip()
        if not video_id:
            raise YouTubeUploadError(
                "Upload record has no video_id to verify; reconcile uncertain uploads manually."
            )

        info = self.client.get_video_status(video_id)
        lock_path = job_dir / ".youtube_upload.lock"
        with _upload_lock(lock_path):
            updated = {
                **record,
                "remote_title": info.title,
                "remote_privacy_status": info.privacy_status,
                "remote_upload_status": info.upload_status,
                "last_verified_at": _utc_now_iso(),
                "updated_at": _utc_now_iso(),
            }
            _atomic_write_json(record_path, updated)
        return info

    def reconcile_uncertain_upload(
        self,
        state_path: Path | str,
        *,
        video_id: str,
        human_confirmed: bool,
    ) -> YouTubeUploadResult:
        """Verify a manually supplied video ID via videos.list and reconcile an uncertain upload."""
        if human_confirmed is not True:
            raise YouTubeUploadError(
                "Explicit human confirmation is required before reconciling an uncertain upload."
            )

        resolved_state_path = Path(state_path)
        if not resolved_state_path.exists():
            raise YouTubeUploadError(f"Pipeline state file not found: {resolved_state_path}")
        state = load_state(resolved_state_path)

        job_dir = resolved_state_path.parent
        record_path = job_dir / "youtube_upload.json"
        if not record_path.exists():
            raise YouTubeUploadError(f"Upload record not found: {record_path}")

        info = self.client.get_video_status(video_id)
        index_path = job_dir.parent / "youtube_uploads_index.json"
        lock_path = job_dir / ".youtube_upload.lock"
        index_lock_path = job_dir.parent / ".youtube_uploads_index.lock"

        with _upload_lock(lock_path, index_lock_path):
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if record.get("status") not in ("uncertain", "in_progress"):
                raise YouTubeUploadError(
                    f"Only 'uncertain' or 'in_progress' uploads can be reconciled (status={record.get('status')!r})."
                )

            file_sha256 = str(record.get("file_sha256") or "")
            if not file_sha256 and state.final_video_path and Path(state.final_video_path).exists():
                file_sha256 = _sha256_file(Path(state.final_video_path))

            now_iso = _utc_now_iso()
            video_url = f"https://www.youtube.com/watch?v={info.video_id}"
            reconciled_record = {
                **record,
                "status": "completed",
                "video_id": info.video_id,
                "video_url": video_url,
                "privacy_status": info.privacy_status or "private",
                "remote_title": info.title,
                "remote_upload_status": info.upload_status,
                "file_sha256": file_sha256,
                "reconciled": True,
                "reconciled_at": now_iso,
                "uploaded_at": str(record.get("uploaded_at") or info.published_at or now_iso),
                "updated_at": now_iso,
            }
            _atomic_write_json(record_path, reconciled_record)

            if file_sha256:
                idx_data = (
                    json.loads(index_path.read_text(encoding="utf-8"))
                    if index_path.exists()
                    else {}
                )
                if not isinstance(idx_data, dict):
                    idx_data = {}
                idx_data[file_sha256] = {
                    "job_id": state.job_id,
                    "video_id": info.video_id,
                    "video_url": video_url,
                    "uploaded_at": reconciled_record["uploaded_at"],
                }
                _atomic_write_json(index_path, idx_data)

            return YouTubeUploadResult(
                video_id=info.video_id,
                video_url=video_url,
                privacy_status=reconciled_record["privacy_status"],
                uploaded_at=reconciled_record["uploaded_at"],
                job_id=state.job_id,
                file_sha256=file_sha256,
            )
