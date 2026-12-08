"""Read-only Streamlit studio dashboard for ScienceShorts-AI."""

from __future__ import annotations

import contextlib
import html
import ipaddress
import json
import os
import shutil
import socket
import sqlite3
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo

import streamlit as st

from src.audio.audio_config import AudioMixConfig
from src.images import ComfyUIClient, ComfyUIError, ImageGenerator
from src.images.comfyui_client import DEFAULT_COMFYUI_URL
from src.images.shot_images import (
    ShotImageError,
    build_contact_sheet,
    generate_shot_images,
    validate_image_bytes,
)
from src.llm.gemini_client import (
    DEFAULT_MODEL as GEMINI_DEFAULT_MODEL,
    SECONDARY_MODEL as GEMINI_SECONDARY_MODEL,
    GeminiAuthError,
    GeminiClient,
    load_gemini_api_key,
)
from src.llm.gemini_usage import GeminiQuotaLimits, GeminiUsageError, GeminiUsageStore
from src.llm.ollama_client import OllamaClient, OllamaError
from src.pipeline import (
    PipelineConfig,
    PipelineError,
    PipelineOrchestrator,
    approve_video,
    approve_visuals,
    load_state,
    reject_video,
    reject_visuals,
    save_state,
)
from src.pipeline.config import (
    DEFAULT_SETTINGS_PATH,
    SUPPORTED_PIPELINE_MODES,
    SUPPORTED_SAMPLERS,
    SUPPORTED_SCHEDULERS,
    SUPPORTED_VIDEO_ENCODERS,
    load_settings,
    reset_settings,
    save_settings,
    validate_pipeline_config,
)
from src.pipeline.orchestrator import _default_job_store_for_state_path, _sha256_json
from src.pipeline.state import (
    INTELLIGENT_PIPELINE_STAGES,
    INTELLIGENT_PRE_STAGES,
    PIPELINE_STAGES,
    utc_now_iso,
)
from src.research.review import (
    EvidenceReviewError,
    approve_evidence,
    has_valid_evidence_approval,
    reject_evidence,
)
from src.scripts.generator import count_words
from src.scripts.review import (
    ReviewError,
    create_initial_review,
    edit_script_file,
    review_script_file,
)
from src.storage import DEFAULT_DB_PATH, DEFAULT_PIPELINE_DIR, JobStore, JobStoreError
from src.subtitles.caption_style import CaptionStyle
from src.subtitles.scene_transcription import (
    SceneTranscriptionError,
    has_valid_transcription_review,
    resolve_transcription_review,
    update_caption_words,
)
from src.tts.engine import KokoroTTS, TTSError
from src.video.ffmpeg_client import FFmpegClient, FFmpegError
from src.video.transitions import SUPPORTED_TRANSITIONS
from src.youtube import (
    ChannelInfo,
    YouTubeAuthError,
    YouTubeChannelMismatchError,
    YouTubeClient,
    YouTubeDuplicateUploadError,
    YouTubeMetadata,
    YouTubeMetadataError,
    YouTubeUncertainUploadError,
    YouTubeUploadError,
    YouTubeUploader,
    generate_youtube_metadata,
    validate_youtube_metadata,
)
from src.youtube.metadata import (
    MAX_DESCRIPTION_LENGTH,
    MAX_TAGS_TOTAL_CHARS,
    MAX_TITLE_LENGTH,
    PREFERRED_TITLE_LENGTH,
    _format_attributions_block,
)
from src.youtube.uploader import _sha256_file

PAGES: tuple[str, ...] = (
    "Overview",
    "Create Video",
    "Series Studio",
    "Evidence Review",
    "Script Review",
    "Visual Review",
    "Transcription Review",
    "Video Review",
    "YouTube Publishing",
    "Job History",
    "Gemini Usage",
    "Settings",
)

KNOWN_STATUSES: tuple[str, ...] = (
    "pending_research",
    "pending_evidence_approval",
    "evidence_rejected",
    "insufficient_evidence",
    "pending_script_approval",
    "running",
    "pending_visual_review",
    "paused_for_review",
    "pending_video_review",
    "approved",
    "rejected",
    "failed",
)

PENDING_REVIEW_STATUSES: frozenset[str] = frozenset(
    {
        "pending_script_approval",
        "pending_visual_review",
        "pending_video_review",
        "paused_for_review",
    }
)

STATUS_LABELS: dict[str, str] = {
    "pending_script_approval": "Pending Script Approval",
    "running": "Running",
    "pending_visual_review": "Pending Visual Review",
    "paused_for_review": "Paused for Review",
    "pending_video_review": "Pending Video Review",
    "approved": "Approved",
    "rejected": "Rejected",
    "failed": "Failed",
}

STATUS_ACCENTS: dict[str, str] = {
    "pending_script_approval": "#F59E0B",
    "running": "#38BDF8",
    "pending_visual_review": "#F59E0B",
    "paused_for_review": "#FB923C",
    "pending_video_review": "#A78BFA",
    "approved": "#22C55E",
    "rejected": "#EF4444",
    "failed": "#EF4444",
}

AVAILABLE_MODELS: tuple[str, ...] = ("qwen2.5:3b", "qwen3:4b")

SHOT_SOURCE_LABELS: tuple[str, ...] = (
    "AI Generated",
    "Local Upload",
    "Remote Image URL",
)
SHOT_SOURCE_MAP: dict[str, str] = {
    "AI Generated": "ai_generated",
    "Local Upload": "local_image",
    "Remote Image URL": "remote_image",
}
FIT_MODES: tuple[str, ...] = ("crop", "contain_pad")
MAX_EXTERNAL_IMAGE_BYTES = 20 * 1024 * 1024

REVIEW_ROUTE_BY_STATUS: dict[str, tuple[str, str]] = {
    "pending_research": ("Evidence Review", "selected_evidence_job_id"),
    "pending_evidence_approval": ("Evidence Review", "selected_evidence_job_id"),
    "pending_script_approval": ("Script Review", "selected_script_job_id"),
    "pending_visual_review": ("Visual Review", "selected_visual_job_id"),
    "paused_for_review": ("Transcription Review", "selected_transcription_job_id"),
    "pending_video_review": ("Video Review", "selected_video_job_id"),
}

NAV_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Production", ("Overview", "Create Video", "Series Studio")),
    (
        "Review",
        (
            "Evidence Review",
            "Script Review",
            "Visual Review",
            "Transcription Review",
            "Video Review",
        ),
    ),
    ("Publishing", ("YouTube Publishing",)),
    ("System", ("Gemini Usage", "Job History", "Settings")),
)

PLACEHOLDER_DESCRIPTIONS: dict[str, str] = {}

KOKORO_VOICES: tuple[str, ...] = (
    "am_adam",
    "af_heart",
    "af_bella",
    "bf_emma",
    "bm_george",
)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0F1116;
            color: #E5E7EB;
        }
        .block-container {
            padding-top: 3.25rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }
        [data-testid="stSidebar"] {
            background-color: #14171F;
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        .ss-header {
            padding: 0 0 0.85rem 0;
            border-bottom: 1px solid rgba(148, 163, 184, 0.14);
            margin-bottom: 1.25rem;
        }
        .ss-title {
            font-size: 1.65rem;
            font-weight: 650;
            letter-spacing: -0.02em;
            color: #F3F4F6;
            margin: 0;
        }
        .ss-subtitle {
            font-size: 0.9rem;
            color: #9CA3AF;
            margin-top: 0.25rem;
        }
        .ss-card {
            background-color: #171A21;
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.75rem;
        }
        .ss-nav-group {
            font-size: 0.7rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #6B7280;
            margin: 0.9rem 0 0.35rem 0;
        }
        .ss-badge {
            display: inline-block;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.01em;
            background-color: rgba(59, 130, 246, 0.08);
            border: 1px solid currentColor;
        }
        .ss-muted {
            color: #9CA3AF;
            font-size: 0.83rem;
        }
        .ss-video-frame {
            max-width: 340px;
            margin: 0 auto 0.75rem auto;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _get_job_store() -> JobStore:
    return JobStore(DEFAULT_DB_PATH)


def _format_status(status: str) -> str:
    return STATUS_LABELS.get(status, status.replace("_", " ").title() or "Unknown")


def _status_badge_html(status: str) -> str:
    label = html.escape(_format_status(status))
    color = STATUS_ACCENTS.get(status, "#94A3B8")
    return f'<span class="ss-badge" style="color: {color};">{label}</span>'


def _load_jobs(
    store: JobStore, *, status_filter: str | None = None
) -> tuple[list[dict[str, Any]], str | None]:
    try:
        return store.list_jobs(status=status_filter), None
    except (JobStoreError, sqlite3.Error, OSError) as exc:
        return [], str(exc)


def _refresh_registry(store: JobStore) -> tuple[int, str | None]:
    try:
        jobs = store.rebuild_from_directory(DEFAULT_PIPELINE_DIR, clear_existing=True)
        return len(jobs), None
    except (JobStoreError, sqlite3.Error, OSError) as exc:
        return 0, str(exc)


def _compute_stats(jobs: list[dict[str, Any]]) -> dict[str, Any]:
    status_counts: dict[str, int] = {}
    pending_review = 0
    approved = 0
    failed_or_rejected = 0
    progress_sum = 0.0

    for job in jobs:
        status = str(job.get("status") or "")
        status_counts[status] = status_counts.get(status, 0) + 1
        if status in PENDING_REVIEW_STATUSES:
            pending_review += 1
        elif status == "approved":
            approved += 1
        elif status in ("failed", "rejected"):
            failed_or_rejected += 1
        progress_sum += float(job.get("progress") or 0.0)

    total = len(jobs)
    avg_progress_pct = round((progress_sum / total) * 100) if total else 0
    return {
        "total": total,
        "approved": approved,
        "pending_review": pending_review,
        "failed_or_rejected": failed_or_rejected,
        "avg_progress_pct": avg_progress_pct,
        "status_counts": status_counts,
    }


def _render_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="ss-header">
            <div class="ss-title">{html.escape(title)}</div>
            <div class="ss-subtitle">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(store: JobStore) -> str:
    current_page = str(st.session_state.get("nav_page") or "Overview")
    with st.sidebar:
        st.markdown("### ScienceShorts AI")
        st.caption("Local AI Video Production Studio")

        for group_label, group_pages in NAV_GROUPS:
            st.markdown(
                f'<div class="ss-nav-group">{html.escape(group_label)}</div>',
                unsafe_allow_html=True,
            )
            for page_name in group_pages:
                is_active = current_page == page_name
                if st.button(
                    page_name,
                    key=f"nav_btn_{page_name}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["nav_page"] = page_name
                    st.rerun()

        st.divider()
        if st.button("Refresh Registry from JSON", use_container_width=True):
            count, err = _refresh_registry(store)
            if err:
                st.error(f"Refresh failed: {err}")
            else:
                st.success(f"Synced {count} job(s) from JSON state files.")
        st.caption(f"Registry: `{DEFAULT_DB_PATH}`")
        st.caption("Source of truth: `pipeline_state.json`")
    return str(st.session_state.get("nav_page") or "Overview")


def _is_job_video_ready(job: dict[str, Any]) -> bool:
    final_video = str(job.get("final_video_path") or "")
    if not final_video or not Path(final_video).exists():
        return False
    state_path_raw = str(job.get("state_path") or "")
    if state_path_raw:
        sp = Path(state_path_raw)
        if sp.exists():
            try:
                state = load_state(sp)
            except (OSError, json.JSONDecodeError, KeyError, ValueError):
                return False
            if (
                not state.final_video_path
                or state.stages.get("video", {}).get("status") != "completed"
                or state.stages.get("audio_mix", {}).get("status") != "completed"
            ):
                return False
    return True


def _render_overview(jobs: list[dict[str, Any]], db_error: str | None) -> None:
    _render_header(
        "Overview",
        "Read-only production telemetry and recent pipeline runs from the local job registry.",
    )

    if db_error:
        st.error(f"Could not read job registry: {db_error}")
        st.info("Use **Refresh Registry from JSON** in the sidebar to rebuild from `pipeline_state.json`.")
        return

    if not jobs:
        st.info(
            "No pipeline jobs are currently registered. "
            "Use **Refresh Registry from JSON** in the sidebar to scan `outputs/pipeline`."
        )
        return

    stats = _compute_stats(jobs)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Jobs", stats["total"], f"{stats['avg_progress_pct']}% avg progress")
    col2.metric("Approved", stats["approved"])
    col3.metric("Pending Review", stats["pending_review"])
    col4.metric("Failed / Rejected", stats["failed_or_rejected"])

    left_col, right_col = st.columns([2, 1])

    with left_col:
        st.subheader("Recent Productions")
        for job in jobs[:5]:
            topic = str(job.get("topic") or "Untitled Topic")
            job_id = str(job.get("job_id") or "")
            status = str(job.get("status") or "")
            progress = min(max(float(job.get("progress") or 0.0), 0.0), 1.0)
            updated_at = str(job.get("updated_at") or "—")
            video_exists = _is_job_video_ready(job)

            with st.container():
                st.markdown(
                    f"""
                    <div class="ss-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; gap:0.75rem;">
                            <strong style="font-size:1.02rem; color:#F8FAFC;">{html.escape(topic)}</strong>
                            {_status_badge_html(status)}
                        </div>
                        <div class="ss-muted" style="margin-top:0.35rem;">
                            ID: <code>{html.escape(job_id)}</code> &middot; Updated: {html.escape(updated_at)}
                            &middot; Video: {"Ready" if video_exists else "Not rendered"}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(progress, text=f"Stage progress: {round(progress * 100)}%")

    with right_col:
        st.subheader("Status Breakdown")
        for status_key, count in sorted(
            stats["status_counts"].items(), key=lambda item: (-item[1], item[0])
        ):
            ratio = count / stats["total"]
            st.markdown(
                f"{_status_badge_html(status_key)} &nbsp; **{count}**",
                unsafe_allow_html=True,
            )
            st.progress(ratio)


def _inspect_job_recovery_summary(state: Any) -> dict[str, Any]:
    stages = getattr(state, "stages", None) or {}
    stage_order = (
        INTELLIGENT_PIPELINE_STAGES
        if getattr(state, "pipeline_mode", "legacy") == "intelligent"
        else PIPELINE_STAGES
    )
    current_stage = "completed"
    error_detail = ""
    is_interrupted = getattr(state, "status", "") == "running"

    for stage_name in stage_order:
        rec = stages.get(stage_name) or {}
        st_status = str(rec.get("status") or "pending")
        if st_status == "running":
            is_interrupted = True
        if st_status in ("failed", "running", "invalidated"):
            current_stage = stage_name
            error_detail = str(rec.get("error") or "")
            break
    else:
        for stage_name in stage_order:
            rec = stages.get(stage_name) or {}
            if str(rec.get("status") or "pending") == "pending":
                current_stage = stage_name
                break

    if not error_detail:
        for stage_name in stage_order:
            rec = stages.get(stage_name) or {}
            if rec.get("error"):
                error_detail = str(rec["error"])
                break

    visual_rejected = (getattr(state, "visual_review", None) or {}).get("status") == "rejected"
    video_rejected = (getattr(state, "video_review", None) or {}).get("status") == "rejected"
    status = str(getattr(state, "status", "") or "")

    return {
        "current_stage": current_stage,
        "error_detail": error_detail,
        "is_interrupted": is_interrupted,
        "is_rejected": status == "rejected" or visual_rejected or video_rejected,
        "review_route": REVIEW_ROUTE_BY_STATUS.get(status),
    }


def _is_pid_alive(pid: int) -> bool:
    """Return True if a process with the given PID is currently running."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            process_query_limited_info = 0x1000
            still_active = 259
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(process_query_limited_info, False, pid)
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == still_active
                return True
            finally:
                kernel32.CloseHandle(handle)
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


def _outputs_root_for_state_path(state_path: Path) -> Path:
    if state_path.parent.parent.name == "pipeline":
        return state_path.parent.parent.parent
    return Path("outputs")


@contextlib.contextmanager
def _pipeline_execution_lock(
    outputs_root: Path,
    *,
    job_id: str | None = None,
    gpu_required: bool = False,
    stale_seconds: float = 1800.0,
):
    """Cross-session file lock preventing concurrent GPU runs and job mutations."""
    locks_dir = outputs_root / ".locks"
    locks_dir.mkdir(parents=True, exist_ok=True)
    lock_paths: list[Path] = []
    if gpu_required:
        lock_paths.append(locks_dir / "gpu_pipeline.lock")
    if job_id:
        safe_id = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in job_id)
        lock_paths.append(locks_dir / f"job_{safe_id}.lock")

    acquired: list[Path] = []
    try:
        for lp in lock_paths:
            if lp.exists():
                should_unlink = False
                try:
                    raw = lp.read_text(encoding="utf-8")
                    meta = json.loads(raw) if raw.strip() else {}
                    owner_pid = meta.get("pid") if isinstance(meta, dict) else None
                    if isinstance(owner_pid, int) and owner_pid > 0:
                        if not _is_pid_alive(owner_pid):
                            should_unlink = True
                    else:
                        age = time.time() - lp.stat().st_mtime
                        if age > stale_seconds:
                            should_unlink = True
                except (OSError, json.JSONDecodeError, ValueError):
                    try:
                        age = time.time() - lp.stat().st_mtime
                        if age > stale_seconds:
                            should_unlink = True
                    except OSError:
                        pass
                if should_unlink:
                    lp.unlink(missing_ok=True)
            try:
                fd = os.open(str(lp), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    os.write(
                        fd,
                        json.dumps(
                            {"pid": os.getpid(), "job_id": job_id, "ts": time.time()}
                        ).encode("utf-8"),
                    )
                finally:
                    os.close(fd)
                acquired.append(lp)
            except FileExistsError as exc:
                scope = "GPU/pipeline" if lp.name == "gpu_pipeline.lock" else f"job '{job_id}'"
                raise PipelineError(
                    f"Another {scope} operation is already in progress. Wait for it to finish."
                ) from exc
        yield
    finally:
        for lp in reversed(acquired):
            try:
                lp.unlink(missing_ok=True)
            except OSError:
                pass


def _restart_job_from_stage(
    state_path: Path,
    stage_name: str,
    *,
    store: JobStore | None = None,
) -> tuple[Any, str | None]:
    state = load_state(state_path)
    allowed_stages = (
        INTELLIGENT_PIPELINE_STAGES if state.pipeline_mode == "intelligent" else PIPELINE_STAGES
    )
    if stage_name not in allowed_stages:
        raise PipelineError(f"Unsupported pipeline stage: {stage_name!r}")

    state.invalidate_from(stage_name)
    if stage_name in INTELLIGENT_PRE_STAGES:
        state.evidence_review = {
            "status": "pending_review",
            "notes": "",
            "rejection_reason": "",
            "approved_hash": "",
            "original_report_hash": "",
        }
        state.reviewed_evidence_path = ""
        state.status = "pending_research"
    elif stage_name == "script":
        script_path = Path(str(state.script_path or ""))
        if script_path.exists():
            script_data = _load_script_preview(str(script_path))
            if isinstance(script_data, dict):
                script_data["review"] = create_initial_review()
                _atomic_write_json(script_path, script_data)
        state.status = "pending_script_approval"
    elif stage_name in ("audio", "shot_plan", "images"):
        state.status = "pending_script_approval"
    else:
        state.status = "pending_visual_review"

    resolved_store = store or _default_job_store_for_state_path(state_path)
    sync_err = _sync_state_and_registry(resolved_store, state_path, state)
    return state, sync_err


def _apply_current_gemini_quota_settings(
    state_path: Path,
    *,
    settings_path: Path = DEFAULT_SETTINGS_PATH,
    store: JobStore | None = None,
) -> tuple[Any, str | None]:
    """Update only Gemini model limits and reset timezone on a job's saved config_snapshot."""
    state = load_state(state_path)
    if state.pipeline_mode != "intelligent":
        raise PipelineError("Gemini quota settings only apply to intelligent jobs.")

    current_settings = load_settings(settings_path)
    snapshot = dict(state.config_snapshot or {})
    snapshot["gemini_model_limits"] = {
        str(model): {
            "rpm": limits.get("rpm"),
            "rpd": limits.get("rpd"),
            "tpm": limits.get("tpm"),
        }
        for model, limits in current_settings.gemini_model_limits.items()
    }
    snapshot["gemini_quota_reset_timezone"] = current_settings.gemini_quota_reset_timezone
    state.config_snapshot = snapshot

    resolved_store = store or _default_job_store_for_state_path(state_path)
    sync_err = _sync_state_and_registry(resolved_store, state_path, state)
    return state, sync_err


def _reopen_rejected_job(
    state_path: Path,
    *,
    store: JobStore | None = None,
) -> tuple[Any, str, str | None]:
    state = load_state(state_path)
    if (state.video_review or {}).get("status") == "rejected":
        state.video_review = {
            "status": "pending_review",
            "notes": "",
            "rejection_reason": "",
            "approved_hash": "",
        }
        state.status = "pending_video_review"
        target_page = "Video Review"
    elif (state.visual_review or {}).get("status") == "rejected":
        state.visual_review = {
            "status": "pending_review",
            "notes": "",
            "rejection_reason": "",
            "approved_hash": "",
        }
        state.status = "pending_visual_review"
        target_page = "Visual Review"
    else:
        script_path = Path(str(state.script_path or ""))
        if script_path.exists():
            script_data = _load_script_preview(str(script_path)) or {}
            if (script_data.get("review") or {}).get("status") == "rejected":
                review_script_file(
                    script_path,
                    "pending_review",
                    notes="Reopened from Job History",
                )
        state.status = "pending_script_approval"
        target_page = "Script Review"

    resolved_store = store or _default_job_store_for_state_path(state_path)
    sync_err = _sync_state_and_registry(resolved_store, state_path, state)
    return state, target_page, sync_err


def _resolve_job_config(state_path: Path) -> PipelineConfig:
    state = load_state(state_path)
    if state.config_snapshot:
        return PipelineConfig.from_dict(state.config_snapshot)
    outputs_root = (
        state_path.parent.parent.parent
        if state_path.parent.parent.name == "pipeline"
        else Path("outputs")
    )
    return PipelineConfig(outputs_root=outputs_root)


def _retry_failed_stage(
    state_path: Path,
    *,
    store: JobStore,
    orchestrator: PipelineOrchestrator | None = None,
) -> Any:
    state = load_state(state_path)
    script_raw = str(state.script_path or "").strip()
    script_ok = bool(script_raw) and Path(script_raw).is_file()
    if state.pipeline_mode != "intelligent" and not script_ok and not state.facts:
        raise PipelineError(
            f"Cannot retry job '{state.job_id}': script file not found ({script_raw or '<empty>'}) and no saved facts exist."
        )
    job_config = _resolve_job_config(state_path)
    runner = orchestrator or PipelineOrchestrator(
        config=job_config,
        job_store=store,
    )
    with _pipeline_execution_lock(
        job_config.outputs_root,
        job_id=state.job_id,
        gpu_required=True,
    ):
        return runner.resume(state_path)


def _render_job_history(store: JobStore) -> None:
    _render_header(
        "Job History",
        "Inspect local pipeline jobs, recover failed/interrupted runs, and route pending reviews.",
    )

    filter_col, search_col = st.columns([1, 2])
    status_options = ("All",) + KNOWN_STATUSES
    selected_status = filter_col.selectbox(
        "Filter by status",
        status_options,
        format_func=lambda value: "All statuses" if value == "All" else _format_status(value),
    )
    query = search_col.text_input(
        "Search by topic or job ID",
        placeholder="e.g. Earth, Sun, what_if...",
    ).strip().lower()

    status_arg = None if selected_status == "All" else selected_status
    jobs, db_error = _load_jobs(store, status_filter=status_arg)

    if db_error:
        st.error(f"Could not query job history: {db_error}")
        return

    if query:
        jobs = [
            job
            for job in jobs
            if query in str(job.get("topic") or "").lower()
            or query in str(job.get("job_id") or "").lower()
        ]

    if not jobs:
        st.info("No matching jobs found in the registry.")
        return

    table_rows = [
        {
            "Job ID": job.get("job_id", ""),
            "Topic": job.get("topic", ""),
            "Status": _format_status(str(job.get("status") or "")),
            "Progress": round(float(job.get("progress") or 0.0) * 100),
            "Updated At": job.get("updated_at", ""),
            "Final Video": Path(str(job["final_video_path"])).name
            if _is_job_video_ready(job)
            else "—",
        }
        for job in jobs
    ]

    st.dataframe(
        table_rows,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Progress": st.column_config.ProgressColumn(
                "Progress",
                min_value=0,
                max_value=100,
                format="%d%%",
            )
        },
    )

    attention_jobs = [
        job
        for job in jobs
        if str(job.get("status") or "")
        in ("failed", "rejected", "running", "paused_for_review")
    ]
    if attention_jobs:
        st.subheader("Failed, Rejected, Interrupted & Paused Jobs")
        for job in attention_jobs:
            jid = str(job.get("job_id") or "")
            j_status = str(job.get("status") or "")
            sp = Path(str(job.get("state_path") or ""))
            stage_label = "unknown"
            err_text = ""
            if sp.exists():
                try:
                    st_obj = load_state(sp)
                    summary = _inspect_job_recovery_summary(st_obj)
                    stage_label = summary["current_stage"]
                    err_text = summary["error_detail"]
                except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
                    err_text = f"Corrupted or unreadable state: {exc}"
            else:
                err_text = f"Missing state file: {sp}"

            st.markdown(
                f"""
                <div class="ss-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; gap:0.75rem;">
                        <strong>{html.escape(str(job.get("topic") or "Untitled"))} (<code>{html.escape(jid)}</code>)</strong>
                        {_status_badge_html(j_status)}
                    </div>
                    <div class="ss-muted" style="margin-top:0.35rem;">
                        Stage: <code>{html.escape(stage_label)}</code>
                        {f" &middot; Error: {html.escape(err_text)}" if err_text else ""}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.subheader("Job Details & Recovery")
    selected_job_id = st.selectbox(
        "Select job to inspect or recover",
        [str(job["job_id"]) for job in jobs],
    )
    selected_job = next((j for j in jobs if j["job_id"] == selected_job_id), None)
    if not selected_job:
        return

    state_path = Path(str(selected_job.get("state_path") or ""))
    if not state_path.exists():
        st.error(f"Pipeline state file is missing: `{state_path}`")
        st.json(selected_job)
        return

    try:
        state = load_state(state_path)
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        st.error(f"Pipeline state file appears corrupted or unreadable: {exc}")
        st.json(selected_job)
        return

    summary = _inspect_job_recovery_summary(state)
    active_jobs = set(st.session_state.get("active_recovery_jobs") or [])
    is_job_busy = selected_job_id in active_jobs

    c1, c2, c3 = st.columns(3)
    c1.markdown(
        f"**Job Status**<br/>{_status_badge_html(state.status)}",
        unsafe_allow_html=True,
    )
    c2.metric("Current / Active Stage", summary["current_stage"])
    c3.metric("Progress", f"{round(float(state.progress or 0.0) * 100)}%")

    if summary["error_detail"]:
        st.error(f"Stage error: {summary['error_detail']}")

    stage_rows, _ = _compute_stage_timings(state)
    with st.expander("Stage Statuses & Registry Record", expanded=False):
        st.dataframe(stage_rows, use_container_width=True, hide_index=True)
        st.json(selected_job)

    review_route = summary["review_route"]
    if review_route is not None:
        target_page, session_key = review_route
        if st.button(f"Go to {target_page}", key=f"jh_route_{selected_job_id}"):
            st.session_state[session_key] = selected_job_id
            st.session_state["pending_nav_page"] = target_page
            st.rerun()

    if summary["is_rejected"]:
        if st.button(
            "Reopen Rejected Item for Review",
            disabled=is_job_busy,
            key=f"jh_reopen_{selected_job_id}",
        ):
            try:
                with _pipeline_execution_lock(
                    _outputs_root_for_state_path(state_path),
                    job_id=selected_job_id,
                    gpu_required=False,
                ):
                    _reopened_state, target_page, sync_err = _reopen_rejected_job(
                        state_path, store=store
                    )
                if sync_err:
                    st.warning(f"Reopened JSON state, but SQLite sync failed: {sync_err}")
                route_info = REVIEW_ROUTE_BY_STATUS.get(_reopened_state.status)
                if route_info:
                    st.session_state[route_info[1]] = selected_job_id
                    st.session_state["pending_nav_page"] = route_info[0]
                else:
                    st.session_state["pending_nav_page"] = target_page
                st.rerun()
            except (ReviewError, PipelineError, OSError, json.JSONDecodeError) as exc:
                st.error(f"Could not reopen rejected job: {exc}")

    if state.status in ("failed", "running") or summary["is_interrupted"]:
        st.markdown("**Retry Failed / Interrupted Stage**")
        if st.button(
            "Retry Failed Stage",
            type="primary",
            disabled=is_job_busy,
            key=f"jh_retry_{selected_job_id}",
        ):
            script_raw = str(state.script_path or "").strip()
            script_ready = (
                bool(script_raw)
                and Path(script_raw).is_file()
                and state.stages.get("script", {}).get("status") == "completed"
            )
            images_needed = (
                script_ready
                and state.stages.get("images", {}).get("status") != "completed"
            )
            can_retry = True
            if images_needed:
                comfy_ok, comfy_msg = _check_comfyui_available()
                if not comfy_ok:
                    can_retry = False
                    st.error(
                        f"ComfyUI is required for image generation and is not available: {comfy_msg}"
                    )

            if can_retry:
                active_jobs.add(selected_job_id)
                st.session_state["active_recovery_jobs"] = list(active_jobs)
                start_t = time.perf_counter()
                try:
                    with st.spinner(f"Retrying `{selected_job_id}` from cached artifacts..."):
                        resumed = _retry_failed_stage(state_path, store=store)
                    elapsed = round(time.perf_counter() - start_t, 2)
                    _refresh_registry(store)
                    st.success(
                        f"Recovery finished in {elapsed:.2f}s — status is now `{resumed.status}`."
                    )
                    st.rerun()
                except PipelineError as exc:
                    elapsed = round(time.perf_counter() - start_t, 2)
                    _refresh_registry(store)
                    refreshed = load_state(state_path)
                    if refreshed.status in REVIEW_ROUTE_BY_STATUS:
                        st.info(
                            f"Job paused for review after {elapsed:.2f}s (`{refreshed.status}`): {exc}"
                        )
                    else:
                        st.error(f"Retry failed after {elapsed:.2f}s: {exc}")
                except (OSError, ValueError, RuntimeError) as exc:
                    _refresh_registry(store)
                    st.error(f"Unexpected retry error: {exc}")
                finally:
                    active_jobs.discard(selected_job_id)
                    st.session_state["active_recovery_jobs"] = list(active_jobs)

    if state.pipeline_mode == "intelligent" and state.status == "failed":
        st.divider()
        st.markdown("**Gemini Quota Recovery**")
        if st.button(
            "Apply current Gemini quota settings",
            disabled=is_job_busy,
            key=f"jh_apply_gemini_quota_{selected_job_id}",
        ):
            try:
                with _pipeline_execution_lock(
                    _outputs_root_for_state_path(state_path),
                    job_id=selected_job_id,
                    gpu_required=False,
                ):
                    _, sync_err = _apply_current_gemini_quota_settings(
                        state_path, store=store
                    )
                if sync_err:
                    st.warning(f"Quota settings updated, but SQLite sync failed: {sync_err}")
                else:
                    st.success("Applied current Gemini quota limits and reset timezone to this job's snapshot.")
                st.rerun()
            except (PipelineError, OSError, ValueError, json.JSONDecodeError) as exc:
                st.error(f"Could not apply Gemini quota settings: {exc}")

    st.divider()
    st.markdown("**Restart From Stage (Invalidates Downstream)**")
    restart_stage_options = (
        INTELLIGENT_PIPELINE_STAGES if state.pipeline_mode == "intelligent" else PIPELINE_STAGES
    )
    restart_stage = st.selectbox(
        "Restart from stage",
        restart_stage_options,
        key=f"jh_restart_stage_{selected_job_id}",
    )
    confirm_restart = st.checkbox(
        f"I confirm restarting from '{restart_stage}' will invalidate downstream stages and affected approvals.",
        key=f"jh_restart_confirm_{selected_job_id}",
    )
    if st.button(
        "Restart From Stage",
        disabled=(not confirm_restart or is_job_busy),
        key=f"jh_restart_btn_{selected_job_id}",
    ):
        try:
            with _pipeline_execution_lock(
                _outputs_root_for_state_path(state_path),
                job_id=selected_job_id,
                gpu_required=False,
            ):
                updated_state, sync_err = _restart_job_from_stage(
                    state_path, restart_stage, store=store
                )
            if sync_err:
                st.warning(f"Stage invalidated, but SQLite sync failed: {sync_err}")
            else:
                st.success(
                    f"Invalidated '{restart_stage}' and downstream stages; status set to `{updated_state.status}`."
                )
            st.rerun()
        except (PipelineError, OSError, json.JSONDecodeError) as exc:
            st.error(f"Could not restart from stage '{restart_stage}': {exc}")


def _parse_facts(raw_facts: str) -> list[str]:
    return [line.strip() for line in raw_facts.splitlines() if line.strip()]


def _validate_create_inputs(topic: str, facts: list[str]) -> str | None:
    if not topic.strip():
        return "Please enter a video topic before generating a script."
    if not facts:
        return "Please enter at least one verified scientific fact (one per line)."
    return None


def _load_script_preview(script_path: str) -> dict[str, Any] | None:
    if not script_path:
        return None
    path = Path(script_path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _render_research_stage_progress(state: Any) -> None:
    cols = st.columns(len(INTELLIGENT_PRE_STAGES))
    for col, stage_name in zip(cols, INTELLIGENT_PRE_STAGES):
        rec = state.stages.get(stage_name, {})
        st_status = str(rec.get("status") or "pending")
        elapsed = float(rec.get("execution_time") or 0.0)
        label = stage_name.replace("_", " ").title()
        col.markdown(
            f"**{html.escape(label)}**<br/>{_status_badge_html(st_status)}"
            f"<br/><span class='ss-muted'>{elapsed:.2f}s</span>",
            unsafe_allow_html=True,
        )
        err = str(rec.get("error") or "").strip()
        if err:
            col.caption(err)


def _render_create_video(store: JobStore) -> None:
    _render_header(
        "Create Video",
        "Start a legacy script job or an intelligent research-grounded pipeline job.",
    )

    is_generating = bool(st.session_state.get("create_video_running", False))
    mode_label = st.radio(
        "Pipeline Mode",
        ["Legacy (Manual Facts)", "Intelligent (Automated Research & Verification)"],
        horizontal=True,
        disabled=is_generating,
        key="create_video_pipeline_mode",
    )
    is_intelligent = mode_label.startswith("Intelligent")

    topic = st.text_input(
        "Topic",
        placeholder="e.g. What if Earth suddenly stopped rotating?",
        disabled=is_generating,
    )

    raw_facts = ""
    model = AVAILABLE_MODELS[0]
    if not is_intelligent:
        raw_facts = st.text_area(
            "Verified Scientific Facts (one fact per line)",
            height=160,
            placeholder=(
                "Earth rotates eastward at about 1,670 km/h at the equator.\n"
                "The atmosphere and oceans carry angular momentum."
            ),
            disabled=is_generating,
        )
        model = st.selectbox(
            "Ollama Model",
            AVAILABLE_MODELS,
            index=0,
            disabled=is_generating,
        )

    btn_label = "Run Research & Fact Verification" if is_intelligent else "Generate Script"
    generate_clicked = st.button(
        btn_label,
        type="primary",
        disabled=is_generating,
    )

    if generate_clicked:
        if is_intelligent:
            if not topic.strip():
                st.error("Topic is required.")
            else:
                st.session_state["create_video_running"] = True
                start_t = time.perf_counter()
                try:
                    with st.spinner("Running query planning, research, extraction, and fact verification..."):
                        try:
                            base_cfg = load_settings()
                        except (OSError, ValueError, json.JSONDecodeError):
                            base_cfg = PipelineConfig()
                        run_cfg = replace(base_cfg, pipeline_mode="intelligent")
                        orchestrator = PipelineOrchestrator(
                            config=run_cfg,
                            job_store=store,
                        )
                        with _pipeline_execution_lock(run_cfg.outputs_root, gpu_required=False):
                            state = orchestrator.start(topic.strip())
                    elapsed = round(time.perf_counter() - start_t, 2)
                    _refresh_registry(store)
                    st.session_state["last_created_job"] = {
                        "job_id": state.job_id,
                        "topic": state.topic,
                        "status": state.status,
                        "pipeline_mode": "intelligent",
                        "state_path": str(orchestrator.state_path_for(state.job_id)),
                        "verification_report_path": state.verification_report_path,
                        "elapsed": elapsed,
                    }
                except (PipelineError, OSError, ValueError, RuntimeError) as exc:
                    elapsed = round(time.perf_counter() - start_t, 2)
                    _refresh_registry(store)
                    st.error(f"Research pipeline failed after {elapsed:.2f}s: {exc}")
                finally:
                    st.session_state["create_video_running"] = False
        else:
            facts = _parse_facts(raw_facts)
            validation_error = _validate_create_inputs(topic, facts)
            if validation_error:
                st.error(validation_error)
            else:
                st.session_state["create_video_running"] = True
                start_t = time.perf_counter()
                try:
                    with st.spinner(f"Generating script with {model}..."):
                        try:
                            base_cfg = load_settings()
                        except (OSError, ValueError, json.JSONDecodeError):
                            base_cfg = PipelineConfig()
                        run_cfg = replace(base_cfg, ollama_model=model, pipeline_mode="legacy")
                        orchestrator = PipelineOrchestrator(
                            config=run_cfg,
                            job_store=store,
                        )
                        with _pipeline_execution_lock(run_cfg.outputs_root, gpu_required=True):
                            state = orchestrator.start(topic.strip(), facts)
                    elapsed = round(time.perf_counter() - start_t, 2)
                    _refresh_registry(store)
                    st.session_state["last_created_job"] = {
                        "job_id": state.job_id,
                        "topic": state.topic,
                        "status": state.status,
                        "pipeline_mode": "legacy",
                        "script_path": state.script_path,
                        "elapsed": elapsed,
                        "model": model,
                    }
                except (PipelineError, OSError, ValueError, RuntimeError) as exc:
                    elapsed = round(time.perf_counter() - start_t, 2)
                    _refresh_registry(store)
                    st.error(f"Script generation failed after {elapsed:.2f}s: {exc}")
                finally:
                    st.session_state["create_video_running"] = False

    last_created = st.session_state.get("last_created_job")
    if isinstance(last_created, dict):
        status = str(last_created.get("status") or "")
        if last_created.get("pipeline_mode") == "intelligent":
            st.success(
                f"Research & verification completed in {last_created.get('elapsed', 0.0):.2f}s — "
                f"Job `{last_created.get('job_id', '')}`"
            )
            st.markdown(f"Status: {_status_badge_html(status)}", unsafe_allow_html=True)
            state_path_raw = str(last_created.get("state_path") or "")
            if state_path_raw and Path(state_path_raw).exists():
                _render_research_stage_progress(load_state(Path(state_path_raw)))
            if st.button("Go to Evidence Review"):
                st.session_state["selected_evidence_job_id"] = str(
                    last_created.get("job_id") or ""
                )
                st.session_state["pending_nav_page"] = "Evidence Review"
                st.rerun()
        else:
            st.success(
                f"Script generated in {last_created.get('elapsed', 0.0):.2f}s "
                f"with `{last_created.get('model', '')}` — "
                f"Job `{last_created.get('job_id', '')}`"
            )
            st.markdown(
                f"Status: {_status_badge_html(status)}",
                unsafe_allow_html=True,
            )

            script_data = _load_script_preview(str(last_created.get("script_path") or ""))
            if script_data:
                st.subheader("Generated Script Preview")
                st.markdown(
                    f"""
                    <div class="ss-card">
                        <strong style="font-size:1.05rem; color:#F8FAFC;">{html.escape(str(script_data.get("title") or "Untitled Script"))}</strong>
                        <p class="ss-muted" style="margin-top:0.35rem; margin-bottom:0.35rem;">
                            Hook: {html.escape(str(script_data.get("hook") or "—"))}
                        </p>
                        <div class="ss-muted">
                            Scenes: {len(script_data.get("scenes") or [])} &middot;
                            Target duration: {html.escape(str(script_data.get("target_duration") or "—"))}s
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.expander("Preview Scenes", expanded=False):
                    for scene in script_data.get("scenes") or []:
                        if not isinstance(scene, dict):
                            continue
                        scene_id = scene.get("scene_id", "?")
                        narration = str(scene.get("narration") or "")
                        st.markdown(f"**Scene {scene_id}:** {narration}")

            if st.button("Go to Script Review"):
                st.session_state["selected_script_job_id"] = str(
                    last_created.get("job_id") or ""
                )
                st.session_state["pending_nav_page"] = "Script Review"
                st.rerun()


def _sync_state_and_registry(
    store: JobStore, state_path: Path, state: Any
) -> str | None:
    save_state(state, state_path)
    try:
        store.sync_from_state(state, state_path=state_path)
        return None
    except (JobStoreError, sqlite3.Error, OSError) as exc:
        return str(exc)


def _check_comfyui_available() -> tuple[bool, str]:
    try:
        checkpoints = ComfyUIClient(request_timeout=5.0).list_checkpoints()
        return True, f"ComfyUI reachable ({len(checkpoints)} checkpoint(s) available)"
    except ComfyUIError as exc:
        return False, str(exc)


def _load_evidence_review_jobs(store: JobStore) -> tuple[list[dict[str, Any]], str | None]:
    jobs, db_error = _load_jobs(store)
    if db_error:
        return [], db_error
    eligible: list[dict[str, Any]] = []
    for job in jobs:
        st_path = Path(str(job.get("state_path") or ""))
        if not st_path.exists():
            continue
        try:
            st_data = load_state(st_path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if st_data.pipeline_mode == "intelligent":
            eligible.append(job)
    return eligible, None


def _build_evidence_decisions_from_ui(
    claims: list[dict[str, Any]],
    *,
    job_id: str,
    session_state: Mapping[str, Any] | Any,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Collect per-claim review decisions and enforce explicit verification on revisions."""
    decisions: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        fid = str(claim.get("fact_id") or "").strip()
        if not fid:
            continue
        raw_choice = str(session_state.get(f"ev_dec_{job_id}_{fid}", "Approve"))
        if raw_choice == "Revise":
            revised_text = str(session_state.get(f"ev_rev_text_{job_id}_{fid}", "")).strip()
            limitations = str(session_state.get(f"ev_rev_lim_{job_id}_{fid}", "")).strip()
            verified_ack = bool(session_state.get(f"ev_rev_ack_{job_id}_{fid}", False))
            if not revised_text:
                errors.append(f"{fid}: Revised claim text cannot be empty.")
            if not verified_ack:
                errors.append(f"{fid}: Explicit human verification of the revised claim is required.")
            decisions[fid] = {
                "decision": "revise",
                "revised_claim": revised_text,
                "limitations": limitations,
            }
        elif raw_choice == "Exclude":
            reason = str(session_state.get(f"ev_exc_reason_{job_id}_{fid}", "")).strip()
            decisions[fid] = {
                "decision": "exclude",
                "reason": reason or "Excluded by human reviewer.",
            }
        else:
            decisions[fid] = {
                "decision": "approve",
                "limitations": str(claim.get("conditions_or_limitations") or "").strip(),
            }
    return decisions, errors


def _render_evidence_review(store: JobStore) -> None:
    _render_header(
        "Evidence Review",
        "Inspect verified scientific claims, approve or revise evidence, and trigger script generation.",
    )

    jobs, db_error = _load_evidence_review_jobs(store)
    if db_error:
        st.error(f"Unable to load jobs: {db_error}")
        return
    if not jobs:
        st.info("No intelligent research jobs found. Create one on the Create Video page.")
        return

    job_options = {f"{j['job_id']} — {j['topic']} [{j['status']}]": j for j in jobs}
    labels = list(job_options.keys())
    preselected_id = str(st.session_state.get("selected_evidence_job_id") or "")
    default_idx = 0
    for idx, label in enumerate(labels):
        if job_options[label]["job_id"] == preselected_id:
            default_idx = idx
            break

    selected_label = st.selectbox("Select Intelligent Job", labels, index=default_idx)
    job = job_options[selected_label]
    job_id = str(job["job_id"])
    st.session_state["selected_evidence_job_id"] = job_id

    state_path = Path(str(job["state_path"]))
    state = load_state(state_path)
    job_cfg = _resolve_job_config(state_path)

    st.markdown(f"**Job Status:** {_status_badge_html(state.status)}", unsafe_allow_html=True)
    _render_research_stage_progress(state)

    pre_incomplete = any(
        state.stages.get(s, {}).get("status") != "completed" for s in INTELLIGENT_PRE_STAGES
    )
    if pre_incomplete:
        if st.button("Resume Research", type="primary"):
            try:
                orch = PipelineOrchestrator(config=job_cfg, job_store=store)
                with _pipeline_execution_lock(job_cfg.outputs_root, gpu_required=False):
                    orch.resume(state_path)
            except PipelineError as exc:
                st.warning(str(exc))
            _refresh_registry(store)
            st.rerun()
        st.warning(
            "Research and verification are not completed yet. "
            "Click 'Resume Research' above before reviewing or approving evidence."
        )
        return

    ver_path_raw = str(state.verification_report_path or "").strip()
    if not ver_path_raw or not Path(ver_path_raw).exists():
        st.warning("Verification report is not available yet.")
        return

    report = json.loads(Path(ver_path_raw).read_text(encoding="utf-8"))
    assumptions = report.get("scenario_assumptions") or []
    if assumptions:
        st.subheader("Scenario Assumptions")
        for item in assumptions:
            st.markdown(f"- {item}")

    req_ev = report.get("required_evidence") or []
    missing_ev = report.get("missing_essential_evidence") or []
    covered_ev = report.get("covered_required_evidence") or []
    st.subheader("Essential Evidence Coverage")
    if req_ev:
        for req in req_ev:
            is_missing = req in missing_ev
            icon = "❌ Missing" if is_missing else "✅ Covered"
            st.markdown(f"- **{icon}:** {req}")
    elif covered_ev:
        for req in covered_ev:
            st.markdown(f"- **✅ Covered:** {req}")
    else:
        st.caption("No required evidence targets recorded.")

    is_insufficient = report.get("status") == "insufficient_evidence" or bool(missing_ev)
    if is_insufficient:
        st.error(
            "Verification reported insufficient evidence or missing essential coverage. "
            "Approval is blocked until research covers all essential requirements."
        )

    claims = [c for c in (report.get("claims") or []) if isinstance(c, dict)]
    grounded_claims = [c for c in claims if c.get("classification") != "hypothetical_inference"]
    hypothetical_claims = [c for c in claims if c.get("classification") == "hypothetical_inference"]

    def _render_claim_group(group_title: str, group_claims: list[dict[str, Any]]) -> None:
        if not group_claims:
            return
        st.subheader(group_title)
        for claim in group_claims:
            fid = str(claim.get("fact_id") or "")
            v_status = str(claim.get("verification_status") or "unsupported")
            with st.expander(
                f"{fid} [{claim.get('classification', '')} | {v_status}] — {claim.get('original_claim', '')[:85]}",
                expanded=True,
            ):
                st.markdown(f"**Original Claim:** {claim.get('original_claim', '')}")
                st.markdown(f"**Verification Status:** `{v_status}`")
                if claim.get("reasoning_summary"):
                    st.caption(f"Reasoning: {claim['reasoning_summary']}")
                if claim.get("conditions_or_limitations"):
                    st.info(f"Limitations: {claim['conditions_or_limitations']}")
                st.markdown("**Supporting Quotes:**")
                for q in claim.get("supporting_quotes") or []:
                    st.markdown(f"> {q}")
                src_links = [
                    f"[{sid}]({sid})" if str(sid).startswith("http") else f"`{sid}`"
                    for sid in (claim.get("source_ids") or [])
                ]
                st.markdown("**Sources:** " + (", ".join(src_links) or "None"))

                default_choice = "Approve" if v_status == "supported" else "Revise"
                options = ["Approve", "Revise", "Exclude"]
                choice_key = f"ev_dec_{job_id}_{fid}"
                if choice_key not in st.session_state:
                    st.session_state[choice_key] = default_choice
                choice = st.radio(
                    f"Decision for {fid}",
                    options,
                    horizontal=True,
                    key=choice_key,
                )
                if choice == "Revise":
                    rev_default = str(
                        claim.get("corrected_claim") or claim.get("original_claim") or ""
                    )
                    st.text_area(
                        f"Revised Claim ({fid})",
                        value=st.session_state.get(f"ev_rev_text_{job_id}_{fid}", rev_default),
                        key=f"ev_rev_text_{job_id}_{fid}",
                    )
                    st.text_input(
                        f"Applicable Limitations ({fid})",
                        value=st.session_state.get(
                            f"ev_rev_lim_{job_id}_{fid}",
                            str(claim.get("conditions_or_limitations") or ""),
                        ),
                        key=f"ev_rev_lim_{job_id}_{fid}",
                    )
                    st.checkbox(
                        f"I have verified this revised claim ({fid}) against the cited source quotes.",
                        key=f"ev_rev_ack_{job_id}_{fid}",
                    )
                elif choice == "Exclude":
                    st.text_input(
                        f"Exclusion Reason ({fid})",
                        key=f"ev_exc_reason_{job_id}_{fid}",
                    )

    _render_claim_group("Established Facts & Research Findings", grounded_claims)
    _render_claim_group("Hypothetical Assumptions & Inferences", hypothetical_claims)

    notes = st.text_input("Reviewer Notes (optional)", key=f"ev_notes_{job_id}")
    col_app, col_rej = st.columns(2)
    with col_app:
        if st.button("Approve Selected Evidence", type="primary", disabled=is_insufficient):
            decisions, form_errors = _build_evidence_decisions_from_ui(
                claims,
                job_id=job_id,
                session_state=st.session_state,
            )
            if form_errors:
                for err in form_errors:
                    st.error(err)
            else:
                try:
                    approve_evidence(
                        state_path,
                        decisions=decisions,
                        notes=notes,
                        job_store=store,
                    )
                    st.success("Evidence approved and bound to SHA-256 report hashes.")
                    _refresh_registry(store)
                    st.rerun()
                except EvidenceReviewError as exc:
                    st.error(str(exc))

    with col_rej:
        rej_reason = st.text_input("Rejection Reason", key=f"ev_rej_reason_{job_id}")
        if st.button("Reject Evidence"):
            try:
                reject_evidence(state_path, reason=rej_reason, job_store=store)
                st.warning("Evidence rejected.")
                _refresh_registry(store)
                st.rerun()
            except EvidenceReviewError as exc:
                st.error(str(exc))

    refreshed_state = load_state(state_path)
    if has_valid_evidence_approval(refreshed_state):
        st.success("Evidence approval is valid and ready for script generation.")
        if st.button("Generate Script", type="primary", key=f"ev_gen_script_{job_id}"):
            try:
                orch = PipelineOrchestrator(config=job_cfg, job_store=store)
                with st.spinner("Generating evidence-grounded script..."):
                    with _pipeline_execution_lock(job_cfg.outputs_root, gpu_required=False):
                        orch.resume(state_path)
                _refresh_registry(store)
                st.session_state["selected_script_job_id"] = job_id
                st.session_state["pending_nav_page"] = "Script Review"
                st.rerun()
            except PipelineError as exc:
                _refresh_registry(store)
                st.error(f"Script generation failed: {exc}")


def _load_script_review_jobs(store: JobStore) -> tuple[list[dict[str, Any]], str | None]:
    jobs, db_error = _load_jobs(store)
    if db_error:
        return [], db_error
    eligible = [
        job
        for job in jobs
        if str(job.get("status") or "") in ("pending_script_approval", "failed")
    ]
    return eligible, None


def _render_visuals_result_banner() -> None:
    last_visuals = st.session_state.get("last_visuals_job")
    if not isinstance(last_visuals, dict):
        return
    job_id = str(last_visuals.get("job_id") or "")
    status = str(last_visuals.get("status") or "")
    elapsed = float(last_visuals.get("elapsed") or 0.0)
    st.success(
        f"Visual generation for `{job_id}` finished in {elapsed:.2f}s "
        f"and paused at `{status}`."
    )
    if st.button("Go to Visual Review", key=f"sr_go_visuals_{job_id}"):
        st.session_state["selected_visual_job_id"] = job_id
        st.session_state["pending_nav_page"] = "Visual Review"
        st.rerun()


def _render_script_review(store: JobStore) -> None:
    _render_header(
        "Script Review",
        "Inspect verified facts, edit script content, approve scripts, and generate visuals.",
    )

    _render_visuals_result_banner()

    jobs, db_error = _load_script_review_jobs(store)
    if db_error:
        st.error(f"Could not load jobs awaiting script approval or continuation: {db_error}")
        return

    if not jobs:
        st.info("No scripts are currently awaiting approval or visual generation.")
        return

    job_map = {str(job["job_id"]): job for job in jobs}
    job_ids = list(job_map.keys())
    preselected_id = str(st.session_state.get("selected_script_job_id") or "")
    default_index = job_ids.index(preselected_id) if preselected_id in job_ids else 0

    selected_job_id = st.selectbox(
        "Job awaiting script review or visual generation",
        job_ids,
        index=default_index,
        format_func=lambda jid: f"{job_map[jid].get('topic', 'Untitled')} ({jid})",
    )
    st.session_state["selected_script_job_id"] = selected_job_id
    selected_job = job_map[selected_job_id]

    state_path = Path(str(selected_job.get("state_path") or ""))
    if not state_path.exists():
        st.error(f"Pipeline state file not found: `{state_path}`")
        return

    try:
        state = load_state(state_path)
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        st.error(f"Failed to load pipeline state: {exc}")
        return

    script_path = Path(state.script_path)
    script_data = _load_script_preview(str(script_path))
    if not script_data:
        st.error(f"Script file not found or invalid JSON: `{script_path}`")
        return

    scenes = [s for s in (script_data.get("scenes") or []) if isinstance(s, dict)]
    verified_facts = [
        f for f in (script_data.get("verified_facts") or []) if isinstance(f, dict)
    ]
    review_meta = script_data.get("review") if isinstance(script_data.get("review"), dict) else {}
    review_status = str(review_meta.get("status") or "pending_review")

    total_words = sum(count_words(str(s.get("narration") or "")) for s in scenes)
    total_duration = round(
        sum(float(s.get("estimated_duration") or 0.0) for s in scenes), 1
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Word Count", total_words)
    m2.metric("Estimated Duration", f"{total_duration}s")
    m3.metric("Scenes", len(scenes))
    m4.markdown(
        f"**Script Review Status**<br/>{_status_badge_html(review_status)}",
        unsafe_allow_html=True,
    )

    st.subheader("Verified Scientific Facts")
    if verified_facts:
        facts_html = "".join(
            f"<div style='margin-bottom:0.35rem;'><strong>{html.escape(str(f.get('fact_id') or ''))}:</strong> "
            f"{html.escape(str(f.get('text') or ''))}</div>"
            for f in verified_facts
        )
        st.markdown(f'<div class="ss-card">{facts_html}</div>', unsafe_allow_html=True)
    else:
        st.caption("No verified facts listed in script metadata.")

    available_fact_ids = [
        str(f.get("fact_id") or "").strip()
        for f in verified_facts
        if str(f.get("fact_id") or "").strip()
    ]

    st.subheader("Edit Script")
    edited_title = st.text_input(
        "Title",
        value=str(script_data.get("title") or ""),
        key=f"sr_title_{selected_job_id}",
    )

    scene_edits: dict[int, dict[str, Any]] = {}
    for scene in scenes:
        sid = int(scene.get("scene_id", 0))
        scene_word_count = count_words(str(scene.get("narration") or ""))
        scene_dur = round(float(scene.get("estimated_duration") or 0.0), 1)
        current_fids = [str(fid).strip() for fid in (scene.get("fact_ids") or []) if str(fid).strip()]
        fid_options = list(dict.fromkeys(available_fact_ids + current_fids))

        with st.expander(
            f"Scene {sid} — {scene_word_count} words · {scene_dur}s",
            expanded=False,
        ):
            narration_val = st.text_area(
                f"Scene {sid} Narration",
                value=str(scene.get("narration") or ""),
                height=95,
                key=f"sr_nar_{selected_job_id}_{sid}",
            )
            prompt_val = st.text_area(
                f"Scene {sid} Image Prompt",
                value=str(scene.get("image_prompt") or ""),
                height=80,
                key=f"sr_prompt_{selected_job_id}_{sid}",
            )
            fids_val = st.multiselect(
                f"Scene {sid} Fact References",
                options=fid_options,
                default=current_fids,
                key=f"sr_fids_{selected_job_id}_{sid}",
            )
            scene_edits[sid] = {
                "narration": narration_val,
                "image_prompt": prompt_val,
                "fact_ids": fids_val,
            }

    edit_notes = st.text_input(
        "Edit Notes (optional)",
        key=f"sr_edit_notes_{selected_job_id}",
    )

    if st.button("Save Script Edits", key=f"sr_save_{selected_job_id}"):
        try:
            with _pipeline_execution_lock(
                _outputs_root_for_state_path(state_path),
                job_id=selected_job_id,
                gpu_required=False,
            ):
                edit_script_file(
                    script_path,
                    title=edited_title,
                    scene_edits=scene_edits,
                    notes=edit_notes,
                )
                state.status = "pending_script_approval"
                state.stages["script"]["updated_at"] = utc_now_iso()
                sync_err = _sync_state_and_registry(store, state_path, state)
            if sync_err:
                st.warning(f"Script saved, but SQLite registry sync failed: {sync_err}")
            else:
                st.success("Script edits saved and review status reset to pending_review.")
            st.rerun()
        except (PipelineError, ReviewError, ValueError, OSError, json.JSONDecodeError) as exc:
            st.error(f"Could not save script edits: {exc}")

    st.divider()
    st.subheader("Human Script Approval")
    st.caption(
        "Approval records human sign-off on the script only. "
        "It does not automatically resume the pipeline, generate media, or publish."
    )

    accuracy_confirmed = st.checkbox(
        "I confirm the scientific claims in this script are accurate and match the verified facts.",
        key=f"sr_confirm_{selected_job_id}",
    )
    review_notes = st.text_input(
        "Review Notes (optional)",
        key=f"sr_review_notes_{selected_job_id}",
    )

    approve_col, reject_col = st.columns(2)
    with approve_col:
        if st.button(
            "Approve Script",
            type="primary",
            disabled=(review_status == "approved" or not accuracy_confirmed),
            use_container_width=True,
            key=f"sr_approve_{selected_job_id}",
        ):
            try:
                with _pipeline_execution_lock(
                    _outputs_root_for_state_path(state_path),
                    job_id=selected_job_id,
                    gpu_required=False,
                ):
                    review_script_file(script_path, "approved", notes=review_notes)
                    sync_err = _sync_state_and_registry(store, state_path, state)
                if sync_err:
                    st.warning(f"Script approved, but SQLite sync failed: {sync_err}")
                else:
                    st.success("Script approved. Pipeline remains paused until you resume it.")
                st.rerun()
            except (PipelineError, ReviewError, OSError, json.JSONDecodeError) as exc:
                st.error(f"Could not approve script: {exc}")

    with reject_col:
        rejection_reason = st.text_input(
            "Rejection Reason (required to reject)",
            key=f"sr_reject_reason_{selected_job_id}",
        )
        if st.button(
            "Reject Script",
            disabled=(review_status == "rejected"),
            use_container_width=True,
            key=f"sr_reject_{selected_job_id}",
        ):
            try:
                with _pipeline_execution_lock(
                    _outputs_root_for_state_path(state_path),
                    job_id=selected_job_id,
                    gpu_required=False,
                ):
                    review_script_file(
                        script_path,
                        "rejected",
                        notes=review_notes,
                        rejection_reason=rejection_reason,
                    )
                    state.status = "rejected"
                    sync_err = _sync_state_and_registry(store, state_path, state)
                if sync_err:
                    st.warning(f"Script rejected, but SQLite sync failed: {sync_err}")
                else:
                    st.warning("Script rejected and job status updated to rejected.")
                st.rerun()
            except (PipelineError, ReviewError, OSError, json.JSONDecodeError) as exc:
                st.error(f"Could not reject script: {exc}")

    st.divider()
    st.subheader("Visual Generation (Pipeline Continuation)")
    st.caption(
        "Available only after the saved script on disk is approved. "
        "Runs narration, shot planning, and ComfyUI image generation, then stops at pending_visual_review."
    )

    stage_cols = st.columns(3)
    for col, stage_key in zip(stage_cols, ("audio", "shot_plan", "images")):
        stage_rec = state.stages.get(stage_key, {})
        col.markdown(
            f"**{stage_key}**<br/>{_status_badge_html(str(stage_rec.get('status') or 'pending'))}",
            unsafe_allow_html=True,
        )

    is_visuals_running = bool(st.session_state.get("generate_visuals_running", False))
    can_generate_visuals = (review_status == "approved") and not is_visuals_running

    if review_status != "approved":
        st.info("Save and approve the script above to enable visual generation.")

    if st.button(
        "Generate Visuals",
        type="primary",
        disabled=not can_generate_visuals,
        key=f"sr_gen_visuals_{selected_job_id}",
    ):
        comfy_ok, comfy_msg = _check_comfyui_available()
        if not comfy_ok:
            st.error(
                f"ComfyUI is not available at {DEFAULT_COMFYUI_URL}: {comfy_msg}. "
                "Start ComfyUI before generating visuals."
            )
        else:
            st.session_state["generate_visuals_running"] = True
            start_t = time.perf_counter()
            try:
                with st.status(
                    f"Generating audio, shot plan, and visuals for `{selected_job_id}`...",
                    expanded=True,
                ) as status_box:
                    st.write(comfy_msg)
                    job_cfg = _resolve_job_config(state_path)
                    orchestrator = PipelineOrchestrator(
                        config=job_cfg,
                        job_store=store,
                    )
                    try:
                        with _pipeline_execution_lock(
                            job_cfg.outputs_root,
                            job_id=selected_job_id,
                            gpu_required=True,
                        ):
                            resumed_state = orchestrator.resume(state_path)
                    except PipelineError as exc:
                        elapsed = round(time.perf_counter() - start_t, 2)
                        refreshed_state = load_state(state_path)
                        _refresh_registry(store)
                        if refreshed_state.status == "pending_visual_review":
                            status_box.update(
                                label=f"Visuals generated in {elapsed:.2f}s — paused at pending_visual_review",
                                state="complete",
                            )
                            st.session_state["last_visuals_job"] = {
                                "job_id": refreshed_state.job_id,
                                "topic": refreshed_state.topic,
                                "status": refreshed_state.status,
                                "elapsed": elapsed,
                            }
                            st.rerun()
                        else:
                            status_box.update(
                                label=f"Visual generation failed after {elapsed:.2f}s",
                                state="error",
                            )
                            st.error(f"Visual generation failed after {elapsed:.2f}s: {exc}")
                    else:
                        elapsed = round(time.perf_counter() - start_t, 2)
                        _refresh_registry(store)
                        status_box.update(
                            label=f"Pipeline paused at {resumed_state.status} in {elapsed:.2f}s",
                            state="complete",
                        )
                        st.session_state["last_visuals_job"] = {
                            "job_id": resumed_state.job_id,
                            "topic": resumed_state.topic,
                            "status": resumed_state.status,
                            "elapsed": elapsed,
                        }
                        st.rerun()
            except (OSError, ValueError, RuntimeError) as exc:
                elapsed = round(time.perf_counter() - start_t, 2)
                _refresh_registry(store)
                st.error(f"Unexpected error after {elapsed:.2f}s: {exc}")
            finally:
                st.session_state["generate_visuals_running"] = False


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".staging_json_") as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        shutil.move(str(staged), str(path))


def _sync_images_stage_input_hash(state: Any, shot_manifest_path: Path) -> None:
    if shot_manifest_path.exists() and "images" in state.stages:
        state.stages["images"]["input_hash"] = _sha256_json(
            {"shot_manifest": shot_manifest_path.read_text(encoding="utf-8")}
        )
        state.stages["images"]["updated_at"] = utc_now_iso()


def _invalidate_visual_downstream(
    state: Any, *, shot_manifest_path: Path | None = None
) -> None:
    if shot_manifest_path is not None:
        _sync_images_stage_input_hash(state, shot_manifest_path)
    state.invalidate_from("video")
    state.visual_review = {
        "status": "pending_review",
        "notes": "",
        "rejection_reason": "",
        "approved_hash": "",
    }
    state.status = "pending_visual_review"
    state.recalculate_progress()


def _build_or_refresh_contact_sheet(
    shot_image_manifest_path: Path,
    *,
    force: bool = False,
) -> tuple[Path | None, str | None]:
    sheet_path = shot_image_manifest_path.parent / "shots_contact_sheet.png"
    try:
        needs_build = (
            force
            or not sheet_path.exists()
            or sheet_path.stat().st_mtime < shot_image_manifest_path.stat().st_mtime
        )
        if needs_build:
            sheet_path = build_contact_sheet(shot_image_manifest_path)
        return sheet_path, None
    except (ShotImageError, OSError, ValueError) as exc:
        return None, str(exc)


def _update_shot_replacement_flags(
    shot_manifest_path: Path,
    shot_image_manifest_path: Path,
    flags_by_id: dict[int, bool],
) -> None:
    img_manifest = json.loads(shot_image_manifest_path.read_text(encoding="utf-8"))
    for shot in img_manifest.get("shots") or []:
        if isinstance(shot, dict) and isinstance(shot.get("shot_id"), int):
            sid = shot["shot_id"]
            if sid in flags_by_id:
                shot["needs_replacement"] = bool(flags_by_id[sid])
    _atomic_write_json(shot_image_manifest_path, img_manifest)

    if shot_manifest_path.exists():
        shot_manifest = json.loads(shot_manifest_path.read_text(encoding="utf-8"))
        for shot in shot_manifest.get("shots") or []:
            if isinstance(shot, dict) and isinstance(shot.get("shot_id"), int):
                sid = shot["shot_id"]
                if sid in flags_by_id:
                    shot["needs_replacement"] = bool(flags_by_id[sid])
        _atomic_write_json(shot_manifest_path, shot_manifest)


def _is_public_ip_address(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _validate_remote_image_url(url: str) -> str:
    clean_url = url.strip()
    parsed = urllib.parse.urlparse(clean_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ShotImageError("Remote URL must be a valid http:// or https:// URL.")
    if parsed.username or parsed.password:
        raise ShotImageError("Remote URL must not include embedded credentials.")

    hostname = parsed.hostname.lower().rstrip(".")
    if hostname == "localhost" or hostname.endswith((".local", ".internal")):
        raise ShotImageError(f"Blocked non-public hostname: {hostname!r}")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ShotImageError(f"Could not resolve remote host {hostname!r}: {exc}") from exc

    if not addr_infos:
        raise ShotImageError(f"Remote host {hostname!r} resolved to no addresses.")

    for info in addr_infos:
        addr = str(info[4][0]).split("%", 1)[0]
        if not _is_public_ip_address(addr):
            raise ShotImageError(
                f"Blocked private or non-routable IP address ({addr}) for {hostname!r}."
            )
    return clean_url


class _SafeImageRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_repeats = 4
    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        orig_scheme = urllib.parse.urlparse(req.full_url).scheme.lower()
        target_scheme = urllib.parse.urlparse(target).scheme.lower()
        if orig_scheme == "https" and target_scheme != "https":
            raise ShotImageError("Blocked unsafe HTTPS-to-HTTP redirect.")
        _validate_remote_image_url(target)
        return super().redirect_request(req, fp, code, msg, headers, target)


def _download_safe_remote_image(
    url: str, *, max_bytes: int = MAX_EXTERNAL_IMAGE_BYTES
) -> tuple[bytes, str, int | None, int | None]:
    validated_url = _validate_remote_image_url(url)
    req = urllib.request.Request(
        validated_url,
        headers={"User-Agent": "ScienceShorts-AI/1.0"},
        method="GET",
    )
    opener = urllib.request.build_opener(_SafeImageRedirectHandler())
    try:
        with opener.open(req, timeout=20.0) as resp:
            data = resp.read(max_bytes + 1)
    except ShotImageError:
        raise
    except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
        raise ShotImageError(f"Failed to download remote image: {exc}") from exc

    if not data:
        raise ShotImageError("Remote image response was empty.")
    if len(data) > max_bytes:
        raise ShotImageError(
            f"Remote image exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
        )

    fmt, width, height = validate_image_bytes(data, label="remote_image")
    return data, fmt, width, height


def _validate_external_inputs(
    *,
    license_name: str,
    attribution: str,
    rights_confirmed: bool,
) -> tuple[str, str]:
    clean_license = license_name.strip()
    clean_attribution = attribution.strip()
    if not clean_license:
        raise ShotImageError("A non-empty license is required for external images.")
    if not clean_attribution:
        raise ShotImageError("Attribution / credit is required for external images.")
    if not rights_confirmed:
        raise ShotImageError("Explicit usage-rights confirmation is required for external images.")
    return clean_license, clean_attribution


def _set_shot_fit_mode(
    shot_image_manifest_path: Path, shot_id: int, fit_mode: str
) -> None:
    manifest = json.loads(shot_image_manifest_path.read_text(encoding="utf-8"))
    for shot in manifest.get("shots") or []:
        if isinstance(shot, dict) and shot.get("shot_id") == shot_id:
            shot["fit_mode"] = fit_mode
            break
    _atomic_write_json(shot_image_manifest_path, manifest)


def _replace_shot_hybrid(
    shot_manifest_path: Path,
    shot_image_manifest_path: Path,
    *,
    shot_id: int,
    source_type: str,
    fit_mode: str,
    prompt: str = "",
    seed_override: int | None = None,
    upload_bytes: bytes | None = None,
    remote_url: str = "",
    license_name: str = "",
    attribution: str = "",
    rights_confirmed: bool = False,
    job_config: PipelineConfig | None = None,
) -> dict[str, Any]:
    if fit_mode not in FIT_MODES:
        raise ShotImageError(f"Unsupported fit_mode {fit_mode!r}; expected one of {FIT_MODES}")

    orig_shot_manifest_text = shot_manifest_path.read_text(encoding="utf-8")
    orig_img_manifest_text = shot_image_manifest_path.read_text(encoding="utf-8")
    orig_img_manifest = json.loads(orig_img_manifest_text)
    prev_entry = next(
        (
            s
            for s in (orig_img_manifest.get("shots") or [])
            if isinstance(s, dict) and s.get("shot_id") == shot_id
        ),
        {},
    )
    prev_image_path = Path(str(prev_entry.get("image_path") or ""))
    prev_image_bytes = (
        prev_image_path.read_bytes()
        if prev_image_path.exists() and prev_image_path.is_file()
        else None
    )

    created_paths: list[Path] = []
    try:
        shot_manifest = json.loads(orig_shot_manifest_text)
        target_shot = next(
            (
                s
                for s in (shot_manifest.get("shots") or [])
                if isinstance(s, dict) and s.get("shot_id") == shot_id
            ),
            None,
        )
        if target_shot is None:
            raise ShotImageError(f"Shot {shot_id} not found in {shot_manifest_path}")

        if source_type == "ai_generated":
            clean_prompt = " ".join(prompt.strip().split())
            if not clean_prompt:
                raise ShotImageError(f"Shot {shot_id} image prompt cannot be empty.")
            target_shot["source_type"] = "ai_generated"
            target_shot["image_prompt"] = clean_prompt
            target_shot["fit_mode"] = fit_mode
            target_shot["needs_replacement"] = False
            _atomic_write_json(shot_manifest_path, shot_manifest)

            cfg = job_config or PipelineConfig()
            shot_generator = ImageGenerator(
                output_dir=shot_image_manifest_path.parent / "shots",
                checkpoint=cfg.image_checkpoint,
                width=cfg.image_width,
                height=cfg.image_height,
                steps=cfg.image_steps,
                cfg=cfg.image_cfg,
                sampler_name=cfg.image_sampler,
                scheduler=cfg.image_scheduler,
            )
            result = generate_shot_images(
                shot_manifest_path,
                generator=shot_generator,
                output_root=shot_image_manifest_path.parent.parent,
                seed_overrides=({shot_id: seed_override} if seed_override is not None else None),
                regenerate_shots={shot_id},
                shot_ids={shot_id},
            )
            _set_shot_fit_mode(shot_image_manifest_path, shot_id, fit_mode)

        elif source_type == "local_image":
            clean_license, clean_attr = _validate_external_inputs(
                license_name=license_name,
                attribution=attribution,
                rights_confirmed=rights_confirmed,
            )
            if not upload_bytes:
                raise ShotImageError("Please upload a PNG, JPEG, or WebP image file.")
            if len(upload_bytes) > MAX_EXTERNAL_IMAGE_BYTES:
                raise ShotImageError(
                    f"Uploaded image exceeds {MAX_EXTERNAL_IMAGE_BYTES // (1024 * 1024)} MB limit."
                )
            fmt, _, _ = validate_image_bytes(upload_bytes, label=f"shot {shot_id} upload")

            uploads_dir = shot_image_manifest_path.parent / "uploads"
            uploads_dir.mkdir(parents=True, exist_ok=True)
            upload_path = uploads_dir / f"shot_{shot_id:02d}_upload.{fmt}"
            upload_path.write_bytes(upload_bytes)
            created_paths.append(upload_path)

            target_shot["source_type"] = "local_image"
            target_shot["local_path"] = str(upload_path)
            target_shot["fit_mode"] = fit_mode
            target_shot["license"] = clean_license
            target_shot["attribution"] = clean_attr
            target_shot["credit"] = clean_attr
            target_shot["rights_confirmed"] = True
            target_shot["needs_replacement"] = False
            _atomic_write_json(shot_manifest_path, shot_manifest)

            result = generate_shot_images(
                shot_manifest_path,
                output_root=shot_image_manifest_path.parent.parent,
                regenerate_shots={shot_id},
                shot_ids={shot_id},
            )
            _set_shot_fit_mode(shot_image_manifest_path, shot_id, fit_mode)

        elif source_type == "remote_image":
            clean_license, clean_attr = _validate_external_inputs(
                license_name=license_name,
                attribution=attribution,
                rights_confirmed=rights_confirmed,
            )
            validated_url = _validate_remote_image_url(remote_url)
            img_bytes, fmt, img_w, img_h = _download_safe_remote_image(validated_url)

            shots_dir = shot_image_manifest_path.parent / "shots"
            shots_dir.mkdir(parents=True, exist_ok=True)
            ext_target = shots_dir / f"shot_{shot_id:02d}.{fmt}"
            with tempfile.TemporaryDirectory(dir=shots_dir, prefix=".staging_img_") as tmp:
                staged = Path(tmp) / ext_target.name
                staged.write_bytes(img_bytes)
                shutil.move(str(staged), str(ext_target))
            if ext_target != prev_image_path:
                created_paths.append(ext_target)

            target_shot["source_type"] = "remote_image"
            target_shot["source_url"] = validated_url
            target_shot["approved_url"] = True
            target_shot["rights_confirmed"] = True
            target_shot["license"] = clean_license
            target_shot["attribution"] = clean_attr
            target_shot["credit"] = clean_attr
            target_shot["fit_mode"] = fit_mode
            target_shot["needs_replacement"] = False
            _atomic_write_json(shot_manifest_path, shot_manifest)

            updated_manifest = json.loads(orig_img_manifest_text)
            new_entry = {
                "shot_id": shot_id,
                "scene_id": target_shot.get("scene_id", prev_entry.get("scene_id")),
                "source_type": "remote_image",
                "fit_mode": fit_mode,
                "start_time": target_shot.get("start_time", prev_entry.get("start_time")),
                "end_time": target_shot.get("end_time", prev_entry.get("end_time")),
                "duration": target_shot.get("duration", prev_entry.get("duration")),
                "camera_movement": target_shot.get(
                    "camera_movement", prev_entry.get("camera_movement")
                ),
                "image_path": str(ext_target),
                "width": img_w,
                "height": img_h,
                "generation_time": 0.0,
                "source_url": validated_url,
                "approved_url": True,
                "rights_confirmed": True,
                "license": clean_license,
                "attribution": clean_attr,
                "credit": clean_attr,
                "needs_replacement": False,
                "reused": False,
            }
            shots_list = updated_manifest.get("shots") or []
            for idx, item in enumerate(shots_list):
                if isinstance(item, dict) and item.get("shot_id") == shot_id:
                    shots_list[idx] = new_entry
                    break
            _atomic_write_json(shot_image_manifest_path, updated_manifest)
            result = updated_manifest
        else:
            raise ShotImageError(f"Unsupported source_type: {source_type!r}")

        build_contact_sheet(shot_image_manifest_path)
        return result
    except Exception:
        shot_manifest_path.write_text(orig_shot_manifest_text, encoding="utf-8")
        shot_image_manifest_path.write_text(orig_img_manifest_text, encoding="utf-8")
        if prev_image_bytes is not None:
            prev_image_path.parent.mkdir(parents=True, exist_ok=True)
            prev_image_path.write_bytes(prev_image_bytes)
        for p in created_paths:
            if p != prev_image_path and p.exists():
                p.unlink(missing_ok=True)
        raise


def _load_visual_review_jobs(store: JobStore) -> tuple[list[dict[str, Any]], str | None]:
    jobs, db_error = _load_jobs(store)
    if db_error:
        return [], db_error
    eligible = [
        job
        for job in jobs
        if str(job.get("status") or "")
        in ("pending_visual_review", "paused_for_review", "failed")
    ]
    return eligible, None


def _render_video_result_banner() -> None:
    last_video = st.session_state.get("last_rendered_video_job")
    if not isinstance(last_video, dict):
        return
    job_id = str(last_video.get("job_id") or "")
    status = str(last_video.get("status") or "")
    elapsed = float(last_video.get("elapsed") or 0.0)
    st.success(
        f"Final video for `{job_id}` rendered in {elapsed:.2f}s "
        f"and paused at `{status}`."
    )
    if st.button("Go to Video Review", key=f"vr_go_video_{job_id}"):
        st.session_state["selected_video_job_id"] = job_id
        st.session_state["pending_nav_page"] = "Video Review"
        st.rerun()


def _render_visual_review(store: JobStore) -> None:
    _render_header(
        "Visual Review",
        "Inspect the contact sheet, flag or replace individual shots, approve visuals, and render final video.",
    )

    _render_video_result_banner()

    jobs, db_error = _load_visual_review_jobs(store)
    if db_error:
        st.error(f"Could not load jobs awaiting visual review or rendering: {db_error}")
        return

    if not jobs:
        st.info("No jobs are currently awaiting visual review or final video rendering.")
        return

    job_map = {str(job["job_id"]): job for job in jobs}
    job_ids = list(job_map.keys())
    preselected_id = str(st.session_state.get("selected_visual_job_id") or "")
    default_index = job_ids.index(preselected_id) if preselected_id in job_ids else 0

    selected_job_id = st.selectbox(
        "Job awaiting visual review",
        job_ids,
        index=default_index,
        format_func=lambda jid: f"{job_map[jid].get('topic', 'Untitled')} ({jid})",
    )
    st.session_state["selected_visual_job_id"] = selected_job_id
    selected_job = job_map[selected_job_id]

    state_path = Path(str(selected_job.get("state_path") or ""))
    if not state_path.exists():
        st.error(f"Pipeline state file not found: `{state_path}`")
        return

    try:
        state = load_state(state_path)
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        st.error(f"Failed to load pipeline state: {exc}")
        return

    shot_manifest_path = Path(str(state.stages.get("shot_plan", {}).get("output_path") or ""))
    shot_image_manifest_path = Path(str(state.stages.get("images", {}).get("output_path") or ""))

    if not shot_manifest_path.exists():
        st.error(f"Shot manifest not found: `{shot_manifest_path}`")
        return
    if not shot_image_manifest_path.exists():
        st.error(f"Shot image manifest not found: `{shot_image_manifest_path}`")
        return

    shot_manifest = _load_script_preview(str(shot_manifest_path))
    shot_image_manifest = _load_script_preview(str(shot_image_manifest_path))
    if not shot_manifest or not shot_image_manifest:
        st.error("Could not parse shot_manifest.json or shot_image_manifest.json.")
        return

    script_data = _load_script_preview(state.script_path) or {}
    narration_by_scene = {
        s.get("scene_id"): str(s.get("narration") or "")
        for s in (script_data.get("scenes") or [])
        if isinstance(s, dict)
    }
    plan_shots_by_id = {
        s.get("shot_id"): s
        for s in (shot_manifest.get("shots") or [])
        if isinstance(s, dict)
    }
    image_shots = [
        s for s in (shot_image_manifest.get("shots") or []) if isinstance(s, dict)
    ]

    if not image_shots:
        st.warning("No shots found in shot_image_manifest.json.")
        return

    flagged_ids = [
        s.get("shot_id") for s in image_shots if bool(s.get("needs_replacement"))
    ]
    visual_review_status = str(state.visual_review.get("status") or "pending_review")

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Shots", len(image_shots))
    m2.metric("Needs Replacement", len(flagged_ids))
    m3.markdown(
        f"**Visual Review Status**<br/>{_status_badge_html(visual_review_status)}",
        unsafe_allow_html=True,
    )

    st.subheader("Contact Sheet")
    sheet_path, sheet_err = _build_or_refresh_contact_sheet(shot_image_manifest_path)
    if sheet_err:
        st.warning(f"Could not generate contact sheet: {sheet_err}")
    elif sheet_path and sheet_path.exists():
        st.image(
            str(sheet_path),
            caption=f"Numbered contact sheet ({len(image_shots)} shots)",
            use_container_width=True,
        )

    st.subheader("Shot Previews")
    is_regen_running = bool(st.session_state.get("vr_regen_running", False))
    replacement_flags: dict[int, bool] = {}

    for row_start in range(0, len(image_shots), 4):
        cols = st.columns(4)
        for col, shot in zip(cols, image_shots[row_start : row_start + 4]):
            shot_id = int(shot.get("shot_id", 0))
            scene_id = shot.get("scene_id")
            plan_shot = plan_shots_by_id.get(shot_id, {})
            narration = str(
                plan_shot.get("narration")
                or shot.get("narration")
                or narration_by_scene.get(scene_id, "")
            )
            prompt_text = str(
                shot.get("image_prompt") or plan_shot.get("image_prompt") or ""
            )
            seed_val = shot.get("seed")
            duration_val = shot.get("duration") or plan_shot.get("duration") or 0.0
            source_type = str(shot.get("source_type") or "ai_generated")
            img_path = Path(str(shot.get("image_path") or ""))

            with col:
                with st.container(border=True):
                    st.markdown(f"**Shot {shot_id:02d}** · `{source_type}`")
                    if img_path.exists():
                        st.image(str(img_path), use_container_width=True)
                    else:
                        st.warning("Image missing")

                    st.caption(
                        f"Duration: {float(duration_val):.2f}s · Seed: {seed_val if seed_val is not None else '—'}"
                    )
                    if narration:
                        short_nar = narration if len(narration) <= 90 else f"{narration[:87]}..."
                        st.caption(f"Narration: {short_nar}")
                    short_prompt = prompt_text if len(prompt_text) <= 90 else f"{prompt_text[:87]}..."
                    st.caption(f"Prompt: {short_prompt or '—'}")

                    replacement_flags[shot_id] = st.checkbox(
                        "Needs replacement",
                        value=bool(shot.get("needs_replacement", False)),
                        key=f"vr_replace_{selected_job_id}_{shot_id}",
                    )

                with st.expander("Edit / Replace Shot", expanded=False):
                    current_source_idx = (
                        list(SHOT_SOURCE_MAP.values()).index(source_type)
                        if source_type in SHOT_SOURCE_MAP.values()
                        else 0
                    )
                    source_label = st.selectbox(
                        "Source",
                        SHOT_SOURCE_LABELS,
                        index=current_source_idx,
                        key=f"vr_src_{selected_job_id}_{shot_id}",
                        disabled=is_regen_running,
                    )
                    selected_source_type = SHOT_SOURCE_MAP[source_label]

                    current_fit = str(
                        shot.get("fit_mode")
                        or ("contain_pad" if selected_source_type != "ai_generated" else "crop")
                    )
                    fit_idx = FIT_MODES.index(current_fit) if current_fit in FIT_MODES else 0
                    fit_mode = st.selectbox(
                        "Fit Mode",
                        FIT_MODES,
                        index=fit_idx,
                        key=f"vr_fit_{selected_job_id}_{shot_id}",
                        disabled=is_regen_running,
                    )

                    edited_prompt = prompt_text
                    seed_input = int(seed_val) if isinstance(seed_val, int) else 0
                    uploaded_file = None
                    remote_url_val = str(shot.get("source_url") or "")
                    license_val = str(shot.get("license") or "")
                    attribution_val = str(
                        shot.get("attribution") or shot.get("credit") or ""
                    )
                    rights_confirmed_val = False

                    if selected_source_type == "ai_generated":
                        edited_prompt = st.text_area(
                            "Prompt",
                            value=prompt_text,
                            height=90,
                            key=f"vr_prompt_{selected_job_id}_{shot_id}",
                            disabled=is_regen_running,
                        )
                        seed_input = int(
                            st.number_input(
                                "Seed",
                                min_value=0,
                                value=seed_input,
                                step=1,
                                key=f"vr_seed_{selected_job_id}_{shot_id}",
                                disabled=is_regen_running,
                            )
                        )
                    else:
                        if selected_source_type == "local_image":
                            uploaded_file = st.file_uploader(
                                "Upload Image (PNG, JPEG, WebP)",
                                type=["png", "jpg", "jpeg", "webp"],
                                key=f"vr_upload_{selected_job_id}_{shot_id}",
                                disabled=is_regen_running,
                            )
                        else:
                            remote_url_val = st.text_input(
                                "Remote Image URL (http/https)",
                                value=remote_url_val,
                                key=f"vr_url_{selected_job_id}_{shot_id}",
                                disabled=is_regen_running,
                            )

                        license_val = st.text_input(
                            "License (required)",
                            value=license_val,
                            placeholder="e.g. Public Domain (NASA), CC BY 4.0",
                            key=f"vr_license_{selected_job_id}_{shot_id}",
                            disabled=is_regen_running,
                        )
                        attribution_val = st.text_input(
                            "Attribution / Credit (required)",
                            value=attribution_val,
                            placeholder="e.g. NASA / JPL-Caltech",
                            key=f"vr_attr_{selected_job_id}_{shot_id}",
                            disabled=is_regen_running,
                        )
                        rights_confirmed_val = st.checkbox(
                            "I confirm I have verified usage rights for this external image.",
                            value=False,
                            key=f"vr_rights_{selected_job_id}_{shot_id}",
                            disabled=is_regen_running,
                        )

                    if st.button(
                        f"Replace Shot {shot_id:02d}",
                        disabled=is_regen_running,
                        use_container_width=True,
                        key=f"vr_regen_btn_{selected_job_id}_{shot_id}",
                    ):
                        can_run_replace = True
                        if selected_source_type == "ai_generated":
                            comfy_ok, comfy_msg = _check_comfyui_available()
                            if not comfy_ok:
                                can_run_replace = False
                                st.error(
                                    f"ComfyUI is not available at {DEFAULT_COMFYUI_URL}: {comfy_msg}"
                                )

                        if can_run_replace:
                            st.session_state["vr_regen_running"] = True
                            try:
                                upload_bytes = (
                                    uploaded_file.getvalue()
                                    if uploaded_file is not None
                                    else None
                                )
                                with st.spinner(f"Replacing shot {shot_id:02d}..."):
                                    job_cfg = _resolve_job_config(state_path)
                                    with _pipeline_execution_lock(
                                        job_cfg.outputs_root,
                                        job_id=selected_job_id,
                                        gpu_required=(selected_source_type == "ai_generated"),
                                    ):
                                        _replace_shot_hybrid(
                                            shot_manifest_path,
                                            shot_image_manifest_path,
                                            shot_id=shot_id,
                                            source_type=selected_source_type,
                                            fit_mode=fit_mode,
                                            prompt=edited_prompt,
                                            seed_override=seed_input,
                                            upload_bytes=upload_bytes,
                                            remote_url=remote_url_val,
                                            license_name=license_val,
                                            attribution=attribution_val,
                                            rights_confirmed=rights_confirmed_val,
                                            job_config=job_cfg,
                                        )
                                        _invalidate_visual_downstream(
                                            state, shot_manifest_path=shot_manifest_path
                                        )
                                        sync_err = _sync_state_and_registry(
                                            store, state_path, state
                                        )
                                    if sync_err:
                                        st.warning(
                                            f"Shot {shot_id:02d} replaced, but SQLite sync failed: {sync_err}"
                                        )
                                    else:
                                        st.success(f"Shot {shot_id:02d} replaced.")
                                    st.rerun()
                            except (ShotImageError, ComfyUIError, OSError, json.JSONDecodeError) as exc:
                                st.error(f"Shot {shot_id:02d} replacement failed: {exc}")
                            finally:
                                st.session_state["vr_regen_running"] = False

    if st.button("Save Replacement Flags", key=f"vr_save_flags_{selected_job_id}"):
        try:
            with _pipeline_execution_lock(
                _outputs_root_for_state_path(state_path),
                job_id=selected_job_id,
                gpu_required=False,
            ):
                _update_shot_replacement_flags(
                    shot_manifest_path,
                    shot_image_manifest_path,
                    replacement_flags,
                )
                if any(replacement_flags.values()):
                    _invalidate_visual_downstream(
                        state, shot_manifest_path=shot_manifest_path
                    )
                    sync_err = _sync_state_and_registry(store, state_path, state)
                    msg = "Replacement flags saved and downstream stages invalidated."
                else:
                    _sync_images_stage_input_hash(state, shot_manifest_path)
                    sync_err = _sync_state_and_registry(store, state_path, state)
                    msg = "Replacement flags saved."
            if sync_err:
                st.warning(f"Flags saved, but SQLite sync failed: {sync_err}")
            else:
                st.success(msg)
            st.rerun()
        except (PipelineError, OSError, json.JSONDecodeError) as exc:
            st.error(f"Could not save replacement flags: {exc}")

    st.divider()
    st.subheader("Human Visual Approval")
    st.caption(
        "Approval records human sign-off on all shots only. "
        "It does not automatically render video or publish."
    )

    if flagged_ids:
        st.warning(
            f"Approval blocked: shots {flagged_ids} are marked as needing replacement. "
            "Regenerate or clear their replacement flags first."
        )

    review_notes = st.text_input(
        "Visual Review Notes (optional)",
        key=f"vr_notes_{selected_job_id}",
    )

    approve_col, reject_col = st.columns(2)
    with approve_col:
        if st.button(
            "Approve Visuals",
            type="primary",
            disabled=bool(flagged_ids),
            use_container_width=True,
            key=f"vr_approve_{selected_job_id}",
        ):
            try:
                with _pipeline_execution_lock(
                    _outputs_root_for_state_path(state_path),
                    job_id=selected_job_id,
                    gpu_required=False,
                ):
                    approve_visuals(state_path, notes=review_notes, job_store=store)
                st.success("Visuals approved. Video rendering remains manual.")
                st.rerun()
            except (PipelineError, OSError, json.JSONDecodeError) as exc:
                st.error(f"Could not approve visuals: {exc}")

    with reject_col:
        rejection_reason = st.text_input(
            "Rejection Reason (required to reject)",
            key=f"vr_reject_reason_{selected_job_id}",
        )
        if st.button(
            "Reject Visuals",
            use_container_width=True,
            key=f"vr_reject_{selected_job_id}",
        ):
            try:
                with _pipeline_execution_lock(
                    _outputs_root_for_state_path(state_path),
                    job_id=selected_job_id,
                    gpu_required=False,
                ):
                    reject_visuals(
                        state_path,
                        rejection_reason=rejection_reason,
                        notes=review_notes,
                        job_store=store,
                    )
                st.warning("Visuals rejected.")
                st.rerun()
            except (PipelineError, OSError, json.JSONDecodeError) as exc:
                st.error(f"Could not reject visuals: {exc}")

    st.divider()
    st.subheader("Final Video Rendering (Pipeline Continuation)")
    st.caption(
        "Available only after visuals are approved with a matching manifest hash and no unresolved "
        "replacement flags. Runs transcription, captions, overlays, video composition, and audio mixing, "
        "then stops at pending_video_review."
    )

    render_stage_cols = st.columns(5)
    for col, stage_key in zip(
        render_stage_cols,
        ("transcription", "captions", "overlays", "video", "audio_mix"),
    ):
        stage_rec = state.stages.get(stage_key, {})
        col.markdown(
            f"**{stage_key}**<br/>{_status_badge_html(str(stage_rec.get('status') or 'pending'))}",
            unsafe_allow_html=True,
        )

    current_visual_hash = _sha256_json(
        shot_image_manifest_path.read_text(encoding="utf-8")
    )
    approved_hash = str(state.visual_review.get("approved_hash") or "")
    hash_matches = bool(approved_hash) and approved_hash == current_visual_hash
    is_render_running = bool(st.session_state.get("vr_render_running", False))
    can_render_video = (
        visual_review_status == "approved"
        and hash_matches
        and not flagged_ids
        and not is_render_running
    )

    if visual_review_status != "approved":
        st.info("Approve visuals above to enable final video rendering.")
    elif not hash_matches:
        st.warning(
            "Shot image manifest has changed since the last approval. "
            "Re-approve visuals before rendering."
        )
    elif flagged_ids:
        st.warning(
            f"Resolve replacement flags on shots {flagged_ids} and re-approve before rendering."
        )

    if state.status == "paused_for_review":
        transcription_err = str(
            state.stages.get("transcription", {}).get("error") or ""
        )
        st.warning(
            f"Pipeline paused for transcription review: {transcription_err or 'Check transcription mismatches.'}"
        )

    if st.button(
        "Render Final Video",
        type="primary",
        disabled=not can_render_video,
        key=f"vr_render_video_{selected_job_id}",
    ):
        st.session_state["vr_render_running"] = True
        start_t = time.perf_counter()
        outputs_root = (
            state_path.parent.parent.parent
            if state_path.parent.parent.name == "pipeline"
            else Path("outputs")
        )
        try:
            with st.status(
                f"Rendering final video for `{selected_job_id}`...",
                expanded=True,
            ) as status_box:
                job_cfg = _resolve_job_config(state_path)
                orchestrator = PipelineOrchestrator(
                    config=job_cfg,
                    job_store=store,
                )
                with _pipeline_execution_lock(
                    job_cfg.outputs_root,
                    job_id=selected_job_id,
                    gpu_required=True,
                ):
                    resumed_state = orchestrator.resume(state_path)
                elapsed = round(time.perf_counter() - start_t, 2)
                _refresh_registry(store)
                status_box.update(
                    label=f"Final video rendered in {elapsed:.2f}s — paused at {resumed_state.status}",
                    state="complete",
                )
                st.session_state["last_rendered_video_job"] = {
                    "job_id": resumed_state.job_id,
                    "topic": resumed_state.topic,
                    "status": resumed_state.status,
                    "elapsed": elapsed,
                }
                st.rerun()
        except PipelineError as exc:
            elapsed = round(time.perf_counter() - start_t, 2)
            _refresh_registry(store)
            refreshed = load_state(state_path)
            if refreshed.status == "paused_for_review":
                st.warning(
                    f"Pipeline paused for transcription review after {elapsed:.2f}s: {exc}"
                )
                st.session_state["selected_transcription_job_id"] = selected_job_id
            else:
                st.error(f"Final video rendering failed after {elapsed:.2f}s: {exc}")
        except (OSError, ValueError, RuntimeError) as exc:
            elapsed = round(time.perf_counter() - start_t, 2)
            _refresh_registry(store)
            st.error(f"Unexpected rendering error after {elapsed:.2f}s: {exc}")
        finally:
            st.session_state["vr_render_running"] = False

    if state.status == "paused_for_review":
        if st.button("Go to Transcription Review", key=f"vr_go_tr_{selected_job_id}"):
            st.session_state["selected_transcription_job_id"] = selected_job_id
            st.session_state["pending_nav_page"] = "Transcription Review"
            st.rerun()


def _invalidate_captions_downstream(state: Any) -> None:
    state.invalidate_from("captions")
    if "transcription" in state.stages:
        state.stages["transcription"]["error"] = ""
    state.recalculate_progress()


def _render_transcription_review(store: JobStore) -> None:
    _render_header(
        "Transcription Review",
        "Inspect flagged audio/script mismatches, correct caption words, and resume rendering.",
    )

    _render_video_result_banner()

    jobs, db_error = _load_jobs(store, status_filter="paused_for_review")
    if db_error:
        st.error(f"Could not load jobs paused for transcription review: {db_error}")
        return

    if not jobs:
        st.info("No jobs are currently paused for transcription review.")
        return

    job_map = {str(job["job_id"]): job for job in jobs}
    job_ids = list(job_map.keys())
    preselected_id = str(st.session_state.get("selected_transcription_job_id") or "")
    default_index = job_ids.index(preselected_id) if preselected_id in job_ids else 0

    selected_job_id = st.selectbox(
        "Job paused for transcription review",
        job_ids,
        index=default_index,
        format_func=lambda jid: f"{job_map[jid].get('topic', 'Untitled')} ({jid})",
    )
    st.session_state["selected_transcription_job_id"] = selected_job_id
    selected_job = job_map[selected_job_id]

    state_path = Path(str(selected_job.get("state_path") or ""))
    if not state_path.exists():
        st.error(f"Pipeline state file not found: `{state_path}`")
        return

    try:
        state = load_state(state_path)
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        st.error(f"Failed to load pipeline state: {exc}")
        return

    t_manifest_path = Path(
        str(state.stages.get("transcription", {}).get("output_path") or "")
    )
    audio_manifest_path = Path(
        str(state.stages.get("audio", {}).get("output_path") or "")
    )
    if not t_manifest_path.exists():
        st.error(f"Transcription manifest not found: `{t_manifest_path}`")
        return

    t_data = _load_script_preview(str(t_manifest_path))
    if not t_data:
        st.error(f"Could not parse transcription manifest: `{t_manifest_path}`")
        return

    mismatched_set = set(t_data.get("mismatched_scenes") or [])
    flagged_scenes = [
        s
        for s in (t_data.get("scenes") or [])
        if isinstance(s, dict)
        and (s.get("has_mismatch") or s.get("scene_id") in mismatched_set)
    ]

    is_resolved = has_valid_transcription_review(
        t_data,
        audio_manifest_path=(
            audio_manifest_path if audio_manifest_path.exists() else None
        ),
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Flagged Scenes", len(flagged_scenes))
    m2.markdown(
        f"**Visual Approval**<br/>{_status_badge_html(str(state.visual_review.get('status') or 'pending_review'))}",
        unsafe_allow_html=True,
    )
    m3.markdown(
        f"**Mismatch Resolution**<br/>{_status_badge_html('approved' if is_resolved else 'paused_for_review')}",
        unsafe_allow_html=True,
    )

    if not flagged_scenes:
        st.info("No mismatched scenes found in transcription_manifest.json.")
    else:
        for scene in flagged_scenes:
            sid = int(scene.get("scene_id", 0))
            match_score = float(scene.get("word_match_ratio") or 0.0)
            expected_text = str(scene.get("expected_narration") or "")
            transcribed_text = str(scene.get("transcribed_text") or "")
            audio_path = Path(str(scene.get("audio_path") or ""))
            words = [w for w in (scene.get("words") or []) if isinstance(w, dict)]
            current_word_str = " ".join(str(w.get("word") or "") for w in words)

            with st.expander(
                f"Scene {sid} — Match Score: {match_score * 100:.1f}%",
                expanded=True,
            ):
                if audio_path.exists():
                    st.audio(str(audio_path))
                else:
                    st.warning(f"Scene audio not found: `{audio_path}`")

                c1, c2 = st.columns(2)
                c1.markdown("**Expected Narration**")
                c1.info(expected_text or "—")
                c2.markdown("**Original Transcribed Text**")
                c2.warning(transcribed_text or "—")

                st.caption(
                    f"Word timestamps count: {len(words)}. "
                    "Edit caption words below (keep the exact same number of space-separated words "
                    "to preserve all original word timestamps and original transcription)."
                )
                edited_words_text = st.text_area(
                    f"Caption Words (Scene {sid})",
                    value=current_word_str,
                    height=80,
                    key=f"tr_words_{selected_job_id}_{sid}",
                )
                if st.button(
                    f"Save Caption Words (Scene {sid})",
                    key=f"tr_save_words_{selected_job_id}_{sid}",
                ):
                    new_tokens = [tok for tok in edited_words_text.split() if tok]
                    try:
                        with _pipeline_execution_lock(
                            _outputs_root_for_state_path(state_path),
                            job_id=selected_job_id,
                            gpu_required=False,
                        ):
                            update_caption_words(
                                t_manifest_path,
                                scene_id=sid,
                                updated_words=new_tokens,
                            )
                            _invalidate_captions_downstream(state)
                            sync_err = _sync_state_and_registry(store, state_path, state)
                        if sync_err:
                            st.warning(
                                f"Caption words saved, but SQLite sync failed: {sync_err}"
                            )
                        else:
                            st.success(
                                f"Scene {sid} caption words updated (timestamps & original transcription preserved)."
                            )
                        st.rerun()
                    except (PipelineError, SceneTranscriptionError, OSError, json.JSONDecodeError) as exc:
                        st.error(f"Could not update caption words: {exc}")

    st.divider()
    st.subheader("Resolve Mismatch & Resume Rendering")
    st.caption(
        "Resolving ties your confirmation and notes to the current audio and transcription hashes. "
        "Any future audio or transcription change invalidates this approval."
    )

    confirmed = st.checkbox(
        "I have reviewed the flagged scene audio and confirm the caption words are accurate.",
        value=is_resolved,
        key=f"tr_confirm_{selected_job_id}",
    )
    existing_notes = str((t_data.get("transcription_review") or {}).get("notes") or "")
    review_notes = st.text_input(
        "Review Notes (required)",
        value=existing_notes,
        placeholder="e.g. Verified pronunciation of Saturn's Roche limit; caption words corrected.",
        key=f"tr_notes_{selected_job_id}",
    )

    if st.button(
        "Resolve Mismatch",
        disabled=not (confirmed and review_notes.strip()),
        key=f"tr_resolve_{selected_job_id}",
    ):
        try:
            with _pipeline_execution_lock(
                _outputs_root_for_state_path(state_path),
                job_id=selected_job_id,
                gpu_required=False,
            ):
                resolve_transcription_review(
                    t_manifest_path,
                    notes=review_notes,
                    confirmed=confirmed,
                    audio_manifest_path=(
                        audio_manifest_path if audio_manifest_path.exists() else None
                    ),
                )
                _invalidate_captions_downstream(state)
                sync_err = _sync_state_and_registry(store, state_path, state)
            if sync_err:
                st.warning(f"Mismatch resolved, but SQLite sync failed: {sync_err}")
            else:
                st.success(
                    "Mismatch resolved. Captions/video/audio_mix invalidated while visual approval is preserved."
                )
            st.rerun()
        except (PipelineError, SceneTranscriptionError, OSError, json.JSONDecodeError) as exc:
            st.error(f"Could not resolve mismatch: {exc}")

    is_render_running = bool(st.session_state.get("tr_render_running", False))
    if st.button(
        "Resume Rendering",
        type="primary",
        disabled=not is_resolved or is_render_running,
        key=f"tr_resume_{selected_job_id}",
    ):
        st.session_state["tr_render_running"] = True
        start_t = time.perf_counter()
        outputs_root = (
            state_path.parent.parent.parent
            if state_path.parent.parent.name == "pipeline"
            else Path("outputs")
        )
        try:
            with st.status(
                f"Resuming rendering for `{selected_job_id}`...",
                expanded=True,
            ) as status_box:
                job_cfg = _resolve_job_config(state_path)
                orchestrator = PipelineOrchestrator(
                    config=job_cfg,
                    job_store=store,
                )
                with _pipeline_execution_lock(
                    job_cfg.outputs_root,
                    job_id=selected_job_id,
                    gpu_required=True,
                ):
                    resumed_state = orchestrator.resume(state_path)
                elapsed = round(time.perf_counter() - start_t, 2)
                _refresh_registry(store)
                status_box.update(
                    label=f"Rendering completed in {elapsed:.2f}s — paused at {resumed_state.status}",
                    state="complete",
                )
                st.session_state["last_rendered_video_job"] = {
                    "job_id": resumed_state.job_id,
                    "topic": resumed_state.topic,
                    "status": resumed_state.status,
                    "elapsed": elapsed,
                }
                st.rerun()
        except PipelineError as exc:
            elapsed = round(time.perf_counter() - start_t, 2)
            _refresh_registry(store)
            st.error(f"Resume rendering failed after {elapsed:.2f}s: {exc}")
        except (OSError, ValueError, RuntimeError) as exc:
            elapsed = round(time.perf_counter() - start_t, 2)
            _refresh_registry(store)
            st.error(f"Unexpected rendering error after {elapsed:.2f}s: {exc}")
        finally:
            st.session_state["tr_render_running"] = False


def _probe_video_metadata(
    video_path: Path,
    *,
    client: FFmpegClient | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    if not video_path.exists() or not video_path.is_file():
        return None, f"Final video file not found: `{video_path}`"
    try:
        size_bytes = video_path.stat().st_size
    except OSError as exc:
        return None, f"Could not stat video file `{video_path}`: {exc}"
    if size_bytes <= 0:
        return None, f"Final video file is empty (0 bytes): `{video_path}`"

    try:
        probe = (client or FFmpegClient()).probe_video(video_path)
    except (FFmpegError, OSError, ValueError) as exc:
        return None, f"Video file appears corrupted or unreadable: {exc}"

    return (
        {
            **probe,
            "file_size_bytes": size_bytes,
            "file_size_mb": round(size_bytes / (1024 * 1024), 2),
        },
        None,
    )


def _collect_external_attributions(
    state: Any,
    shot_image_manifest_path: Path | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[tuple[Any, str, str, str]] = set()

    def _add(item: dict[str, Any]) -> None:
        shot_id = item.get("shot_id")
        license_name = str(item.get("license") or "").strip()
        attribution = str(item.get("attribution") or item.get("credit") or "").strip()
        source_url = str(item.get("source_url") or "").strip()
        source_type = str(item.get("source_type") or "")
        if not (license_name or attribution or source_url or source_type in ("local_image", "remote_image")):
            return
        key = (shot_id, source_url, attribution, license_name)
        if key in seen:
            return
        seen.add(key)
        records.append(
            {
                "shot_id": shot_id,
                "source_type": source_type or "external",
                "license": license_name or "Unspecified",
                "attribution": attribution or "Unspecified",
                "source_url": source_url,
            }
        )

    for attr in getattr(state, "attributions", None) or []:
        if isinstance(attr, dict):
            _add(attr)

    if shot_image_manifest_path and shot_image_manifest_path.exists():
        manifest = _load_script_preview(str(shot_image_manifest_path)) or {}
        for shot in manifest.get("shots") or []:
            if isinstance(shot, dict):
                _add(shot)

    return sorted(records, key=lambda r: (r["shot_id"] is None, r["shot_id"] or 0))


def _compute_stage_timings(state: Any) -> tuple[list[dict[str, Any]], float]:
    rows: list[dict[str, Any]] = []
    total = 0.0
    stages = getattr(state, "stages", None) or {}
    stage_order = (
        INTELLIGENT_PIPELINE_STAGES
        if getattr(state, "pipeline_mode", "legacy") == "intelligent"
        else PIPELINE_STAGES
    )
    for stage_name in stage_order:
        rec = stages.get(stage_name)
        if not isinstance(rec, dict):
            continue
        exec_t = round(float(rec.get("execution_time") or 0.0), 3)
        total += exec_t
        rows.append(
            {
                "Stage": stage_name,
                "Status": _format_status(str(rec.get("status") or "pending")),
                "Duration (s)": exec_t,
            }
        )
    return rows, round(total, 2)


def _can_approve_video(*, video_valid: bool, confirmations: tuple[bool, ...]) -> bool:
    return bool(video_valid) and all(confirmations)


def _render_video_review(store: JobStore) -> None:
    _render_header(
        "Video Review",
        "Inspect the final rendered Short, verify metadata and attributions, and record human approval.",
    )

    jobs, db_error = _load_jobs(store, status_filter="pending_video_review")
    if db_error:
        st.error(f"Could not load jobs awaiting video review: {db_error}")
        return

    if not jobs:
        st.info("No jobs are currently awaiting video review.")
        return

    job_map = {str(job["job_id"]): job for job in jobs}
    job_ids = list(job_map.keys())
    preselected_id = str(st.session_state.get("selected_video_job_id") or "")
    default_index = job_ids.index(preselected_id) if preselected_id in job_ids else 0

    selected_job_id = st.selectbox(
        "Job awaiting video review",
        job_ids,
        index=default_index,
        format_func=lambda jid: f"{job_map[jid].get('topic', 'Untitled')} ({jid})",
    )
    st.session_state["selected_video_job_id"] = selected_job_id
    selected_job = job_map[selected_job_id]

    state_path = Path(str(selected_job.get("state_path") or ""))
    if not state_path.exists():
        st.error(f"Pipeline state file not found: `{state_path}`")
        return

    try:
        state = load_state(state_path)
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        st.error(f"Failed to load pipeline state: {exc}")
        return

    script_data = _load_script_preview(state.script_path) or {}
    script_title = str(script_data.get("title") or state.topic or "Untitled")
    final_video_path = Path(str(state.final_video_path or ""))
    video_meta, video_err = _probe_video_metadata(final_video_path)
    video_valid = video_meta is not None

    st.markdown(
        f"""
        <div class="ss-card">
            <strong style="font-size:1.05rem; color:#F8FAFC;">{html.escape(script_title)}</strong>
            <div class="ss-muted" style="margin-top:0.35rem;">
                Topic: {html.escape(state.topic)} &middot; Job ID: <code>{html.escape(state.job_id)}</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    player_col, details_col = st.columns([1, 2], gap="large")
    with player_col:
        st.subheader("Final Video")
        if video_valid and video_meta is not None:
            st.markdown('<div class="ss-video-frame">', unsafe_allow_html=True)
            st.video(str(final_video_path))
            st.markdown("</div>", unsafe_allow_html=True)
            st.download_button(
                "Download MP4",
                data=final_video_path.read_bytes(),
                file_name=final_video_path.name,
                mime="video/mp4",
                use_container_width=True,
                key=f"vid_dl_{selected_job_id}",
            )
        else:
            st.error(video_err or "Final video is unavailable.")

    with details_col:
        meta_tab, timings_tab, rights_tab = st.tabs(
            ["Video Metadata", "Stage Timings", "Licenses & Attributions"]
        )
        with meta_tab:
            if video_valid and video_meta is not None:
                r1c1, r1c2, r1c3 = st.columns(3)
                r1c1.metric("Duration", f"{video_meta['duration']:.2f}s")
                r1c2.metric("Resolution", f"{video_meta['width']}x{video_meta['height']}")
                r1c3.metric("FPS", f"{video_meta['fps']}")

                r2c1, r2c2 = st.columns(2)
                r2c1.metric(
                    "Codecs",
                    f"{video_meta['video_codec']} / {video_meta['audio_codec']}",
                )
                r2c2.metric("File Size", f"{video_meta['file_size_mb']:.2f} MB")
            else:
                st.warning("Video metadata unavailable until a valid MP4 is present.")

        with timings_tab:
            stage_rows, total_processing_time = _compute_stage_timings(state)
            st.caption(f"Total processing time: {total_processing_time:.2f}s")
            st.dataframe(stage_rows, use_container_width=True, hide_index=True)

        with rights_tab:
            img_manifest_raw = str(state.stages.get("images", {}).get("output_path") or "")
            attributions = _collect_external_attributions(
                state, Path(img_manifest_raw) if img_manifest_raw else None
            )
            if attributions:
                st.dataframe(attributions, use_container_width=True, hide_index=True)
            else:
                st.caption("No external image attributions recorded for this job.")

        st.divider()
        st.subheader("Human Final Video Approval")
        st.caption(
            "Confirm all quality and rights checks below to approve this video. "
            "Approval never automatically publishes to YouTube."
        )

        c_acc = st.checkbox(
            "Scientific claims and facts are accurate and properly distinguished from hypothetical scenarios.",
            key=f"vid_c_acc_{selected_job_id}",
        )
        c_vis = st.checkbox(
            "Visual framing, transitions, and overlays look clean without clipping or artifacts.",
            key=f"vid_c_vis_{selected_job_id}",
        )
        c_cap = st.checkbox(
            "Captions are accurate, legible, and synchronized with narration.",
            key=f"vid_c_cap_{selected_job_id}",
        )
        c_aud = st.checkbox(
            "Audio mix, narration clarity, and volume levels sound balanced without distortion.",
            key=f"vid_c_aud_{selected_job_id}",
        )
        c_rights = st.checkbox(
            "All external image licenses, attributions, and usage rights are verified.",
            key=f"vid_c_rights_{selected_job_id}",
        )

        can_approve = _can_approve_video(
            video_valid=video_valid,
            confirmations=(c_acc, c_vis, c_cap, c_aud, c_rights),
        )

        review_notes = st.text_input(
            "Video Review Notes (optional)",
            key=f"vid_notes_{selected_job_id}",
        )

        approve_col, reject_col = st.columns(2)
        with approve_col:
            if st.button(
                "Approve Video",
                type="primary",
                disabled=not can_approve,
                use_container_width=True,
                key=f"vid_approve_{selected_job_id}",
            ):
                try:
                    with _pipeline_execution_lock(
                        _outputs_root_for_state_path(state_path),
                        job_id=selected_job_id,
                        gpu_required=False,
                    ):
                        approve_video(state_path, notes=review_notes, job_store=store)
                    st.success("Video approved and recorded. Publishing remains manual.")
                    st.rerun()
                except (PipelineError, OSError, json.JSONDecodeError) as exc:
                    st.error(f"Could not approve video: {exc}")

        with reject_col:
            rejection_reason = st.text_input(
                "Rejection Reason (required to reject)",
                key=f"vid_reject_reason_{selected_job_id}",
            )
            if st.button(
                "Reject Video",
                use_container_width=True,
                key=f"vid_reject_{selected_job_id}",
            ):
                try:
                    with _pipeline_execution_lock(
                        _outputs_root_for_state_path(state_path),
                        job_id=selected_job_id,
                        gpu_required=False,
                    ):
                        reject_video(
                            state_path,
                            rejection_reason=rejection_reason,
                            notes=review_notes,
                            job_store=store,
                        )
                    st.warning("Video rejected.")
                    st.rerun()
                except (PipelineError, OSError, json.JSONDecodeError) as exc:
                    st.error(f"Could not reject video: {exc}")


def _ass_to_hex(ass_color: str, fallback: str = "#FFFFFF") -> str:
    cleaned = ass_color.strip().upper()
    if cleaned.startswith("&H") and len(cleaned) >= 10:
        bbggrr = cleaned[-6:]
        return f"#{bbggrr[4:6]}{bbggrr[2:4]}{bbggrr[0:2]}"
    return fallback


def _hex_to_ass(hex_color: str, alpha: str = "00") -> str:
    cleaned = hex_color.strip().lstrip("#").upper()
    if len(cleaned) != 6:
        return f"&H{alpha}FFFFFF"
    rr, gg, bb = cleaned[0:2], cleaned[2:4], cleaned[4:6]
    return f"&H{alpha}{bb}{gg}{rr}"


def _collect_system_health(outputs_root: Path = Path("outputs")) -> dict[str, Any]:
    ollama_models: list[str] = []
    ollama_ok = False
    ollama_msg = ""
    try:
        ollama_models = OllamaClient().check_connection(timeout=3.0)
        ollama_ok = True
        ollama_msg = f"Online ({len(ollama_models)} model(s))"
    except OllamaError as exc:
        ollama_msg = str(exc)

    comfy_checkpoints: list[str] = []
    comfy_ok = False
    comfy_msg = ""
    try:
        comfy_checkpoints = ComfyUIClient(request_timeout=3.0).list_checkpoints()
        comfy_ok = True
        comfy_msg = f"Online ({len(comfy_checkpoints)} checkpoint(s))"
    except ComfyUIError as exc:
        comfy_msg = str(exc)

    ffmpeg_ok = False
    nvenc_ok = False
    ffmpeg_msg = ""
    try:
        client = FFmpegClient()
        client.check_availability()
        ffmpeg_ok = True
        encoder = client.select_video_encoder()
        nvenc_ok = encoder == "h264_nvenc"
        ffmpeg_msg = f"Available (selected encoder: {encoder})"
    except FFmpegError as exc:
        ffmpeg_msg = str(exc)

    disk_target = outputs_root if outputs_root.exists() else Path(".")
    usage = shutil.disk_usage(disk_target)
    free_gb = round(usage.free / (1024**3), 2)
    total_gb = round(usage.total / (1024**3), 2)

    return {
        "ollama_ok": ollama_ok,
        "ollama_msg": ollama_msg,
        "ollama_models": ollama_models,
        "comfy_ok": comfy_ok,
        "comfy_msg": comfy_msg,
        "comfy_checkpoints": comfy_checkpoints,
        "ffmpeg_ok": ffmpeg_ok,
        "nvenc_ok": nvenc_ok,
        "ffmpeg_msg": ffmpeg_msg,
        "disk_free_gb": free_gb,
        "disk_total_gb": total_gb,
    }


def _render_settings() -> None:
    _render_header(
        "Settings",
        "Configure local pipeline defaults and inspect system health. Existing jobs keep their saved snapshots.",
    )

    try:
        current = load_settings(DEFAULT_SETTINGS_PATH)
        settings_load_err = None
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        current = PipelineConfig()
        settings_load_err = str(exc)

    if settings_load_err:
        st.warning(f"Could not load saved settings ({settings_load_err}); showing defaults.")

    st.subheader("System Health")
    health = _collect_system_health(current.outputs_root)
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Ollama", "Online" if health["ollama_ok"] else "Offline", health["ollama_msg"])
    h2.metric("ComfyUI", "Online" if health["comfy_ok"] else "Offline", health["comfy_msg"])
    h3.metric(
        "FFmpeg / NVENC",
        "NVENC" if health["nvenc_ok"] else ("CPU Only" if health["ffmpeg_ok"] else "Missing"),
        health["ffmpeg_msg"],
    )
    h4.metric("Disk Space", f"{health['disk_free_gb']} GB free", f"of {health['disk_total_gb']} GB")

    st.divider()
    tab_llm, tab_gemini, tab_img, tab_vid, tab_aud = st.tabs(
        ["LLM & TTS", "Gemini", "Image Generation", "Video & Captions", "Audio Mix"]
    )

    with tab_llm:
        llm_col, tts_col = st.columns(2)
        with llm_col:
            model_options = list(
                dict.fromkeys(
                    [current.ollama_model]
                    + (health["ollama_models"] or list(AVAILABLE_MODELS))
                )
            )
            selected_model = st.selectbox(
                "Ollama Model",
                model_options,
                index=model_options.index(current.ollama_model),
            )

        with tts_col:
            voice_options = list(dict.fromkeys([current.tts_voice] + list(KOKORO_VOICES)))
            selected_voice = st.selectbox(
                "Kokoro Voice",
                voice_options,
                index=voice_options.index(current.tts_voice),
            )
            selected_speed = float(
                st.slider(
                    "Narration Speed",
                    min_value=0.5,
                    max_value=2.0,
                    value=float(current.tts_speed),
                    step=0.05,
                )
            )
            preview_text = st.text_input(
                "TTS Preview Text",
                value="Gravity bends light around massive stars.",
                key="settings_tts_preview_text",
            )
            if st.button("Preview Voice", key="settings_tts_preview_btn"):
                if not preview_text.strip():
                    st.warning("Enter preview text first.")
                else:
                    preview_path = current.outputs_root / "config" / "tts_preview.wav"
                    try:
                        with st.spinner("Synthesizing Kokoro preview..."):
                            engine = KokoroTTS(voice=selected_voice, speed=selected_speed)
                            try:
                                engine.synthesize(preview_text.strip(), preview_path)
                            finally:
                                engine.release()
                        st.audio(str(preview_path))
                    except (TTSError, OSError, RuntimeError) as exc:
                        st.error(f"TTS preview failed: {exc}")

    with tab_gemini:
        key_ok, key_msg = _check_gemini_api_key_status()
        if key_ok:
            st.success(f"Gemini API Key: {key_msg}")
        else:
            st.warning(f"Gemini API Key: {key_msg}")

        g1, g2, g3 = st.columns(3)
        selected_pipeline_mode = g1.selectbox(
            "Default Pipeline Mode",
            SUPPORTED_PIPELINE_MODES,
            index=SUPPORTED_PIPELINE_MODES.index(current.pipeline_mode)
            if current.pipeline_mode in SUPPORTED_PIPELINE_MODES
            else 0,
            key="settings_pipeline_mode",
        )
        tz_options = list(
            dict.fromkeys(
                [current.gemini_quota_reset_timezone, "UTC", "America/Los_Angeles", "Asia/Kolkata", "Europe/London"]
            )
        )
        selected_reset_tz = g2.selectbox(
            "Quota Reset Timezone",
            tz_options,
            index=tz_options.index(current.gemini_quota_reset_timezone),
            key="settings_gemini_reset_tz",
        )
        usage_db_input = g3.text_input(
            "Usage DB Path (optional)",
            value=str(current.gemini_usage_db_path or ""),
            placeholder="outputs/database/gemini_usage.db",
            key="settings_gemini_db_path",
        )

        st.caption(
            "Per-model local quota limits (0 = disabled). These track local requests only, not Google project-wide quota."
        )
        gemini_models = list(
            dict.fromkeys([GEMINI_DEFAULT_MODEL, GEMINI_SECONDARY_MODEL, *current.gemini_model_limits.keys()])
        )
        raw_gemini_limits: dict[str, dict[str, int]] = {}
        for g_model in gemini_models:
            existing_lim = current.gemini_model_limits.get(g_model, {})
            mc1, mc2, mc3, mc4 = st.columns([2, 1, 1, 1])
            mc1.markdown(f"**`{g_model}`**")
            raw_gemini_limits[g_model] = {
                "rpm": int(
                    mc2.number_input(
                        "RPM",
                        min_value=0,
                        value=int(existing_lim.get("rpm") or 0),
                        step=1,
                        key=f"gem_rpm_{g_model}",
                    )
                ),
                "rpd": int(
                    mc3.number_input(
                        "RPD",
                        min_value=0,
                        value=int(existing_lim.get("rpd") or 0),
                        step=10,
                        key=f"gem_rpd_{g_model}",
                    )
                ),
                "tpm": int(
                    mc4.number_input(
                        "TPM",
                        min_value=0,
                        value=int(existing_lim.get("tpm") or 0),
                        step=1000,
                        key=f"gem_tpm_{g_model}",
                    )
                ),
            }

    with tab_img:
        st.caption("4GB VRAM safe limits enforced for Stable Diffusion 1.5.")
        ckpt_options = list(
            dict.fromkeys([current.image_checkpoint] + health["comfy_checkpoints"])
        )
        i1, i2, i3 = st.columns(3)
        selected_ckpt = i1.selectbox(
            "Checkpoint",
            ckpt_options,
            index=ckpt_options.index(current.image_checkpoint),
        )
        img_w = int(
            i2.number_input(
                "Image Width (256-768, multiple of 8)",
                min_value=256,
                max_value=768,
                value=int(current.image_width),
                step=8,
            )
        )
        img_h = int(
            i3.number_input(
                "Image Height (256-1024, multiple of 8)",
                min_value=256,
                max_value=1024,
                value=int(current.image_height),
                step=8,
            )
        )

        i4, i5, i6, i7 = st.columns(4)
        img_steps = int(
            i4.number_input(
                "Steps",
                min_value=1,
                max_value=50,
                value=int(current.image_steps),
                step=1,
            )
        )
        img_cfg = float(
            i5.number_input(
                "CFG Scale",
                min_value=1.0,
                max_value=20.0,
                value=float(current.image_cfg),
                step=0.5,
            )
        )
        img_sampler = i6.selectbox(
            "Sampler",
            SUPPORTED_SAMPLERS,
            index=SUPPORTED_SAMPLERS.index(current.image_sampler)
            if current.image_sampler in SUPPORTED_SAMPLERS
            else 0,
        )
        img_scheduler = i7.selectbox(
            "Scheduler",
            SUPPORTED_SCHEDULERS,
            index=SUPPORTED_SCHEDULERS.index(current.image_scheduler)
            if current.image_scheduler in SUPPORTED_SCHEDULERS
            else 0,
        )

    with tab_vid:
        v1, v2, v3, v4 = st.columns(4)
        vid_w = int(v1.number_input("Video Width", min_value=360, max_value=2160, value=int(current.video_width), step=2))
        vid_h = int(v2.number_input("Video Height", min_value=360, max_value=2160, value=int(current.video_height), step=2))
        vid_fps = int(
            v3.selectbox(
                "FPS",
                (24, 30, 60),
                index=(24, 30, 60).index(current.video_fps)
                if current.video_fps in (24, 30, 60)
                else 1,
            )
        )
        vid_encoder = v4.selectbox(
            "Encoder Preference",
            SUPPORTED_VIDEO_ENCODERS,
            index=SUPPORTED_VIDEO_ENCODERS.index(current.video_encoder)
            if current.video_encoder in SUPPORTED_VIDEO_ENCODERS
            else 0,
        )

        v5, v6, v7 = st.columns(3)
        trans_name = v5.selectbox(
            "Transition",
            SUPPORTED_TRANSITIONS,
            index=SUPPORTED_TRANSITIONS.index(current.transition)
            if current.transition in SUPPORTED_TRANSITIONS
            else 0,
        )
        trans_dur = float(
            v6.slider(
                "Transition Duration (s)",
                min_value=0.0,
                max_value=2.0,
                value=float(current.transition_duration),
                step=0.05,
            )
        )
        enable_anim = v7.checkbox("Enable Motion Effects", value=bool(current.enable_animations))

        st.divider()
        c1, c2, c3, c4 = st.columns(4)
        enable_subs = c1.checkbox("Enable Captions", value=bool(current.enable_subtitles))
        kinetic_enabled = c2.checkbox(
            "Kinetic Pop & Keyword Emphasis",
            value=bool(current.caption_style.enable_pop_animation),
        )
        cap_font = c3.text_input("Font Name", value=str(current.caption_style.font_name))
        cap_size = int(
            c4.slider(
                "Font Size (px)",
                min_value=24,
                max_value=140,
                value=int(current.caption_style.font_size),
                step=2,
            )
        )

        cc1, cc2, cc3, cc4 = st.columns(4)
        primary_hex = cc1.color_picker(
            "Primary Text Color", value=_ass_to_hex(current.caption_style.primary_color, "#FFFFFF")
        )
        highlight_hex = cc2.color_picker(
            "Active Word Color", value=_ass_to_hex(current.caption_style.highlight_color, "#FFFF00")
        )
        keyword_hex = cc3.color_picker(
            "Keyword Color", value=_ass_to_hex(current.caption_style.keyword_color, "#FFFF7F")
        )
        outline_hex = cc4.color_picker(
            "Outline Color", value=_ass_to_hex(current.caption_style.outline_color, "#000000")
        )

    with tab_aud:
        a1, a2, a3, a4 = st.columns(4)
        music_vol = float(
            a1.slider(
                "Music Volume",
                min_value=0.0,
                max_value=1.0,
                value=float(current.audio_mix_config.music_volume),
                step=0.02,
            )
        )
        duck_ratio = float(
            a2.slider(
                "Sidechain Duck Ratio",
                min_value=1.0,
                max_value=20.0,
                value=float(current.audio_mix_config.duck_ratio),
                step=0.5,
            )
        )
        enable_sfx = a3.checkbox("Enable Sound Effects", value=bool(current.enable_sfx))
        a4.metric("Narration Volume", "1.0 (Fixed)", f"{current.audio_mix_config.target_lufs} LUFS norm")

    st.divider()
    save_col, reset_col = st.columns(2)
    with save_col:
        if st.button("Save Settings", type="primary", use_container_width=True):
            try:
                updated_caption = replace(
                    current.caption_style,
                    font_name=cap_font.strip() or "Arial",
                    font_size=cap_size,
                    primary_color=_hex_to_ass(primary_hex),
                    highlight_color=_hex_to_ass(highlight_hex),
                    keyword_color=_hex_to_ass(keyword_hex),
                    outline_color=_hex_to_ass(outline_hex),
                    enable_pop_animation=kinetic_enabled,
                    emphasize_keywords=kinetic_enabled,
                )
                updated_mix = replace(
                    current.audio_mix_config,
                    music_volume=music_vol,
                    duck_ratio=duck_ratio,
                )
                new_cfg = replace(
                    current,
                    ollama_model=selected_model,
                    tts_voice=selected_voice,
                    tts_speed=selected_speed,
                    image_checkpoint=selected_ckpt,
                    image_width=img_w,
                    image_height=img_h,
                    image_steps=img_steps,
                    image_cfg=img_cfg,
                    image_sampler=img_sampler,
                    image_scheduler=img_scheduler,
                    video_width=vid_w,
                    video_height=vid_h,
                    video_fps=vid_fps,
                    video_encoder=vid_encoder,
                    transition=trans_name,
                    transition_duration=trans_dur,
                    enable_animations=enable_anim,
                    enable_subtitles=enable_subs,
                    caption_style=updated_caption,
                    audio_mix_config=updated_mix,
                    enable_sfx=enable_sfx,
                    pipeline_mode=selected_pipeline_mode,
                    gemini_usage_db_path=(Path(usage_db_input.strip()) if usage_db_input.strip() else None),
                    gemini_model_limits=_build_gemini_model_limits(raw_gemini_limits),
                    gemini_quota_reset_timezone=selected_reset_tz,
                )
                saved_path = save_settings(new_cfg, DEFAULT_SETTINGS_PATH)
                st.success(f"Settings saved atomically to `{saved_path}`.")
            except (ValueError, OSError) as exc:
                st.error(f"Invalid settings: {exc}")

    with reset_col:
        confirm_reset = st.checkbox(
            "Confirm resetting all settings to defaults",
            key="settings_confirm_reset",
        )
        if st.button(
            "Reset to Defaults",
            disabled=not confirm_reset,
            use_container_width=True,
        ):
            reset_settings(DEFAULT_SETTINGS_PATH)
            st.success("Settings reset to defaults.")
            st.rerun()


def _check_gemini_api_key_status() -> tuple[bool, str]:
    """Check Gemini API key availability without ever returning or logging the secret."""
    try:
        load_gemini_api_key()
        return True, "Available (credentials/gemini_api_key.txt or GEMINI_API_KEY)"
    except GeminiAuthError:
        return False, "Not configured (set GEMINI_API_KEY or credentials/gemini_api_key.txt)"


def _build_gemini_model_limits(
    raw_limits: Mapping[str, Mapping[str, int | None]],
) -> dict[str, dict[str, int | None]]:
    """Convert UI 0-or-positive limits into PipelineConfig.gemini_model_limits (0 -> None/omitted)."""
    cleaned: dict[str, dict[str, int | None]] = {}
    for model_name, limits in raw_limits.items():
        rpm = int(limits["rpm"]) if limits.get("rpm") and int(limits["rpm"]) > 0 else None
        rpd = int(limits["rpd"]) if limits.get("rpd") and int(limits["rpd"]) > 0 else None
        tpm = int(limits["tpm"]) if limits.get("tpm") and int(limits["tpm"]) > 0 else None
        if rpm is not None or rpd is not None or tpm is not None:
            cleaned[str(model_name)] = {"rpm": rpm, "rpd": rpd, "tpm": tpm}
    return cleaned


def _load_gemini_usage_snapshot(
    config: PipelineConfig,
) -> tuple[dict[str, Any] | None, str | None]:
    """Load rolling 60s and daily usage summary gracefully when DB is missing or empty."""
    db_path = config.gemini_usage_db_path or (config.outputs_root / "database" / "gemini_usage.db")
    if not db_path.exists():
        return None, None
    try:
        model_limits = {
            m: GeminiQuotaLimits(rpm=lim.get("rpm"), rpd=lim.get("rpd"), tpm=lim.get("tpm"))
            for m, lim in config.gemini_model_limits.items()
        }
        store = GeminiUsageStore(
            db_path=db_path,
            model_limits=model_limits,
            reset_tz=ZoneInfo(config.gemini_quota_reset_timezone),
        )
        return store.get_usage_summary(), None
    except (GeminiUsageError, sqlite3.Error, OSError, ValueError) as exc:
        return None, str(exc)


def _compute_remaining_quota(
    summary: Mapping[str, Any] | None,
    model_limits: Mapping[str, Mapping[str, int | None]],
) -> list[dict[str, Any]]:
    """Compute remaining locally tracked RPM/RPD/TPM quota per configured model."""
    rolling_models = ((summary or {}).get("rolling_60s") or {}).get("by_model") or {}
    daily_models = ((summary or {}).get("daily") or {}).get("by_model") or {}
    rows: list[dict[str, Any]] = []
    for model_name, limits in model_limits.items():
        r_bucket = rolling_models.get(model_name, {})
        d_bucket = daily_models.get(model_name, {})
        rpm_lim = limits.get("rpm")
        rpd_lim = limits.get("rpd")
        tpm_lim = limits.get("tpm")
        rpm_used = int(r_bucket.get("requests", 0))
        rpd_used = int(d_bucket.get("requests", 0))
        tpm_used = int(r_bucket.get("effective_tokens", r_bucket.get("total_tokens", 0)))
        rows.append(
            {
                "model": model_name,
                "rpm_limit": rpm_lim,
                "rpm_used": rpm_used,
                "rpm_remaining": max(0, rpm_lim - rpm_used) if rpm_lim is not None else None,
                "rpd_limit": rpd_lim,
                "rpd_used": rpd_used,
                "rpd_remaining": max(0, rpd_lim - rpd_used) if rpd_lim is not None else None,
                "tpm_limit": tpm_lim,
                "tpm_used": tpm_used,
                "tpm_remaining": max(0, tpm_lim - tpm_used) if tpm_lim is not None else None,
                "blocked_local": int(d_bucket.get("blocked_local", 0)),
            }
        )
    return rows


def _render_gemini_usage() -> None:
    _render_header(
        "Gemini Usage",
        "Monitor locally tracked Gemini API requests, token consumption, and configured quota limits.",
    )
    st.info(
        "Note: Metrics below reflect only requests tracked locally in this workspace's SQLite usage "
        "database (`gemini_usage.db`), not Google's actual project-wide API quota."
    )

    try:
        cfg = load_settings(DEFAULT_SETTINGS_PATH)
    except (OSError, ValueError, json.JSONDecodeError):
        cfg = PipelineConfig()

    summary, err = _load_gemini_usage_snapshot(cfg)
    if err:
        st.error(f"Unable to read Gemini usage database: {err}")
        return
    if summary is None:
        st.info("No local Gemini usage database found yet. Run an intelligent research job to start tracking.")
        return

    daily = summary.get("daily") or {}
    rolling = summary.get("rolling_60s") or {}
    st.caption(
        f"Quota Date: `{summary.get('quota_date', '')}` · Reset Timezone: `{summary.get('reset_timezone', 'UTC')}`"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Daily Requests", int(daily.get("requests", 0)))
    c2.metric("Rolling 60s Requests", int(rolling.get("requests", 0)))
    c3.metric("Blocked Locally (Daily)", int(daily.get("blocked_local", 0)))
    c4.metric("Unknown Token Requests", int(daily.get("unknown_token_requests", 0)))

    t1, t2, t3, t4, t5 = st.columns(5)
    t1.metric("Prompt Tokens", int(daily.get("prompt_tokens", 0)))
    t2.metric("Completion Tokens", int(daily.get("completion_tokens", 0)))
    t3.metric("Thinking Tokens", int(daily.get("thinking_tokens", 0)))
    t4.metric("Confirmed Total Tokens", int(daily.get("total_tokens", 0)))
    t5.metric("Estimated Tokens", int(daily.get("estimated_tokens", 0)))

    if int(daily.get("requests", 0)) == 0 and int(daily.get("blocked_local", 0)) == 0:
        st.info("No Gemini API attempts recorded for today.")

    st.subheader("Daily Usage by Model")
    by_model = daily.get("by_model") or {}
    if by_model:
        st.dataframe(
            [{"model": k, **v} for k, v in by_model.items()],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No per-model usage recorded today.")

    st.subheader("Daily Usage by Feature")
    by_feature = daily.get("by_feature") or {}
    if by_feature:
        st.dataframe(
            [{"feature": k, **v} for k, v in by_feature.items()],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No per-feature usage recorded today.")

    st.subheader("Configured Local Quota Limits & Remaining")
    quota_rows = _compute_remaining_quota(summary, cfg.gemini_model_limits)
    if quota_rows:
        st.dataframe(quota_rows, use_container_width=True, hide_index=True)
    else:
        st.caption("Local quota enforcement is currently disabled (no RPM/RPD/TPM limits configured).")


def _load_youtube_upload_record(job_dir: Path) -> dict[str, Any] | None:
    path = job_dir / "youtube_upload.json"
    if not path.exists():
        return None
    return _load_script_preview(str(path))


def _load_youtube_metadata_file(job_dir: Path) -> dict[str, Any] | None:
    path = job_dir / "youtube_metadata.json"
    if not path.exists():
        return None
    return _load_script_preview(str(path))


def _save_youtube_metadata_atomic(
    job_dir: Path,
    metadata: YouTubeMetadata,
    *,
    synthetic_content: bool = False,
) -> Path:
    path = job_dir / "youtube_metadata.json"
    payload = {
        **metadata.to_dict(),
        "synthetic_content": bool(synthetic_content),
        "updated_at": utc_now_iso(),
    }
    _atomic_write_json(path, payload)
    return path


def _ensure_attributions_and_hashtags(
    description: str,
    *,
    hashtags: list[str] | tuple[str, ...],
    attributions: list[dict[str, Any]],
) -> str:
    """Ensure required asset attributions and hashtags are preserved in description."""
    base = description.strip()
    if not base:
        return base

    sections = [base]
    missing_attrs = [
        item
        for item in attributions
        if isinstance(item, dict)
        and any(
            val
            and val.lower() not in base.lower()
            for val in (
                str(item.get("attribution") or item.get("credit") or "").strip(),
                str(item.get("license") or "").strip(),
            )
        )
    ]
    if missing_attrs:
        attr_block = _format_attributions_block(missing_attrs)
        if attr_block:
            sections.append(attr_block)

    norm_hashtags = ["#Shorts"] + [
        h if h.startswith("#") else f"#{h}"
        for h in hashtags
        if h.strip() and h.lstrip("#").strip().lower() != "shorts"
    ]
    missing_tags = [
        h for h in norm_hashtags if h.lower() not in base.lower()
    ]
    if missing_tags:
        sections.append(" ".join(dict.fromkeys(missing_tags)))

    return "\n\n".join(s for s in sections if s)


def _sync_youtube_metadata_widget_state(
    session_state: Any,
    job_id: str,
    metadata: YouTubeMetadata,
) -> None:
    """Populate YouTube metadata editor widget keys in session_state for a specific job."""
    session_state[f"yt_title_{job_id}"] = metadata.title
    session_state[f"yt_desc_{job_id}"] = metadata.description
    session_state[f"yt_tags_{job_id}"] = ", ".join(metadata.tags)
    session_state[f"yt_hashtags_{job_id}"] = " ".join(metadata.hashtags)


def _compute_upload_approval_binding(
    *,
    file_sha256: str,
    metadata: YouTubeMetadata,
    synthetic_content: bool,
    made_for_kids: bool | None,
) -> str:
    return _sha256_json(
        {
            "file_sha256": file_sha256,
            "metadata": metadata.to_dict(),
            "synthetic_content": bool(synthetic_content),
            "made_for_kids": made_for_kids,
        }
    )


def _list_publishable_jobs(store: JobStore) -> tuple[list[dict[str, Any]], str | None]:
    jobs, db_error = _load_jobs(store, status_filter="approved")
    if db_error:
        return [], db_error

    publishable: list[dict[str, Any]] = []
    for job in jobs:
        if not _is_job_video_ready(job):
            continue
        state_path = Path(str(job.get("state_path") or ""))
        if not state_path.exists():
            continue
        try:
            state = load_state(state_path)
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            continue
        if (
            state.status != "approved"
            or (state.video_review or {}).get("status") != "approved"
            or state.stages.get("video", {}).get("status") != "completed"
            or state.stages.get("audio_mix", {}).get("status") != "completed"
        ):
            continue
        upload_rec = _load_youtube_upload_record(state_path.parent) or {}
        enriched = dict(job)
        enriched["upload_status"] = str(upload_rec.get("status") or "")
        enriched["youtube_video_id"] = str(upload_rec.get("video_id") or "")
        publishable.append(enriched)
    return publishable, None


def _connect_youtube_channel(
    *,
    force_reauth: bool = False,
    client: YouTubeClient | None = None,
) -> tuple[ChannelInfo | None, str | None]:
    try:
        yt_client = client or YouTubeClient(force_reauth=force_reauth)
        channel = yt_client.verify_channel()
        return channel, None
    except (YouTubeChannelMismatchError, YouTubeAuthError) as exc:
        return None, str(exc)
    except (OSError, RuntimeError, ValueError) as exc:
        return None, f"Unexpected authentication error: {exc}"


def _list_upload_history_records(
    pipeline_dir: Path = DEFAULT_PIPELINE_DIR,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not pipeline_dir.exists():
        return records

    for rec_path in sorted(pipeline_dir.rglob("youtube_upload.json")):
        rec = _load_script_preview(str(rec_path))
        if not isinstance(rec, dict):
            continue
        job_dir = rec_path.parent
        state_path = job_dir / "pipeline_state.json"
        topic = ""
        if state_path.exists():
            try:
                topic = load_state(state_path).topic
            except (OSError, json.JSONDecodeError, KeyError, ValueError):
                pass
        video_id = str(rec.get("video_id") or "")
        timestamp = str(
            rec.get("uploaded_at")
            or rec.get("reconciled_at")
            or rec.get("updated_at")
            or rec.get("started_at")
            or ""
        )
        records.append(
            {
                "job_id": str(rec.get("job_id") or job_dir.name),
                "title": str(rec.get("title") or topic or job_dir.name),
                "status": str(rec.get("status") or "unknown"),
                "video_id": video_id,
                "uploaded_at": timestamp,
                "privacy_status": str(
                    rec.get("remote_privacy_status") or rec.get("privacy_status") or "private"
                ),
                "studio_url": f"https://studio.youtube.com/video/{video_id}/edit" if video_id else "",
                "error": str(rec.get("error") or ""),
                "state_path": str(state_path),
                "remote_upload_status": str(rec.get("remote_upload_status") or ""),
                "last_verified_at": str(rec.get("last_verified_at") or ""),
                "reconciled": bool(rec.get("reconciled", False)),
            }
        )
    records.sort(key=lambda r: r["uploaded_at"], reverse=True)
    return records


def _render_upload_history_section(store: JobStore) -> None:
    st.divider()
    st.subheader("6. Upload History & Reconciliation")
    pipeline_dir = store.db_path.parent.parent / "pipeline"
    if not pipeline_dir.exists():
        pipeline_dir = DEFAULT_PIPELINE_DIR

    history = _list_upload_history_records(pipeline_dir)
    if not history:
        st.info("No YouTube upload records found yet.")
        return

    table_rows = [
        {
            "Title": r["title"],
            "Status": _format_status(r["status"]),
            "Video ID": r["video_id"] or "—",
            "Timestamp": r["uploaded_at"] or "—",
            "Visibility": r["privacy_status"],
            "Studio Link": r["studio_url"] or "—",
        }
        for r in history
    ]
    st.dataframe(
        table_rows,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Studio Link": st.column_config.LinkColumn("YouTube Studio"),
        },
    )

    for rec in history:
        jid = rec["job_id"]
        st_path = Path(rec["state_path"])
        label = f"{rec['title']} ({jid}) — {rec['status']}"
        with st.expander(label, expanded=(rec["status"] in ("uncertain", "in_progress"))):
            c1, c2, c3 = st.columns(3)
            c1.markdown(
                f"**Status**<br/>{_status_badge_html(rec['status'])}",
                unsafe_allow_html=True,
            )
            c2.metric("Video ID", rec["video_id"] or "—")
            c3.metric("Visibility", rec["privacy_status"])

            if rec["studio_url"]:
                st.markdown(f"[Open in YouTube Studio]({rec['studio_url']})")
            if rec["last_verified_at"]:
                st.caption(
                    f"Last verified: {rec['last_verified_at']} (remote status: {rec['remote_upload_status'] or 'unknown'})"
                )
            if rec["error"]:
                st.error(rec["error"])

            if rec["video_id"]:
                if st.button("Verify Upload", key=f"yt_verify_{jid}"):
                    try:
                        info = YouTubeUploader().verify_uploaded_video(st_path)
                        st.success(
                            f"Verified `{info.video_id}`: title={info.title!r}, "
                            f"visibility={info.privacy_status}, uploadStatus={info.upload_status}"
                        )
                        st.rerun()
                    except (YouTubeAuthError, YouTubeChannelMismatchError, YouTubeUploadError, OSError) as exc:
                        st.error(f"Verification failed: {exc}")

            if rec["status"] in ("uncertain", "in_progress"):
                st.warning(
                    "This upload has an uncertain outcome. Automatic retry is blocked. "
                    "Inspect the video in YouTube Studio, enter its Video ID below, verify ownership/metadata, "
                    "and explicitly confirm before reconciling."
                )
                manual_vid = st.text_input(
                    "YouTube Video ID",
                    value=rec["video_id"],
                    key=f"yt_rec_vid_{jid}",
                ).strip()

                if st.button("Inspect Video via YouTube API", key=f"yt_rec_inspect_{jid}"):
                    if not manual_vid:
                        st.warning("Enter a YouTube Video ID first.")
                    else:
                        try:
                            inspected = YouTubeClient().get_video_status(manual_vid)
                            st.session_state[f"yt_rec_preview_{jid}"] = {
                                "video_id": inspected.video_id,
                                "channel_id": inspected.channel_id,
                                "title": inspected.title,
                                "privacy_status": inspected.privacy_status,
                                "upload_status": inspected.upload_status,
                            }
                        except (YouTubeAuthError, YouTubeChannelMismatchError, OSError) as exc:
                            st.session_state.pop(f"yt_rec_preview_{jid}", None)
                            st.error(f"YouTube API inspection failed: {exc}")

                preview = st.session_state.get(f"yt_rec_preview_{jid}")
                if isinstance(preview, dict):
                    st.info(
                        f"YouTube API result — Channel: `{preview['channel_id']}` · "
                        f"Title: {preview['title']!r} · Visibility: `{preview['privacy_status']}` · "
                        f"Status: `{preview['upload_status']}`"
                    )

                human_confirm = st.checkbox(
                    "I manually verified in YouTube Studio that this Video ID matches this exact video file "
                    "(matching metadata alone is not proof).",
                    key=f"yt_rec_confirm_{jid}",
                )
                if st.button(
                    "Reconcile Uncertain Upload",
                    disabled=not (manual_vid and human_confirm),
                    key=f"yt_rec_btn_{jid}",
                ):
                    try:
                        res = YouTubeUploader().reconcile_uncertain_upload(
                            st_path,
                            video_id=manual_vid,
                            human_confirmed=human_confirm,
                        )
                        st.success(f"Reconciled upload as `{res.video_id}` ({res.privacy_status}).")
                        st.rerun()
                    except (YouTubeAuthError, YouTubeChannelMismatchError, YouTubeUploadError, OSError) as exc:
                        st.error(f"Reconciliation failed: {exc}")


def _generate_job_youtube_metadata(
    state: Any,
    state_path: Path,
    *,
    attributions: list[dict[str, Any]],
    gemini_client: GeminiClient | None = None,
    ollama_client: OllamaClient | None = None,
) -> tuple[YouTubeMetadata, PipelineConfig]:
    """Generate YouTube metadata for a legacy or intelligent job using its saved config snapshot."""
    job_cfg = _resolve_job_config(state_path)
    if getattr(state, "pipeline_mode", "legacy") == "intelligent":
        if not has_valid_evidence_approval(state):
            raise YouTubeMetadataError(
                f"Cannot generate metadata for intelligent job '{state.job_id}': "
                "valid human evidence approval is required."
            )
        if not str(state.script_path or "").strip() or not Path(str(state.script_path)).exists():
            raise YouTubeMetadataError(
                f"Approved script file not found for job '{state.job_id}'."
            )
        if gemini_client is None:
            usage_db = job_cfg.gemini_usage_db_path or (
                job_cfg.outputs_root / "database" / "gemini_usage.db"
            )
            model_limits = {
                m: GeminiQuotaLimits(rpm=lim.get("rpm"), rpd=lim.get("rpd"), tpm=lim.get("tpm"))
                for m, lim in job_cfg.gemini_model_limits.items()
            }
            usage_store = GeminiUsageStore(
                db_path=usage_db,
                model_limits=model_limits,
                reset_tz=ZoneInfo(job_cfg.gemini_quota_reset_timezone),
            )
            gemini_client = GeminiClient(
                usage_tracker=usage_store,
                feature="youtube_metadata",
                job_id=state.job_id,
            )
        meta = generate_youtube_metadata(
            state.script_path,
            attributions=attributions,
            ollama_client=ollama_client,
            model=job_cfg.ollama_model,
            gemini_client=gemini_client,
        )
        return meta, job_cfg

    meta = generate_youtube_metadata(
        state.script_path,
        attributions=attributions,
        ollama_client=ollama_client,
        model=job_cfg.ollama_model,
    )
    return meta, job_cfg


def _render_youtube_publishing(store: JobStore) -> None:
    _render_header(
        "YouTube Publishing",
        "Verify channel identity, edit metadata, confirm disclosures, and upload as private Shorts.",
    )

    # 1. Channel Connection
    st.subheader("1. Channel Connection")
    channel_info = st.session_state.get("yt_channel_info")
    conn_col1, conn_col2, conn_col3 = st.columns([2, 1, 1])

    with conn_col1:
        if isinstance(channel_info, ChannelInfo):
            st.markdown(
                f"{_status_badge_html('approved')} &nbsp; "
                f"**{html.escape(channel_info.title or 'Verified Channel')}** "
                f"(`{html.escape(channel_info.channel_id)}`)",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"{_status_badge_html('pending_video_review')} &nbsp; **Not connected**",
                unsafe_allow_html=True,
            )

    with conn_col2:
        connect_label = "Verify Connection" if isinstance(channel_info, ChannelInfo) else "Connect"
        if st.button(connect_label, use_container_width=True, key="yt_connect_btn"):
            with st.spinner("Verifying YouTube Desktop OAuth connection..."):
                info, err = _connect_youtube_channel(force_reauth=False)
            if err:
                st.session_state.pop("yt_channel_info", None)
                st.error(f"Channel verification failed: {err}")
            elif info:
                st.session_state["yt_channel_info"] = info
                st.success(f"Connected to {info.title} ({info.channel_id}).")
                st.rerun()

    with conn_col3:
        if st.button("Reauthenticate", use_container_width=True, key="yt_reauth_btn"):
            with st.spinner("Starting localhost Desktop OAuth flow..."):
                info, err = _connect_youtube_channel(force_reauth=True)
            if err:
                st.session_state.pop("yt_channel_info", None)
                st.error(f"Reauthentication failed: {err}")
            elif info:
                st.session_state["yt_channel_info"] = info
                st.success(f"Reauthenticated as {info.title} ({info.channel_id}).")
                st.rerun()

    st.divider()

    # 2. Video Selection
    st.subheader("2. Video Selection")
    jobs, db_error = _list_publishable_jobs(store)
    if db_error:
        st.error(f"Could not load approved jobs: {db_error}")
        _render_upload_history_section(store)
        return

    if not jobs:
        st.info("No approved jobs with completed final videos are ready for publishing.")
        _render_upload_history_section(store)
        return

    job_map = {str(job["job_id"]): job for job in jobs}
    selected_job_id = st.selectbox(
        "Select approved job",
        list(job_map.keys()),
        format_func=lambda jid: f"{job_map[jid].get('topic', 'Untitled')} ({jid})",
        key="yt_selected_job_id",
    )
    selected_job = job_map[selected_job_id]
    state_path = Path(str(selected_job.get("state_path") or ""))
    state = load_state(state_path)
    job_dir = state_path.parent
    final_video_path = Path(str(state.final_video_path or ""))
    video_meta, video_err = _probe_video_metadata(final_video_path)
    upload_record = _load_youtube_upload_record(job_dir)
    upload_status = str((upload_record or {}).get("status") or "")

    file_sha256 = _sha256_file(final_video_path) if video_meta is not None else ""
    v_col1, v_col2 = st.columns([1, 2], gap="large")
    with v_col1:
        if video_meta is not None:
            st.markdown('<div class="ss-video-frame">', unsafe_allow_html=True)
            st.video(str(final_video_path))
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.error(video_err or "Final video file unavailable.")
    with v_col2:
        if video_meta is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric("Duration", f"{video_meta['duration']:.2f}s")
            m2.metric("Resolution", f"{video_meta['width']}x{video_meta['height']}")
            m3.metric("File Size", f"{video_meta['file_size_mb']:.2f} MB")
            st.caption(
                f"FPS: {video_meta['fps']} · Codecs: {video_meta['video_codec']}/{video_meta['audio_codec']} · "
                f"SHA-256: `{file_sha256[:16]}...`"
            )

        if upload_status == "completed" and upload_record:
            vid = str(upload_record.get("video_id") or "")
            studio_url = f"https://studio.youtube.com/video/{vid}/edit"
            st.success(f"Already uploaded as private video `{vid}`.")
            st.markdown(f"[Open in YouTube Studio]({studio_url})")
        elif upload_status in ("uncertain", "in_progress"):
            st.error(
                f"Upload blocked: prior upload state is `{upload_status}`. "
                "Reconcile manually in YouTube Studio before attempting any upload."
            )

    st.divider()

    # 3. Metadata Editor
    st.subheader("3. Metadata Editor")
    img_manifest_raw = str(state.stages.get("images", {}).get("output_path") or "")
    attributions = _collect_external_attributions(
        state, Path(img_manifest_raw) if img_manifest_raw else None
    )
    job_cfg = _resolve_job_config(state_path)
    saved_meta_raw = _load_youtube_metadata_file(job_dir) or {}
    is_intelligent = getattr(state, "pipeline_mode", "legacy") == "intelligent"
    gen_btn_label = (
        "Generate Metadata with Gemini" if is_intelligent else "Generate Metadata with Ollama"
    )

    if st.button(
        gen_btn_label,
        disabled=(upload_status in ("completed", "uncertain", "in_progress")),
        key=f"yt_gen_meta_{selected_job_id}",
    ):
        try:
            spinner_msg = (
                "Generating metadata with Gemini (Ollama fallback enabled)..."
                if is_intelligent
                else f"Generating metadata using `{job_cfg.ollama_model}`..."
            )
            with st.spinner(spinner_msg):
                generated, _ = _generate_job_youtube_metadata(
                    state,
                    state_path,
                    attributions=attributions,
                )
            _save_youtube_metadata_atomic(
                job_dir,
                generated,
                synthetic_content=bool(saved_meta_raw.get("synthetic_content", True)),
            )
            _sync_youtube_metadata_widget_state(
                st.session_state, selected_job_id, generated
            )
            st.session_state.pop(f"yt_upload_binding_{selected_job_id}", None)
            if generated.used_fallback:
                st.session_state[f"yt_meta_notice_{selected_job_id}"] = (
                    "warning",
                    f"Primary engine fell back to `{generated.engine}` ({generated.fallback_reason or 'fallback used'}).",
                )
            else:
                st.session_state[f"yt_meta_notice_{selected_job_id}"] = (
                    "success",
                    f"Generated YouTube metadata using `{generated.engine or 'llm'}` (`{generated.model or job_cfg.ollama_model}`).",
                )
            st.rerun()
        except (YouTubeMetadataError, OSError) as exc:
            st.error(f"Metadata generation failed: {exc}")

    gen_meta_info = saved_meta_raw.get("generation_metadata")
    if isinstance(gen_meta_info, dict) and gen_meta_info.get("engine"):
        tok_total = (gen_meta_info.get("token_usage") or {}).get("total_tokens", 0)
        fb_note = (
            f" · Fallback: `{gen_meta_info.get('fallback_reason', '')}`"
            if gen_meta_info.get("fallback_used")
            else ""
        )
        st.caption(
            f"Metadata Engine: `{gen_meta_info.get('engine')}` · "
            f"Model: `{gen_meta_info.get('model') or '—'}` · "
            f"Tokens: {tok_total} · "
            f"Duration: {float(gen_meta_info.get('duration_seconds') or 0.0):.2f}s{fb_note}"
        )

    meta_notice = st.session_state.pop(f"yt_meta_notice_{selected_job_id}", None)
    if isinstance(meta_notice, tuple) and len(meta_notice) == 2:
        level, msg = meta_notice
        if level == "warning":
            st.warning(msg)
        else:
            st.success(msg)

    default_title = str(saved_meta_raw.get("title") or state.topic or "")
    default_desc = str(saved_meta_raw.get("description") or "")
    default_tags = ", ".join(str(t) for t in (saved_meta_raw.get("tags") or []))
    default_hashtags = " ".join(str(h) for h in (saved_meta_raw.get("hashtags") or ["#Shorts"]))

    st.session_state.setdefault(f"yt_title_{selected_job_id}", default_title)
    st.session_state.setdefault(f"yt_desc_{selected_job_id}", default_desc)
    st.session_state.setdefault(f"yt_tags_{selected_job_id}", default_tags)
    st.session_state.setdefault(f"yt_hashtags_{selected_job_id}", default_hashtags)

    current_title_len = len(str(st.session_state.get(f"yt_title_{selected_job_id}") or "").strip())
    title_val = st.text_input(
        f"Title ({current_title_len}/{MAX_TITLE_LENGTH}, target <= {PREFERRED_TITLE_LENGTH})",
        key=f"yt_title_{selected_job_id}",
    )
    st.caption(f"Title length: {len(title_val.strip())}/{MAX_TITLE_LENGTH} characters")

    desc_val = st.text_area(
        "Description",
        height=180,
        key=f"yt_desc_{selected_job_id}",
    )
    st.caption(f"Description length: {len(desc_val.strip())}/{MAX_DESCRIPTION_LENGTH} characters")

    t_col, h_col = st.columns(2)
    tags_raw = t_col.text_input(
        "Tags (comma-separated)",
        key=f"yt_tags_{selected_job_id}",
    )
    parsed_tags = [t.strip() for t in tags_raw.split(",") if t.strip()]
    t_col.caption(f"Tags length: {sum(len(t) for t in parsed_tags)}/{MAX_TAGS_TOTAL_CHARS} characters")

    hashtags_raw = h_col.text_input(
        "Hashtags (space-separated, #Shorts enforced)",
        key=f"yt_hashtags_{selected_job_id}",
    )
    parsed_hashtags = [h.strip() for h in hashtags_raw.split() if h.strip()]

    if attributions:
        with st.expander("Preserved External Asset Attributions", expanded=False):
            st.dataframe(attributions, use_container_width=True, hide_index=True)

    validated_meta: YouTubeMetadata | None = None
    meta_validation_err: str | None = None
    try:
        enforced_desc = _ensure_attributions_and_hashtags(
            desc_val,
            hashtags=parsed_hashtags,
            attributions=attributions,
        )
        validated_meta = validate_youtube_metadata(
            title=title_val,
            description=enforced_desc,
            tags=parsed_tags,
            hashtags=parsed_hashtags,
            used_fallback=bool(saved_meta_raw.get("used_fallback", False)),
        )
    except YouTubeMetadataError as exc:
        meta_validation_err = str(exc)
        st.warning(f"Metadata validation: {meta_validation_err}")

    if st.button(
        "Save Metadata",
        disabled=(validated_meta is None),
        key=f"yt_save_meta_{selected_job_id}",
    ):
        assert validated_meta is not None
        _save_youtube_metadata_atomic(
            job_dir,
            validated_meta,
            synthetic_content=bool(saved_meta_raw.get("synthetic_content", True)),
        )
        st.session_state.pop(f"yt_upload_binding_{selected_job_id}", None)
        st.success("Metadata saved atomically. Re-confirm upload approval below.")
        st.rerun()

    st.divider()

    # 4. Upload Approval
    st.subheader("4. Upload Approval & Disclosures")
    st.text_input(
        "Visibility (fixed)",
        value="private",
        disabled=True,
        key=f"yt_vis_{selected_job_id}",
    )

    kids_choice = st.radio(
        "Audience (Made for Kids — required, no default)",
        ("No, it's not made for kids", "Yes, it's made for kids"),
        index=None,
        key=f"yt_kids_{selected_job_id}",
    )
    made_for_kids: bool | None = (
        None
        if kids_choice is None
        else (kids_choice == "Yes, it's made for kids")
    )

    synthetic_choice = st.radio(
        "Altered or Synthetic Media Disclosure",
        (
            "Yes, discloses AI-generated / synthetic visuals or narration",
            "No synthetic or altered media",
        ),
        index=0 if saved_meta_raw.get("synthetic_content", True) else 1,
        key=f"yt_synth_{selected_job_id}",
    )
    synthetic_content = synthetic_choice.startswith("Yes")

    c_sci = st.checkbox(
        "I confirm the scientific claims and hypothetical framing are accurate.",
        key=f"yt_c_sci_{selected_job_id}",
    )
    c_meta = st.checkbox(
        "I confirm the title, description, tags, and hashtags are accurate and non-misleading.",
        key=f"yt_c_meta_{selected_job_id}",
    )
    c_rights = st.checkbox(
        "I confirm all external asset attributions, licenses, and usage rights are included.",
        key=f"yt_c_rights_{selected_job_id}",
    )

    current_binding = (
        _compute_upload_approval_binding(
            file_sha256=file_sha256,
            metadata=validated_meta,
            synthetic_content=synthetic_content,
            made_for_kids=made_for_kids,
        )
        if validated_meta is not None and file_sha256 and made_for_kids is not None
        else ""
    )
    saved_binding = str(st.session_state.get(f"yt_upload_binding_{selected_job_id}") or "")
    binding_confirmed = bool(current_binding) and saved_binding == current_binding

    if st.button(
        "Confirm Upload Approval",
        disabled=(
            validated_meta is None
            or made_for_kids is None
            or not (c_sci and c_meta and c_rights)
        ),
        key=f"yt_confirm_btn_{selected_job_id}",
    ):
        st.session_state[f"yt_upload_binding_{selected_job_id}"] = current_binding
        st.success("Upload approval bound to current video SHA-256 and metadata.")
        st.rerun()

    if saved_binding and not binding_confirmed:
        st.warning("Video or metadata changed since confirmation; please re-confirm upload approval.")

    st.divider()

    # 5. Upload Execution
    st.subheader("5. Upload Execution")
    is_uploading = bool(st.session_state.get("yt_upload_running", False))
    upload_blocked = upload_status in ("completed", "uncertain", "in_progress")
    can_upload = (
        isinstance(channel_info, ChannelInfo)
        and video_meta is not None
        and validated_meta is not None
        and made_for_kids is not None
        and binding_confirmed
        and not upload_blocked
        and not is_uploading
    )

    if st.button(
        "Upload Private Video to YouTube",
        type="primary",
        disabled=not can_upload,
        key=f"yt_upload_btn_{selected_job_id}",
    ):
        assert validated_meta is not None
        assert made_for_kids is not None
        st.session_state["yt_upload_running"] = True
        progress_bar = st.progress(0.0, text="Verifying YouTube channel and starting upload...")
        try:
            with _pipeline_execution_lock(
                _outputs_root_for_state_path(state_path),
                job_id=selected_job_id,
                gpu_required=False,
            ):
                live_sha256 = _sha256_file(final_video_path)
                live_binding = _compute_upload_approval_binding(
                    file_sha256=live_sha256,
                    metadata=validated_meta,
                    synthetic_content=synthetic_content,
                    made_for_kids=made_for_kids,
                )
                if not saved_binding or live_binding != saved_binding:
                    st.session_state.pop(f"yt_upload_binding_{selected_job_id}", None)
                    raise YouTubeUploadError(
                        "Video file or metadata changed since approval confirmation; please re-confirm."
                    )

                verified_info, conn_err = _connect_youtube_channel(force_reauth=False)
                if conn_err or verified_info is None:
                    raise YouTubeAuthError(conn_err or "Channel verification failed.")
                st.session_state["yt_channel_info"] = verified_info

                _save_youtube_metadata_atomic(
                    job_dir,
                    validated_meta,
                    synthetic_content=synthetic_content,
                )
                uploader = YouTubeUploader()

                def _on_progress(fraction: float) -> None:
                    pct = min(max(fraction, 0.0), 1.0)
                    progress_bar.progress(pct, text=f"Uploading... {round(pct * 100)}%")

                result = uploader.upload_job(
                    state_path,
                    title=validated_meta.title,
                    description=validated_meta.description,
                    tags=validated_meta.tags,
                    upload_confirmed=True,
                    self_declared_made_for_kids=made_for_kids,
                    contains_synthetic_media=synthetic_content,
                    privacy_status="private",
                    progress_callback=_on_progress,
                )
                st.session_state[f"yt_last_upload_{selected_job_id}"] = {
                    "video_id": result.video_id,
                    "video_url": result.video_url,
                    "privacy_status": result.privacy_status,
                    "uploaded_at": result.uploaded_at,
                }
                st.rerun()
        except (
            YouTubeChannelMismatchError,
            YouTubeAuthError,
            YouTubeDuplicateUploadError,
            YouTubeUncertainUploadError,
            YouTubeUploadError,
            PipelineError,
            OSError,
        ) as exc:
            st.error(f"YouTube upload stopped: {exc}")
        finally:
            st.session_state["yt_upload_running"] = False

    last_upload = st.session_state.get(f"yt_last_upload_{selected_job_id}")
    if isinstance(last_upload, dict):
        vid = str(last_upload.get("video_id") or "")
        studio_url = f"https://studio.youtube.com/video/{vid}/edit"
        st.success(
            f"Uploaded private video `{vid}` at {last_upload.get('uploaded_at', '')}."
        )
        st.markdown(
            f"[Watch (Private)]({last_upload.get('video_url', '')}) · "
            f"[Open in YouTube Studio]({studio_url})"
        )

    _render_upload_history_section(store)


def _render_placeholder(page_name: str) -> None:
    _render_header(page_name, "Planned studio workspace")
    description = PLACEHOLDER_DESCRIPTIONS.get(
        page_name, "This section is not yet enabled."
    )
    st.markdown(
        f"""
        <div class="ss-card">
            <strong style="color:#F8FAFC;">{html.escape(page_name)} — Coming Next</strong>
            <p class="ss-muted" style="margin-top:0.45rem; margin-bottom:0;">
                {html.escape(description)}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="ScienceShorts AI",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Overview"
    pending_page = st.session_state.pop("pending_nav_page", None)
    if pending_page in PAGES:
        st.session_state["nav_page"] = pending_page

    store = _get_job_store()
    selected_page = _render_sidebar(store)

    if selected_page == "Overview":
        jobs, db_error = _load_jobs(store)
        _render_overview(jobs, db_error)
    elif selected_page == "Series Studio":
        from src.comedy2d.studio_page import render_series_studio
        render_series_studio()
    elif selected_page == "Create Video":
        _render_create_video(store)
    elif selected_page == "Evidence Review":
        _render_evidence_review(store)
    elif selected_page == "Script Review":
        _render_script_review(store)
    elif selected_page == "Visual Review":
        _render_visual_review(store)
    elif selected_page == "Transcription Review":
        _render_transcription_review(store)
    elif selected_page == "Video Review":
        _render_video_review(store)
    elif selected_page == "YouTube Publishing":
        _render_youtube_publishing(store)
    elif selected_page == "Job History":
        _render_job_history(store)
    elif selected_page == "Gemini Usage":
        _render_gemini_usage()
    elif selected_page == "Settings":
        _render_settings()
    else:
        _render_placeholder(selected_page)


if __name__ == "__main__":
    main()
