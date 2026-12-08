"""SQLite-backed centralized Gemini API usage tracking and quota safeguards."""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any

DEFAULT_USAGE_DB_PATH = Path("outputs") / "database" / "gemini_usage.db"

_ALLOWED_STATUSES = frozenset(
    {
        "reserved",
        "success",
        "retry_503",
        "rate_limited",
        "auth_error",
        "invalid_response",
        "error",
        "blocked_local",
        "interrupted",
    }
)


class GeminiUsageError(RuntimeError):
    """Raised when the Gemini usage database fails or cannot enforce tracking."""


class GeminiQuotaBlockedError(GeminiUsageError):
    """Raised before an API call when a configured local RPM/RPD/TPM limit is reached."""


@dataclass(frozen=True)
class GeminiQuotaLimits:
    """Configurable per-minute and daily quota limits (None disables a limit)."""

    rpm: int | None = None
    rpd: int | None = None
    tpm: int | None = None


def _sanitize_label(value: str | None, *, max_len: int = 64) -> str:
    if not value:
        return ""
    cleaned = "".join(ch for ch in str(value).strip() if ch.isalnum() or ch in ("_", "-", ".", ":"))
    return cleaned[:max_len]


def _default_now() -> datetime:
    return datetime.now(timezone.utc)


class GeminiUsageStore:
    """Thread-safe SQLite store for Gemini API reservations, usage metrics, and quota checks."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_USAGE_DB_PATH,
        *,
        default_limits: GeminiQuotaLimits | None = None,
        model_limits: dict[str, GeminiQuotaLimits] | None = None,
        now_fn: Callable[[], datetime] = _default_now,
        reset_tz: tzinfo = timezone.utc,
    ) -> None:
        self.db_path = Path(db_path)
        self.default_limits = default_limits or GeminiQuotaLimits()
        self.model_limits = dict(model_limits or {})
        self._now_fn = now_fn
        self.reset_tz = reset_tz

    @contextlib.contextmanager
    def _immediate_tx(self) -> Iterator[sqlite3.Connection]:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                self.db_path,
                timeout=10.0,
                isolation_level=None,
            )
            conn.row_factory = sqlite3.Row
        except (OSError, sqlite3.Error) as exc:
            raise GeminiUsageError(f"Unable to open Gemini usage database: {exc}") from exc

        try:
            conn.execute("BEGIN IMMEDIATE")
            self._ensure_schema(conn)
            yield conn
            conn.execute("COMMIT")
        except GeminiUsageError:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
            raise
        except sqlite3.Error as exc:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
            raise GeminiUsageError(f"Gemini usage database transaction failed: {exc}") from exc
        finally:
            conn.close()

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS gemini_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                epoch_seconds REAL NOT NULL,
                utc_date TEXT NOT NULL,
                model TEXT NOT NULL,
                feature TEXT NOT NULL DEFAULT '',
                job_id TEXT NOT NULL DEFAULT '',
                attempt_number INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL,
                is_api_attempt INTEGER NOT NULL DEFAULT 1,
                http_status INTEGER,
                latency_ms REAL,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                thinking_tokens INTEGER,
                total_tokens INTEGER,
                reserved_tokens INTEGER,
                error_category TEXT NOT NULL DEFAULT ''
            )
            """
        )
        cols = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(gemini_usage)").fetchall()
        }
        if "reserved_tokens" not in cols:
            conn.execute("ALTER TABLE gemini_usage ADD COLUMN reserved_tokens INTEGER")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_gemini_usage_date_model ON gemini_usage (utc_date, model)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_gemini_usage_epoch_model ON gemini_usage (epoch_seconds, model)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_gemini_usage_feature ON gemini_usage (feature, utc_date)"
        )

    def initialize(self) -> None:
        """Create the usage table and indexes if they do not exist."""
        with self._immediate_tx():
            pass

    def _limits_for_model(self, model: str) -> GeminiQuotaLimits:
        return self.model_limits.get(model, self.default_limits)

    def _daily_bounds_epoch(self, now_utc: datetime, target_date: str | None = None) -> tuple[str, float, float]:
        if target_date is not None:
            day = date.fromisoformat(target_date)
        else:
            day = now_utc.astimezone(self.reset_tz).date()
        local_start = datetime.combine(day, time.min, tzinfo=self.reset_tz)
        local_end = datetime.combine(day + timedelta(days=1), time.min, tzinfo=self.reset_tz)
        return day.strftime("%Y-%m-%d"), local_start.timestamp(), local_end.timestamp()

    def reserve_attempt(
        self,
        *,
        model: str,
        feature: str = "",
        job_id: str = "",
        attempt_number: int = 1,
        estimated_tokens: int | None = None,
    ) -> int:
        """Atomically check configured RPM/RPD/TPM limits and reserve an API attempt row."""
        now = self._now_fn()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        now_utc = now.astimezone(timezone.utc)
        ts_iso = now_utc.isoformat()
        epoch_sec = now_utc.timestamp()
        utc_date = now_utc.strftime("%Y-%m-%d")
        _, day_start_epoch, day_end_epoch = self._daily_bounds_epoch(now_utc)

        clean_model = _sanitize_label(model, max_len=80) or "unknown"
        clean_feature = _sanitize_label(feature, max_len=64)
        clean_job_id = _sanitize_label(job_id, max_len=64)
        limits = self._limits_for_model(clean_model)

        valid_estimate: int | None = None
        if estimated_tokens is not None and not isinstance(estimated_tokens, bool) and int(estimated_tokens) > 0:
            valid_estimate = int(estimated_tokens)

        blocked_msg: str | None = None
        with self._immediate_tx() as conn:
            window_start = epoch_sec - 60.0
            if limits.tpm is not None and valid_estimate is None:
                self._record_blocked(
                    conn,
                    ts_iso=ts_iso,
                    epoch_sec=epoch_sec,
                    utc_date=utc_date,
                    model=clean_model,
                    feature=clean_feature,
                    job_id=clean_job_id,
                    attempt_number=attempt_number,
                    reason="local_quota_tpm_invalid_estimate",
                )
                blocked_msg = (
                    f"TPM enforcement requires a positive estimated_tokens value for model '{clean_model}'."
                )

            if blocked_msg is None and (limits.rpm is not None or limits.tpm is not None):
                row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS req_count,
                        COALESCE(SUM(COALESCE(total_tokens, reserved_tokens, 0)), 0) AS tok_sum
                    FROM gemini_usage
                    WHERE is_api_attempt = 1
                      AND model = ?
                      AND epoch_seconds >= ?
                    """,
                    (clean_model, window_start),
                ).fetchone()
                rpm_used = int(row["req_count"])
                tpm_used = int(row["tok_sum"])

                if limits.rpm is not None and rpm_used >= limits.rpm:
                    self._record_blocked(
                        conn,
                        ts_iso=ts_iso,
                        epoch_sec=epoch_sec,
                        utc_date=utc_date,
                        model=clean_model,
                        feature=clean_feature,
                        job_id=clean_job_id,
                        attempt_number=attempt_number,
                        reason="local_quota_rpm",
                    )
                    blocked_msg = (
                        f"Local Gemini RPM limit ({limits.rpm}) reached for model '{clean_model}'."
                    )
                elif limits.tpm is not None and valid_estimate is not None and (tpm_used + valid_estimate) > limits.tpm:
                    self._record_blocked(
                        conn,
                        ts_iso=ts_iso,
                        epoch_sec=epoch_sec,
                        utc_date=utc_date,
                        model=clean_model,
                        feature=clean_feature,
                        job_id=clean_job_id,
                        attempt_number=attempt_number,
                        reason="local_quota_tpm",
                    )
                    blocked_msg = (
                        f"Local Gemini TPM limit ({limits.tpm}) would be exceeded by {valid_estimate} "
                        f"estimated tokens (used={tpm_used}) for model '{clean_model}'."
                    )

            if blocked_msg is None and limits.rpd is not None:
                row = conn.execute(
                    """
                    SELECT COUNT(*) AS req_count
                    FROM gemini_usage
                    WHERE is_api_attempt = 1
                      AND model = ?
                      AND epoch_seconds >= ?
                      AND epoch_seconds < ?
                    """,
                    (clean_model, day_start_epoch, day_end_epoch),
                ).fetchone()
                rpd_used = int(row["req_count"])
                if rpd_used >= limits.rpd:
                    self._record_blocked(
                        conn,
                        ts_iso=ts_iso,
                        epoch_sec=epoch_sec,
                        utc_date=utc_date,
                        model=clean_model,
                        feature=clean_feature,
                        job_id=clean_job_id,
                        attempt_number=attempt_number,
                        reason="local_quota_rpd",
                    )
                    blocked_msg = (
                        f"Local Gemini RPD limit ({limits.rpd}) reached for model '{clean_model}'."
                    )

            if blocked_msg is None:
                cur = conn.execute(
                    """
                    INSERT INTO gemini_usage (
                        timestamp_utc, epoch_seconds, utc_date, model, feature, job_id,
                        attempt_number, status, is_api_attempt,
                        http_status, latency_ms,
                        prompt_tokens, completion_tokens, thinking_tokens, total_tokens,
                        reserved_tokens, error_category
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'reserved', 1, NULL, NULL, NULL, NULL, NULL, NULL, ?, '')
                    """,
                    (
                        ts_iso,
                        epoch_sec,
                        utc_date,
                        clean_model,
                        clean_feature,
                        clean_job_id,
                        int(attempt_number),
                        valid_estimate,
                    ),
                )
                return int(cur.lastrowid)

        raise GeminiQuotaBlockedError(blocked_msg)

    def _record_blocked(
        self,
        conn: sqlite3.Connection,
        *,
        ts_iso: str,
        epoch_sec: float,
        utc_date: str,
        model: str,
        feature: str,
        job_id: str,
        attempt_number: int,
        reason: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO gemini_usage (
                timestamp_utc, epoch_seconds, utc_date, model, feature, job_id,
                attempt_number, status, is_api_attempt,
                http_status, latency_ms,
                prompt_tokens, completion_tokens, thinking_tokens, total_tokens,
                error_category
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 'blocked_local', 0, NULL, NULL, NULL, NULL, NULL, NULL, ?)
            """,
            (ts_iso, epoch_sec, utc_date, model, feature, job_id, int(attempt_number), _sanitize_label(reason)),
        )

    def finalize_attempt(
        self,
        attempt_id: int,
        *,
        status: str,
        http_status: int | None = None,
        latency_ms: float | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        thinking_tokens: int | None = None,
        total_tokens: int | None = None,
        error_category: str = "",
    ) -> None:
        """Finalize a reserved attempt record with outcome status, latency, and nullable tokens."""
        clean_status = status if status in _ALLOWED_STATUSES else "error"
        clean_cat = _sanitize_label(error_category, max_len=64)
        with self._immediate_tx() as conn:
            conn.execute(
                """
                UPDATE gemini_usage
                SET status = ?,
                    http_status = ?,
                    latency_ms = ?,
                    prompt_tokens = ?,
                    completion_tokens = ?,
                    thinking_tokens = ?,
                    total_tokens = ?,
                    error_category = ?
                WHERE id = ?
                """,
                (
                    clean_status,
                    int(http_status) if http_status is not None else None,
                    round(float(latency_ms), 2) if latency_ms is not None else None,
                    int(prompt_tokens) if prompt_tokens is not None else None,
                    int(completion_tokens) if completion_tokens is not None else None,
                    int(thinking_tokens) if thinking_tokens is not None else None,
                    int(total_tokens) if total_tokens is not None else None,
                    clean_cat,
                    int(attempt_id),
                ),
            )

    def mark_stale_reservations_interrupted(self, *, max_age_seconds: float = 300.0) -> int:
        """Mark old unfinished 'reserved' rows as 'interrupted' conservatively."""
        cutoff = self._now_fn().astimezone(timezone.utc).timestamp() - max(1.0, float(max_age_seconds))
        with self._immediate_tx() as conn:
            cur = conn.execute(
                """
                UPDATE gemini_usage
                SET status = 'interrupted',
                    error_category = 'interrupted_stale'
                WHERE status = 'reserved'
                  AND epoch_seconds < ?
                """,
                (cutoff,),
            )
            return int(cur.rowcount or 0)

    def _aggregate_window(
        self,
        conn: sqlite3.Connection,
        *,
        where_sql: str,
        params: tuple[Any, ...],
    ) -> dict[str, Any]:
        rows = conn.execute(
            f"""
            SELECT
                model,
                feature,
                is_api_attempt,
                status,
                prompt_tokens,
                completion_tokens,
                thinking_tokens,
                total_tokens,
                reserved_tokens
            FROM gemini_usage
            WHERE {where_sql}
            """,
            params,
        ).fetchall()

        total_requests = 0
        blocked_local = 0
        unknown_token_requests = 0
        prompt_sum = 0
        completion_sum = 0
        thinking_sum = 0
        total_sum = 0
        estimated_sum = 0
        by_model: dict[str, dict[str, int]] = {}
        by_feature: dict[str, dict[str, int]] = {}

        def _bucket(mapping: dict[str, dict[str, int]], key: str) -> dict[str, int]:
            return mapping.setdefault(
                key,
                {
                    "requests": 0,
                    "blocked_local": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "thinking_tokens": 0,
                    "total_tokens": 0,
                    "estimated_tokens": 0,
                    "effective_tokens": 0,
                    "unknown_token_requests": 0,
                },
            )

        for r in rows:
            model_k = str(r["model"])
            feat_k = str(r["feature"] or "unspecified")
            m_b = _bucket(by_model, model_k)
            f_b = _bucket(by_feature, feat_k)

            if int(r["is_api_attempt"]) == 0 or r["status"] == "blocked_local":
                blocked_local += 1
                m_b["blocked_local"] += 1
                f_b["blocked_local"] += 1
                continue

            total_requests += 1
            m_b["requests"] += 1
            f_b["requests"] += 1

            if r["total_tokens"] is None:
                unknown_token_requests += 1
                m_b["unknown_token_requests"] += 1
                f_b["unknown_token_requests"] += 1
                if r["reserved_tokens"] is not None:
                    est = int(r["reserved_tokens"])
                    estimated_sum += est
                    m_b["estimated_tokens"] += est
                    f_b["estimated_tokens"] += est
                    m_b["effective_tokens"] += est
                    f_b["effective_tokens"] += est
            else:
                tot = int(r["total_tokens"])
                total_sum += tot
                m_b["total_tokens"] += tot
                f_b["total_tokens"] += tot
                m_b["effective_tokens"] += tot
                f_b["effective_tokens"] += tot

            if r["prompt_tokens"] is not None:
                p = int(r["prompt_tokens"])
                prompt_sum += p
                m_b["prompt_tokens"] += p
                f_b["prompt_tokens"] += p
            if r["completion_tokens"] is not None:
                c = int(r["completion_tokens"])
                completion_sum += c
                m_b["completion_tokens"] += c
                f_b["completion_tokens"] += c
            if r["thinking_tokens"] is not None:
                th = int(r["thinking_tokens"])
                thinking_sum += th
                m_b["thinking_tokens"] += th
                f_b["thinking_tokens"] += th

        return {
            "requests": total_requests,
            "blocked_local": blocked_local,
            "prompt_tokens": prompt_sum,
            "completion_tokens": completion_sum,
            "thinking_tokens": thinking_sum,
            "total_tokens": total_sum,
            "estimated_tokens": estimated_sum,
            "effective_tokens": total_sum + estimated_sum,
            "unknown_token_requests": unknown_token_requests,
            "by_model": by_model,
            "by_feature": by_feature,
        }

    def get_usage_summary(
        self,
        *,
        model: str | None = None,
        feature: str | None = None,
        window_seconds: float = 60.0,
        utc_date: str | None = None,
    ) -> dict[str, Any]:
        """Return rolling 60-second and daily usage summaries by model and feature."""
        now = self._now_fn()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        now_utc = now.astimezone(timezone.utc)
        target_date, day_start_epoch, day_end_epoch = self._daily_bounds_epoch(
            now_utc, target_date=utc_date
        )
        window_start = now_utc.timestamp() - max(1.0, float(window_seconds))

        filters: list[str] = []
        filter_params: list[Any] = []
        if model:
            filters.append("model = ?")
            filter_params.append(_sanitize_label(model, max_len=80))
        if feature:
            filters.append("feature = ?")
            filter_params.append(_sanitize_label(feature, max_len=64))
        extra_sql = (" AND " + " AND ".join(filters)) if filters else ""

        with self._immediate_tx() as conn:
            rolling = self._aggregate_window(
                conn,
                where_sql=f"epoch_seconds >= ?{extra_sql}",
                params=(window_start, *filter_params),
            )
            daily = self._aggregate_window(
                conn,
                where_sql=f"epoch_seconds >= ? AND epoch_seconds < ?{extra_sql}",
                params=(day_start_epoch, day_end_epoch, *filter_params),
            )

        return {
            "utc_date": target_date,
            "quota_date": target_date,
            "reset_timezone": str(self.reset_tz),
            "window_seconds": float(window_seconds),
            "rolling_60s": rolling,
            "daily": daily,
        }
