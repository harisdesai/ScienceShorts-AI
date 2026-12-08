"""Mocked unit tests for src/llm/gemini_usage.py and GeminiClient usage tracking."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm.gemini_client import (  # noqa: E402
    DEFAULT_MODEL,
    SECONDARY_MODEL,
    GeminiClient,
    GeminiRateLimitError,
)
from src.llm.gemini_usage import (  # noqa: E402
    GeminiQuotaBlockedError,
    GeminiQuotaLimits,
    GeminiUsageError,
    GeminiUsageStore,
)


def _fake_response(
    text: str,
    *,
    prompt_tokens: int | None = 15,
    completion_tokens: int | None = 25,
    thinking_tokens: int | None = 5,
    total_tokens: int | None = 45,
    with_metadata: bool = True,
) -> types.SimpleNamespace:
    meta = (
        types.SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=completion_tokens,
            thoughts_token_count=thinking_tokens,
            total_token_count=total_tokens,
        )
        if with_metadata
        else None
    )
    return types.SimpleNamespace(text=text, usage_metadata=meta)


class _StatusError(Exception):
    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.code = code


class TestGeminiUsageTracking(unittest.TestCase):
    def test_tracks_successful_request_tokens_and_summaries_without_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gemini_usage.db"
            now = datetime(2026, 12, 8, 11, 0, 0, tzinfo=timezone.utc)
            store = GeminiUsageStore(db_path=db_path, now_fn=lambda: now)

            mock_sdk = MagicMock()
            mock_sdk.models.generate_content.return_value = _fake_response(
                "SECRET_RESPONSE_BODY",
                prompt_tokens=100,
                completion_tokens=50,
                thinking_tokens=10,
                total_tokens=160,
            )

            client = GeminiClient(
                api_key="AIzaSuperSecretKey123456789012345",
                client=mock_sdk,
                usage_tracker=store,
                feature="script_gen",
                job_id="job_42",
            )
            res = client.generate_text("SECRET_PROMPT_TEXT")
            self.assertEqual(res.usage.thinking_tokens, 10)
            self.assertEqual(res.usage.total_tokens, 160)

            summary = store.get_usage_summary()
            self.assertEqual(summary["rolling_60s"]["requests"], 1)
            self.assertEqual(summary["rolling_60s"]["total_tokens"], 160)
            self.assertEqual(summary["rolling_60s"]["thinking_tokens"], 10)
            self.assertEqual(summary["daily"]["by_feature"]["script_gen"]["requests"], 1)
            self.assertEqual(summary["daily"]["by_model"][DEFAULT_MODEL]["total_tokens"], 160)

            # Verify no secrets, prompts, or response content stored anywhere in SQLite
            conn = sqlite3.connect(db_path)
            rows = conn.execute("SELECT * FROM gemini_usage").fetchall()
            conn.close()
            blob = repr(rows)
            self.assertNotIn("AIzaSuperSecretKey", blob)
            self.assertNotIn("SECRET_PROMPT_TEXT", blob)
            self.assertNotIn("SECRET_RESPONSE_BODY", blob)

    def test_tracks_retries_and_model_fallback_and_secret_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gemini_usage.db"
            store = GeminiUsageStore(db_path=db_path)

            mock_sdk = MagicMock()
            mock_sdk.models.generate_content.side_effect = [
                _StatusError("503 UNAVAILABLE key=AIzaLeak12345678901234567890", 503),
                _StatusError("429 RESOURCE_EXHAUSTED raw_detail", 429),
                _fake_response("Recovered on secondary", prompt_tokens=20, completion_tokens=10, thinking_tokens=0, total_tokens=30),
            ]

            client = GeminiClient(
                client=mock_sdk,
                max_503_retries=1,
                sleep_fn=lambda _d: None,
                usage_tracker=store,
                feature="fact_verify",
                job_id="job_99",
            )
            res = client.generate_text("Verify claim.")
            self.assertEqual(res.model, SECONDARY_MODEL)

            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT model, attempt_number, status, http_status, error_category FROM gemini_usage ORDER BY id").fetchall()
            conn.close()

            self.assertEqual(len(rows), 3)
            self.assertEqual((rows[0]["model"], rows[0]["status"], rows[0]["http_status"]), (DEFAULT_MODEL, "retry_503", 503))
            self.assertEqual((rows[1]["model"], rows[1]["status"], rows[1]["http_status"]), (DEFAULT_MODEL, "rate_limited", 429))
            self.assertEqual((rows[2]["model"], rows[2]["status"], rows[2]["http_status"]), (SECONDARY_MODEL, "success", 200))
            self.assertNotIn("AIzaLeak", repr([dict(r) for r in rows]))
            self.assertNotIn("raw_detail", repr([dict(r) for r in rows]))

    def test_unknown_tokens_preserved_as_null_while_backward_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gemini_usage.db"
            store = GeminiUsageStore(db_path=db_path)

            mock_sdk = MagicMock()
            mock_sdk.models.generate_content.return_value = _fake_response(
                "Response without metadata",
                with_metadata=False,
            )

            client = GeminiClient(client=mock_sdk, usage_tracker=store)
            res = client.generate_text("Hello")
            # Backward-compatible int defaults for existing consumers
            self.assertEqual(res.usage.prompt_tokens, 0)
            self.assertEqual(res.usage.total_tokens, 0)
            self.assertIsNone(res.usage.raw_total_tokens)

            conn = sqlite3.connect(db_path)
            row = conn.execute(
                "SELECT prompt_tokens, completion_tokens, thinking_tokens, total_tokens FROM gemini_usage"
            ).fetchone()
            conn.close()
            self.assertEqual(row, (None, None, None, None))

            summary = store.get_usage_summary()
            self.assertEqual(summary["daily"]["unknown_token_requests"], 1)

    def test_quota_enforcement_rpm_rpd_tpm_distinguishes_blocked_local(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gemini_usage.db"
            current = [datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)]
            store = GeminiUsageStore(
                db_path=db_path,
                default_limits=GeminiQuotaLimits(rpm=1, rpd=2, tpm=100),
                now_fn=lambda: current[0],
            )

            mock_sdk = MagicMock()
            mock_sdk.models.generate_content.return_value = _fake_response(
                "ok",
                prompt_tokens=30,
                completion_tokens=30,
                thinking_tokens=0,
                total_tokens=60,
            )
            client = GeminiClient(
                client=mock_sdk,
                secondary_model=None,
                usage_tracker=store,
                feature="planner",
            )
            client.generate_text("First call", max_output_tokens=20)

            # Second call within 60s hits RPM=1 locally before SDK is called
            with self.assertRaises(GeminiRateLimitError):
                client.generate_text("Blocked by RPM", max_output_tokens=20)
            self.assertEqual(mock_sdk.models.generate_content.call_count, 1)

            # Advance >60s on same UTC day -> second API call succeeds (rolling 60s is 0)
            current[0] = current[0] + timedelta(seconds=65)
            client.generate_text("Second call after 60s", max_output_tokens=20)
            self.assertEqual(mock_sdk.models.generate_content.call_count, 2)

            # Advance another >60s -> hits RPD=2 locally
            current[0] = current[0] + timedelta(seconds=65)
            with self.assertRaises(GeminiRateLimitError):
                client.generate_text("Blocked by RPD", max_output_tokens=20)
            self.assertEqual(mock_sdk.models.generate_content.call_count, 2)

            summary = store.get_usage_summary()
            self.assertEqual(summary["daily"]["requests"], 2)
            self.assertEqual(summary["daily"]["blocked_local"], 2)

    def test_concurrent_reservations_prevent_quota_race(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gemini_usage.db"
            store = GeminiUsageStore(
                db_path=db_path,
                default_limits=GeminiQuotaLimits(rpm=2),
            )

            def _try_reserve(i: int) -> bool:
                try:
                    store.reserve_attempt(model=DEFAULT_MODEL, feature="conc", job_id=f"j{i}")
                    return True
                except GeminiQuotaBlockedError:
                    return False

            with ThreadPoolExecutor(max_workers=6) as pool:
                outcomes = list(pool.map(_try_reserve, range(6)))

            self.assertEqual(sum(1 for ok in outcomes if ok), 2)
            summary = store.get_usage_summary()
            self.assertEqual(summary["rolling_60s"]["requests"], 2)
            self.assertEqual(summary["rolling_60s"]["blocked_local"], 4)

    def test_database_failure_prevents_untracked_api_request_and_interrupted_recorded(self) -> None:
        failing_store = MagicMock()
        failing_store.reserve_attempt.side_effect = GeminiUsageError("disk full")
        mock_sdk = MagicMock()

        client = GeminiClient(client=mock_sdk, usage_tracker=failing_store)
        with self.assertRaises(GeminiUsageError):
            client.generate_text("Should not reach SDK")
        mock_sdk.models.generate_content.assert_not_called()

        # Interrupted request finalized conservatively
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gemini_usage.db"
            store = GeminiUsageStore(db_path=db_path)
            mock_sdk2 = MagicMock()
            mock_sdk2.models.generate_content.side_effect = KeyboardInterrupt()
            client2 = GeminiClient(client=mock_sdk2, usage_tracker=store)
            with self.assertRaises(KeyboardInterrupt):
                client2.generate_text("Interrupted")

            conn = sqlite3.connect(db_path)
            row = conn.execute("SELECT status, is_api_attempt FROM gemini_usage").fetchone()
            conn.close()
            self.assertEqual(row, ("interrupted", 1))

    def test_concurrent_tpm_reservations_and_incoming_overflow_and_invalid_estimate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gemini_usage.db"
            store = GeminiUsageStore(
                db_path=db_path,
                default_limits=GeminiQuotaLimits(tpm=250),
            )

            # Missing or non-positive estimate is rejected when TPM is enabled
            with self.assertRaises(GeminiQuotaBlockedError):
                store.reserve_attempt(model=DEFAULT_MODEL, estimated_tokens=None)
            with self.assertRaises(GeminiQuotaBlockedError):
                store.reserve_attempt(model=DEFAULT_MODEL, estimated_tokens=0)

            def _try_tpm(i: int) -> bool:
                try:
                    store.reserve_attempt(
                        model=DEFAULT_MODEL,
                        feature="tpm_race",
                        job_id=f"j{i}",
                        estimated_tokens=100,
                    )
                    return True
                except GeminiQuotaBlockedError:
                    return False

            with ThreadPoolExecutor(max_workers=6) as pool:
                outcomes = list(pool.map(_try_tpm, range(6)))

            # 2 * 100 = 200 <= 250; 3rd would be 300 > 250
            self.assertEqual(sum(1 for ok in outcomes if ok), 2)
            summary = store.get_usage_summary()
            self.assertEqual(summary["rolling_60s"]["requests"], 2)
            self.assertEqual(summary["rolling_60s"]["blocked_local"], 6)
            self.assertEqual(summary["rolling_60s"]["total_tokens"], 0)
            self.assertEqual(summary["rolling_60s"]["estimated_tokens"], 200)
            self.assertEqual(summary["rolling_60s"]["effective_tokens"], 200)

    def test_unknown_and_interrupted_usage_use_reserved_tokens_until_actual_known(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gemini_usage.db"
            store = GeminiUsageStore(
                db_path=db_path,
                default_limits=GeminiQuotaLimits(tpm=1500),
            )

            mock_sdk = MagicMock()
            mock_sdk.models.generate_content.side_effect = [
                _fake_response("No metadata", with_metadata=False),
                KeyboardInterrupt(),
            ]

            client = GeminiClient(client=mock_sdk, secondary_model=None, usage_tracker=store)
            # First call: unknown usage_metadata -> total_tokens stays NULL, reserved_tokens used for TPM
            client.generate_text("Short prompt", max_output_tokens=100)
            # Second call: interrupted -> total_tokens stays NULL, reserved_tokens used for TPM
            with self.assertRaises(KeyboardInterrupt):
                client.generate_text("Short prompt", max_output_tokens=100)

            summary = store.get_usage_summary()
            self.assertEqual(summary["rolling_60s"]["requests"], 2)
            self.assertEqual(summary["rolling_60s"]["unknown_token_requests"], 2)
            self.assertEqual(summary["rolling_60s"]["total_tokens"], 0)
            self.assertGreater(summary["rolling_60s"]["estimated_tokens"], 0)

            # A large incoming request that exceeds remaining TPM (1500 - 2*reserved) is blocked
            with self.assertRaises(GeminiRateLimitError):
                client.generate_text("Short prompt", max_output_tokens=1400)

    def test_database_migration_adds_reserved_tokens_column_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_usage.db"
            conn = sqlite3.connect(db_path)
            conn.execute(
                """
                CREATE TABLE gemini_usage (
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
                    error_category TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                INSERT INTO gemini_usage (
                    timestamp_utc, epoch_seconds, utc_date, model, status, is_api_attempt, total_tokens
                ) VALUES ('2026-12-08T00:00:00+00:00', 1796688000.0, '2026-12-08', 'gemini-3.6-flash', 'success', 1, 50)
                """
            )
            conn.commit()
            conn.close()

            store = GeminiUsageStore(db_path=db_path)
            store.initialize()

            conn = sqlite3.connect(db_path)
            cols = {row[1] for row in conn.execute("PRAGMA table_info(gemini_usage)").fetchall()}
            count = conn.execute("SELECT COUNT(*) FROM gemini_usage").fetchone()[0]
            conn.close()

            self.assertIn("reserved_tokens", cols)
            self.assertEqual(count, 1)

    def test_configurable_reset_timezone_and_dst_transition(self) -> None:
        la_tz = ZoneInfo("America/Los_Angeles")
        # 2026-03-08 is US spring-forward DST day (07:30 UTC is 23:30 PST on 2026-03-07;
        # 08:30 UTC is 00:30 PST on 2026-03-08; 07:30 UTC on 2026-03-09 is 00:30 PDT on 2026-03-09)
        t_before_midnight = datetime(2026, 3, 8, 7, 30, 0, tzinfo=timezone.utc)
        t_dst_day = datetime(2026, 3, 8, 8, 30, 0, tzinfo=timezone.utc)
        t_next_day_dst = datetime(2026, 3, 9, 7, 30, 0, tzinfo=timezone.utc)

        current = [t_before_midnight]
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "dst_usage.db"
            store = GeminiUsageStore(
                db_path=db_path,
                default_limits=GeminiQuotaLimits(rpd=1),
                now_fn=lambda: current[0],
                reset_tz=la_tz,
            )

            # Uses 1 RPD on 2026-03-07 (America/Los_Angeles)
            store.reserve_attempt(model=DEFAULT_MODEL)

            # Crosses Pacific midnight into 2026-03-08 -> quota resets
            current[0] = t_dst_day
            store.reserve_attempt(model=DEFAULT_MODEL)
            with self.assertRaises(GeminiQuotaBlockedError):
                store.reserve_attempt(model=DEFAULT_MODEL)

            # Crosses 23-hour DST day midnight (07:00 UTC on 2026-03-09) -> quota resets again
            current[0] = t_next_day_dst
            store.reserve_attempt(model=DEFAULT_MODEL)
            summary = store.get_usage_summary()
            self.assertEqual(summary["quota_date"], "2026-03-09")
            self.assertEqual(summary["daily"]["requests"], 1)


if __name__ == "__main__":
    unittest.main()
