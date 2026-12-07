"""Deterministic unit tests for the SQLite JobStore."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.state import PipelineState  # noqa: E402
from src.storage import DEFAULT_DB_PATH, JobStore, JobStoreError  # noqa: E402


class TestJobStore(unittest.TestCase):
    def test_default_db_path(self) -> None:
        self.assertEqual(DEFAULT_DB_PATH, Path("outputs") / "database" / "jobs.db")

    def test_initialize_creates_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "database" / "jobs.db"
            store = JobStore(db_path)
            store.initialize()

            self.assertTrue(db_path.exists())
            conn = sqlite3.connect(db_path)
            try:
                columns = [
                    row[1]
                    for row in conn.execute("PRAGMA table_info(jobs)").fetchall()
                ]
            finally:
                conn.close()

            self.assertEqual(
                columns,
                [
                    "job_id",
                    "topic",
                    "status",
                    "progress",
                    "state_path",
                    "final_video_path",
                    "created_at",
                    "updated_at",
                ],
            )

    def test_upsert_and_get_job(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(Path(tmp) / "jobs.db")
            store.initialize()

            self.assertIsNone(store.get_job("missing_job"))

            store.upsert_job(
                {
                    "job_id": "job_001",
                    "topic": "What if gravity doubled?",
                    "status": "pending_script_approval",
                    "progress": 0.111,
                    "state_path": "outputs/pipeline/job_001/pipeline_state.json",
                    "final_video_path": "",
                    "created_at": "2026-12-07T10:00:00+00:00",
                    "updated_at": "2026-12-07T10:01:00+00:00",
                }
            )
            store.upsert_job(
                {
                    "job_id": "job_001",
                    "topic": "What if gravity doubled?",
                    "status": "pending_video_review",
                    "progress": 1.0,
                    "state_path": "outputs/pipeline/job_001/pipeline_state.json",
                    "final_video_path": "outputs/videos/job_001/final.mp4",
                    "created_at": "2026-12-07T10:00:00+00:00",
                    "updated_at": "2026-12-07T10:15:00+00:00",
                }
            )

            record = store.get_job("job_001")
            self.assertIsNotNone(record)
            assert record is not None
            self.assertEqual(record["status"], "pending_video_review")
            self.assertEqual(record["progress"], 1.0)
            self.assertEqual(
                record["final_video_path"], "outputs/videos/job_001/final.mp4"
            )

    def test_list_jobs_with_status_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(Path(tmp) / "jobs.db")
            store.upsert_job(
                {
                    "job_id": "job_old",
                    "topic": "Topic A",
                    "status": "failed",
                    "progress": 0.25,
                    "created_at": "2026-12-07T08:00:00+00:00",
                    "updated_at": "2026-12-07T08:05:00+00:00",
                }
            )
            store.upsert_job(
                {
                    "job_id": "job_new",
                    "topic": "Topic B",
                    "status": "approved",
                    "progress": 1.0,
                    "created_at": "2026-12-07T09:00:00+00:00",
                    "updated_at": "2026-12-07T09:30:00+00:00",
                }
            )
            store.upsert_job(
                {
                    "job_id": "job_mid",
                    "topic": "Topic C",
                    "status": "approved",
                    "progress": 1.0,
                    "created_at": "2026-12-07T09:00:00+00:00",
                    "updated_at": "2026-12-07T09:10:00+00:00",
                }
            )

            all_jobs = store.list_jobs()
            self.assertEqual(
                [job["job_id"] for job in all_jobs],
                ["job_new", "job_mid", "job_old"],
            )

            approved = store.list_jobs(status="approved")
            self.assertEqual(
                [job["job_id"] for job in approved],
                ["job_new", "job_mid"],
            )
            self.assertEqual(store.list_jobs(status="nonexistent"), [])

    def test_sync_from_state_object_and_json_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            store = JobStore(tmp_path / "jobs.db")

            state = PipelineState(
                job_id="job_state_01",
                topic="What if the Moon vanished?",
                status="pending_visual_review",
                progress=0.444,
                final_video_path="",
                created_at="2026-12-07T11:00:00+00:00",
                updated_at="2026-12-07T11:05:00+00:00",
            )
            state_file = tmp_path / "pipeline" / "job_state_01" / "pipeline_state.json"
            state_file.parent.mkdir(parents=True, exist_ok=True)
            state_file.write_text(json.dumps(state.to_dict(), indent=2), encoding="utf-8")

            synced_from_obj = store.sync_from_state(state, state_path=state_file)
            self.assertEqual(synced_from_obj["state_path"], str(state_file))
            self.assertEqual(synced_from_obj["status"], "pending_visual_review")

            # Mutate JSON file as source of truth and re-sync from path.
            updated_payload = state.to_dict()
            updated_payload["status"] = "pending_video_review"
            updated_payload["progress"] = 1.0
            updated_payload["stages"]["video"]["status"] = "completed"
            updated_payload["stages"]["audio_mix"]["status"] = "completed"
            updated_payload["final_video_path"] = "outputs/videos/moon/final.mp4"
            updated_payload["updated_at"] = "2026-12-07T11:20:00+00:00"
            state_file.write_text(json.dumps(updated_payload, indent=2), encoding="utf-8")

            store.sync_from_state(state_file)
            stored = store.get_job("job_state_01")
            self.assertIsNotNone(stored)
            assert stored is not None
            self.assertEqual(stored["status"], "pending_video_review")
            self.assertEqual(stored["progress"], 1.0)
            self.assertEqual(stored["final_video_path"], "outputs/videos/moon/final.mp4")
            self.assertEqual(stored["state_path"], str(state_file))

    def test_rebuild_from_directory_replaces_stale_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pipeline_dir = tmp_path / "outputs" / "pipeline"
            store = JobStore(tmp_path / "outputs" / "database" / "jobs.db")

            store.upsert_job(
                {
                    "job_id": "stale_job",
                    "topic": "Old stale job",
                    "status": "failed",
                    "progress": 0.0,
                }
            )

            for idx, status in enumerate(("pending_script_approval", "approved"), start=1):
                job_dir = pipeline_dir / f"job_{idx}"
                job_dir.mkdir(parents=True, exist_ok=True)
                (job_dir / "pipeline_state.json").write_text(
                    json.dumps(
                        {
                            "job_id": f"job_{idx}",
                            "topic": f"Topic {idx}",
                            "status": status,
                            "progress": 0.5 * idx,
                            "final_video_path": "",
                            "created_at": f"2026-12-07T12:0{idx}:00+00:00",
                            "updated_at": f"2026-12-07T12:1{idx}:00+00:00",
                        }
                    ),
                    encoding="utf-8",
                )

            rebuilt = store.rebuild_from_directory(pipeline_dir)
            self.assertEqual([job["job_id"] for job in rebuilt], ["job_2", "job_1"])
            self.assertIsNone(store.get_job("stale_job"))
            self.assertEqual(
                rebuilt[0]["state_path"],
                str(pipeline_dir / "job_2" / "pipeline_state.json"),
            )

    def test_rebuild_preserves_existing_rows_on_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pipeline_dir = tmp_path / "pipeline"
            bad_dir = pipeline_dir / "broken_job"
            bad_dir.mkdir(parents=True, exist_ok=True)
            (bad_dir / "pipeline_state.json").write_text("{not valid json", encoding="utf-8")

            store = JobStore(tmp_path / "jobs.db")
            store.upsert_job(
                {
                    "job_id": "existing_job",
                    "topic": "Existing Topic",
                    "status": "approved",
                    "progress": 1.0,
                }
            )

            with self.assertRaises(JobStoreError):
                store.rebuild_from_directory(pipeline_dir)

            self.assertIsNotNone(store.get_job("existing_job"))

    def test_upsert_requires_job_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(Path(tmp) / "jobs.db")
            with self.assertRaises(JobStoreError):
                store.upsert_job({"job_id": "", "topic": "Missing ID", "status": "pending"})


if __name__ == "__main__":
    unittest.main()
