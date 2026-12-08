"""Mocked integration tests for YouTube Publishing dashboard helpers."""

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

from src.pipeline import PipelineState, save_state  # noqa: E402
from src.storage import JobStore  # noqa: E402
from src.youtube import (  # noqa: E402
    EXPECTED_CHANNEL_ID,
    ChannelInfo,
    YouTubeChannelMismatchError,
    YouTubeMetadata,
)


def _import_dashboard():
    with patch.dict(sys.modules, {"streamlit": MagicMock()}):
        if "dashboard" in sys.modules:
            return importlib.reload(sys.modules["dashboard"])
        return importlib.import_module("dashboard")


class TestYouTubePublishingDashboard(unittest.TestCase):
    def test_navigation_includes_publishing_group(self) -> None:
        dashboard = _import_dashboard()
        self.assertIn("YouTube Publishing", dashboard.PAGES)
        group_dict = dict(dashboard.NAV_GROUPS)
        self.assertEqual(group_dict.get("Publishing"), ("YouTube Publishing",))

    def test_list_publishable_jobs_filters_approved_and_flags_prior_uploads(self) -> None:
        dashboard = _import_dashboard()
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            store = JobStore(outputs_root / "database" / "jobs.db")

            # Approved job with valid MP4 and completed video/audio_mix
            mp4_ok = outputs_root / "videos" / "job_pub" / "final.mp4"
            mp4_ok.parent.mkdir(parents=True, exist_ok=True)
            mp4_ok.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32)
            sp_ok = outputs_root / "pipeline" / "job_pub" / "pipeline_state.json"
            st_ok = PipelineState(
                job_id="job_pub",
                topic="Publishable Job",
                status="approved",
                final_video_path=str(mp4_ok),
                video_review={"status": "approved", "notes": "", "rejection_reason": "", "approved_hash": "h"},
            )
            for s in ("script", "audio", "shot_plan", "images", "transcription", "captions", "overlays", "video", "audio_mix"):
                st_ok.stages[s]["status"] = "completed"
            save_state(st_ok, sp_ok)
            store.sync_from_state(st_ok, state_path=sp_ok)
            (sp_ok.parent / "youtube_upload.json").write_text(
                json.dumps({"status": "uncertain", "error": "timeout"}),
                encoding="utf-8",
            )

            # Unapproved job should not appear
            sp_pending = outputs_root / "pipeline" / "job_pend" / "pipeline_state.json"
            st_pend = PipelineState(
                job_id="job_pend",
                topic="Pending Job",
                status="pending_video_review",
                final_video_path=str(mp4_ok),
            )
            save_state(st_pend, sp_pending)
            store.sync_from_state(st_pend, state_path=sp_pending)

            jobs, err = dashboard._list_publishable_jobs(store)
            self.assertIsNone(err)
            self.assertEqual([j["job_id"] for j in jobs], ["job_pub"])
            self.assertEqual(jobs[0]["upload_status"], "uncertain")

    def test_connect_youtube_channel_success_and_mismatch(self) -> None:
        dashboard = _import_dashboard()
        ok_client = MagicMock()
        ok_client.verify_channel.return_value = ChannelInfo(
            channel_id=EXPECTED_CHANNEL_ID,
            title="ScienceShorts AI",
        )
        info, err = dashboard._connect_youtube_channel(client=ok_client)
        self.assertIsNone(err)
        self.assertEqual(info.channel_id, EXPECTED_CHANNEL_ID)

        bad_client = MagicMock()
        bad_client.verify_channel.side_effect = YouTubeChannelMismatchError(
            "Channel mismatch"
        )
        info2, err2 = dashboard._connect_youtube_channel(client=bad_client)
        self.assertIsNone(info2)
        self.assertIn("mismatch", (err2 or "").lower())

    def test_atomic_metadata_save_and_approval_binding_invalidation(self) -> None:
        dashboard = _import_dashboard()
        with tempfile.TemporaryDirectory() as tmp:
            job_dir = Path(tmp) / "job_meta"
            job_dir.mkdir(parents=True, exist_ok=True)
            meta = YouTubeMetadata(
                title="Why Do Planets Spin?",
                description="Explaining angular momentum. #Shorts",
                tags=("planets", "physics"),
                hashtags=("#Shorts", "#Science"),
                used_fallback=False,
            )
            saved = dashboard._save_youtube_metadata_atomic(
                job_dir, meta, synthetic_content=True
            )
            self.assertTrue(saved.exists())
            loaded = dashboard._load_youtube_metadata_file(job_dir)
            assert loaded is not None
            self.assertEqual(loaded["title"], "Why Do Planets Spin?")
            self.assertTrue(loaded["synthetic_content"])

            b1 = dashboard._compute_upload_approval_binding(
                file_sha256="abc123",
                metadata=meta,
                synthetic_content=True,
                made_for_kids=False,
            )
            b2 = dashboard._compute_upload_approval_binding(
                file_sha256="def456",
                metadata=meta,
                synthetic_content=True,
                made_for_kids=False,
            )
            meta_edited = YouTubeMetadata(
                title="Edited Title",
                description=meta.description,
                tags=meta.tags,
                hashtags=meta.hashtags,
            )
            b3 = dashboard._compute_upload_approval_binding(
                file_sha256="abc123",
                metadata=meta_edited,
                synthetic_content=True,
                made_for_kids=False,
            )
            self.assertNotEqual(b1, b2)
            self.assertNotEqual(b1, b3)

    def test_ensure_attributions_and_hashtags_preserves_removed_items(self) -> None:
        dashboard = _import_dashboard()
        attrs = [
            {
                "shot_id": 1,
                "credit": "NASA / JPL-Caltech",
                "license": "Public Domain",
                "source_url": "https://images.nasa.gov/details/1",
            }
        ]
        result = dashboard._ensure_attributions_and_hashtags(
            "Edited description without tags or credits.",
            hashtags=["#Shorts", "#Astronomy"],
            attributions=attrs,
        )
        self.assertIn("NASA / JPL-Caltech", result)
        self.assertIn("Public Domain", result)
        self.assertIn("#Shorts", result)
        self.assertIn("#Astronomy", result)

    def test_upload_history_lists_all_statuses_and_survives_pipeline_reset(self) -> None:
        dashboard = _import_dashboard()
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp) / "outputs"
            pipeline_dir = outputs_root / "pipeline"
            store = JobStore(outputs_root / "database" / "jobs.db")

            for jid, u_status, vid in (
                ("job_c", "completed", "yt_1"),
                ("job_u", "uncertain", ""),
                ("job_f", "failed", ""),
                ("job_i", "in_progress", ""),
            ):
                jdir = pipeline_dir / jid
                sp = jdir / "pipeline_state.json"
                st = PipelineState(job_id=jid, topic=f"Topic {jid}", status="approved")
                st.stages["video"]["status"] = "completed"
                st.stages["audio_mix"]["status"] = "completed"
                save_state(st, sp)
                store.sync_from_state(st, state_path=sp)
                (jdir / "youtube_upload.json").write_text(
                    json.dumps(
                        {
                            "job_id": jid,
                            "title": f"Title {jid}",
                            "status": u_status,
                            "video_id": vid,
                            "privacy_status": "private",
                            "uploaded_at": "2026-12-08T01:00:00Z",
                        }
                    ),
                    encoding="utf-8",
                )

            # Pipeline reset must preserve youtube_upload.json
            dashboard._restart_job_from_stage(
                pipeline_dir / "job_c" / "pipeline_state.json",
                "captions",
                store=store,
            )
            publishable, _ = dashboard._list_publishable_jobs(store)
            self.assertEqual(publishable, [])

            history = dashboard._list_upload_history_records(pipeline_dir)
            self.assertEqual(len(history), 4)
            statuses = {r["job_id"]: r["status"] for r in history}
            self.assertEqual(
                statuses,
                {
                    "job_c": "completed",
                    "job_u": "uncertain",
                    "job_f": "failed",
                    "job_i": "in_progress",
                },
            )
            completed_rec = next(r for r in history if r["job_id"] == "job_c")
            self.assertEqual(
                completed_rec["studio_url"],
                "https://studio.youtube.com/video/yt_1/edit",
            )

    def test_sync_youtube_metadata_widget_state_updates_and_isolates_per_job(self) -> None:
        dashboard = _import_dashboard()
        session_state: dict[str, str] = {
            "yt_title_job_1": "Old 48-char topic title",
            "yt_desc_job_1": "",
            "yt_tags_job_1": "",
            "yt_hashtags_job_1": "#Shorts",
            "yt_title_job_2": "Manual edit on job 2",
            "yt_desc_job_2": "Keep job 2 description",
        }
        generated = YouTubeMetadata(
            title="What If Earth Lost Its Atmosphere for 5 Seconds? Here Is What Actually Happens!",
            description="Verified atmosphere facts.\n\n#Shorts #Science",
            tags=("earth", "atmosphere", "physics"),
            hashtags=("#Shorts", "#Science"),
            used_fallback=False,
        )

        dashboard._sync_youtube_metadata_widget_state(session_state, "job_1", generated)

        self.assertEqual(session_state["yt_title_job_1"], generated.title)
        self.assertEqual(session_state["yt_desc_job_1"], generated.description)
        self.assertEqual(session_state["yt_tags_job_1"], "earth, atmosphere, physics")
        self.assertEqual(session_state["yt_hashtags_job_1"], "#Shorts #Science")

        # Other job's manual edits remain isolated and untouched
        self.assertEqual(session_state["yt_title_job_2"], "Manual edit on job 2")
        self.assertEqual(session_state["yt_desc_job_2"], "Keep job 2 description")

        # Ordinary rerun via setdefault preserves manual edits
        session_state["yt_title_job_1"] = "Manually Tweaked Title"
        session_state.setdefault("yt_title_job_1", "Saved Title")
        self.assertEqual(session_state["yt_title_job_1"], "Manually Tweaked Title")

    def test_intelligent_vs_legacy_metadata_generation_usage_attribution_and_attribution_overflow(self) -> None:
        import types as py_types
        from unittest.mock import MagicMock
        from src.llm.gemini_client import GeminiClient
        from src.llm.gemini_usage import GeminiUsageStore
        from src.pipeline.config import PipelineConfig
        from src.pipeline.state import INTELLIGENT_PRE_STAGES, PipelineState, save_state
        from src.research.review import approve_evidence
        from src.youtube.metadata import YouTubeMetadataError, generate_youtube_metadata

        dashboard = _import_dashboard()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outputs_root = root / "outputs"
            research_dir = outputs_root / "research"
            research_dir.mkdir(parents=True, exist_ok=True)
            ver_path = research_dir / "ver_yt.json"
            ver_path.write_text(
                json.dumps(
                    {
                        "topic": "What if Earth stopped rotating?",
                        "status": "verified_pending_human_approval",
                        "verified": False,
                        "required_evidence": ["Equatorial speed"],
                        "missing_essential_evidence": [],
                        "claims": [
                            {
                                "fact_id": "F1",
                                "original_claim": "At the equator, Earth rotates eastward at an equatorial speed of 465 m/s.",
                                "classification": "established_fact",
                                "verification_status": "supported",
                                "source_ids": ["wikipedia:1"],
                                "supporting_quotes": [
                                    "At the equator, Earth rotates eastward at an equatorial speed of 465 m/s."
                                ],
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
            script_path = script_dir / "approved_yt.json"
            script_path.write_text(
                json.dumps(
                    {
                        "title": "If Earth Stopped Spinning",
                        "hook": "What if Earth stopped spinning?",
                        "verified_facts": [{"fact_id": "F1", "text": "Earth spins at 465 m/s."}],
                        "scenes": [{"scene_id": 1, "narration": "What if Earth stopped spinning for 5 seconds?"}],
                        "hashtags": ["#Science", "#Earth"],
                        "review": {"status": "approved"},
                    }
                ),
                encoding="utf-8",
            )

            # 1. Intelligent job requires valid evidence approval
            intel_cfg = PipelineConfig(
                outputs_root=outputs_root,
                pipeline_mode="intelligent",
                gemini_usage_db_path=outputs_root / "database" / "gemini_usage.db",
            )
            intel_state_path = outputs_root / "pipeline" / "job_intel_yt" / "pipeline_state.json"
            intel_state = PipelineState(
                job_id="job_intel_yt",
                topic="What if Earth stopped rotating?",
                pipeline_mode="intelligent",
                status="pending_evidence_approval",
                verification_report_path=str(ver_path),
                script_path=str(script_path),
                config_snapshot=intel_cfg.to_dict(),
            )
            for pre in INTELLIGENT_PRE_STAGES:
                intel_state.stages[pre]["status"] = "completed"
                intel_state.stages[pre]["output_path"] = str(ver_path)
            save_state(intel_state, intel_state_path)

            with self.assertRaises(YouTubeMetadataError):
                dashboard._generate_job_youtube_metadata(
                    intel_state, intel_state_path, attributions=[]
                )

            approved_state = approve_evidence(
                intel_state_path, decisions={"F1": {"decision": "approve"}}
            )
            usage_store = GeminiUsageStore(db_path=intel_cfg.gemini_usage_db_path)
            mock_sdk = MagicMock()
            mock_sdk.models.generate_content.return_value = py_types.SimpleNamespace(
                text=json.dumps(
                    {
                        "title": "What If Earth Stopped Spinning for 5 Seconds?",
                        "description": "How inertia affects Earth's atmosphere.",
                        "tags": ["earth", "physics"],
                        "hashtags": ["#Physics"],
                    }
                ),
                usage_metadata=py_types.SimpleNamespace(
                    prompt_token_count=90, candidates_token_count=40, total_token_count=130
                ),
            )
            gem_client = GeminiClient(
                client=mock_sdk,
                usage_tracker=usage_store,
                feature="youtube_metadata",
                job_id="job_intel_yt",
            )
            meta, resolved_cfg = dashboard._generate_job_youtube_metadata(
                approved_state,
                intel_state_path,
                attributions=[{"credit": "NASA", "license": "Public Domain", "source_url": "https://nasa.gov/1"}],
                gemini_client=gem_client,
            )
            self.assertEqual(resolved_cfg.pipeline_mode, "intelligent")
            self.assertEqual(meta.engine, "gemini")
            self.assertIn("NASA", meta.description)
            summary = usage_store.get_usage_summary()
            self.assertEqual(summary["daily"]["by_feature"]["youtube_metadata"]["requests"], 1)

            # 2. Legacy job uses Ollama without Gemini
            legacy_cfg = PipelineConfig(outputs_root=outputs_root, pipeline_mode="legacy")
            legacy_state_path = outputs_root / "pipeline" / "job_leg_yt" / "pipeline_state.json"
            legacy_state = PipelineState(
                job_id="job_leg_yt",
                topic="Legacy",
                pipeline_mode="legacy",
                script_path=str(script_path),
                config_snapshot=legacy_cfg.to_dict(),
            )
            save_state(legacy_state, legacy_state_path)
            mock_ollama = MagicMock()
            mock_ollama.model = "qwen2.5:3b"
            mock_ollama.generate_json.return_value = {
                "title": "Legacy Science Short",
                "description": "Legacy description.",
                "tags": ["science"],
                "hashtags": ["#Science"],
            }
            leg_meta, _ = dashboard._generate_job_youtube_metadata(
                legacy_state,
                legacy_state_path,
                attributions=[],
                ollama_client=mock_ollama,
            )
            self.assertEqual(leg_meta.engine, "ollama")
            self.assertFalse(leg_meta.used_fallback)

            # 3. Mandatory attribution exceeding 5000 chars fails closed
            huge_attr = [{"credit": "A" * 5100, "license": "CC BY 4.0", "source_url": "https://example.com"}]
            with self.assertRaises(YouTubeMetadataError):
                generate_youtube_metadata(
                    script_path,
                    attributions=huge_attr,
                    ollama_client=mock_ollama,
                )


if __name__ == "__main__":
    unittest.main()
