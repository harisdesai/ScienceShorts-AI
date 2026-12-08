"""Centralized video generation pipeline orchestrator."""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import logging
import re
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

from src.audio.mixer import AudioMixer
from src.images.generator import ImageGenerator
from src.images.scene_images import generate_scene_images
from src.images.shot_images import generate_shot_images
from src.llm.gemini_client import GeminiClient
from src.llm.gemini_usage import GeminiQuotaLimits, GeminiUsageStore
from src.overlays.generator import generate_overlays_ass
from src.pipeline.config import PipelineConfig
from src.pipeline.state import (
    INTELLIGENT_PRE_STAGES,
    PipelineState,
    load_state,
    save_state,
    utc_now_iso,
)
from src.research.evidence_extractor import EvidenceExtractor
from src.research.fact_verifier import FactVerifier
from src.research.orchestrator import ResearchOrchestrator
from src.research.query_planner import QueryPlanner
from src.research.review import has_valid_evidence_approval
from src.scripts.enhanced_generator import EnhancedScriptGenerator
from src.scripts.generator import ScriptGenerator
from src.storage.job_store import JobStore
from src.subtitles.caption_generator import generate_captions
from src.subtitles.scene_transcription import (
    has_valid_transcription_review,
    transcribe_scenes,
)
from src.subtitles.transcriber import WhisperTranscriber
from src.tts.engine import KokoroTTS
from src.tts.scene_audio import generate_scene_audio
from src.video.composer import VideoComposer
from src.visuals.shot_planner import plan_shots


logger = logging.getLogger(__name__)


class PipelineError(Exception):
    """Raised when pipeline execution, approval gating, or validation fails."""


def _default_job_store_for_state_path(state_path: Path) -> JobStore:
    if state_path.parent.parent.name == "pipeline":
        db_path = state_path.parent.parent.parent / "database" / "jobs.db"
    else:
        db_path = state_path.parent / "jobs.db"
    return JobStore(db_path)


def _persist_and_sync_state(
    state: PipelineState,
    state_path: Path,
    *,
    job_store: JobStore | None = None,
) -> Path:
    saved_path = save_state(state, state_path)
    store = job_store or _default_job_store_for_state_path(saved_path)
    try:
        store.sync_from_state(state, state_path=saved_path)
    except Exception as exc:
        logger.warning(
            "Failed to sync job '%s' to SQLite job store (%s): %s",
            state.job_id,
            store.db_path,
            exc,
        )
    return saved_path


def _sha256_json(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _release_vram_and_ram() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:40] or "job"


def _validate_manifest_files(manifest_path: Path, path_key: str, list_key: str = "scenes") -> bool:
    if not manifest_path.exists():
        return False
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    items = data.get(list_key)
    if not isinstance(items, list) or not items:
        return False
    return all(Path(str(s.get(path_key, ""))).exists() for s in items if isinstance(s, dict))


def approve_visuals(
    state_path: Path | str,
    *,
    notes: str = "",
    job_store: JobStore | None = None,
) -> PipelineState:
    """Explicitly approve generated shot visuals for a pipeline job."""
    path = Path(state_path)
    state = load_state(path)
    img_manifest_path = Path(state.stages["images"].get("output_path", ""))
    if not img_manifest_path.exists():
        raise PipelineError(f"Image manifest not found for visual approval: {img_manifest_path}")

    manifest_data = json.loads(img_manifest_path.read_text(encoding="utf-8"))
    shots = manifest_data.get("shots") or manifest_data.get("scenes") or []
    flagged = [s.get("shot_id") for s in shots if isinstance(s, dict) and s.get("needs_replacement")]
    if flagged:
        raise PipelineError(f"Cannot approve visuals while shots {flagged} require replacement")

    visual_hash = _sha256_json(img_manifest_path.read_text(encoding="utf-8"))
    state.visual_review = {
        "status": "approved",
        "notes": notes.strip(),
        "rejection_reason": "",
        "approved_hash": visual_hash,
    }
    _persist_and_sync_state(state, path, job_store=job_store)
    return state


def reject_visuals(
    state_path: Path | str,
    *,
    rejection_reason: str,
    notes: str = "",
    job_store: JobStore | None = None,
) -> PipelineState:
    """Reject generated shot visuals with an explicit reason."""
    if not rejection_reason.strip():
        raise PipelineError("A non-empty rejection_reason is required")
    path = Path(state_path)
    state = load_state(path)
    state.visual_review = {
        "status": "rejected",
        "notes": notes.strip(),
        "rejection_reason": rejection_reason.strip(),
        "approved_hash": "",
    }
    state.status = "pending_visual_review"
    _persist_and_sync_state(state, path, job_store=job_store)
    return state


def approve_video(
    state_path: Path | str,
    *,
    notes: str = "",
    job_store: JobStore | None = None,
) -> PipelineState:
    """Explicitly approve the final rendered video (never auto-publishes)."""
    path = Path(state_path)
    state = load_state(path)
    if not state.final_video_path or not Path(state.final_video_path).exists():
        raise PipelineError("Final video file does not exist for approval")
    state.video_review = {
        "status": "approved",
        "notes": notes.strip(),
        "rejection_reason": "",
        "approved_hash": _sha256_json(state.final_video_path),
    }
    state.status = "approved"
    _persist_and_sync_state(state, path, job_store=job_store)
    return state


def reject_video(
    state_path: Path | str,
    *,
    rejection_reason: str,
    notes: str = "",
    job_store: JobStore | None = None,
) -> PipelineState:
    """Reject the final rendered video with an explicit reason."""
    if not rejection_reason.strip():
        raise PipelineError("A non-empty rejection_reason is required")
    path = Path(state_path)
    state = load_state(path)
    state.video_review = {
        "status": "rejected",
        "notes": notes.strip(),
        "rejection_reason": rejection_reason.strip(),
        "approved_hash": "",
    }
    state.status = "rejected"
    _persist_and_sync_state(state, path, job_store=job_store)
    return state


class PipelineOrchestrator:
    """Coordinates all ScienceShorts-AI stages sequentially with atomic state persistence."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        *,
        script_generator: ScriptGenerator | None = None,
        tts: KokoroTTS | None = None,
        image_generator: ImageGenerator | None = None,
        transcriber: WhisperTranscriber | None = None,
        video_composer: VideoComposer | None = None,
        audio_mixer: AudioMixer | None = None,
        scene_audio_fn: Callable[..., dict[str, Any]] = generate_scene_audio,
        scene_images_fn: Callable[..., dict[str, Any]] = generate_scene_images,
        shot_planner_fn: Callable[..., dict[str, Any]] = plan_shots,
        shot_images_fn: Callable[..., dict[str, Any]] = generate_shot_images,
        transcribe_scenes_fn: Callable[..., dict[str, Any]] = transcribe_scenes,
        generate_captions_fn: Callable[..., dict[str, Any]] = generate_captions,
        generate_overlays_fn: Callable[..., dict[str, Any]] = generate_overlays_ass,
        job_store: JobStore | None = None,
        gemini_usage_store: GeminiUsageStore | None = None,
        gemini_client_factory: Callable[..., GeminiClient] | None = None,
        research_orchestrator: ResearchOrchestrator | None = None,
        enhanced_script_generator: EnhancedScriptGenerator | None = None,
    ) -> None:
        self._explicit_config = config is not None
        self._explicit_job_store = job_store is not None
        self.config = config or PipelineConfig()
        self.script_generator = script_generator
        self.tts = tts
        self.image_generator = image_generator
        self.transcriber = transcriber
        self.video_composer = video_composer
        self.audio_mixer = audio_mixer
        self._scene_audio_fn = scene_audio_fn
        self._scene_images_fn = scene_images_fn
        self._shot_planner_fn = shot_planner_fn
        self._shot_images_fn = shot_images_fn
        self._transcribe_scenes_fn = transcribe_scenes_fn
        self._generate_captions_fn = generate_captions_fn
        self._generate_overlays_fn = generate_overlays_fn
        self.job_store = job_store or JobStore(
            self.config.job_db_path or (self.config.outputs_root / "database" / "jobs.db")
        )
        self._gemini_usage_store = gemini_usage_store
        self._gemini_client_factory = gemini_client_factory
        self._research_orchestrator = research_orchestrator
        self._enhanced_script_generator = enhanced_script_generator

    def _get_gemini_usage_store(self) -> GeminiUsageStore:
        if self._gemini_usage_store is not None:
            return self._gemini_usage_store
        db_path = self.config.gemini_usage_db_path or (
            self.config.outputs_root / "database" / "gemini_usage.db"
        )
        model_limits = {
            model: GeminiQuotaLimits(
                rpm=limits.get("rpm"),
                rpd=limits.get("rpd"),
                tpm=limits.get("tpm"),
            )
            for model, limits in self.config.gemini_model_limits.items()
        }
        self._gemini_usage_store = GeminiUsageStore(
            db_path=db_path,
            model_limits=model_limits,
            reset_tz=ZoneInfo(self.config.gemini_quota_reset_timezone),
        )
        return self._gemini_usage_store

    def _make_gemini_client(self, *, feature: str, job_id: str) -> GeminiClient:
        usage_store = self._get_gemini_usage_store()
        if self._gemini_client_factory is not None:
            return self._gemini_client_factory(
                feature=feature,
                job_id=job_id,
                usage_tracker=usage_store,
            )
        return GeminiClient(
            usage_tracker=usage_store,
            feature=feature,
            job_id=job_id,
        )

    def _save_and_sync(self, state: PipelineState, state_path: Path) -> Path:
        return _persist_and_sync_state(state, state_path, job_store=self.job_store)

    def state_path_for(self, job_id: str) -> Path:
        """Return the canonical pipeline_state.json path for a job_id."""
        return self.config.outputs_root / "pipeline" / job_id / "pipeline_state.json"

    def start(
        self,
        topic: str,
        facts: list[str] | None = None,
        *,
        job_id: str | None = None,
    ) -> PipelineState:
        """Start a legacy or intelligent pipeline job depending on config.pipeline_mode."""
        if self.config.pipeline_mode == "intelligent":
            return self.start_research(topic, job_id=job_id)

        facts_list = list(facts or [])
        resolved_job_id = job_id or (
            f"{_slugify(topic)}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        )
        state_path = self.state_path_for(resolved_job_id)
        state = PipelineState(
            job_id=resolved_job_id,
            topic=topic,
            pipeline_mode="legacy",
            status="running",
            facts=facts_list,
            config_snapshot=self.config.to_dict(),
        )

        script_gen = self.script_generator or ScriptGenerator(
            model=self.config.ollama_model,
            output_dir=self.config.outputs_root / "scripts",
        )

        start_t = time.perf_counter()
        state.stages["script"]["status"] = "running"
        try:
            _script, _validation, saved_path = script_gen.generate(
                topic=topic,
                facts=facts_list,
                save=True,
            )
        except Exception as exc:
            state.status = "failed"
            state.stages["script"].update(
                {
                    "status": "failed",
                    "execution_time": round(time.perf_counter() - start_t, 3),
                    "error": str(exc),
                    "updated_at": utc_now_iso(),
                }
            )
            self._save_and_sync(state, state_path)
            raise PipelineError(f"Script generation failed: {exc}") from exc

        if saved_path is None:
            raise PipelineError("ScriptGenerator did not return a saved script path")

        state.script_path = str(saved_path)
        state.status = "pending_script_approval"
        state.stages["script"].update(
            {
                "status": "completed",
                "execution_time": round(time.perf_counter() - start_t, 3),
                "error": "",
                "input_hash": _sha256_json(
                    {"topic": topic, "facts": facts_list, "model": self.config.ollama_model}
                ),
                "output_path": str(saved_path),
                "updated_at": utc_now_iso(),
            }
        )
        self._save_and_sync(state, state_path)
        _release_vram_and_ram()
        return state

    def start_research(
        self,
        topic: str,
        *,
        job_id: str | None = None,
    ) -> PipelineState:
        """Create an intelligent job, run research/verification stages, and pause for evidence approval."""
        resolved_job_id = job_id or (
            f"{_slugify(topic)}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        )
        state_path = self.state_path_for(resolved_job_id)
        state = PipelineState(
            job_id=resolved_job_id,
            topic=topic,
            pipeline_mode="intelligent",
            status="running",
            config_snapshot=self.config.to_dict(),
        )
        # Persist job before making any external or Gemini API calls.
        self._save_and_sync(state, state_path)
        return self._run_research_stages(state, state_path)

    def _run_research_stages(
        self,
        state: PipelineState,
        state_path: Path,
    ) -> PipelineState:
        """Execute QueryPlanner -> ResearchOrchestrator -> EvidenceExtractor -> FactVerifier."""
        research_dir = self.config.outputs_root / "research"
        research_dir.mkdir(parents=True, exist_ok=True)

        # 1. Query planning
        qp_hash = _sha256_json({"topic": state.topic, "pipeline_mode": state.pipeline_mode})

        def _run_query_planning() -> Path:
            planner = QueryPlanner(
                gemini_client=self._make_gemini_client(
                    feature="query_planning",
                    job_id=state.job_id,
                )
            )
            plan = planner.plan(state.topic)
            out_path = research_dir / f"query_plan_{state.job_id}.json"
            out_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
            state.query_plan_path = str(out_path)
            return out_path

        qp_path = self._run_stage(
            state,
            state_path,
            "query_planning",
            qp_hash,
            lambda p: p.exists(),
            _run_query_planning,
        )
        state.query_plan_path = str(qp_path)
        query_plan = json.loads(qp_path.read_text(encoding="utf-8"))

        # 2. Research retrieval
        queries = list(query_plan.get("queries") or [])
        res_hash = _sha256_json({"topic": state.topic, "queries": queries})

        def _run_research() -> Path:
            orchestrator = self._research_orchestrator or ResearchOrchestrator(
                output_dir=research_dir,
            )
            report = orchestrator.research(state.topic, queries=queries, save=True)
            report_path = Path(str(report.get("report_path") or ""))
            if not report_path.exists():
                raise PipelineError("ResearchOrchestrator did not save a research report.")
            state.research_report_path = str(report_path)
            return report_path

        res_path = self._run_stage(
            state,
            state_path,
            "research",
            res_hash,
            lambda p: p.exists(),
            _run_research,
        )
        state.research_report_path = str(res_path)

        # 3. Evidence extraction
        required_evidence = list(query_plan.get("required_evidence") or [])
        scenario_assumptions = list(query_plan.get("scenario_assumptions") or [])
        res_text = res_path.read_text(encoding="utf-8")
        ev_hash = _sha256_json(
            {"research_report": res_text, "required_evidence": required_evidence}
        )

        def _run_evidence_extraction() -> Path:
            extractor = EvidenceExtractor(
                gemini_client=self._make_gemini_client(
                    feature="evidence_extraction",
                    job_id=state.job_id,
                ),
                output_dir=research_dir,
            )
            ev_report = extractor.extract(
                res_path,
                required_evidence=required_evidence,
                save=True,
                raise_on_error=True,
            )
            ev_path = Path(str(ev_report.get("report_path") or ""))
            if not ev_path.exists():
                raise PipelineError("EvidenceExtractor did not save an evidence report.")
            state.evidence_report_path = str(ev_path)
            return ev_path

        ev_path = self._run_stage(
            state,
            state_path,
            "evidence_extraction",
            ev_hash,
            lambda p: p.exists(),
            _run_evidence_extraction,
        )
        state.evidence_report_path = str(ev_path)

        # 4. Fact verification
        ev_text = ev_path.read_text(encoding="utf-8")
        ver_hash = _sha256_json(
            {
                "evidence_report": ev_text,
                "required_evidence": required_evidence,
                "scenario_assumptions": scenario_assumptions,
            }
        )

        def _run_verification() -> Path:
            verifier = FactVerifier(
                gemini_client=self._make_gemini_client(
                    feature="fact_verification",
                    job_id=state.job_id,
                ),
                output_dir=research_dir,
            )
            ver_report = verifier.verify(
                ev_path,
                res_path,
                required_evidence=required_evidence,
                scenario_assumptions=scenario_assumptions,
                save=True,
                raise_on_error=True,
            )
            ver_path = Path(str(ver_report.get("report_path") or ""))
            if not ver_path.exists():
                raise PipelineError("FactVerifier did not save a verification report.")
            state.verification_report_path = str(ver_path)
            if ver_report.get("status") == "insufficient_evidence":
                raise PipelineError(
                    ver_report.get("error")
                    or "Insufficient evidence: essential scientific claims could not be supported."
                )
            return ver_path

        ver_path = self._run_stage(
            state,
            state_path,
            "verification",
            ver_hash,
            lambda p: p.exists(),
            _run_verification,
        )
        state.verification_report_path = str(ver_path)
        ver_data = json.loads(ver_path.read_text(encoding="utf-8"))
        if ver_data.get("status") == "insufficient_evidence":
            state.status = "insufficient_evidence"
            self._save_and_sync(state, state_path)
            raise PipelineError(
                ver_data.get("error")
                or "Insufficient evidence: essential scientific claims could not be supported."
            )

        state.status = "pending_evidence_approval"
        self._save_and_sync(state, state_path)
        return state

    def _run_intelligent_script_stage(
        self,
        state: PipelineState,
        state_path: Path,
        input_hash: str,
    ) -> PipelineState:
        """Generate an evidence-grounded script for an approved intelligent job and pause for review."""
        record = state.stages["script"]
        record["status"] = "running"
        record["error"] = ""
        record["updated_at"] = utc_now_iso()
        state.status = "running"
        self._save_and_sync(state, state_path)

        start_t = time.perf_counter()
        try:
            reviewed_path = Path(str(state.reviewed_evidence_path))
            reviewed_data = json.loads(reviewed_path.read_text(encoding="utf-8"))
            approved_ids = [
                str(c.get("fact_id")).strip()
                for c in (reviewed_data.get("claims") or [])
                if isinstance(c, dict) and c.get("verified") is True and str(c.get("fact_id") or "").strip()
            ]
            enh_gen = self._enhanced_script_generator or EnhancedScriptGenerator(
                gemini_client=self._make_gemini_client(
                    feature="script_generation",
                    job_id=state.job_id,
                ),
                ollama_model=self.config.ollama_model,
                output_dir=self.config.outputs_root / "scripts",
            )
            script, _validation, saved_path = enh_gen.generate(
                reviewed_path,
                approved_fact_ids=approved_ids,
                human_approved=True,
                save=True,
            )
        except Exception as exc:
            record.update(
                {
                    "status": "failed",
                    "execution_time": round(time.perf_counter() - start_t, 3),
                    "error": str(exc),
                    "updated_at": utc_now_iso(),
                }
            )
            state.status = "failed"
            self._save_and_sync(state, state_path)
            raise PipelineError(f"Intelligent script generation failed: {exc}") from exc

        if saved_path is None:
            raise PipelineError("EnhancedScriptGenerator did not return a saved script path")

        state.script_path = str(saved_path)
        state.status = "pending_script_approval"
        record.update(
            {
                "status": "completed",
                "execution_time": round(time.perf_counter() - start_t, 3),
                "error": "",
                "input_hash": input_hash,
                "output_path": str(saved_path),
                "generation_metadata": dict(script.get("generation_metadata") or {}),
                "updated_at": utc_now_iso(),
            }
        )
        self._save_and_sync(state, state_path)
        _release_vram_and_ram()
        return state

    def _run_stage(
        self,
        state: PipelineState,
        state_path: Path,
        stage_name: str,
        input_hash: str,
        validator: Callable[[Path], bool],
        runner: Callable[[], Path],
    ) -> Path:
        record = state.stages[stage_name]
        existing_output = Path(record["output_path"]) if record.get("output_path") else None

        if (
            record.get("status") == "completed"
            and record.get("input_hash") == input_hash
            and existing_output is not None
            and validator(existing_output)
        ):
            return existing_output

        if record.get("status") == "completed" and record.get("input_hash") != input_hash:
            state.invalidate_from(stage_name)
            self._save_and_sync(state, state_path)

        record["status"] = "running"
        record["error"] = ""
        record["updated_at"] = utc_now_iso()
        self._save_and_sync(state, state_path)

        start_t = time.perf_counter()
        try:
            output_path = runner()
        except Exception as exc:
            record["status"] = "failed"
            record["execution_time"] = round(time.perf_counter() - start_t, 3)
            record["error"] = str(exc)
            record["updated_at"] = utc_now_iso()
            state.status = "failed"
            self._save_and_sync(state, state_path)
            raise PipelineError(f"Stage '{stage_name}' failed: {exc}") from exc

        record["status"] = "completed"
        record["execution_time"] = round(time.perf_counter() - start_t, 3)
        record["error"] = ""
        record["input_hash"] = input_hash
        record["output_path"] = str(output_path)
        record["updated_at"] = utc_now_iso()
        self._save_and_sync(state, state_path)
        return output_path

    def resume(self, state_path: Path | str) -> PipelineState:
        """Resume an approved pipeline job sequentially, reusing valid completed stages."""
        resolved_state_path = Path(state_path)
        if not resolved_state_path.exists():
            raise PipelineError(f"Pipeline state file not found: {resolved_state_path}")

        state = load_state(resolved_state_path)
        if not self._explicit_config and state.config_snapshot:
            self.config = PipelineConfig.from_dict(state.config_snapshot)
            if not self._explicit_job_store:
                self.job_store = JobStore(
                    self.config.job_db_path or (self.config.outputs_root / "database" / "jobs.db")
                )
        elif not self._explicit_config and not self._explicit_job_store:
            self.job_store = _default_job_store_for_state_path(resolved_state_path)

        if state.pipeline_mode == "intelligent":
            all_pre_completed = all(
                state.stages.get(s, {}).get("status") == "completed"
                and state.stages.get(s, {}).get("output_path")
                and Path(state.stages[s]["output_path"]).exists()
                for s in INTELLIGENT_PRE_STAGES
            )
            if not all_pre_completed:
                state = self._run_research_stages(state, resolved_state_path)
            if not has_valid_evidence_approval(state):
                was_approved = state.evidence_review.get("status") == "approved"
                if was_approved:
                    state.evidence_review = {
                        "status": "pending_review",
                        "notes": "",
                        "rejection_reason": "",
                        "approved_hash": "",
                        "original_report_hash": "",
                    }
                    state.reviewed_evidence_path = ""
                if state.evidence_review.get("status") != "rejected":
                    state.status = "pending_evidence_approval"
                self._save_and_sync(state, resolved_state_path)
                if was_approved:
                    raise PipelineError(
                        f"Evidence approval for job '{state.job_id}' is invalid because "
                        "verification or reviewed evidence files are missing or modified."
                    )
                raise PipelineError(
                    f"Evidence for job '{state.job_id}' is not approved "
                    f"(evidence_review.status={state.evidence_review.get('status')!r})"
                )

            script_input_hash = _sha256_json(
                {
                    "approved_hash": state.evidence_review.get("approved_hash", ""),
                    "original_report_hash": state.evidence_review.get("original_report_hash", ""),
                    "ollama_model": self.config.ollama_model,
                }
            )
            script_rec = state.stages.get("script", {})
            existing_script_raw = str(state.script_path or "").strip()
            existing_script_path = Path(existing_script_raw) if existing_script_raw else None
            if (
                script_rec.get("status") == "completed"
                and script_rec.get("input_hash") != script_input_hash
            ):
                state.invalidate_from("script")
                self._save_and_sync(state, resolved_state_path)

            needs_script_gen = (
                script_rec.get("status") in ("pending", "failed", "invalidated")
                or script_rec.get("input_hash") != script_input_hash
                or existing_script_path is None
                or not existing_script_path.exists()
                or not existing_script_path.is_file()
            )
            if needs_script_gen:
                return self._run_intelligent_script_stage(
                    state,
                    resolved_state_path,
                    script_input_hash,
                )

        script_path_raw = str(state.script_path or "").strip()
        script_path = Path(script_path_raw) if script_path_raw else None
        script_stage_status = str(state.stages.get("script", {}).get("status") or "pending")
        if (
            script_stage_status == "failed"
            or script_path is None
            or not script_path.exists()
            or not script_path.is_file()
        ):
            if state.facts:
                return self.start(state.topic, list(state.facts), job_id=state.job_id)
            raise PipelineError(
                f"Script file not found ({script_path_raw or '<empty>'}) and no saved facts are available to regenerate it."
            )

        script_data = json.loads(script_path.read_text(encoding="utf-8"))
        review_status = (script_data.get("review") or {}).get("status")
        if review_status != "approved":
            state.status = "pending_script_approval"
            self._save_and_sync(state, resolved_state_path)
            raise PipelineError(
                f"Script {script_path.name} is not approved (review.status={review_status!r})"
            )

        if script_stage_status != "completed":
            state.stages["script"]["status"] = "completed"
            state.stages["script"]["error"] = ""
            state.stages["script"]["output_path"] = str(script_path)
            state.stages["script"]["updated_at"] = utc_now_iso()

        state.status = "running"
        self._save_and_sync(state, resolved_state_path)
        script_id = script_path.stem

        # 1. Audio generation
        audio_hash = _sha256_json(
            {
                "script_id": script_id,
                "narrations": [s.get("narration") for s in script_data.get("scenes", [])],
                "voice": self.config.tts_voice,
                "speed": self.config.tts_speed,
            }
        )
        audio_manifest_path = self._run_stage(
            state,
            resolved_state_path,
            "audio",
            audio_hash,
            lambda p: _validate_manifest_files(p, "audio_path", "scenes"),
            lambda: Path(
                self._scene_audio_fn(
                    script_path,
                    tts=self.tts,
                    output_root=self.config.outputs_root / "audio",
                    voice=self.config.tts_voice,
                    speed=self.config.tts_speed,
                    script_id=script_id,
                )["manifest_path"]
            ),
        )
        _release_vram_and_ram()
        audio_manifest_bytes = audio_manifest_path.read_text(encoding="utf-8")

        # 2. Visual planning & image sourcing/generation
        shot_manifest_path: Path | None = None
        if self.config.use_multishot:
            plan_hash_payload: dict[str, Any] = {
                "script_id": script_id,
                "audio_manifest": audio_manifest_bytes,
                "prompts": [s.get("image_prompt") for s in script_data.get("scenes", [])],
                "narrations": [s.get("narration") for s in script_data.get("scenes", [])],
            }
            if state.pipeline_mode == "intelligent":
                plan_hash_payload["pipeline_mode"] = "intelligent"
                plan_hash_payload["approved_evidence_hash"] = state.evidence_review.get(
                    "approved_hash", ""
                )
                plan_hash_payload["verified_facts"] = script_data.get("verified_facts", [])
            plan_hash = _sha256_json(plan_hash_payload)

            def _run_shot_plan_stage() -> Path:
                planner_kwargs: dict[str, Any] = {
                    "output_root": self.config.outputs_root / "images",
                }
                if state.pipeline_mode == "intelligent":
                    sig = inspect.signature(self._shot_planner_fn)
                    if "gemini_client" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    ):
                        planner_kwargs["gemini_client"] = self._make_gemini_client(
                            feature="shot_planning",
                            job_id=state.job_id,
                        )
                plan_result = self._shot_planner_fn(
                    script_path,
                    audio_manifest_path,
                    **planner_kwargs,
                )
                out_path = Path(plan_result["manifest_path"])
                if "planning_metadata" in plan_result:
                    state.stages["shot_plan"]["planning_metadata"] = dict(
                        plan_result["planning_metadata"]
                    )
                return out_path

            shot_manifest_path = self._run_stage(
                state,
                resolved_state_path,
                "shot_plan",
                plan_hash,
                lambda p: p.exists(),
                _run_shot_plan_stage,
            )
            if "planning_metadata" not in state.stages["shot_plan"]:
                try:
                    sm_data = json.loads(shot_manifest_path.read_text(encoding="utf-8"))
                    if isinstance(sm_data, dict) and "planning_metadata" in sm_data:
                        state.stages["shot_plan"]["planning_metadata"] = dict(
                            sm_data["planning_metadata"]
                        )
                        self._save_and_sync(state, resolved_state_path)
                except (OSError, json.JSONDecodeError):
                    pass
            images_hash = _sha256_json(
                {
                    "shot_manifest": shot_manifest_path.read_text(encoding="utf-8"),
                }
            )
            image_manifest_path = self._run_stage(
                state,
                resolved_state_path,
                "images",
                images_hash,
                lambda p: _validate_manifest_files(p, "image_path", "shots"),
                lambda: Path(
                    self._shot_images_fn(
                        shot_manifest_path,
                        generator=self.image_generator
                        or ImageGenerator(
                            output_dir=self.config.outputs_root / "images" / script_id / "shots",
                            checkpoint=self.config.image_checkpoint,
                            width=self.config.image_width,
                            height=self.config.image_height,
                            steps=self.config.image_steps,
                            cfg=self.config.image_cfg,
                            sampler_name=self.config.image_sampler,
                            scheduler=self.config.image_scheduler,
                        ),
                        output_root=self.config.outputs_root / "images",
                    )["manifest_path"]
                ),
            )
            _release_vram_and_ram()

            img_manifest_text = image_manifest_path.read_text(encoding="utf-8")
            img_manifest_data = json.loads(img_manifest_text)
            flagged = [
                s.get("shot_id")
                for s in img_manifest_data.get("shots", [])
                if isinstance(s, dict) and s.get("needs_replacement")
            ]
            if flagged:
                state.visual_review["status"] = "pending_review"
                state.visual_review["approved_hash"] = ""
                state.status = "pending_visual_review"
                self._save_and_sync(state, resolved_state_path)
                raise PipelineError(
                    f"Shots {flagged} are marked needs_replacement; replace and approve visuals before continuing"
                )

            if self.config.require_visual_review:
                current_visual_hash = _sha256_json(img_manifest_text)
                if (
                    state.visual_review.get("status") != "approved"
                    or state.visual_review.get("approved_hash") != current_visual_hash
                ):
                    if (
                        state.visual_review.get("approved_hash")
                        and state.visual_review.get("approved_hash") != current_visual_hash
                    ):
                        state.visual_review["status"] = "pending_review"
                        state.visual_review["approved_hash"] = ""
                    state.status = "pending_visual_review"
                    self._save_and_sync(state, resolved_state_path)
                    raise PipelineError(
                        "Visual review approval required before continuing pipeline"
                    )
        else:
            state.stages["shot_plan"]["status"] = "completed"
            state.stages["shot_plan"]["updated_at"] = utc_now_iso()
            images_hash = _sha256_json(
                {
                    "script_id": script_id,
                    "prompts": [s.get("image_prompt") for s in script_data.get("scenes", [])],
                }
            )
            image_manifest_path = self._run_stage(
                state,
                resolved_state_path,
                "images",
                images_hash,
                lambda p: _validate_manifest_files(p, "image_path", "scenes"),
                lambda: Path(
                    self._scene_images_fn(
                        script_path,
                        generator=self.image_generator,
                        output_root=self.config.outputs_root / "images",
                        script_id=script_id,
                    )["manifest_path"]
                ),
            )
            _release_vram_and_ram()

        # 3. Word-level transcription
        transcription_hash = _sha256_json(
            {
                "audio_manifest": audio_manifest_bytes,
                "narrations": [s.get("narration") for s in script_data.get("scenes", [])],
            }
        )
        transcription_manifest_path = self._run_stage(
            state,
            resolved_state_path,
            "transcription",
            transcription_hash,
            lambda p: p.exists(),
            lambda: Path(
                self._transcribe_scenes_fn(
                    audio_manifest_path,
                    script_path=script_path,
                    transcriber=self.transcriber,
                    output_root=self.config.outputs_root / "subtitles",
                )["manifest_path"]
            ),
        )
        _release_vram_and_ram()

        t_data = json.loads(transcription_manifest_path.read_text(encoding="utf-8"))
        if t_data.get("needs_review") and not self.config.allow_transcription_mismatches:
            if not has_valid_transcription_review(
                t_data, audio_manifest_path=audio_manifest_path
            ):
                mismatched = t_data.get("mismatched_scenes", [])
                msg = f"Unresolved transcription mismatches in scenes {mismatched}; human review required"
                state.status = "paused_for_review"
                state.stages["transcription"]["error"] = msg
                self._save_and_sync(state, resolved_state_path)
                raise PipelineError(msg)

        # 4. Captions
        subtitles_path: Path | None = None
        if self.config.enable_subtitles:
            captions_hash = _sha256_json(
                {
                    "transcription": transcription_manifest_path.read_text(encoding="utf-8"),
                    "style": asdict(self.config.caption_style),
                }
            )
            subtitles_path = self._run_stage(
                state,
                resolved_state_path,
                "captions",
                captions_hash,
                lambda p: p.exists() and p.stat().st_size > 0,
                lambda: Path(
                    self._generate_captions_fn(
                        transcription_manifest_path,
                        style=self.config.caption_style,
                        output_root=self.config.outputs_root / "subtitles",
                        allow_mismatches=self.config.allow_transcription_mismatches,
                    )["output_path"]
                ),
            )
        else:
            state.stages["captions"]["status"] = "completed"
            state.stages["captions"]["updated_at"] = utc_now_iso()
            self._save_and_sync(state, resolved_state_path)

        # 5. Scientific overlays (optional)
        overlays_path: Path | None = None
        candidate_ov_manifest = (
            self.config.overlay_manifest_path
            or (self.config.outputs_root / "subtitles" / script_id / "overlay_manifest.json")
        )
        if self.config.use_multishot and self.config.enable_overlays and candidate_ov_manifest.exists():
            ov_hash = _sha256_json(candidate_ov_manifest.read_text(encoding="utf-8"))
            overlays_path = self._run_stage(
                state,
                resolved_state_path,
                "overlays",
                ov_hash,
                lambda p: p.exists() and p.stat().st_size > 0,
                lambda: Path(
                    self._generate_overlays_fn(
                        candidate_ov_manifest,
                        output_path=self.config.outputs_root / "subtitles" / script_id / "overlays.ass",
                    )["output_path"]
                ),
            )
        else:
            state.stages["overlays"]["status"] = "completed"
            state.stages["overlays"]["updated_at"] = utc_now_iso()
            self._save_and_sync(state, resolved_state_path)

        # 6. Video composition
        video_hash = _sha256_json(
            {
                "use_multishot": self.config.use_multishot,
                "audio_manifest": audio_manifest_bytes,
                "image_manifest": image_manifest_path.read_text(encoding="utf-8"),
                "shot_manifest": shot_manifest_path.read_text(encoding="utf-8") if shot_manifest_path else "",
                "subtitles": subtitles_path.read_text(encoding="utf-8") if subtitles_path else "",
                "overlays": overlays_path.read_text(encoding="utf-8") if overlays_path else "",
                "enable_animations": self.config.enable_animations,
                "enable_transitions": self.config.enable_transitions,
                "transition": self.config.transition,
                "transition_duration": self.config.transition_duration,
            }
        )
        composer = self.video_composer or VideoComposer(
            output_root=self.config.outputs_root / "videos",
            width=self.config.video_width,
            height=self.config.video_height,
            fps=self.config.video_fps,
        )
        attributions_holder: list[dict[str, Any]] = []

        def _compose_runner() -> Path:
            if self.config.use_multishot:
                assert shot_manifest_path is not None
                res = composer.compose_multishot(
                    audio_manifest_path,
                    shot_manifest_path,
                    image_manifest_path,
                    transition=self.config.transition,
                    transition_duration=self.config.transition_duration,
                    enable_transitions=self.config.enable_transitions,
                    subtitles_path=subtitles_path,
                    enable_subtitles=self.config.enable_subtitles,
                    overlays_path=overlays_path,
                    enable_overlays=self.config.enable_overlays,
                    output_filename=f"{script_id}_composed.mp4",
                )
            else:
                res = composer.compose(
                    audio_manifest_path,
                    image_manifest_path,
                    script_path=script_path,
                    enable_animations=self.config.enable_animations,
                    enable_transitions=self.config.enable_transitions,
                    transition=self.config.transition,
                    transition_duration=self.config.transition_duration,
                    subtitles_path=subtitles_path,
                    enable_subtitles=self.config.enable_subtitles,
                    output_filename=f"{script_id}_composed.mp4",
                )
            attributions_holder.extend(res.attributions)
            return res.output_path

        composed_video_path = self._run_stage(
            state,
            resolved_state_path,
            "video",
            video_hash,
            lambda p: p.exists() and p.stat().st_size > 0,
            _compose_runner,
        )
        if attributions_holder:
            state.attributions = attributions_holder

        # 7. Audio mixing & loudness normalization
        music_path = self.config.music_path if self.config.enable_music else None
        sfx_path = self.config.sfx_manifest_path if self.config.enable_sfx else None
        mix_hash = _sha256_json(
            {
                "composed_video": str(composed_video_path),
                "composed_size": composed_video_path.stat().st_size if composed_video_path.exists() else 0,
                "enable_music": self.config.enable_music,
                "music_path": str(music_path) if music_path else "",
                "enable_sfx": self.config.enable_sfx,
                "sfx_manifest": sfx_path.read_text(encoding="utf-8") if sfx_path and sfx_path.exists() else "",
                "audio_mix_config": asdict(self.config.audio_mix_config),
            }
        )
        mixer = self.audio_mixer or AudioMixer(config=self.config.audio_mix_config)
        final_video_path = self.config.outputs_root / "videos" / script_id / f"{script_id}_final.mp4"
        final_path = self._run_stage(
            state,
            resolved_state_path,
            "audio_mix",
            mix_hash,
            lambda p: p.exists() and p.stat().st_size > 0,
            lambda: mixer.mix(
                composed_video_path,
                final_video_path,
                music_path=music_path,
                sfx_manifest_path=sfx_path,
                config=self.config.audio_mix_config,
            ).output_path,
        )

        state.final_video_path = str(final_path)
        state.video_review = {
            "status": "pending_review",
            "notes": "",
            "rejection_reason": "",
            "approved_hash": "",
        }
        state.status = "pending_video_review"
        self._save_and_sync(state, resolved_state_path)
        return state
