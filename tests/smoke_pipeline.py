"""End-to-end smoke test CLI for the enhanced Phase 7A PipelineOrchestrator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import PipelineConfig, PipelineError, PipelineOrchestrator, load_state  # noqa: E402
from src.video.ffmpeg_client import FFmpegClient, FFmpegError  # noqa: E402

TOPIC = "What if the Sun suddenly disappeared?"

VERIFIED_FACTS = [
    "Sunlight takes approximately 8 minutes and 20 seconds to travel from the Sun to Earth.",
    "Without the Sun's gravity, Earth would stop orbiting and travel in a straight line into interstellar space.",
    "Without solar radiation, Earth's average surface temperature would drop rapidly within days and freeze oceans at the surface over time.",
    "Without sunlight, photosynthesis would stop, collapsing most surface food chains.",
    "Deep ocean ecosystems near hydrothermal vents could survive temporarily using geothermal energy.",
    "The sudden disappearance of the Sun is a hypothetical thought experiment, not a possible physical event.",
]


def _build_orchestrator(*, legacy: bool = False) -> PipelineOrchestrator:
    config = PipelineConfig(
        outputs_root=PROJECT_ROOT / "outputs",
        ollama_model="qwen2.5:3b",
        use_multishot=not legacy,
        require_visual_review=not legacy,
    )
    return PipelineOrchestrator(config=config)


def _cmd_start(job_id: str | None, *, legacy: bool) -> int:
    orch = _build_orchestrator(legacy=legacy)
    try:
        state = orch.start(TOPIC, VERIFIED_FACTS, job_id=job_id)
    except PipelineError as exc:
        print(f"[FAIL] Pipeline start failed: {exc}", file=sys.stderr)
        return 1

    state_path = orch.state_path_for(state.job_id)
    script_data = json.loads(Path(state.script_path).read_text(encoding="utf-8"))

    print("[OK] Pipeline started and paused at script approval gate.")
    print(f"Job ID:      {state.job_id}")
    print(f"Status:      {state.status}")
    print(f"Progress:    {state.progress:.3f}")
    print(f"State path:  {state_path}")
    print(f"Script path: {state.script_path}")
    print(f"\nTitle: {script_data.get('title')}")
    print(f"Hook:  {script_data.get('hook')}")
    print("\nGenerated Narration by Scene (for manual review):")
    for scene in script_data.get("scenes", []):
        print(
            f"  Scene {scene['scene_id']} (facts={scene.get('fact_ids')}, "
            f"est={scene.get('estimated_duration')}s): {scene.get('narration')}"
        )
    return 0


def _cmd_resume(state_path: str, *, legacy: bool) -> int:
    orch = _build_orchestrator(legacy=legacy)
    try:
        state = orch.resume(state_path)
    except PipelineError as exc:
        current = load_state(state_path) if Path(state_path).exists() else None
        print(f"[PAUSED/STOPPED] {exc}", file=sys.stderr)
        if current is not None:
            print(f"Job status:    {current.status}", file=sys.stderr)
            print(f"Visual review: {current.visual_review.get('status')}", file=sys.stderr)
            img_manifest = current.stages.get("images", {}).get("output_path")
            if img_manifest:
                print(f"Images manifest: {img_manifest}", file=sys.stderr)
        return 1

    print("[OK] Pipeline resumed and completed (awaiting human video review).")
    print(f"Job ID:       {state.job_id}")
    print(f"Status:       {state.status}")
    print(f"Video review: {state.video_review.get('status')}")
    print(f"Final video:  {state.final_video_path}")
    print("\nStage Timings & Artifacts:")
    for name, info in state.stages.items():
        print(
            f"  {name:14s}: status={info.get('status')} "
            f"time={info.get('execution_time', 0.0):.3f}s "
            f"output={info.get('output_path')}"
        )

    if state.attributions:
        print("\nPreserved External Attributions:")
        for attr in state.attributions:
            print(f"  Shot {attr.get('shot_id')}: {attr.get('credit')} ({attr.get('license')})")

    final_path = Path(state.final_video_path)
    if final_path.exists():
        try:
            probe = FFmpegClient().probe_video(final_path)
            size = final_path.stat().st_size
            print("\nFinal Video Specifications:")
            print(f"  Resolution:  {probe['width']}x{probe['height']} @ {probe['fps']} FPS")
            print(f"  Codecs:      {probe['video_codec']} / {probe['audio_codec']} ({probe['pix_fmt']})")
            print(f"  Duration:    {probe['duration']:.3f}s")
            print(f"  File size:   {size} bytes")
        except FFmpegError as exc:
            print(f"[WARN] Could not probe final video: {exc}", file=sys.stderr)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="ScienceShorts-AI Phase 7A pipeline smoke test")
    parser.add_argument("--legacy", action="store_true", help="Run legacy single-image pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_start = sub.add_parser("start", help="Generate script and pause for approval")
    p_start.add_argument("--job-id", default=None, help="Optional job ID")

    p_resume = sub.add_parser("resume", help="Resume an approved pipeline job")
    p_resume.add_argument("--state", required=True, help="Path to pipeline_state.json")

    args = parser.parse_args()
    if args.command == "start":
        return _cmd_start(args.job_id, legacy=args.legacy)
    return _cmd_resume(args.state, legacy=args.legacy)


if __name__ == "__main__":
    raise SystemExit(main())
