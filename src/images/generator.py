"""Reusable local Stable Diffusion 1.5 image generator backed by ComfyUI."""

from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.images.comfyui_client import ComfyUIClient, ComfyUIError

DEFAULT_CHECKPOINT = "v1-5-pruned-emaonly.safetensors"
DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 896
DEFAULT_BATCH_SIZE = 1
DEFAULT_STEPS = 25
DEFAULT_CFG = 7.0
DEFAULT_SAMPLER = "dpmpp_2m"
DEFAULT_SCHEDULER = "karras"
DEFAULT_DENOISE = 1.0
DEFAULT_NEGATIVE_PROMPT = "blurry, low quality, watermark, text, deformed, bad anatomy"
DEFAULT_WORKFLOW_PATH = Path(__file__).resolve().parent.parent.parent / "workflows" / "sd15_text_to_image_api.json"


@dataclass(frozen=True)
class ImageResult:
    """Metadata returned after generating and saving a single image."""

    output_path: Path
    seed: int
    width: int
    height: int
    generation_time: float


class ImageGenerator:
    """Generates one SD 1.5 image at a time using a local ComfyUI server."""

    def __init__(
        self,
        client: ComfyUIClient | None = None,
        workflow_path: Path | str = DEFAULT_WORKFLOW_PATH,
        output_dir: Path | str = Path("outputs/images"),
        checkpoint: str = DEFAULT_CHECKPOINT,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        steps: int = DEFAULT_STEPS,
        cfg: float = DEFAULT_CFG,
        sampler_name: str = DEFAULT_SAMPLER,
        scheduler: str = DEFAULT_SCHEDULER,
        denoise: float = DEFAULT_DENOISE,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    ) -> None:
        self.client = client or ComfyUIClient()
        self.workflow_path = Path(workflow_path)
        self.output_dir = Path(output_dir)
        self.checkpoint = checkpoint
        self.width = width
        self.height = height
        self.steps = steps
        self.cfg = cfg
        self.sampler_name = sampler_name
        self.scheduler = scheduler
        self.denoise = denoise
        self.negative_prompt = negative_prompt

    def _load_workflow_template(self) -> dict[str, Any]:
        if not self.workflow_path.exists():
            raise ComfyUIError(f"Workflow template not found: {self.workflow_path}")
        try:
            data = json.loads(self.workflow_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ComfyUIError(f"Failed to load workflow template {self.workflow_path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ComfyUIError(f"Workflow template must be a JSON object: {self.workflow_path}")
        return data

    def build_workflow(
        self,
        positive_prompt: str,
        *,
        negative_prompt: str | None = None,
        seed: int | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        sampler_name: str | None = None,
        scheduler: str | None = None,
        denoise: float | None = None,
        checkpoint: str | None = None,
    ) -> tuple[dict[str, Any], int, int, int, str]:
        """Populate a copy of the SD 1.5 API workflow with the requested parameters."""
        if not isinstance(positive_prompt, str) or not positive_prompt.strip():
            raise ValueError("positive_prompt must be a non-empty string")

        eff_negative = self.negative_prompt if negative_prompt is None else negative_prompt
        eff_seed = random.randint(0, 2**32 - 1) if seed is None else int(seed)
        eff_width = self.width if width is None else int(width)
        eff_height = self.height if height is None else int(height)
        eff_steps = self.steps if steps is None else int(steps)
        eff_cfg = self.cfg if cfg is None else float(cfg)
        eff_sampler = self.sampler_name if sampler_name is None else sampler_name
        eff_scheduler = self.scheduler if scheduler is None else scheduler
        eff_denoise = self.denoise if denoise is None else float(denoise)
        eff_checkpoint = self.checkpoint if checkpoint is None else checkpoint

        if eff_width <= 0 or eff_height <= 0 or eff_width % 8 != 0 or eff_height % 8 != 0:
            raise ValueError(f"width and height must be positive multiples of 8 (got {eff_width}x{eff_height})")
        if eff_steps < 1:
            raise ValueError(f"steps must be >= 1 (got {eff_steps})")
        if eff_cfg <= 0:
            raise ValueError(f"cfg must be > 0 (got {eff_cfg})")
        if not (0.0 < eff_denoise <= 1.0):
            raise ValueError(f"denoise must be in (0, 1.0] (got {eff_denoise})")

        workflow = copy.deepcopy(self._load_workflow_template())
        workflow["1"]["inputs"]["ckpt_name"] = eff_checkpoint
        workflow["2"]["inputs"]["text"] = positive_prompt.strip()
        workflow["3"]["inputs"]["text"] = eff_negative.strip()
        workflow["4"]["inputs"]["width"] = eff_width
        workflow["4"]["inputs"]["height"] = eff_height
        workflow["4"]["inputs"]["batch_size"] = DEFAULT_BATCH_SIZE
        workflow["5"]["inputs"]["seed"] = eff_seed
        workflow["5"]["inputs"]["steps"] = eff_steps
        workflow["5"]["inputs"]["cfg"] = eff_cfg
        workflow["5"]["inputs"]["sampler_name"] = eff_sampler
        workflow["5"]["inputs"]["scheduler"] = eff_scheduler
        workflow["5"]["inputs"]["denoise"] = eff_denoise

        return workflow, eff_seed, eff_width, eff_height, eff_checkpoint

    def generate(
        self,
        positive_prompt: str,
        *,
        output_path: Path | str | None = None,
        negative_prompt: str | None = None,
        seed: int | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        cfg: float | None = None,
        sampler_name: str | None = None,
        scheduler: str | None = None,
        denoise: float | None = None,
        checkpoint: str | None = None,
    ) -> ImageResult:
        """Generate a single image via ComfyUI, save it to disk, and return metadata."""
        workflow, eff_seed, eff_width, eff_height, eff_checkpoint = self.build_workflow(
            positive_prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            sampler_name=sampler_name,
            scheduler=scheduler,
            denoise=denoise,
            checkpoint=checkpoint,
        )

        self.client.check_checkpoint(eff_checkpoint)

        start = time.perf_counter()
        prompt_id = self.client.queue_prompt(workflow)
        images = self.client.wait_for_images(prompt_id)
        first = images[0]
        image_bytes = self.client.fetch_image(
            first["filename"],
            subfolder=first.get("subfolder", ""),
            image_type=first.get("type", "output"),
        )
        elapsed = round(time.perf_counter() - start, 3)

        if output_path is not None:
            target_path = Path(output_path)
        else:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            target_path = self.output_dir / f"sd15_{timestamp}_{eff_seed}.png"

        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(image_bytes)

        return ImageResult(
            output_path=target_path,
            seed=eff_seed,
            width=eff_width,
            height=eff_height,
            generation_time=elapsed,
        )
