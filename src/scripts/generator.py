"""Modular science YouTube Shorts script generator backed by OllamaClient."""

from __future__ import annotations

import gc
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.llm.ollama_client import OllamaClient, OllamaResponseError
from src.scripts.review import REVIEW_STATUSES, create_initial_review

SUPPORTED_ANIMATIONS: tuple[str, ...] = (
    "slow_zoom_in",
    "slow_zoom_out",
    "pan_left",
    "pan_right",
    "static",
)

SCENE_COUNT = 6
TARGET_DURATION_SECONDS = 45
TARGET_WORDS = 100
MIN_WORDS = 80
MAX_WORDS = 120
DEFAULT_VISUAL_STYLE = (
    "cinematic 3D scientific visualization, dramatic space and Earth lighting, "
    "high-detail realistic textures, 9:16 vertical composition"
)

LLM_SCRIPT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "scenes": {
            "type": "array",
            "minItems": SCENE_COUNT,
            "maxItems": SCENE_COUNT,
            "items": {
                "type": "object",
                "properties": {
                    "narration": {"type": "string"},
                    "image_prompt": {"type": "string"},
                    "fact_ids": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string"},
                    },
                },
                "required": ["narration", "image_prompt", "fact_ids"],
                "additionalProperties": False,
            },
        },
        "description": {"type": "string"},
        "hashtags": {
            "type": "array",
            "minItems": 3,
            "items": {"type": "string"},
        },
    },
    "required": ["title", "scenes", "description", "hashtags"],
    "additionalProperties": False,
}


class ScriptValidationError(ValueError):
    """Raised when a generated script fails structural or content validation."""

    def __init__(
        self,
        errors: list[str],
        raw_response: dict[str, Any] | None = None,
    ) -> None:
        self.errors = errors
        self.raw_response = raw_response
        super().__init__("; ".join(errors))


def count_words(text: str) -> int:
    """Count words in a narration string."""
    return len(re.findall(r"\b[\w'-]+\b", text))


def assign_fact_ids(facts: list[str]) -> list[dict[str, str]]:
    """Assign a unique deterministic ID (F1, F2, ...) to each supplied fact."""
    return [
        {"fact_id": f"F{idx}", "text": fact.strip()}
        for idx, fact in enumerate(facts, start=1)
    ]


def extract_hook(first_narration: str) -> str:
    """Extract the first sentence from scene 1's narration as the hook."""
    cleaned = " ".join(first_narration.strip().split())
    if not cleaned:
        return ""
    match = re.match(r"^(.+?[.!?])(?:\s+|$)", cleaned)
    return match.group(1).strip() if match else cleaned


def assign_animations(count: int) -> list[str]:
    """Deterministically assign varied supported animations across scenes."""
    sequence = ("slow_zoom_in", "pan_right", "slow_zoom_out", "pan_left", "slow_zoom_in", "static")
    return [sequence[i % len(sequence)] for i in range(count)]


def compute_scene_durations(
    word_counts: list[int],
    target_duration: int = TARGET_DURATION_SECONDS,
) -> list[float]:
    """Allocate scene durations proportional to narration word counts, summing to target."""
    total_words = sum(word_counts)
    if total_words <= 0 or not word_counts:
        return []

    durations: list[float] = []
    running = 0.0
    for count in word_counts[:-1]:
        dur = round(target_duration * (count / total_words), 1)
        dur = max(1.0, dur)
        durations.append(dur)
        running = round(running + dur, 1)

    last_dur = round(target_duration - running, 1)
    durations.append(max(1.0, last_dur))
    return durations


def _normalize_fact_ids(fact_ids: Any) -> list[str]:
    if not isinstance(fact_ids, list):
        return []
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in fact_ids:
        if isinstance(item, str):
            fid = item.strip()
            if fid and fid not in seen:
                seen.add(fid)
                cleaned.append(fid)
    return cleaned


def _has_excessive_repetition(text: str) -> bool:
    """Detect repeated 3-word phrases or consecutive duplicate words in generated text."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < 4:
        return False

    consecutive = 1
    for idx in range(1, len(tokens)):
        if tokens[idx] == tokens[idx - 1]:
            consecutive += 1
            if consecutive >= 4:
                return True
        else:
            consecutive = 1

    trigram_counts: dict[tuple[str, str, str], int] = {}
    for idx in range(len(tokens) - 2):
        gram = (tokens[idx], tokens[idx + 1], tokens[idx + 2])
        trigram_counts[gram] = trigram_counts.get(gram, 0) + 1
        if trigram_counts[gram] >= 3:
            return True
    return False


def _has_scene_specific_prompt(image_prompt: str, visual_style: str) -> bool:
    """Ensure image_prompt includes scene-specific description beyond the shared visual style."""
    norm_prompt = " ".join(image_prompt.lower().split())
    norm_style = " ".join(visual_style.lower().split())
    remainder = norm_prompt.replace(norm_style, "").strip(" ,.;:-")
    return count_words(remainder) >= 4


def _validate_raw_llm_output(
    raw: dict[str, Any],
    valid_fact_ids: set[str],
    visual_style: str = DEFAULT_VISUAL_STYLE,
) -> None:
    """Validate the minimal JSON returned by the LLM before Python assembly."""
    errors: list[str] = []

    title = raw.get("title")
    if not isinstance(title, str) or not title.strip():
        errors.append("'title' must be a non-empty string")

    description = raw.get("description")
    if not isinstance(description, str) or not description.strip():
        errors.append("'description' must be a non-empty string")

    hashtags = raw.get("hashtags")
    if (
        not isinstance(hashtags, list)
        or not hashtags
        or not all(isinstance(tag, str) and tag.strip() for tag in hashtags)
    ):
        errors.append("'hashtags' must be a non-empty list of non-empty strings")

    scenes = raw.get("scenes")
    total_words = 0
    if not isinstance(scenes, list):
        errors.append("'scenes' must be a list")
    else:
        if len(scenes) != SCENE_COUNT:
            errors.append(f"'scenes' must contain exactly {SCENE_COUNT} items (got {len(scenes)})")
        for idx, scene in enumerate(scenes, start=1):
            if not isinstance(scene, dict):
                errors.append(f"Scene {idx} must be an object")
                continue
            narration = scene.get("narration")
            if not isinstance(narration, str) or not narration.strip():
                errors.append(f"Scene {idx} 'narration' must be a non-empty string")
            else:
                total_words += count_words(narration)
            image_prompt = scene.get("image_prompt")
            if not isinstance(image_prompt, str) or not image_prompt.strip():
                errors.append(f"Scene {idx} 'image_prompt' must be a non-empty string")
            elif not _has_scene_specific_prompt(image_prompt, visual_style):
                errors.append(
                    f"Scene {idx} 'image_prompt' must describe the specific scene, "
                    "not only the shared visual style"
                )
            elif _has_excessive_repetition(image_prompt):
                errors.append(
                    f"Scene {idx} 'image_prompt' contains excessive phrase repetition; "
                    "keep it concise (20-40 words)"
                )
            elif count_words(image_prompt) > 60:
                errors.append(
                    f"Scene {idx} 'image_prompt' is too long ({count_words(image_prompt)} words); "
                    "keep descriptions concise (20-40 words)"
                )

            raw_fact_ids = scene.get("fact_ids")
            if not isinstance(raw_fact_ids, list) or not raw_fact_ids:
                errors.append(f"Scene {idx} 'fact_ids' must be a non-empty list")
            else:
                for fid in raw_fact_ids:
                    if not isinstance(fid, str) or fid.strip() not in valid_fact_ids:
                        errors.append(
                            f"Scene {idx} references unknown fact_id {fid!r} "
                            f"(valid: {sorted(valid_fact_ids)})"
                        )

    if not (MIN_WORDS <= total_words <= MAX_WORDS):
        errors.append(
            f"Total narration word count ({total_words}) must be between {MIN_WORDS} and {MAX_WORDS}"
        )

    if errors:
        raise ScriptValidationError(errors, raw_response=raw)


def assemble_script(
    raw: dict[str, Any],
    verified_facts: list[dict[str, str]],
) -> dict[str, Any]:
    """Assemble full script JSON with Python-computed fields, facts, and pending review."""
    raw_scenes: list[dict[str, Any]] = raw["scenes"]
    narrations = [" ".join(s["narration"].strip().split()) for s in raw_scenes]
    word_counts = [count_words(n) for n in narrations]
    durations = compute_scene_durations(word_counts, TARGET_DURATION_SECONDS)
    animations = assign_animations(len(raw_scenes))
    hook = extract_hook(narrations[0])

    scenes = [
        {
            "scene_id": idx,
            "estimated_duration": durations[idx - 1],
            "narration": narrations[idx - 1],
            "fact_ids": _normalize_fact_ids(raw_scenes[idx - 1]["fact_ids"]),
            "image_prompt": " ".join(raw_scenes[idx - 1]["image_prompt"].strip().split()),
            "animation": animations[idx - 1],
        }
        for idx in range(1, len(raw_scenes) + 1)
    ]

    return {
        "title": raw["title"].strip(),
        "hook": hook,
        "target_duration": TARGET_DURATION_SECONDS,
        "verified_facts": verified_facts,
        "scenes": scenes,
        "description": raw["description"].strip(),
        "hashtags": [tag.strip() for tag in raw["hashtags"]],
        "review": create_initial_review(),
    }


def validate_script(
    script: dict[str, Any],
    *,
    visual_style: str = DEFAULT_VISUAL_STYLE,
    min_words: int = MIN_WORDS,
    max_words: int = MAX_WORDS,
) -> dict[str, Any]:
    """Validate the assembled script and return validation metrics."""
    errors: list[str] = []

    required = (
        "title",
        "hook",
        "target_duration",
        "verified_facts",
        "scenes",
        "description",
        "hashtags",
        "review",
    )
    for field in required:
        if field not in script:
            errors.append(f"Missing required field '{field}'")

    if not isinstance(script.get("title"), str) or not script["title"].strip():
        errors.append("'title' must be a non-empty string")
    if not isinstance(script.get("hook"), str) or not script["hook"].strip():
        errors.append("'hook' must be a non-empty string")
    if script.get("target_duration") != TARGET_DURATION_SECONDS:
        errors.append(f"'target_duration' must be {TARGET_DURATION_SECONDS}")

    verified_facts = script.get("verified_facts")
    valid_fact_ids: set[str] = set()
    if not isinstance(verified_facts, list) or not verified_facts:
        errors.append("'verified_facts' must be a non-empty list")
    else:
        for idx, item in enumerate(verified_facts, start=1):
            if not isinstance(item, dict):
                errors.append(f"verified_facts[{idx - 1}] must be an object")
                continue
            fid = item.get("fact_id")
            text = item.get("text")
            if not isinstance(fid, str) or not fid.strip():
                errors.append(f"verified_facts[{idx - 1}] missing valid 'fact_id'")
            elif fid in valid_fact_ids:
                errors.append(f"Duplicate fact_id {fid!r} in 'verified_facts'")
            else:
                valid_fact_ids.add(fid)
            if not isinstance(text, str) or not text.strip():
                errors.append(f"verified_facts[{idx - 1}] missing valid 'text'")

    review = script.get("review")
    if not isinstance(review, dict):
        errors.append("'review' must be an object")
    else:
        status = review.get("status")
        if status not in REVIEW_STATUSES:
            errors.append(f"Invalid review status {status!r}")
        if status == "rejected" and not str(review.get("rejection_reason", "")).strip():
            errors.append("Rejected script must include a non-empty 'rejection_reason'")

    scenes = script.get("scenes")
    total_words = 0
    total_duration = 0.0
    if not isinstance(scenes, list) or len(scenes) != SCENE_COUNT:
        errors.append(f"'scenes' must contain exactly {SCENE_COUNT} items")
    else:
        for idx, scene in enumerate(scenes, start=1):
            if scene.get("scene_id") != idx:
                errors.append(f"Scene {idx} has invalid 'scene_id'")
            est = scene.get("estimated_duration")
            if not isinstance(est, (int, float)) or est <= 0:
                errors.append(f"Scene {idx} 'estimated_duration' must be positive")
            else:
                total_duration += float(est)
            narration = scene.get("narration", "")
            if not isinstance(narration, str) or not narration.strip():
                errors.append(f"Scene {idx} 'narration' must be a non-empty string")
            else:
                total_words += count_words(narration)
            if scene.get("animation") not in SUPPORTED_ANIMATIONS:
                errors.append(f"Scene {idx} has unsupported 'animation'")

            image_prompt = scene.get("image_prompt", "")
            if not isinstance(image_prompt, str) or not image_prompt.strip():
                errors.append(f"Scene {idx} 'image_prompt' must be a non-empty string")
            elif not _has_scene_specific_prompt(image_prompt, visual_style):
                errors.append(
                    f"Scene {idx} 'image_prompt' must describe the specific scene, "
                    "not only the shared visual style"
                )
            elif _has_excessive_repetition(image_prompt):
                errors.append(
                    f"Scene {idx} 'image_prompt' contains excessive phrase repetition; "
                    "keep it concise (20-40 words)"
                )
            elif count_words(image_prompt) > 60:
                errors.append(
                    f"Scene {idx} 'image_prompt' is too long ({count_words(image_prompt)} words); "
                    "keep descriptions concise (20-40 words)"
                )

            fact_ids = scene.get("fact_ids")
            if not isinstance(fact_ids, list) or not fact_ids:
                errors.append(f"Scene {idx} 'fact_ids' must be a non-empty list")
            else:
                for fid in fact_ids:
                    if not isinstance(fid, str) or fid not in valid_fact_ids:
                        errors.append(f"Scene {idx} references unknown fact_id {fid!r}")

        if script.get("hook") and scenes:
            if script["hook"] not in scenes[0].get("narration", ""):
                errors.append("First scene 'narration' must include 'hook'")

    if not (min_words <= total_words <= max_words):
        errors.append(
            f"Total narration word count ({total_words}) must be between {min_words} and {max_words}"
        )
    if round(total_duration, 1) != float(TARGET_DURATION_SECONDS):
        errors.append(
            f"Total estimated duration ({total_duration:.1f}s) must equal {TARGET_DURATION_SECONDS}s"
        )

    if errors:
        raise ScriptValidationError(errors, raw_response=script)

    return {
        "scene_count": len(scenes),
        "total_words": total_words,
        "total_estimated_duration": round(total_duration, 1),
        "word_count_range": [min_words, max_words],
        "fact_count": len(valid_fact_ids),
        "review_status": review["status"],
    }


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:48] or "script"


def save_script(
    script: dict[str, Any],
    topic: str,
    output_dir: Path | str = Path("outputs/scripts"),
) -> Path:
    """Save a validated script JSON to outputs/scripts/ and return the file path."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    file_path = target_dir / f"{_slugify(topic)}_{timestamp}.json"
    file_path.write_text(json.dumps(script, indent=2, ensure_ascii=False), encoding="utf-8")
    return file_path


def _build_prompt(
    topic: str,
    verified_facts: list[dict[str, str]],
    visual_style: str,
    feedback: str | None = None,
) -> str:
    target_words_per_scene = round(TARGET_WORDS / SCENE_COUNT)
    facts_block = "\n".join(f"{f['fact_id']}: {f['text']}" for f in verified_facts)
    prompt = (
        f"Topic: {topic}\n"
        f"Generate exactly {SCENE_COUNT} scenes.\n"
        f"Word budget: Aim for {TARGET_WORDS} total narration words across all {SCENE_COUNT} "
        f"scenes (~{target_words_per_scene} words per scene, acceptable range {MIN_WORDS}-{MAX_WORDS} words).\n"
        "Start scene 1's narration with a punchy opening hook sentence.\n\n"
        "Verified scientific facts (USE ONLY THESE FACTS in the narration; do NOT invent "
        f"new facts, numbers, or claims):\n{facts_block}\n\n"
        "Requirements:\n"
        "1. For each scene, set 'fact_ids' to a non-empty list of the exact fact IDs "
        "(e.g. [\"F1\"]) that support that scene's narration.\n"
        "2. For each scene, write a unique, concise 'image_prompt' of 20-40 words describing "
        f"the concrete subject, action, and setting, combined with this shared style: \"{visual_style}\". "
        "Never repeat phrases.\n"
        "3. Provide a concise YouTube Shorts 'title', 'description', and 4-6 relevant 'hashtags' "
        "starting with '#'.\n"
    )
    if feedback:
        prompt += (
            "\nPREVIOUS ATTEMPT FAILED VALIDATION. Follow these stricter rules:\n"
            f"{feedback}\n"
            f"Target ~{TARGET_WORDS} total narration words ({MIN_WORDS}-{MAX_WORDS} acceptable), "
            "use only valid fact IDs, keep every 'image_prompt' concise (20-40 words) with NO repeated phrases, "
            "and return complete, valid JSON.\n"
        )
    return prompt


class ScriptGenerator:
    """Generates and validates science YouTube Shorts scripts via OllamaClient."""

    def __init__(
        self,
        client: OllamaClient | None = None,
        model: str | None = None,
        visual_style: str = DEFAULT_VISUAL_STYLE,
        output_dir: Path | str = Path("outputs/scripts"),
    ) -> None:
        self.client = client or OllamaClient()
        self.model = model
        self.visual_style = visual_style
        self.output_dir = Path(output_dir)

    def generate(
        self,
        topic: str,
        facts: list[str],
        *,
        model: str | None = None,
        save: bool = True,
    ) -> tuple[dict[str, Any], dict[str, Any], Path | None]:
        """Generate, assemble, validate (max 1 retry), and optionally save a script."""
        if not topic.strip():
            raise ValueError("topic must be a non-empty string")
        if not facts or not all(isinstance(f, str) and f.strip() for f in facts):
            raise ValueError("facts must be a non-empty list of non-empty strings")

        verified_facts = assign_fact_ids(facts)
        valid_fact_ids = {f["fact_id"] for f in verified_facts}
        selected_model = model or self.model

        system_prompt = (
            "You are a science YouTube Shorts scriptwriter. "
            "Follow the JSON schema strictly. Use ONLY the provided verified facts for narration, "
            "reference supporting fact_ids for every scene, keep total narration around 100 words "
            "(80-120 words), and write a distinct, concise 20-40 word image_prompt for each scene without repeating phrases."
        )

        feedback: str | None = None
        last_error: Exception | None = None

        for attempt in range(3):
            prompt = _build_prompt(
                topic=topic,
                verified_facts=verified_facts,
                visual_style=self.visual_style,
                feedback=feedback,
            )
            try:
                raw = self.client.generate_json(
                    prompt=prompt,
                    schema=LLM_SCRIPT_SCHEMA,
                    system=system_prompt,
                    model=selected_model,
                    options={
                        "temperature": 0.4,
                        "repeat_penalty": 1.2,
                        "repeat_last_n": 128,
                        "num_predict": 1200,
                    },
                )
                _validate_raw_llm_output(
                    raw,
                    valid_fact_ids=valid_fact_ids,
                    visual_style=self.visual_style,
                )
                script = assemble_script(raw, verified_facts=verified_facts)
                validation = validate_script(script, visual_style=self.visual_style)
                saved_path = (
                    save_script(script, topic=topic, output_dir=self.output_dir)
                    if save
                    else None
                )
                return script, validation, saved_path
            except (OllamaResponseError, ScriptValidationError) as exc:
                last_error = exc
                if attempt < 2:
                    feedback = str(exc)[:300]
                    continue
                raise
            finally:
                gc.collect()

        assert last_error is not None  # pragma: no cover
        raise last_error
