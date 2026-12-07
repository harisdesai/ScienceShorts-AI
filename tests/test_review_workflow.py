"""Deterministic unit tests for script validation, fact IDs, and review workflow."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.scripts.generator import (  # noqa: E402
    DEFAULT_VISUAL_STYLE,
    ScriptGenerator,
    ScriptValidationError,
    assemble_script,
    assign_fact_ids,
    validate_script,
)
from src.scripts.review import (  # noqa: E402
    ReviewError,
    edit_script_file,
    review_script_file,
    update_review_status,
)


def _sample_facts() -> list[str]:
    return [
        "Fact one about tides.",
        "Fact two about moonlight.",
        "Fact three about axial tilt.",
    ]


def _sample_raw_llm_output() -> dict:
    # 16 words per scene * 6 scenes = 96 words (within 90-110).
    return {
        "title": "What If the Moon Vanished?",
        "scenes": [
            {
                "narration": "What if the Moon vanished tonight? Earth's ocean tides would shrink dramatically without lunar gravity pulling.",
                "image_prompt": "Earth in dark space without the Moon, 9:16 vertical.",
                "fact_ids": ["F1"],
            },
            {
                "narration": "Without the Moon reflecting sunlight, nights across the entire planet would immediately become much darker.",
                "image_prompt": "Dark night sky over Earth's oceans, 9:16 vertical.",
                "fact_ids": ["F2"],
            },
            {
                "narration": "Nocturnal animals and marine species would lose vital moonlight cues used for navigation and survival.",
                "image_prompt": "Nocturnal wildlife under starlight, 9:16 vertical.",
                "fact_ids": ["F2"],
            },
            {
                "narration": "Over millions of years, Earth's axial tilt would wobble dramatically without the Moon stabilizing it.",
                "image_prompt": "Tilted Earth axis diagram in space, 9:16 vertical.",
                "fact_ids": ["F3"],
            },
            {
                "narration": "Extreme shifts in Earth's tilt would trigger severe and unpredictable climate swings across all seasons.",
                "image_prompt": "Extreme weather patterns across Earth's continents, 9:16 vertical.",
                "fact_ids": ["F3"],
            },
            {
                "narration": "Even Earth's day length would stop lengthening because lunar tidal friction would no longer exist.",
                "image_prompt": "Spinning Earth from orbit, 9:16 vertical.",
                "fact_ids": ["F1"],
            },
        ],
        "description": "Science short exploring what happens if the Moon disappeared.",
        "hashtags": ["#Science", "#Space", "#Moon"],
    }


class TestReviewWorkflow(unittest.TestCase):
    def test_assign_fact_ids_and_default_pending_review(self) -> None:
        facts = assign_fact_ids(_sample_facts())
        self.assertEqual(
            facts,
            [
                {"fact_id": "F1", "text": "Fact one about tides."},
                {"fact_id": "F2", "text": "Fact two about moonlight."},
                {"fact_id": "F3", "text": "Fact three about axial tilt."},
            ],
        )

        script = assemble_script(_sample_raw_llm_output(), verified_facts=facts)
        self.assertEqual(script["review"]["status"], "pending_review")
        self.assertEqual(script["verified_facts"], facts)
        self.assertEqual(script["hook"], "What if the Moon vanished tonight?")

        metrics = validate_script(script)
        self.assertEqual(metrics["scene_count"], 6)
        self.assertEqual(metrics["total_estimated_duration"], 45.0)
        self.assertEqual(metrics["review_status"], "pending_review")
        self.assertEqual(metrics["word_count_range"], [80, 120])
        self.assertTrue(80 <= metrics["total_words"] <= 120)

    def test_validation_rejects_unknown_fact_id(self) -> None:
        facts = assign_fact_ids(_sample_facts())
        script = assemble_script(_sample_raw_llm_output(), verified_facts=facts)
        script["scenes"][2]["fact_ids"] = ["F99"]

        with self.assertRaises(ScriptValidationError) as ctx:
            validate_script(script)
        self.assertIn("unknown fact_id 'F99'", str(ctx.exception))

    def test_validation_rejects_missing_fact_ids(self) -> None:
        facts = assign_fact_ids(_sample_facts())
        script = assemble_script(_sample_raw_llm_output(), verified_facts=facts)
        script["scenes"][0]["fact_ids"] = []

        with self.assertRaises(ScriptValidationError) as ctx:
            validate_script(script)
        self.assertIn("fact_ids", str(ctx.exception))

    def test_validation_rejects_word_count_out_of_bounds(self) -> None:
        facts = assign_fact_ids(_sample_facts())
        script = assemble_script(_sample_raw_llm_output(), verified_facts=facts)
        for scene in script["scenes"]:
            scene["narration"] = "Too short."
        script["hook"] = "Too short."

        with self.assertRaises(ScriptValidationError) as ctx:
            validate_script(script)
        self.assertIn("word count", str(ctx.exception))

    def test_validation_rejects_style_only_image_prompt(self) -> None:
        facts = assign_fact_ids(_sample_facts())
        script = assemble_script(_sample_raw_llm_output(), verified_facts=facts)
        script["scenes"][1]["image_prompt"] = DEFAULT_VISUAL_STYLE

        with self.assertRaises(ScriptValidationError) as ctx:
            validate_script(script)
        self.assertIn("specific scene", str(ctx.exception))

    def test_configurable_model_forwarded_to_client(self) -> None:
        class _StubClient:
            def __init__(self) -> None:
                self.seen_model: str | None = None

            def generate_json(self, **kwargs):  # type: ignore[no-untyped-def]
                self.seen_model = kwargs.get("model")
                return _sample_raw_llm_output()

        stub = _StubClient()
        generator = ScriptGenerator(client=stub, model="qwen2.5:7b")  # type: ignore[arg-type]
        script, validation, saved = generator.generate(
            topic="Moon",
            facts=_sample_facts(),
            save=False,
        )
        self.assertIsNone(saved)
        self.assertEqual(stub.seen_model, "qwen2.5:7b")
        self.assertEqual(validation["review_status"], "pending_review")
        self.assertEqual(script["review"]["status"], "pending_review")

    def test_review_transitions_and_rejection_reason(self) -> None:
        facts = assign_fact_ids(_sample_facts())
        base_script = assemble_script(_sample_raw_llm_output(), verified_facts=facts)

        # pending_review -> approved
        approved = update_review_status(
            copy.deepcopy(base_script),
            "approved",
            notes="Verified all claims against NASA fact sheet.",
        )
        self.assertEqual(approved["review"]["status"], "approved")
        self.assertEqual(approved["review"]["notes"], "Verified all claims against NASA fact sheet.")
        self.assertEqual(approved["review"]["rejection_reason"], "")

        # pending_review -> rejected requires reason
        with self.assertRaises(ReviewError):
            update_review_status(copy.deepcopy(base_script), "rejected", rejection_reason="   ")

        rejected = update_review_status(
            copy.deepcopy(base_script),
            "rejected",
            notes="Needs tighter wording in scene 5.",
            rejection_reason="Scene 5 overstates climate impact.",
        )
        self.assertEqual(rejected["review"]["status"], "rejected")
        self.assertEqual(rejected["review"]["rejection_reason"], "Scene 5 overstates climate impact.")

        # rejected -> pending_review
        reopened = update_review_status(rejected, "pending_review", notes="Revised scene 5.")
        self.assertEqual(reopened["review"]["status"], "pending_review")
        self.assertEqual(reopened["review"]["rejection_reason"], "")

        # invalid transition: approved -> approved
        with self.assertRaises(ReviewError):
            update_review_status(approved, "approved")

        # unknown status
        with self.assertRaises(ReviewError):
            update_review_status(copy.deepcopy(base_script), "published")

    def test_review_script_file_persistence(self) -> None:
        facts = assign_fact_ids(_sample_facts())
        script = assemble_script(_sample_raw_llm_output(), verified_facts=facts)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sample.json"
            path.write_text(json.dumps(script, indent=2), encoding="utf-8")

            updated = review_script_file(
                path,
                "approved",
                notes="Human reviewer approved.",
            )
            self.assertEqual(updated["review"]["status"], "approved")

            reloaded = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(reloaded["review"]["status"], "approved")
            self.assertEqual(reloaded["review"]["notes"], "Human reviewer approved.")

    def test_edit_script_file_revalidates_recalculates_and_resets_approval(self) -> None:
        facts = assign_fact_ids(_sample_facts())
        script = assemble_script(_sample_raw_llm_output(), verified_facts=facts)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "editable.json"
            path.write_text(json.dumps(script, indent=2), encoding="utf-8")
            review_script_file(path, "approved", notes="Initial approval")

            # Valid edit resets review to pending_review, preserves verified_facts, updates hook & durations
            edited = edit_script_file(
                path,
                title="Updated Moon Short",
                scene_edits={
                    1: {
                        "narration": "What if Earth lost the Moon? Ocean tides would shrink dramatically across the entire globe.",
                        "image_prompt": "cinematic 3D scientific visualization, receding ocean tides under starlight, 9:16 vertical composition",
                        "fact_ids": ["F1", "F2"],
                    }
                },
                notes="Corrected scene 1",
            )
            self.assertEqual(edited["title"], "Updated Moon Short")
            self.assertEqual(edited["hook"], "What if Earth lost the Moon?")
            self.assertEqual(edited["verified_facts"], facts)
            self.assertEqual(edited["review"]["status"], "pending_review")
            self.assertEqual(edited["scenes"][0]["fact_ids"], ["F1", "F2"])
            self.assertEqual(round(sum(s["estimated_duration"] for s in edited["scenes"]), 1), 45.0)

            # Invalid edit (unknown fact_id) raises and leaves file untouched
            snapshot = path.read_text(encoding="utf-8")
            with self.assertRaises(ScriptValidationError):
                edit_script_file(path, scene_edits={2: {"fact_ids": ["F99"]}})
            self.assertEqual(path.read_text(encoding="utf-8"), snapshot)


if __name__ == "__main__":
    unittest.main()
