"""Offline unit tests for episode_renderer instruction mapping and timeline conversion."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from src.entertainment.blender.episode_renderer import (
    EpisodeRenderError,
    build_render_plan,
    load_and_validate_episode,
    seconds_to_frame,
    time_range_to_frames,
)
from src.entertainment.episode_schema import EpisodeValidationError, validate_episode
from src.entertainment.story_director import get_gravity_episode_fixture


class TestEpisodeRenderer(unittest.TestCase):
    def test_timeline_conversion_seconds_to_frames(self) -> None:
        self.assertEqual(seconds_to_frame(0.0, fps=24), 1)
        self.assertEqual(seconds_to_frame(1.5, fps=24), 37)
        self.assertEqual(seconds_to_frame(28.0, fps=24), 673)
        start, dur = time_range_to_frames(1.5, 6.0, fps=24)
        self.assertEqual((start, dur), (37, 108))

    def test_build_render_plan_for_gravity_fixture(self) -> None:
        episode = validate_episode(get_gravity_episode_fixture())
        plan = build_render_plan(episode, fps=24)

        self.assertEqual(plan.title, "Someone Uninstalled Gravity")
        self.assertEqual(plan.fps, 24)
        self.assertEqual(plan.total_frames, 672)
        self.assertEqual(len(plan.scenes), 8)

        # Scene 1: 0.0..4.0 -> frames 1..97
        s1 = plan.scenes[0]
        self.assertEqual((s1.start_frame, s1.end_frame), (1, 97))
        self.assertEqual(s1.camera.function, "character_closeup_shot")
        self.assertEqual([e.effect for e in s1.effects], ["gravity_panel_activate", "gravity_off"])
        self.assertEqual(s1.effects[1].start_frame, 37)  # 1.5s * 24 + 1

        # Scene 8: gravity_500 + camera_shake payoff
        s8 = plan.scenes[7]
        self.assertEqual(s8.camera.function, "camera_shake")
        self.assertEqual([e.effect for e in s8.effects], ["gravity_500"])

    def test_load_and_validate_episode_from_json_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            ep_path = Path(tmp_dir) / "episode.json"
            ep_path.write_text(json.dumps(get_gravity_episode_fixture()), encoding="utf-8")
            ep = load_and_validate_episode(ep_path)
            self.assertEqual(ep.title, "Someone Uninstalled Gravity")

        with self.assertRaises(EpisodeRenderError):
            load_and_validate_episode(Path("nonexistent_episode_999.json"))

    def test_rejects_unsupported_instructions_and_conflicting_frames(self) -> None:
        bad_action = copy.deepcopy(get_gravity_episode_fixture())
        bad_action["scenes"][0]["actions"][0]["action"] = "teleport"
        with self.assertRaises(EpisodeValidationError):
            load_and_validate_episode(bad_action)

        # Bypass validate_episode to test build_render_plan's own allowlist/conflict guards
        ep = validate_episode(get_gravity_episode_fixture())
        bad_cam_scene = copy.deepcopy(ep.scenes[0])
        object.__setattr__(bad_cam_scene.camera, "function", "drone_spin")
        bad_ep = copy.deepcopy(ep)
        object.__setattr__(bad_ep, "scenes", (bad_cam_scene, *ep.scenes[1:]))
        with self.assertRaisesRegex(EpisodeRenderError, "Unsupported camera instruction"):
            build_render_plan(bad_ep, fps=24)


if __name__ == "__main__":
    unittest.main()
