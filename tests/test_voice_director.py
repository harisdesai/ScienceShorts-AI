"""Offline unit tests for Glitchverse voice_director."""

from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from src.entertainment.episode_schema import validate_episode
from src.entertainment.story_director import get_gravity_episode_fixture
from src.entertainment.voice_director import (
    ALLOWED_CHARACTERS,
    VOICE_PROFILES,
    VoiceDirectorError,
    build_audio_mix_filter,
    generate_episode_captions,
    generate_episode_sfx,
    get_voice_profile,
    synchronize_episode_with_audio,
    synthesize_episode_dialogue,
)
from src.tts.engine import TTSResult


def _write_dummy_wav(path: Path, duration_sec: float, sample_rate: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(round(duration_sec * sample_rate)))
    samples = np.zeros(n_frames, dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())


class TestVoiceDirector(unittest.TestCase):
    def test_four_distinct_voices_and_character_speeds(self) -> None:
        voices = set()
        speeds = set()
        for char in ALLOWED_CHARACTERS:
            profile = get_voice_profile(char)
            voices.add(profile.voice)
            speeds.add(profile.speed)
        self.assertEqual(len(voices), 4)
        self.assertEqual(len(speeds), 4)
        self.assertLess(VOICE_PROFILES["Laggy"].speed, VOICE_PROFILES["Intern"].speed)

    def test_synthesize_dialogue_caches_and_validates_fit(self) -> None:
        episode = validate_episode(get_gravity_episode_fixture())
        with tempfile.TemporaryDirectory() as tmp_dir:
            cache_dir = Path(tmp_dir) / "tts"

            def fake_synth(text: str, output_path: Path | str, *, voice: str, speed: float) -> TTSResult:
                out = Path(output_path)
                _write_dummy_wav(out, 2.0)
                return TTSResult(output_path=out, duration_seconds=2.0, sample_rate=24000, voice=voice)

            mock_tts = MagicMock()
            mock_tts.synthesize.side_effect = fake_synth

            tracks_first = synthesize_episode_dialogue(episode, cache_dir=cache_dir, tts_engine=mock_tts)
            self.assertEqual(len(tracks_first), 6)
            self.assertTrue(all(not t.cached for t in tracks_first))
            self.assertEqual(mock_tts.synthesize.call_count, 6)

            # Second run should hit cache without calling Kokoro again
            tracks_second = synthesize_episode_dialogue(episode, cache_dir=cache_dir, tts_engine=mock_tts)
            self.assertTrue(all(t.cached for t in tracks_second))
            self.assertEqual(mock_tts.synthesize.call_count, 6)

    def test_rejects_overflowing_speech_never_truncates(self) -> None:
        episode = validate_episode(get_gravity_episode_fixture())
        with tempfile.TemporaryDirectory() as tmp_dir:
            cache_dir = Path(tmp_dir) / "tts"

            def too_long_synth(text: str, output_path: Path | str, *, voice: str, speed: float) -> TTSResult:
                out = Path(output_path)
                _write_dummy_wav(out, 8.0)  # Exceeds 3.7s slot
                return TTSResult(output_path=out, duration_seconds=8.0, sample_rate=24000, voice=voice)

            mock_tts = MagicMock()
            mock_tts.synthesize.side_effect = too_long_synth

            with self.assertRaisesRegex(VoiceDirectorError, "exceeds allocated slot"):
                synthesize_episode_dialogue(episode, cache_dir=cache_dir, tts_engine=mock_tts)

    def test_synchronizes_talk_animations_and_captions_with_actual_audio(self) -> None:
        episode = validate_episode(get_gravity_episode_fixture())
        with tempfile.TemporaryDirectory() as tmp_dir:
            cache_dir = Path(tmp_dir) / "tts"
            sfx_dir = Path(tmp_dir) / "sfx"

            def exact_synth(text: str, output_path: Path | str, *, voice: str, speed: float) -> TTSResult:
                out = Path(output_path)
                _write_dummy_wav(out, 1.85)
                return TTSResult(output_path=out, duration_seconds=1.85, sample_rate=24000, voice=voice)

            mock_tts = MagicMock()
            mock_tts.synthesize.side_effect = exact_synth

            tracks = synthesize_episode_dialogue(episode, cache_dir=cache_dir, tts_engine=mock_tts)
            synced = synchronize_episode_with_audio(episode, tracks)

            # Intern's talk action in scene 1 should now match 0.3 .. 2.15s
            intern_talk = next(a for a in synced.scenes[0].actions if a.character == "Intern" and a.action == "talk")
            self.assertAlmostEqual(intern_talk.start_sec, 0.3)
            self.assertAlmostEqual(intern_talk.end_sec, 2.15)

            # Procedural SFX + mix filter + ASS captions
            cues = generate_episode_sfx(synced, sfx_dir=sfx_dir)
            self.assertGreaterEqual(len(cues), 5)
            self.assertTrue(all(c.audio_path.exists() for c in cues))

            mix_filter = build_audio_mix_filter(tracks, cues, total_duration_sec=synced.total_duration_sec)
            self.assertIn("adelay=", mix_filter)
            self.assertIn("amix=inputs=", mix_filter)

            ass_path = Path(tmp_dir) / "captions.ass"
            generate_episode_captions(tracks, ass_path)
            ass_text = ass_path.read_text(encoding="utf-8")
            self.assertIn("\nDialogue: ", ass_text)
            self.assertIn("Intern:", ass_text)


if __name__ == "__main__":
    unittest.main()
