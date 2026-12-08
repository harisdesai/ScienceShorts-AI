import tempfile
import unittest
from pathlib import Path
import numpy as np
import soundfile as sf
from test_comedy2d_schema import fixture
from src.comedy2d.engine.schema import validate_episode
from src.comedy2d.engine.audio_timeline import synthesize_timeline, AudioTimelineError, cache_path

class FakeTTS:
    def __init__(self, seconds=5):
        self.seconds = seconds
        self.calls = 0
        self.released = False
    def synthesize(self, text, path, **kwargs):
        self.calls += 1
        sf.write(str(path), np.r_[np.zeros(2400), np.full(int(24000*self.seconds), .1), np.zeros(2400)], 24000)
    def release(self):
        self.released = True

class AudioTests(unittest.TestCase):
    def test_timing_and_cache(self):
        with tempfile.TemporaryDirectory() as d:
            fake = FakeTTS()
            episode = validate_episode(fixture())
            result = synthesize_timeline(episode, Path(d), tts_factory=lambda: fake)
            self.assertEqual(fake.calls, 1)
            self.assertTrue(fake.released)
            self.assertAlmostEqual(result.lines[0].duration_sec, 5.02)
            self.assertAlmostEqual(result.lines[1].start_sec-result.lines[0].end_sec, .14)
            self.assertAlmostEqual(result.lines[2].start_sec-result.lines[1].end_sec, .18)
            self.assertEqual(result.max_gap_sec, .18)
            self.assertAlmostEqual(result.lines[0].resolve(1), result.lines[1].start_sec)
            self.assertTrue(any(result.lines[0].rms_envelope))
            def no_tts(): self.fail('Cache miss')
            self.assertEqual(result, synthesize_timeline(episode, Path(d), tts_factory=no_tts))
    def test_cache_identity(self):
        args = ('text', 'voice', 1., 'model')
        base = cache_path('.', *args)
        for i, v in enumerate(('other', 'other', 1.1, 'other')):
            changed = list(args); changed[i] = v
            self.assertNotEqual(base, cache_path('.', *changed))
    def test_duration_bounds(self):
        for seconds in (.2, 21):
            with self.subTest(seconds=seconds), tempfile.TemporaryDirectory() as d:
                fake = FakeTTS(seconds)
                with self.assertRaises(AudioTimelineError):
                    synthesize_timeline(validate_episode(fixture()), Path(d), tts_factory=lambda: fake)
                self.assertTrue(fake.released)
    def test_corrupt_cache(self):
        with tempfile.TemporaryDirectory() as d:
            fake = FakeTTS()
            episode = validate_episode(fixture())
            result = synthesize_timeline(episode, Path(d), tts_factory=lambda: fake)
            result.lines[0].audio_path.write_bytes(b'broken')
            synthesize_timeline(episode, Path(d), tts_factory=lambda: fake)
            self.assertEqual(fake.calls, 2)

    def test_flexible_duration(self):
        for seconds in (1, 10, 19):
            with self.subTest(seconds=seconds), tempfile.TemporaryDirectory() as d:
                result = synthesize_timeline(validate_episode(fixture()), Path(d), tts_factory=lambda: FakeTTS(seconds))
                self.assertAlmostEqual(result.total_duration_sec, seconds*3 + .89, places=2)
                self.assertEqual(result.max_gap_sec, .18)

