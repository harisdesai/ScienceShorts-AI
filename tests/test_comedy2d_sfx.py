import tempfile
import unittest
from pathlib import Path
import numpy as np
import soundfile as sf
from test_comedy2d_schema import fixture
from test_comedy2d_audio_timeline import FakeTTS
from src.comedy2d.engine.schema import validate_episode, SFX
from src.comedy2d.engine.audio_timeline import synthesize_timeline
from src.comedy2d.engine.sfx import generate_sfx, resolve_cues, mix_audio, RATE

class SfxTests(unittest.TestCase):
    def test_presets(self):
        for name in SFX:
            wave = generate_sfx(name)
            self.assertTrue(np.isfinite(wave).all())
            self.assertGreater(np.max(np.abs(wave)), .01)
            self.assertLessEqual(np.max(np.abs(wave)), 1)
            np.testing.assert_array_equal(wave, generate_sfx(name))
        with self.assertRaises(ValueError):
            generate_sfx('unknown')

    def test_mix_and_timing(self):
        with tempfile.TemporaryDirectory() as d:
            payload = fixture()
            for beat in payload['beats']:
                beat['sfx'] = []
            payload['beats'][0]['sfx'] = [{'name':'ding','at':.5,'volume':1}]
            episode = validate_episode(payload)
            timeline = synthesize_timeline(episode, Path(d), tts_factory=FakeTTS)
            cue, = resolve_cues(episode,timeline)
            self.assertAlmostEqual(cue.start_sec,timeline.lines[0].resolve(.5))
            path = mix_audio(episode,timeline,Path(d)/'mix.wav')
            samples,rate = sf.read(path)
            self.assertEqual(rate,RATE)
            self.assertEqual(len(samples),round(timeline.total_duration_sec*RATE))
            self.assertLessEqual(np.max(np.abs(samples)),.951)
            start = round(cue.start_sec*RATE)
            self.assertGreater(np.std(samples[start:start+1000]),.001)

    def test_mismatched_episode(self):
        with tempfile.TemporaryDirectory() as d:
            payload = fixture()
            timeline = synthesize_timeline(validate_episode(payload),Path(d),tts_factory=FakeTTS)
            payload['beats'][0]['dialogue']['text'] = 'Different dialogue'
            with self.assertRaises(ValueError):
                resolve_cues(validate_episode(payload),timeline)
