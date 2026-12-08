import unittest
import tempfile
from pathlib import Path
from test_comedy2d_schema import fixture
from src.comedy2d.engine.schema import validate_episode, EpisodeValidationError
from src.comedy2d.engine.audio_timeline import synthesize_timeline
from src.comedy2d.engine.sfx import mix_audio
from src.comedy2d.engine.captions import caption_at
from src.comedy2d.engine.compositor import FrameCompositor
from test_comedy2d_audio_timeline import FakeTTS
import soundfile as sf

class SilentTests(unittest.TestCase):
    def test_validation(self):
        for duration in (0, 6, True, float('nan')):
            data = fixture(); b = data['beats'][0]; del b['dialogue']; b['silent_duration_sec'] = duration
            with self.assertRaises(EpisodeValidationError): validate_episode(data)
        data = fixture(); data['beats'][0]['silent_duration_sec'] = 1
        with self.assertRaises(EpisodeValidationError): validate_episode(data)
    def test_mixed(self):
        data = fixture(); b = data['beats'][1]; del b['dialogue']; b['silent_duration_sec'] = 1.2
        b['sfx'] = [dict(name='ding', at=.5, volume=1)]
        episode = validate_episode(data)
        with tempfile.TemporaryDirectory() as d:
            fake = FakeTTS(1); t = synthesize_timeline(episode, Path(d), tts_factory=lambda: fake)
            line = t.lines[1]; self.assertIsNone(line.audio_path)
            self.assertAlmostEqual(t.lines[2].start_sec-line.start_sec, 1.2)
            self.assertIsNone(caption_at(t, line.resolve(.5)))
            self.assertEqual(FrameCompositor(episode,t).timing_at(line.resolve(.5)).mouth_open, 0)
            samples, rate = sf.read(mix_audio(episode,t,Path(d)/'mix.wav'))
            self.assertGreater(abs(samples[round(line.resolve(.5)*rate):round(line.beat_end_sec*rate)]).max(), 0)
    def test_all_silent(self):
        data = fixture()
        for b in data['beats']:
            del b['dialogue']; b['silent_duration_sec'] = 1
        episode = validate_episode(data)
        with tempfile.TemporaryDirectory() as d:
            t = synthesize_timeline(episode,Path(d),tts_factory=lambda: self.fail('Unexpected TTS'))
            self.assertAlmostEqual(t.total_duration_sec,3.06)
            samples, _ = sf.read(mix_audio(episode,t,Path(d)/'mix.wav'))
            self.assertFalse(samples.any())
