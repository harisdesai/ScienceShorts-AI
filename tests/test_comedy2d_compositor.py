import unittest
import tempfile
import importlib.util
from pathlib import Path
from test_comedy2d_schema import fixture
from test_comedy2d_audio_timeline import FakeTTS
from src.comedy2d.engine.schema import validate_episode
from src.comedy2d.engine.audio_timeline import synthesize_timeline
from src.comedy2d.engine.compositor import FrameCompositor

class CompositorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.episode = validate_episode(fixture())
        self.timeline = synthesize_timeline(self.episode, Path(temp.name), tts_factory=FakeTTS)
        self.comp = FrameCompositor(self.episode, self.timeline)
    def test_timing(self):
        a,b = self.timeline.lines[:2]
        self.assertEqual(self.comp.timing_at(0).mouth_open,0)
        self.assertGreater(self.comp.timing_at(a.start_sec+.1).mouth_open,0)
        self.assertEqual(self.comp.timing_at(a.end_sec+.01).mouth_open,0)
        self.assertEqual(self.comp.timing_at(b.start_sec).beat_index,1)
        self.assertEqual(self.comp.timing_at(self.timeline.total_duration_sec).progress,1)
        with self.assertRaises(ValueError): self.comp.timing_at(-1)
    def test_mismatch(self):
        data=fixture(); data['beats'][0]['dialogue']['text']='Different'
        with self.assertRaises(ValueError): FrameCompositor(validate_episode(data),self.timeline)
    @unittest.skipUnless(importlib.util.find_spec('pygame'), 'Pygame unavailable')
    def test_render(self):
        for index in (0,10,self.comp.frame_count-1):
            self.assertEqual(self.comp.render_frame(index).get_size(),(1080,1920))
        with self.assertRaises(ValueError): self.comp.render_frame(self.comp.frame_count)
