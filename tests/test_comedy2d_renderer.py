import unittest
from src.comedy2d.engine.renderer import validate_video

class RendererTests(unittest.TestCase):
    def setUp(self):
        self.info = dict(width=1080,height=1920,fps=30,video_codec='h264',audio_codec='aac',pix_fmt='yuv420p',duration=18.45)
    def test_valid(self):
        validate_video(self.info,18.42)
    def test_bad_format(self):
        with self.assertRaises(ValueError):
            validate_video(dict(self.info,width=720),18.42)
    def test_bad_duration(self):
        with self.assertRaises(ValueError):
            validate_video(self.info,20)
