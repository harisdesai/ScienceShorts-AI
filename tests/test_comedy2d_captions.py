import unittest
from types import SimpleNamespace
from src.comedy2d.engine.captions import caption_at, draw_caption

class CaptionTests(unittest.TestCase):
    def setUp(self):
        self.timeline = SimpleNamespace(lines=[SimpleNamespace(start_sec=1.,end_sec=5.,duration_sec=4.,text='one two six ten',speaker='Bro')])
    def test_boundaries(self):
        self.assertIsNone(caption_at(self.timeline,.99))
        self.assertIsNone(caption_at(self.timeline,5.))
        self.assertEqual(caption_at(self.timeline,1.).active,0)
    def test_groups(self):
        self.assertEqual(caption_at(self.timeline,2.1).active,1)
        self.assertEqual(caption_at(self.timeline,4.1).words,('ten',))
    def test_draw(self):
        try:
            import pygame
        except ImportError:
            self.skipTest('Pygame unavailable')
        pygame.font.init()
        surface=pygame.Surface((1080,1920))
        draw_caption(surface,caption_at(self.timeline,1.))
        self.assertGreater(surface.get_bounding_rect().width,0)
        self.assertLessEqual(surface.get_bounding_rect().right,1080)
