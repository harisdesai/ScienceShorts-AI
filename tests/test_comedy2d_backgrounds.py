import unittest
import pygame
from src.comedy2d.engine.backgrounds import BACKGROUND_REGISTRY, draw_background
from src.comedy2d.engine.schema import BACKGROUNDS

class BackgroundTests(unittest.TestCase):
    def setUp(self):
        pygame.font.init()
        self.surface = pygame.Surface((1080, 1920))

    def test_registry_matches_schema(self):
        self.assertEqual(set(BACKGROUND_REGISTRY), set(BACKGROUNDS))

    def test_all_backgrounds_draw(self):
        colors = set()
        for name in BACKGROUNDS:
            with self.subTest(name=name):
                self.surface.fill((255, 0, 255))
                draw_background(self.surface, name, t=1.0)
                colors.add(tuple(self.surface.get_at((0, 0))))
                self.assertNotEqual(tuple(self.surface.get_at((0, 0))), (255, 0, 255, 255))
        self.assertEqual(len(colors), len(BACKGROUNDS))

    def test_invalid_inputs(self):
        for name, time in [('unknown', 0), ('park_day', float('nan')), ('park_day', -1)]:
            with self.assertRaises(ValueError):
                draw_background(self.surface, name, t=time)
        with self.assertRaises(ValueError):
            draw_background(pygame.Surface((10, 10)), 'park_day')
