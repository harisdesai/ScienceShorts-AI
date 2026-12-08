import unittest
import pygame
from src.comedy2d.engine.characters import CHARACTER_REGISTRY, draw_character
from src.comedy2d.engine.schema import CHARACTERS

class CharacterTests(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(set(CHARACTER_REGISTRY), set(CHARACTERS))
    def test_draw(self):
        for name, expr in [("Bro","zero_files"),("Dude","panic"),("Demon","terrified")]:
            with self.subTest(name=name):
                surface = pygame.Surface((1080,1920),pygame.SRCALPHA)
                draw_character(surface,character=name,x=540,y=1000,expression=expr,angle_deg=15,squash=(1.1,.9),mouth_open=.7,bunny_ears=name=="Demon")
                self.assertGreater(surface.get_bounding_rect().width,0)
    def test_invalid(self):
        surface = pygame.Surface((100,100))
        for kwargs in ({"character":"System"},{"character":"Demon"},{"character":"Bro","scale":float("nan")}):
            with self.assertRaises(ValueError): draw_character(surface,x=50,y=50,**kwargs)
