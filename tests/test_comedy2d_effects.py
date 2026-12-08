import unittest
from types import SimpleNamespace as S
from src.comedy2d.engine.effects import evaluate_effects

class EffectsTests(unittest.TestCase):
    def setUp(self):
        self.beat = S(actions=[], sfx=[S(name='crash',at=.5,volume=.8)])
    def test_cue_timing(self):
        self.assertEqual(evaluate_effects(self.beat,[],[],.49,2),())
        self.assertEqual(evaluate_effects(self.beat,[],[],.5,2)[0].kind,'impact')
        self.assertEqual(evaluate_effects(self.beat,[],[],.8,2),())
    def test_prop_anchor(self):
        p=S(state='visible',kind='computer',x=300,y=400)
        e=evaluate_effects(self.beat,[],[p],.5,2)[0]
        self.assertEqual((e.x,e.y),(300,400))
    def test_deterministic(self):
        self.assertEqual(evaluate_effects(self.beat,[],[],.55,2),evaluate_effects(self.beat,[],[],.55,2))
    def test_invalid_duration(self):
        with self.assertRaises(ValueError): evaluate_effects(self.beat,[],[],.5,0)
