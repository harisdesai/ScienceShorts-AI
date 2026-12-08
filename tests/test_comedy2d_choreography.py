import unittest
import json
from dataclasses import replace
from pathlib import Path
from src.comedy2d.engine.schema import validate_episode, EpisodeValidationError
from src.comedy2d.engine.animator import evaluate_poses

class ChoreographyTests(unittest.TestCase):
    def setUp(self):
        self.data=json.loads(Path('examples/comedy2d/choreography_demo.json').read_text())
        self.beat=validate_episode(self.data).beats[1]
    def test_easing(self):
        legacy=replace(self.beat,smooth_motion=0)
        self.assertLess(abs(evaluate_poses(self.beat,.001)[0].y-.5),abs(evaluate_poses(legacy,.001)[0].y-.5))
        for t in (0,.2,.45,.7,1):
            self.assertAlmostEqual(evaluate_poses(self.beat,t)[0].y,.5)
    def test_delayed_reaction(self):
        self.assertEqual(evaluate_poses(self.beat,.4)[1].angle_deg,0)
        self.assertNotEqual(evaluate_poses(self.beat,.55)[1].angle_deg,0)
        self.assertEqual(evaluate_poses(self.beat,.85)[1].gesture[0],'facepalm')
    def test_validation_and_default(self):
        self.data['beats'][1]['smooth_motion']=2
        with self.assertRaises(EpisodeValidationError): validate_episode(self.data)
        del self.data['beats'][1]['smooth_motion']
        self.assertEqual(validate_episode(self.data).beats[1].smooth_motion,0)
