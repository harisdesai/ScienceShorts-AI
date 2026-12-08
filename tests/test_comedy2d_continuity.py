import json
import unittest
from pathlib import Path
from src.comedy2d.engine.schema import validate_episode, EpisodeValidationError
from src.comedy2d.engine.animator import evaluate_poses

class ContinuityTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(Path('examples/comedy2d/continuity_demo.json').read_text())
    def test_boundary(self):
        beats = validate_episode(self.data).beats
        a,b = evaluate_poses(beats[1],1)[0],evaluate_poses(beats[2],0)[0]
        self.assertEqual((a.x,a.y,a.angle_deg),(b.x,b.y,b.angle_deg))
    def test_midpoint(self):
        beat = validate_episode(self.data).beats[1]
        from dataclasses import replace
        p = evaluate_poses(replace(beat,actions=()),.5)[0]
        self.assertAlmostEqual(p.x,.415)
        self.assertAlmostEqual(p.angle_deg,37.5)
    def test_invalid(self):
        self.data['beats'][1]['actors'][0]['end_x']=2
        with self.assertRaises(EpisodeValidationError): validate_episode(self.data)
