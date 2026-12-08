import json, unittest
from pathlib import Path
from src.comedy2d.engine.schema import validate_episode
from src.comedy2d.engine.animator import evaluate_poses
from src.comedy2d.engine.interactions import resolve_props
class GroundingTests(unittest.TestCase):
    def setUp(self):
        self.beat=validate_episode(json.loads(Path('examples/comedy2d/grounding_demo.json').read_text())).beats[0]
    def test_ground(self):
        p=evaluate_poses(self.beat,0)[0]
        self.assertLessEqual(p.y*1920+144*p.scale,.76*1920+1e-6)
    def test_carry(self):
        self.assertEqual(resolve_props(self.beat,evaluate_poses(self.beat,.5),.5)[0].attached_to,'Bro')
    def test_release(self):
        p=resolve_props(self.beat,evaluate_poses(self.beat,1),1)[0]
        self.assertEqual(p.attached_to,'')
        self.assertAlmostEqual(p.y+220*p.scale,.76*1920)
