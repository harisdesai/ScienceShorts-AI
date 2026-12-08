import unittest
from src.comedy2d.engine.animator import limb_motion
from src.comedy2d.engine.schema import ACTIONS

class LimbTests(unittest.TestCase):
    def test_boundaries(self):
        for action in ACTIONS:
            for p,a in ((0,1),(1,1),(.3,0)):
                self.assertEqual(limb_motion(action,p,a),(0.,)*4)
    def test_run_opposition(self):
        l,r,f,g=limb_motion('run',.0625,1)
        self.assertNotEqual(l,0)
        self.assertAlmostEqual(l,-r)
        self.assertAlmostEqual(f,-g)
    def test_talk(self):
        l,r,f,g=limb_motion('talk',.5,1)
        self.assertLess(r,l)
        self.assertEqual((f,g),(0,0))
