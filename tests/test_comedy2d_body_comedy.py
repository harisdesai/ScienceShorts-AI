import unittest
from src.comedy2d.engine.animator import motion_offset, limb_motion

class BodyComedyTests(unittest.TestCase):
    def test_new_actions_move_body_and_limbs(self):
        for action in ('stumble', 'anticipation', 'victory_dance', 'recoil'):
            self.assertTrue(any(motion_offset(action,.3,1)))
            self.assertTrue(any(limb_motion(action,.3,1)))
            for p in (0,1):
                self.assertEqual(motion_offset(action,p,1),(0,)*5)
                self.assertEqual(limb_motion(action,p,1),(0,)*4)
    def test_anticipation_crouches(self):
        _,dy,sx,sy,_ = motion_offset('anticipation',.5,1)
        self.assertGreater(dy,0)
        self.assertGreater(sx,0)
        self.assertLess(sy,0)
    def test_stumble_changes_rotation_direction(self):
        self.assertGreater(motion_offset('stumble',.25,1)[4],0)
        self.assertLess(motion_offset('stumble',.75,1)[4],0)
