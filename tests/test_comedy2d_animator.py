import unittest
from src.comedy2d.engine.animator import motion_offset, evaluate_poses
from src.comedy2d.engine.schema import ACTIONS, ActorPose, ActionSpec, BeatSpec, DialogueSpec, CameraSpec

class MotionTests(unittest.TestCase):
    def test_boundaries_and_zero_intensity(self):
        for action in ACTIONS:
            for p,a in [(0,1),(1,1),(.4,0)]:
                self.assertEqual(motion_offset(action,p,a),(0,0,0,0,0))
    def test_direction_and_invalid(self):
        self.assertLess(motion_offset('jump',.5,1)[1],0)
        self.assertGreater(motion_offset('fall',.5,1)[1],0)
        self.assertGreater(motion_offset('run',.5,1)[0],0)
        for args in [('bad',.5,1),('jump',-1,1),('jump',.5,2)]:
            with self.assertRaises(ValueError): motion_offset(*args)
    def test_composition_and_speaker(self):
        beat=BeatSpec(DialogueSpec('Bro','Hello'),'computer_room',
            (ActorPose('Bro','deadpan',.5,.5,1),ActorPose('Dude','panic',.8,.5,1)),
            (ActionSpec('Bro','jump',.2,.8,1),ActionSpec('Bro','shiver',0,1,1)),
            (),(),CameraSpec('wide',(),0),())
        bro,dude=evaluate_poses(beat,.5,mouth_open=.7)
        self.assertAlmostEqual(bro.y,.3)
        self.assertEqual(bro.mouth_open,.7)
        self.assertEqual(dude.mouth_open,0)
        self.assertEqual(evaluate_poses(beat,0)[0].y,.5)
        self.assertEqual(evaluate_poses(beat,.5),evaluate_poses(beat,.5))
        for i in range(101):
            for pose in evaluate_poses(beat,i/100):
                self.assertTrue(0<=pose.x<=1 and 0<=pose.y<=1)
                self.assertTrue(all(.5<=s<=1.5 for s in pose.squash))
