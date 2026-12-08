import unittest
from src.comedy2d.engine.animator import evaluate_poses, GESTURES
from src.comedy2d.engine.schema import ActorPose, ActionSpec, BeatSpec, DialogueSpec, CameraSpec

class GestureTests(unittest.TestCase):
    def test_gesture_envelope(self):
        for name in GESTURES:
            beat = BeatSpec(DialogueSpec('Bro','Hello'),'computer_room',
                (ActorPose('Bro','deadpan',.5,.5,1),),
                (ActionSpec('Bro',name,0,1,.8),),(),(),CameraSpec('wide',(),0),())
            self.assertIsNone(evaluate_poses(beat,0)[0].gesture)
            self.assertEqual(evaluate_poses(beat,.5)[0].gesture,(name,.8,.5))
            self.assertIsNone(evaluate_poses(beat,1)[0].gesture)
            self.assertLess(evaluate_poses(beat,.05)[0].gesture[1],.8)
