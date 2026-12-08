import unittest
from types import SimpleNamespace as Pose
from src.comedy2d.engine.faces import evaluate_face

class FaceTests(unittest.TestCase):
    def setUp(self):
        self.a = Pose(character='Bro',x=.2,y=.6,scale=1,expression='panic',mouth_open=.5)
        self.b = Pose(character='Dude',x=.8,y=.6,scale=1,expression='deadpan',mouth_open=0)
    def test_gaze(self):
        self.assertGreater(evaluate_face(self.a,[self.a,self.b],'Dude',0,.5).gaze_x,0)
        self.assertLess(evaluate_face(self.b,[self.a,self.b],'Bro',0,.5).gaze_x,0)
    def test_blink(self):
        self.assertLess(evaluate_face(self.a,[self.a],'Bro',1.45,.5).openness,.35)
        self.assertEqual(evaluate_face(self.a,[self.a],'Bro',0,.5).openness,1)
    def test_contact(self):
        face=evaluate_face(self.a,[self.a,self.b],'Bro',0,.5,{'left':(-200,-320,1)})
        self.assertLess(face.gaze_x,0)
    def test_boundaries(self):
        face=evaluate_face(self.a,[self.a],'Bro',0,0)
        self.assertEqual((face.nod,face.brow),(0,0))
