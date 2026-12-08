import unittest
from src.comedy2d.engine.camera import evaluate_camera
from src.comedy2d.engine.schema import CameraSpec
from src.comedy2d.engine.animator import MotionPose

class CameraTests(unittest.TestCase):
    def setUp(self):
        self.poses=(MotionPose('Bro','deadpan',.3,.65,1.,(1.,1.),0.,0.),MotionPose('Dude','panic',.7,.65,1.,(1.,1.),0.,0.))
    def test_framing(self):
        wide=evaluate_camera(CameraSpec('wide',(),1.),self.poses,.5)
        self.assertEqual(wide.project(100,200),(100,200))
        close=evaluate_camera(CameraSpec('closeup',('Bro',),1.),self.poses,.5)
        self.assertGreater(close.zoom,1.5)
        two=evaluate_camera(CameraSpec('two_shot',('Bro','Dude'),1.),self.poses,.5)
        self.assertLess(two.zoom,close.zoom)
        for p in self.poses:
            x,y=two.project(p.x*1080,p.y*1920)
            self.assertTrue(0<=x<=1080 and 0<=y<=1920)
    def test_effects(self):
        for mode in ('zoom','shake','flash'):
            spec=CameraSpec(mode,(),1.)
            self.assertEqual(evaluate_camera(spec,self.poses,0).zoom,1.)
            self.assertEqual(evaluate_camera(spec,self.poses,1).zoom,1.)
            for i in range(101):
                f=evaluate_camera(spec,self.poses,i/100)
                self.assertGreaterEqual(f.x+1e-8,540/f.zoom)
                self.assertLessEqual(f.x-1e-8,1080-540/f.zoom)
        self.assertEqual(evaluate_camera(CameraSpec('flash',(),1.),self.poses,.15).flash,1.)
    def test_invalid(self):
        with self.assertRaises(ValueError): evaluate_camera(CameraSpec('closeup',('Demon',),1.),self.poses,.5)
        with self.assertRaises(ValueError): evaluate_camera(CameraSpec('wide',(),1.),self.poses,1.1)
