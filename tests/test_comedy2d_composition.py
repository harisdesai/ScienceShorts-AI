import unittest
from src.comedy2d.engine.camera import evaluate_camera
from src.comedy2d.engine.schema import CameraSpec
from src.comedy2d.engine.animator import MotionPose

class CompositionTests(unittest.TestCase):
    def test_contact_expands_zoom_bounds(self):
        poses = (MotionPose('Bro','deadpan',.5,.65,1.,(1.,1.),0.,0.),)
        spec = CameraSpec('zoom',('Bro',),1.)
        normal = evaluate_camera(spec,poses,.5)
        contact = evaluate_camera(spec,poses,.5,focus_points=((950,850),))
        self.assertLess(contact.zoom,normal.zoom)
        x,y = contact.project(950,850)
        self.assertTrue(0 <= x <= 1080 and 0 <= y <= 1920)

    def test_closeup_ignores_contact(self):
        poses = (MotionPose('Bro','deadpan',.5,.65,1.,(1.,1.),0.,0.),)
        spec = CameraSpec('closeup',('Bro',),1.)
        self.assertEqual(evaluate_camera(spec,poses,.5),evaluate_camera(spec,poses,.5,focus_points=((950,850),)))
