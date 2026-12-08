import unittest
from src.comedy2d.engine.camera import evaluate_camera
from src.comedy2d.engine.schema import CameraSpec
from src.comedy2d.engine.animator import MotionPose

class SafeFramingTests(unittest.TestCase):
    def test_low_intensity_closeup_is_still_a_closeup(self):
        p=MotionPose('Bro','deadpan',.5,.65,1.,(1.,1.),0.,0.)
        f=evaluate_camera(CameraSpec('closeup',('Bro',),0.),(p,),.5)
        self.assertGreater(f.zoom,1.5)

    def test_zoom_preserves_visible_bounds(self):
        for x in (.12,.5,.88):
            for y in (.3,.55,.85):
                p=MotionPose('Bro','deadpan',x,y,.8,(1.,1.),0.,0.)
                f=evaluate_camera(CameraSpec('zoom',('Bro',),1.),(p,),.5)
                for px in (max(0,x*1080-152),min(1080,x*1080+152)):
                    for py in (max(0,y*1920-416),min(1920,y*1920+124)):
                        a,b=f.project(px,py)
                        self.assertTrue(-1e-6<=a<=1080+1e-6 and -1e-6<=b<=1920+1e-6,(x,y,a,b))
