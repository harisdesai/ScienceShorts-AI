import unittest
import math
from src.comedy2d.engine.schema import validate_episode, EpisodeValidationError
from src.comedy2d.engine.animator import evaluate_poses
from src.comedy2d.engine.interactions import resolve_props, prop_anchor, hand_targets, solve_arm
from test_comedy2d_schema import fixture

class ContactAnchorTests(unittest.TestCase):
    def beat(self):
        d=fixture(); b=d['beats'][0]; b['props'][0].update(kind='sun_breaker',state='on'); b['prop_changes']=[dict(prop_id='pc',state='off',at=.8)]; b['contacts']=[dict(character='Bro',prop_id='pc',hand='right',start=.1,end=1.)]; return validate_episode(d).beats[0]
    def test_lever_continuity(self):
        b=self.beat(); p=lambda t: resolve_props(b,evaluate_poses(b,t),t)[0]
        self.assertEqual(p(.62).lever_position,0.)
        self.assertAlmostEqual(p(.71).lever_position,.5)
        self.assertAlmostEqual(p(.8-1e-7).lever_position,1.,places=5)
        self.assertEqual(p(.8).lever_position,1.)
        self.assertEqual(p(.71).state,'on')
    def test_target_tracks_anchor(self):
        b=self.beat(); t=.71; poses=evaluate_poses(b,t); props=resolve_props(b,poses,t); x,y,w=hand_targets(b,poses[0],props,t)['right']; a=prop_anchor(props[0],'handle'); self.assertAlmostEqual(x,a[0]-540); self.assertAlmostEqual(y,a[1]-960); self.assertEqual(w,1.)
    def test_reach_clamp(self):
        elbow,hand=solve_arm((0,0),(300,0),90,1); self.assertAlmostEqual(math.dist((0,0),elbow),90); self.assertAlmostEqual(math.dist(elbow,hand),90); self.assertEqual(hand,(180.,0.))
    def test_generic_anchor(self):
        d=fixture(); d['beats'][0]['contacts']=[dict(character='Bro',prop_id='pc',hand='right',start=0,end=1,anchor='center')]; b=validate_episode(d).beats[0]; self.assertEqual(prop_anchor(resolve_props(b,evaluate_poses(b,.5),.5)[0],'center'),(540,960)); d['beats'][0]['contacts'][0]['anchor']='grip'; self.assertRaises(EpisodeValidationError,validate_episode,d)
