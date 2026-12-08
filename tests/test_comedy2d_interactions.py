import unittest
from dataclasses import replace
from src.comedy2d.engine.schema import validate_episode, PropChange
from src.comedy2d.engine.animator import evaluate_poses
from src.comedy2d.engine.interactions import resolve_props
from test_comedy2d_schema import fixture

class InteractionTests(unittest.TestCase):
    def setUp(self):
        self.beat = validate_episode(fixture()).beats[0]
        self.poses = evaluate_poses(self.beat, .5)

    def test_state_changes(self):
        beat = replace(self.beat, prop_changes=(PropChange('pc','cleaning',.8), PropChange('pc','downloading',.2)))
        for t, state in [(0,'idle'),(.2,'downloading'),(.8,'cleaning')]:
            self.assertEqual(resolve_props(beat,self.poses,t)[0].state,state)
        self.assertEqual(resolve_props(beat,self.poses,0)[0].state,'idle')

    def test_attachment(self):
        beat = replace(self.beat, props=(replace(self.beat.props[0], attached_to='Bro',x=.6),))
        pose = replace(self.poses[0], x=.4,y=.5,angle_deg=90)
        prop = resolve_props(beat,(pose,),.5)[0]
        self.assertAlmostEqual(prop.x,432)
        self.assertAlmostEqual(prop.y,852)
        moved = resolve_props(beat,(replace(pose,x=.5),),.5)[0]
        self.assertAlmostEqual(moved.x-prop.x,108)
        with self.assertRaises(ValueError): resolve_props(beat,(),.5)

    def test_world_prop(self):
        prop = resolve_props(self.beat,(),.5)[0]
        self.assertEqual((prop.x,prop.y),(540,960))
        with self.assertRaises(ValueError): resolve_props(self.beat,(),1.1)
