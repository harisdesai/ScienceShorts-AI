import unittest
import pygame
from src.comedy2d.engine.schema import PROPS, PROP_STATES, PropSpec, PropChange
from src.comedy2d.engine.props import PROP_REGISTRY, draw_prop, resolve_prop_state

class PropTests(unittest.TestCase):
    def test_registry_and_render(self):
        self.assertEqual(set(PROPS),set(PROP_REGISTRY))
        for kind in PROPS:
            for state in PROP_STATES[kind]:
                with self.subTest(kind=kind,state=state):
                    surface=pygame.Surface((1080,1920),pygame.SRCALPHA)
                    result=draw_prop(surface,kind=kind,state=state,x=540,y=960,scale=.8,progress=.5,t=1)
                    visible=state not in ('hidden','unlocked')
                    self.assertEqual(bool(surface.get_bounding_rect().width),visible)
                    self.assertEqual(result is not None,visible)
    def test_invalid(self):
        surface=pygame.Surface((100,100))
        for kwargs in ({'kind':'unknown'},{'state':'broken'},{'scale':0},{'progress':2}):
            args=dict(kind='computer',state='idle',x=50,y=50)
            args.update(kwargs)
            with self.assertRaises(ValueError): draw_prop(surface,**args)
    def test_state_changes(self):
        prop=PropSpec('switch','sun_breaker','on',.5,.5,1,'')
        changes=[PropChange('switch','broken',.8),PropChange('switch','off',.4)]
        self.assertEqual(resolve_prop_state(prop,changes,.3),'on')
        self.assertEqual(resolve_prop_state(prop,changes,.4),'off')
        self.assertEqual(resolve_prop_state(prop,changes,.9),'broken')
