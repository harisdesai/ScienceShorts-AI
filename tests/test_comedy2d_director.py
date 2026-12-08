import unittest
from copy import deepcopy
from src.comedy2d.engine.director import compile_plan, generate_episode, DirectorError
from src.comedy2d.engine.schema import EpisodeValidationError, validate_episode

def fixture():
    return {'title':'Test','beats':[dict(speaker='Bro',text=f'Bro I have a very strange plan number {i} today.',background='park_day',actors=[dict(character='Bro',expression='flex',action='talk')],props=[],sound='') for i in range(6)]}
class Fake:
    def __init__(self,plans): self.plans=iter(plans); self.calls=0
    def generate_json(self,*a,**kw): self.calls+=1; return next(self.plans)
class DirectorTests(unittest.TestCase):
    def test_compile(self): self.assertEqual(len(validate_episode(compile_plan(fixture())).beats),6)
    def test_bad_state(self):
        p=fixture(); p['beats'][0]['props']=[dict(kind='computer',state='visible')]
        with self.assertRaises(EpisodeValidationError): compile_plan(p)
    def test_retry(self):
        c=Fake([{},fixture()]); _,n=generate_episode('test',client=c,model='fake'); self.assertEqual(n,2)
    def test_exhaustion(self):
        c=Fake([{},{}]);
        with self.assertRaises(DirectorError): generate_episode('test',client=c,model='fake')
        self.assertEqual(c.calls,2)
    def test_repeated_dialogue(self):
        p=fixture(); p['beats'][1]['text']=p['beats'][0]['text']
        with self.assertRaises(EpisodeValidationError): compile_plan(p)
