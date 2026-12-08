import unittest, json
from pathlib import Path
from src.comedy2d.engine.schema import validate_episode, EpisodeValidationError
from src.comedy2d.engine.effects import active_punchlines, frozen_progress

class PunchlineTests(unittest.TestCase):
    def setUp(self):
        self.data=json.loads(Path('examples/comedy2d/punchline_demo.json').read_text())
    def test_timing(self):
        beat=validate_episode(self.data).beats[0]
        self.assertEqual(active_punchlines(beat,0,4),())
        self.assertEqual(frozen_progress(beat,.55,4),.5)
        self.assertEqual(frozen_progress(beat,.9,4),.9)
    def test_invalid(self):
        self.data['beats'][0]['punchline_effects'][0]['duration']=2
        with self.assertRaises(EpisodeValidationError): validate_episode(self.data)
    def test_legacy(self):
        del self.data['beats'][0]['punchline_effects']
        self.assertEqual(validate_episode(self.data).beats[0].punchline_effects,())
