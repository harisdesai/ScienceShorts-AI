import copy
import json
import tempfile
import unittest
from pathlib import Path
from src.comedy2d.engine.series import load_series, validate_series, SeriesValidationError

FIXTURE = Path(__file__).resolve().parents[1] / 'examples/comedy2d/series_smoke.json'

class SeriesTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(FIXTURE.read_text(encoding='utf-8'))

    def test_load(self):
        self.assertEqual(load_series(FIXTURE).series_id, 'import_smoke')

    def test_preserve_dialogue(self):
        result = validate_series(self.data)
        self.assertEqual([b.dialogue.text for b in result.episodes[0].episode.beats], [b['dialogue']['text'] for b in self.data['episodes'][0]['episode']['beats']])

    def test_order(self):
        second = copy.deepcopy(self.data['episodes'][0]); second['number'] = 2
        self.data['episodes'].append(second)
        self.assertEqual([e.number for e in validate_series(self.data).episodes], [1,2])
        second['number'] = 1
        with self.assertRaises(SeriesValidationError): validate_series(self.data)

    def test_invalid_later_episode(self):
        second = copy.deepcopy(self.data['episodes'][0]); second['number'] = 2
        second['episode']['beats'][0]['background'] = 'unknown'
        self.data['episodes'].append(second)
        with self.assertRaisesRegex(SeriesValidationError, r'episodes\[1\]'): validate_series(self.data)

    def test_invalid_metadata(self):
        for key, value in [('version', True), ('series_id', '../bad'), ('title', ' '), ('episodes', [])]:
            with self.subTest(key=key):
                data = dict(self.data, **{key:value})
                with self.assertRaises(SeriesValidationError): validate_series(data)

    def test_unknown_field(self):
        self.data['unexpected'] = 1
        with self.assertRaises(SeriesValidationError): validate_series(self.data)

    def test_bad_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'bad.json'
            for content in ['{', '{"version":1,"version":1}', '{"version":NaN}']:
                path.write_text(content)
                with self.assertRaises(SeriesValidationError): load_series(path)
