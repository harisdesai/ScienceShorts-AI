import json
import tempfile
import unittest
from pathlib import Path
from src.comedy2d.studio import import_package, inspect_production
from src.comedy2d.engine.batch import run_batch

class StudioTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = (Path(__file__).resolve().parents[1] / 'examples/comedy2d/series_smoke.json').read_bytes()
    def test_import_idempotent_and_conflict(self):
        p = import_package(self.raw, self.root)
        self.assertEqual(p, import_package(self.raw, self.root))
        data = json.loads(self.raw); data['title'] = 'Different title'
        with self.assertRaises(ValueError): import_package(json.dumps(data).encode(), self.root)
        self.assertEqual(p.read_bytes(), self.raw)
    def test_invalid_import(self):
        with self.assertRaises(ValueError): import_package(b'{}', self.root)
        self.assertEqual(list(self.root.glob('*.json')), [])
    def test_status_and_corruption(self):
        p = import_package(self.raw, self.root)
        out = self.root/'out'
        self.assertEqual(inspect_production(p,out)[1][0]['status'], 'pending')
        def render(payload, output, cache):
            output.write_bytes(b'video'); return {}
        run_batch(p,out,self.root/'cache',render=render)
        _, rows, locked = inspect_production(p,out)
        self.assertFalse(locked); self.assertEqual(rows[0]['status'],'completed')
        rows[0]['path'].write_bytes(b'bad')
        self.assertEqual(inspect_production(p,out)[1][0]['status'],'invalid output')
