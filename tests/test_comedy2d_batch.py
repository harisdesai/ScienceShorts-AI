import copy
import json
import tempfile
import unittest
from pathlib import Path
from src.comedy2d.engine.batch import run_batch

FIXTURE = Path(__file__).resolve().parents[1] / 'examples/comedy2d/series_smoke.json'

class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.package = self.root / 'series.json'
        self.data = json.loads(FIXTURE.read_text(encoding='utf-8'))
        second = copy.deepcopy(self.data['episodes'][0])
        second['number'] = 2
        self.data['episodes'].append(second)
        self.write()
        self.calls = []
        self.folder = self.root / 'out' / self.data['series_id']

    def write(self):
        self.package.write_text(json.dumps(self.data), encoding='utf-8')

    def render(self, payload, output, cache):
        self.calls.append(output.name)
        output.write_bytes(b'mock video')
        return {'duration': 20}

    def run_queue(self, render=None):
        return run_batch(self.package, self.root/'out', self.root/'cache', render=render or self.render)

    def test_order_and_skip(self):
        self.run_queue(); self.run_queue()
        self.assertEqual(self.calls, ['episode_001.mp4', 'episode_002.mp4'])

    def test_resume_failure(self):
        def fail(payload, output, cache):
            if output.name == 'episode_002.mp4':
                raise RuntimeError('mock failure')
            return self.render(payload, output, cache)
        with self.assertRaises(RuntimeError): self.run_queue(fail)
        state = json.loads((self.folder/'production.json').read_text())
        self.assertEqual(state['episodes']['2']['status'], 'failed')
        self.run_queue()
        self.assertEqual(self.calls, ['episode_001.mp4', 'episode_002.mp4'])

    def test_corrupt_output(self):
        self.run_queue()
        (self.folder/'episode_001.mp4').write_bytes(b'corrupt')
        self.run_queue()
        self.assertEqual(self.calls[-1], 'episode_001.mp4')
        self.assertEqual(len(self.calls), 3)

    def test_changed_package(self):
        self.run_queue(); self.data['title'] = 'Changed'; self.write()
        with self.assertRaises(ValueError): self.run_queue()
        self.assertEqual(len(self.calls), 2)

    def test_invalid_later_episode(self):
        self.data['episodes'][1]['episode']['beats'][0]['background'] = 'unknown'; self.write()
        with self.assertRaises(ValueError): self.run_queue()
        self.assertEqual(self.calls, [])

    def test_lock(self):
        self.folder.mkdir(parents=True)
        (self.folder/'.production.lock').write_text('123')
        with self.assertRaises(RuntimeError): self.run_queue()
        self.assertEqual(self.calls, [])

    def test_missing_output(self):
        with self.assertRaises(RuntimeError): self.run_queue(lambda *args: {})

    def test_interrupt_resume(self):
        with self.assertRaises(KeyboardInterrupt): self.run_queue(lambda *args: (_ for _ in ()).throw(KeyboardInterrupt()))
        self.run_queue()
        self.assertEqual(len(self.calls), 2)
