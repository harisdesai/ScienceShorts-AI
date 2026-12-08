import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.comedy2d.worker import launch, status, cancel, work

FIXTURE = Path(__file__).resolve().parents[1] / 'examples/comedy2d/series_smoke.json'

class WorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = (FIXTURE, self.root/'worker', self.root/'out', self.root/'cache')

    def reserve(self):
        with patch('src.comedy2d.worker.subprocess.Popen'):
            launch(*self.args)

    def test_exclusive(self):
        self.reserve()
        with self.assertRaises(FileExistsError): self.reserve()

    def test_cancel_and_resume(self):
        self.reserve(); cancel(self.args[1])
        work(*self.args, render=lambda *a: self.fail('cancelled render'))
        self.assertEqual(status(self.args[1])[0]['status'], 'stopped')
        self.reserve()
        def render(payload, output, cache):
            output.write_bytes(b'video'); return {}
        work(*self.args, render=render)
        self.assertEqual(status(self.args[1])[0]['status'], 'completed')
        self.assertFalse(status(self.args[1])[1])

    def test_launch_failure(self):
        with patch('src.comedy2d.worker.subprocess.Popen', side_effect=OSError('failed')):
            with self.assertRaises(OSError): launch(*self.args)
        self.assertFalse(status(self.args[1])[1])
