import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from src.comedy2d.approval import review
from src.comedy2d.engine.batch import run_batch
from src.comedy2d.publishing import queue, next_episode, upload_next

class PublishingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.package = Path('examples/comedy2d/series_smoke.json')
        def render(payload, output, cache):
            output.write_bytes(b'0000ftyp'+b'0'*20); return {}
        run_batch(self.package,self.root,self.root/'cache',render=render)
    def approve(self):
        review(self.package,self.root,1,review(self.package,self.root,1)['metadata'],'approved')
    def upload(self, fn):
        uploader=SimpleNamespace(client=SimpleNamespace(verify_channel=lambda: SimpleNamespace(channel_id='test')), _execute_resumable_upload=fn)
        return upload_next(self.package,self.root,number=1,confirmed=True,made_for_kids=False,synthetic=False,uploader=uploader)
    def test_pending_blocks(self):
        self.assertIsNone(next_episode(queue(self.package,self.root)[1]))
        with self.assertRaises(ValueError): self.upload(lambda **kw: self.fail('unexpected upload'))
    def test_completed_blocks_repeat(self):
        self.approve()
        self.assertEqual(self.upload(lambda **kw: {'id':'fake'})['status'],'completed')
        with self.assertRaises(ValueError): self.upload(lambda **kw: self.fail('duplicate'))
    def test_uncertain_blocks_repeat(self):
        self.approve()
        def fail(**kw): raise TimeoutError()
        with self.assertRaises(TimeoutError): self.upload(fail)
        self.assertEqual(queue(self.package,self.root)[1][0]['upload']['status'],'uncertain')
        with self.assertRaises(ValueError): self.upload(lambda **kw: self.fail('duplicate'))
