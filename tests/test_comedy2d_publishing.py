import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from src.comedy2d.approval import review
from src.comedy2d.engine.batch import run_batch
from src.comedy2d.publishing import queue, next_episode, upload_next, reconcile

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

    def test_reconcile(self):
        self.approve()
        def fail(**kw): raise TimeoutError()
        with self.assertRaises(TimeoutError): self.upload(fail)
        record = queue(self.package,self.root)[1][0]['upload']
        info = SimpleNamespace(channel_id='test', title=record['title'], privacy_status='private', upload_status='processed', video_id='remote', published_at='')
        uploader = SimpleNamespace(client=SimpleNamespace(get_video_status=lambda _: info))
        with self.assertRaises(ValueError): reconcile(self.package,self.root,number=1,video_id='remote',confirmed=False,uploader=uploader)
        info.channel_id='wrong'
        with self.assertRaises(ValueError): reconcile(self.package,self.root,number=1,video_id='remote',confirmed=True,uploader=uploader)
        info.channel_id='test'
        self.assertEqual(reconcile(self.package,self.root,number=1,video_id='remote',confirmed=True,uploader=uploader)['status'],'completed')

    def test_cross_pipeline_attempt_blocks(self):
        from src.youtube.uploader import check_other_uploads, YouTubeDuplicateUploadError
        from src.comedy2d.engine.batch import digest
        import json
        self.approve()
        row = queue(self.package,self.root)[1][0]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'job'/'youtube_upload.json'; p.parent.mkdir()
            p.write_text(json.dumps({'status':'uncertain','file_sha256':digest(row['path'])}))
            with self.assertRaises(YouTubeDuplicateUploadError): check_other_uploads(Path(tmp),digest(row['path']),'*/youtube_upload.json')
