import tempfile
import unittest
from pathlib import Path
from src.comedy2d.approval import review, validate_metadata
from src.comedy2d.engine.batch import run_batch

class ApprovalTests(unittest.TestCase):
    def test_review_and_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); package=Path('examples/comedy2d/series_smoke.json')
            def render(payload, output, cache):
                output.write_bytes(b'video'); return {}
            run_batch(package,root,root/'cache',render=render)
            m=review(package,root,1)['metadata']
            review(package,root,1,m,'approved')
            self.assertEqual(review(package,root,1)['decision'],'approved')
            review(package,root,1,m,'pending')
            self.assertEqual(review(package,root,1)['decision'],'pending')
            review(package,root,1,m,'approved')
            next(root.glob('*/episode_001.mp4')).write_bytes(b'changed')
            self.assertEqual(review(package,root,1)['decision'],'pending')
            with self.assertRaises(ValueError): review(package,root,1,m,'approved')
    def test_invalid_metadata(self):
        with self.assertRaises(ValueError): validate_metadata({'title':'x'*101,'description':'ok','tags':[]})
