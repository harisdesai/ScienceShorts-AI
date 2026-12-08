import unittest
from types import SimpleNamespace
import test_comedy2d_publishing as fixtures
from src.comedy2d.scheduler import authorize, tick, pause
from src.comedy2d.approval import review

class ScheduleTests(unittest.TestCase):
    setUp = fixtures.PublishingTests.setUp
    approve = fixtures.PublishingTests.approve
    def plan(self):
        self.approve()
        return authorize(self.package,self.root,confirmed=True,kids=False,synthetic=False,interval=60,now=100)
    def test_due_and_complete(self):
        self.plan()
        self.assertEqual(tick(self.package,self.root,now=99)['status'],'active')
        uploader=SimpleNamespace(client=SimpleNamespace(verify_channel=lambda: SimpleNamespace(channel_id='test')), _execute_resumable_upload=lambda **kw:{'id':'fake'})
        self.assertEqual(tick(self.package,self.root,now=100,uploader=uploader)['status'],'completed')
    def test_pause(self):
        self.plan(); pause(self.package,self.root)
        self.assertEqual(tick(self.package,self.root,now=100)['status'],'paused')
    def test_changed_metadata(self):
        self.plan()
        m=review(self.package,self.root,1)['metadata']; m['title']='Changed'
        review(self.package,self.root,1,m,'approved')
        self.assertEqual(tick(self.package,self.root,now=100)['status'],'blocked')
