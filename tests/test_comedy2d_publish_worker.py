import unittest
from unittest.mock import patch
from contextlib import nullcontext
from src.comedy2d.publish_worker import work

class PublishWorkerTests(unittest.TestCase):
    @patch('src.comedy2d.publish_worker._upload_lock', return_value=nullcontext())
    @patch('src.comedy2d.publish_worker.schedule_path')
    @patch('src.comedy2d.publish_worker.load', side_effect=[{'status':'active','due':0},{'status':'completed'}])
    def test_due(self, load, path, lock):
        calls=[]
        work('package','output',sleep=lambda _:None,step=lambda *a:calls.append(a))
        self.assertEqual(calls,[('package','output')])

    @patch('src.comedy2d.publish_worker._upload_lock', return_value=nullcontext())
    @patch('src.comedy2d.publish_worker.schedule_path')
    @patch('src.comedy2d.publish_worker.load', return_value={'status':'paused'})
    def test_paused(self, load, path, lock):
        work('package','output',sleep=lambda _:self.fail(),step=lambda *a:self.fail())
