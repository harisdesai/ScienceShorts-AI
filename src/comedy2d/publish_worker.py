"""Detached private schedule runner; no authorization is created here."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from .scheduler import load, tick, schedule_path
from src.youtube.uploader import _upload_lock


def launch(package, output):
    package, output = Path(package).resolve(), Path(output).resolve()
    log = schedule_path(package, output).with_suffix('.worker.log')
    with log.open('a', encoding='utf-8') as stream:
        subprocess.Popen([sys.executable, '-m', 'src.comedy2d.publish_worker', str(package), str(output)], stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if os.name == 'nt' else 0, start_new_session=os.name != 'nt')


def work(package, output, *, sleep=time.sleep, step=tick):
    with _upload_lock(schedule_path(package, output).with_suffix('.worker.lock')):
        while True:
            plan = load(package, output)
            if not plan or plan['status'] != 'active':
                return
            if plan['due'] <= time.time():
                step(package, output)
            sleep(2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('package', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    work(args.package, args.output)
