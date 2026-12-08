"""Detached series worker with cooperative cancellation and exclusive ownership."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from .engine.batch import run_batch, save


def launch(package, root, output, cache):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = root / 'active.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('starting')
        (root / 'cancel').unlink(missing_ok=True)
        save(root / 'status.json', {'status': 'starting', 'package': str(Path(package).resolve()), 'started': time.time()})
        with (root / 'worker.log').open('w', encoding='utf-8') as log:
            subprocess.Popen([sys.executable, '-m', 'src.comedy2d.worker', str(Path(package).resolve()), str(root), str(Path(output).resolve()), str(Path(cache).resolve())], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if os.name == 'nt' else 0, start_new_session=os.name != 'nt')
    except BaseException:
        lock.unlink(missing_ok=True)
        raise


def status(root):
    root = Path(root)
    path = root / 'status.json'
    state = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    return state, (root / 'active.lock').exists()


def cancel(root):
    root = Path(root)
    if (root / 'active.lock').exists():
        (root / 'cancel').touch()


def work(package, root, output, cache, *, render=None):
    root = Path(root)
    state, active = status(root)
    if not active or state.get('status') != 'starting' or state.get('package') != str(Path(package).resolve()):
        raise RuntimeError('No matching worker reservation')
    state.update(status='running', pid=os.getpid())
    try:
        save(root / 'status.json', state)
        (root / 'active.lock').write_text(str(os.getpid()), encoding='utf-8')
        run_batch(package, output, cache, render=render, should_stop=lambda: (root / 'cancel').exists())
        state['status'] = 'stopped' if (root / 'cancel').exists() else 'completed'
    except BaseException as exc:
        state.update(status='failed', error=str(exc)[:1000])
        raise
    finally:
        state['finished'] = time.time()
        try:
            save(root / 'status.json', state)
        finally:
            (root / 'active.lock').unlink(missing_ok=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('package', 'root', 'output', 'cache'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    work(a.package, a.root, a.output, a.cache)
