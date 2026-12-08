"""Sequential, resumable production of validated series packages."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from .series import MAX_PACKAGE_BYTES, validate_series, _unique_pairs, _invalid_constant


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, state):
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(state, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def run_batch(package, output_root, cache_dir, *, render=None, should_stop=None):
    with Path(package).open('rb') as stream:
        raw = stream.read(MAX_PACKAGE_BYTES + 1)
    if len(raw) > MAX_PACKAGE_BYTES:
        raise ValueError('Package exceeds size limit')
    payload = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant)
    series = validate_series(payload)
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    folder = Path(output_root) / series.series_id
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / '.production.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f'Batch locked: {lock}. Remove only after confirming no producer is running.') from exc
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(str(os.getpid()))
        path = folder / 'production.json'
        if path.exists():
            state = json.loads(path.read_text(encoding='utf-8'))
            if state.get('package_sha256') != fingerprint:
                raise ValueError('Series package changed; use a new series_id or output root')
            if state.get('version') != 1 or set(state['episodes']) != {str(e.number) for e in series.episodes}:
                raise ValueError('Invalid production state')
        else:
            state = {'version': 1, 'series_id': series.series_id, 'package_sha256': fingerprint,
                     'episodes': {str(e.number): {'status': 'pending'} for e in series.episodes}}
            save(path, state)
        if render is None:
            from .renderer import render_episode
            render = render_episode
        for entry in payload['episodes']:
            if should_stop is not None and should_stop():
                break
            key = str(entry['number'])
            output = folder / f'episode_{entry["number"]:03d}.mp4'
            record = state['episodes'][key]
            if record['status'] == 'completed' and output.is_file() and output.stat().st_size > 0 and digest(output) == record.get('sha256'):
                continue
            state['episodes'][key] = {'status': 'rendering'}
            save(path, state)
            try:
                # Never mistake a stale output for a newly produced video.
                output.unlink(missing_ok=True)
                info = render(entry['episode'], output, Path(cache_dir))
                if not output.is_file() or not output.stat().st_size:
                    raise RuntimeError('Renderer produced no video')
                state['episodes'][key] = {'status': 'completed', 'sha256': digest(output), 'metadata': info}
                save(path, state)
            except Exception as exc:
                state['episodes'][key] = {'status': 'failed', 'error': str(exc)[:1000]}
                save(path, state)
                raise
        return state
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path)
    parser.add_argument('--output-root', type=Path, default=Path('outputs/series'))
    parser.add_argument('--cache', type=Path, default=Path('outputs/cache/comedy2d/engine_tts'))
    args = parser.parse_args()
    print(json.dumps(run_batch(args.package, args.output_root, args.cache), indent=2))


if __name__ == '__main__':
    main()
