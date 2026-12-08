"""Local series package registry and read-only production inspection."""
import hashlib
import json
import os
import tempfile
from pathlib import Path
from .engine.series import MAX_PACKAGE_BYTES, validate_series, _unique_pairs, _invalid_constant
from .engine.batch import digest


def parse_package(raw):
    if len(raw) > MAX_PACKAGE_BYTES:
        raise ValueError('Package exceeds 8 MiB')
    payload = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant)
    series = validate_series(payload)
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    return series, fingerprint


def import_package(raw, registry):
    series, fingerprint = parse_package(raw)
    registry = Path(registry)
    registry.mkdir(parents=True, exist_ok=True)
    path = registry / f'{series.series_id}.json'
    # Exclusive creation via hard link prevents concurrent replacement.
    with tempfile.NamedTemporaryFile(dir=registry, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(raw)
    try:
        try:
            os.link(temp, path)
        except FileExistsError:
            if parse_package(path.read_bytes())[1] != fingerprint:
                raise ValueError('Series ID already imported with different content; use a new ID')
    finally:
        temp.unlink(missing_ok=True)
    return path


def inspect_production(package, output_root):
    series, fingerprint = parse_package(Path(package).read_bytes())
    folder = Path(output_root) / series.series_id
    state_path = folder / 'production.json'
    state = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else None
    if state is not None and (state.get('version') != 1 or state.get('package_sha256') != fingerprint or set(state['episodes']) != {str(e.number) for e in series.episodes}):
        raise ValueError('Production state does not match this package')
    rows = []
    for ep in series.episodes:
        record = state['episodes'][str(ep.number)] if state else {'status': 'pending'}
        path = folder / f'episode_{ep.number:03d}.mp4'
        status = record['status']
        if status == 'completed' and not (path.is_file() and path.stat().st_size and digest(path) == record.get('sha256')):
            status = 'invalid output'
        rows.append({'number': ep.number, 'title': ep.episode.title, 'status': status, 'path': path, 'error': record.get('error', '')})
    return series, rows, (folder / '.production.lock').exists()
