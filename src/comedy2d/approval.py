"""Local review records bound to package, video and metadata; no uploads."""
import json
from pathlib import Path
from .studio import inspect_production, parse_package
from .engine.batch import digest, save


def default_metadata(series, ep):
    suffix = f' | Ep. {ep.number}'
    return {'title': ep.episode.title[:100-len(suffix)] + suffix,
            'description': f'{ep.episode.title}\n{series.title} — Episode {ep.number}.\nOriginal animated comedy.\n#Shorts #Animation #Comedy',
            'tags': ['animation', 'comedy', 'Bro Logic', 'shorts']}


def validate_metadata(m):
    if not isinstance(m, dict) or set(m) != {'title','description','tags'}:
        raise ValueError('Invalid metadata fields')
    for k, limit in [('title',100),('description',5000)]:
        if not isinstance(m[k],str) or not m[k].strip() or len(m[k].encode('utf-8')) > limit or any(c in m[k] for c in '<>'):
            raise ValueError(f'Invalid {k}')
    tags = m['tags']
    if not isinstance(tags,list) or any(not isinstance(t,str) or not t.strip() or ',' in t or '<' in t or '>' in t for t in tags) or sum(len(t)+3 for t in tags)>500:
        raise ValueError('Invalid tags')


def review(package, output, number, metadata=None, decision=None):
    series, rows, locked = inspect_production(package, output)
    fingerprint = parse_package(Path(package).read_bytes())[1]
    row = next(r for r in rows if r['number']==number)
    path = row['path'].parent / f'review_{number:03d}.json'
    ep = series.episodes[number-1]
    record = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    sha = digest(row['path']) if row['status']=='completed' else None
    valid = sha is not None and record.get('video_sha256')==sha and record.get('package_sha256')==fingerprint
    if decision is None:
        return {'metadata':record.get('metadata',default_metadata(series,ep)), 'decision':record.get('decision','pending') if valid else 'pending'}
    if locked or sha is None or decision not in ('approved','rejected','pending'):
        raise ValueError('Review requires a verified, unlocked render')
    validate_metadata(metadata)
    save(path, {'version':1,'package_sha256':fingerprint,'video_sha256':sha,'metadata':metadata,'decision':decision})
