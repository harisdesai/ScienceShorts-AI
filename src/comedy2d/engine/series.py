"""Validate complete, data-only series packages before production."""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from dataclasses import dataclass
from .schema import Comedy2DEpisode, EpisodeValidationError, validate_episode

MAX_PACKAGE_BYTES = 8 * 1024 * 1024

class SeriesValidationError(ValueError):
    pass

@dataclass(frozen=True)
class SeriesEpisode:
    number: int
    continuity: str
    episode: Comedy2DEpisode

@dataclass(frozen=True)
class Series:
    series_id: str
    title: str
    episodes: tuple[SeriesEpisode, ...]


def _object(value, keys, path):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise SeriesValidationError(f'{path}: expected exactly {", ".join(keys)}')


def _text(value, limit, path):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise SeriesValidationError(f'{path}: expected nonblank text up to {limit} characters')
    return value


def validate_series(payload) -> Series:
    _object(payload, ('version', 'series_id', 'title', 'episodes'), 'series')
    if type(payload['version']) is not int or payload['version'] != 1:
        raise SeriesValidationError('series.version: expected 1')
    sid = payload['series_id']
    if not isinstance(sid, str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,47}', sid):
        raise SeriesValidationError('series.series_id: invalid identifier')
    title = _text(payload['title'], 100, 'series.title')
    entries = payload['episodes']
    if not isinstance(entries, list) or not 1 <= len(entries) <= 100:
        raise SeriesValidationError('series.episodes: expected 1 to 100 episodes')
    episodes = []
    for number, entry in enumerate(entries, 1):
        path = f'series.episodes[{number-1}]'
        _object(entry, ('number', 'continuity', 'episode'), path)
        if type(entry['number']) is not int or entry['number'] != number:
            raise SeriesValidationError(f'{path}.number: expected {number}')
        continuity = _text(entry['continuity'], 2000, path+'.continuity')
        try:
            episode = validate_episode(entry['episode'])
        except EpisodeValidationError as exc:
            raise SeriesValidationError(f'{path}.{exc}') from exc
        episodes.append(SeriesEpisode(number, continuity, episode))
    return Series(sid, title, tuple(episodes))


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise SeriesValidationError(f'duplicate JSON key: {key}')
        result[key] = value
    return result


def _invalid_constant(value):
    raise SeriesValidationError(f'invalid JSON constant: {value}')


def load_series(path: Path) -> Series:
    try:
        with Path(path).open('rb') as stream:
            data = stream.read(MAX_PACKAGE_BYTES + 1)
        if len(data) > MAX_PACKAGE_BYTES:
            raise SeriesValidationError('series package exceeds 8 MiB')
        payload = json.loads(data.decode('utf-8-sig'), object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant)
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise SeriesValidationError(f'cannot read series package: {exc}') from exc
    return validate_series(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path)
    args = parser.parse_args()
    try:
        series = load_series(args.package)
    except SeriesValidationError as exc:
        parser.exit(1, f'Invalid series: {exc}\n')
    print(json.dumps({'series_id': series.series_id, 'title': series.title, 'episode_count': len(series.episodes), 'episodes': [{'number': e.number, 'title': e.episode.title, 'beats': len(e.episode.beats)} for e in series.episodes]}, indent=2))

if __name__ == '__main__':
    main()
