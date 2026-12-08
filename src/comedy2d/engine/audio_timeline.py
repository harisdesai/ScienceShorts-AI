"""Audio-first timing, independent of rendering and live LLMs."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import tempfile
import math
import numpy as np
import soundfile as sf
from .schema import Comedy2DEpisode, MIN_DURATION_SEC, MAX_DURATION_SEC

SPEAKER_CONFIG = {
    'Bro': ('am_adam', 1.18, (45, 230, 255)),
    'Dude': ('am_michael', 1.12, (255, 210, 60)),
    'System': ('af_heart', 1.08, (255, 70, 120)),
    'Demon': ('am_michael', .96, (255, 85, 115)),
}

class AudioTimelineError(ValueError):
    pass

@dataclass(frozen=True)
class TimedLine:
    index: int
    speaker: str
    text: str
    start_sec: float
    end_sec: float
    duration_sec: float
    audio_path: Path | None
    rms_envelope: tuple[float, ...]
    beat_end_sec: float

    def resolve(self, progress: float) -> float:
        if not 0 <= progress <= 1:
            raise AudioTimelineError('Progress must be between 0 and 1')
        return self.start_sec + progress * (self.beat_end_sec - self.start_sec)

@dataclass(frozen=True)
class AudioTimeline:
    lines: tuple[TimedLine, ...]
    total_duration_sec: float
    max_gap_sec: float
    fps: int


def _default_tts():
    from src.tts.engine import KokoroTTS
    return KokoroTTS(device='cpu', lang_code='a')


def cache_path(directory, text, voice, speed, model_identity):
    key = json.dumps(['trim-v1', model_identity, 'a', text, voice, speed], ensure_ascii=False)
    return Path(directory) / (hashlib.sha256(key.encode('utf-8')).hexdigest() + '.wav')


def _read(path):
    samples, rate = sf.read(str(path), dtype='float32', always_2d=True)
    if not len(samples) or rate <= 0 or not np.isfinite(samples).all():
        raise AudioTimelineError('Invalid or empty WAV')
    return samples, rate


def _trim(samples, rate):
    # Conservative edge-only trim: retain quiet speech and internal pauses.
    active = np.flatnonzero(np.max(np.abs(samples), axis=1) >= .001)
    if not len(active):
        raise AudioTimelineError('TTS produced silent audio')
    pad = int(rate * .01)
    return samples[max(0, int(active[0])-pad):min(len(samples), int(active[-1])+pad+1)]


def _rms(samples, rate, fps):
    result = []
    for i in range(math.ceil(len(samples)*fps/rate)):
        chunk = samples[int(i*rate/fps):int((i+1)*rate/fps)]
        result.append(min(1., float(np.sqrt(np.mean(chunk**2)))*4.5) if chunk.size else 0.)
    return tuple(result)


def synthesize_timeline(episode: Comedy2DEpisode, cache_dir: Path, *,
                        tts_factory=None, model_identity='kokoro-82m:0.9.4', fps=30):
    """One line per beat. Last beat includes the ending hold; others include the gap."""
    if type(fps) is not int or not 1 <= fps <= 120:
        raise AudioTimelineError('Invalid FPS')
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tts = None
    lines = []
    cursor = .06
    gaps = []
    try:
        for i, beat in enumerate(episode.beats):
            speaker, text = beat.dialogue.speaker, beat.dialogue.text
            if beat.silent_duration_sec:
                end = cursor + beat.silent_duration_sec
                lines.append(TimedLine(i, "", "", cursor, cursor, 0., None, (), end))
                cursor = end
                if cursor > MAX_DURATION_SEC:
                    raise AudioTimelineError(f"Episode exceeds {MAX_DURATION_SEC}s at beat {i+1}")
                continue
            voice, speed, _ = SPEAKER_CONFIG[speaker]
            path = cache_path(cache_dir, text, voice, speed, model_identity)
            try:
                samples, rate = _read(path)
                if not np.any(np.abs(samples) >= .001):
                    raise AudioTimelineError('Silent cache')
            except (OSError, RuntimeError, AudioTimelineError):
                if tts is None:
                    tts = (tts_factory or _default_tts)()
                with tempfile.TemporaryDirectory(dir=cache_dir) as temp:
                    raw = Path(temp) / 'raw.wav'
                    tts.synthesize(text, raw, voice=voice, speed=speed)
                    samples, rate = _read(raw)
                    samples = _trim(samples, rate)
                    ready = Path(temp) / 'ready.wav'
                    sf.write(str(ready), samples, rate, subtype='PCM_16')
                    samples, rate = _read(ready)
                    ready.replace(path)
            duration = len(samples)/rate
            end = cursor + duration
            last = i == len(episode.beats)-1
            gap = .45 if last else (.18 if i == len(episode.beats)-2 else .14)
            if not last:
                gaps.append(gap)
            lines.append(TimedLine(i, speaker, text, cursor, end, duration, path,
                                   _rms(samples, rate, fps), end+gap))
            cursor = end+gap
            if cursor > MAX_DURATION_SEC:
                raise AudioTimelineError(f'Episode exceeds {MAX_DURATION_SEC}s at beat {i+1} ({cursor:.2f}s); shorten dialogue and retry')
    finally:
        if tts is not None:
            tts.release()
    if cursor < MIN_DURATION_SEC:
        raise AudioTimelineError(f'Episode is {cursor:.2f}s; add meaningful action or dialogue to reach {MIN_DURATION_SEC}s')
    return AudioTimeline(tuple(lines), cursor, max(gaps, default=0.), fps)
