"""Deterministic procedural effects and sample-aligned PCM mixing."""
from dataclasses import dataclass
from pathlib import Path
import tempfile
import numpy as np
import soundfile as sf
from .schema import SFX, Comedy2DEpisode
from .audio_timeline import AudioTimeline

RATE = 24000
# duration, initial frequency, final frequency, noise fraction
PRESETS = dict(zip(SFX, [(.24,880,1320,0),(.22,140,45,.2),(.55,180,1800,.1),(.65,95,55,.5),(.25,1800,180,.05),(.18,330,90,.3),(.45,180,45,.85),(.45,1600,600,.5),(.09,900,150,.8),(.8,65,85,.05),(.35,180,480,.02),(.3,110,35,.5),(.3,750,1200,.35),(.65,650,950,.02)]))

@dataclass(frozen=True)
class ResolvedCue:
    name: str
    start_sec: float
    volume: float


def generate_sfx(name: str, *, seed: int = 0) -> np.ndarray:
    if name not in PRESETS:
        raise ValueError(f'Unknown SFX: {name}')
    duration, f0, f1, noise = PRESETS[name]
    t = np.arange(round(duration * RATE)) / RATE
    phase = 2*np.pi*(f0*t + (f1-f0)*t*t/(2*duration))
    tone = np.sin(phase)
    if name in ('alarm','glitch'):
        tone *= (np.sin(2*np.pi*12*t) > 0)
    if name in ('roar','drone','boing'):
        tone = .7*tone + .3*np.sin(phase*2.03)
    wave = (1-noise)*tone + noise*np.random.default_rng(seed).uniform(-1,1,len(t))
    envelope = np.minimum(1,t/.008)*np.minimum(1,(duration-t)/.025)*np.exp(-2*t/duration)
    return (wave*envelope).astype(np.float32)


def resolve_cues(episode: Comedy2DEpisode, timeline: AudioTimeline) -> tuple[ResolvedCue,...]:
    if len(episode.beats) != len(timeline.lines):
        raise ValueError('Episode and timeline length mismatch')
    cues = []
    for i,(beat,line) in enumerate(zip(episode.beats,timeline.lines)):
        if (line.index,line.speaker,line.text) != (i,beat.dialogue.speaker,beat.dialogue.text):
            raise ValueError('Episode and timeline dialogue mismatch')
        for cue in beat.sfx:
            if cue.name not in PRESETS or not 0 <= cue.volume <= 1:
                raise ValueError('Invalid cue')
            cues.append(ResolvedCue(cue.name,line.resolve(cue.at),cue.volume))
    return tuple(sorted(cues,key=lambda c:c.start_sec))


def mix_audio(episode: Comedy2DEpisode, timeline: AudioTimeline, output_path: Path) -> Path:
    """Mix mono 24kHz WAV; duck effects during speech, preserve timeline length."""
    cues = resolve_cues(episode,timeline)
    n = round(timeline.total_duration_sec*RATE)
    voice = np.zeros(n,dtype=np.float32)
    effects = np.zeros_like(voice)
    duck = np.ones_like(voice)
    for line in timeline.lines:
        if line.audio_path is None:
            if line.speaker or line.text or line.duration_sec != 0:
                raise ValueError("Missing dialogue WAV")
            continue
        samples,rate = sf.read(str(line.audio_path),dtype='float32',always_2d=True)
        if rate <= 0 or not len(samples) or not np.isfinite(samples).all():
            raise ValueError('Invalid dialogue WAV')
        mono = samples.mean(axis=1)
        if rate != RATE:
            mono = np.interp(np.arange(round(len(mono)*RATE/rate))*rate/RATE,np.arange(len(mono)),mono)
        start = round(line.start_sec*RATE)
        end = start+len(mono)
        if start < 0 or end > n or abs(len(mono)/RATE-line.duration_sec) > .002:
            raise ValueError('Dialogue WAV does not match timeline')
        voice[start:end] += mono
        duck[start:end] = .35
    for i,cue in enumerate(cues):
        start = round(cue.start_sec*RATE)
        if not 0 <= start <= n:
            raise ValueError('Cue outside timeline')
        wave = generate_sfx(cue.name,seed=i)[:n-start]
        effects[start:start+len(wave)] += wave*cue.volume*.35
    mixed = voice + effects*duck
    peak = float(np.max(np.abs(mixed)))
    if peak > .95:
        mixed *= .95/peak
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_path.parent) as temp:
        path = Path(temp)/'mix.wav'
        sf.write(str(path),mixed,RATE,subtype='PCM_16')
        path.replace(output_path)
    return output_path
