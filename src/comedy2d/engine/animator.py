"""Deterministic, beat-relative sprite motion; no rendering dependencies."""
from dataclasses import dataclass
import math
from .schema import BeatSpec, ACTIONS

@dataclass(frozen=True)
class MotionPose:
    character: str
    expression: str
    x: float
    y: float
    scale: float
    squash: tuple[float, float]
    angle_deg: float
    mouth_open: float


def motion_offset(action: str, progress: float, intensity: float):
    """Return normalized dx/dy, squash deltas and rotation in degrees.

    Motions return to the base pose at interval boundaries. Persistent
    displacement is expressed by the next beat's actor position.
    """
    if action not in ACTIONS or not 0 <= progress <= 1 or not 0 <= intensity <= 1:
        raise ValueError('Invalid motion parameters')
    if progress in (0, 1):
        return (0., 0., 0., 0., 0.)
    p, a = progress, intensity
    e = math.sin(math.pi*p)
    wave = lambda cycles: math.sin(2*math.pi*cycles*p)*e
    if action == 'idle': values = (0, -.008*e, .025*wave(2), -.025*wave(2), 0)
    elif action in ('run', 'chase'): values = (.20*e, -.035*abs(wave(4)), .07*wave(4), -.07*wave(4), -12*e)
    elif action == 'jump': values = (0, -.20*e, -.10*e, .15*e, 8*wave(1))
    elif action == 'fall': values = (.05*e, .10*e, .12*e, -.18*e, 75*e)
    elif action == 'bounce': values = (0, -.10*abs(wave(2)), .12*wave(2), -.15*wave(2), 0)
    elif action == 'recoil': values = (-.10*e*(1-p), .025*e, .15*e, -.20*e, 22*e)
    elif action == 'shiver': values = (.009*wave(12), 0, 0, 0, 4*wave(12))
    elif action == 'sleep': values = (0, .045*e, .04*e, -.08*e, 85*e)
    else: values = (0, -.005*abs(wave(3)), .025*wave(3), -.025*wave(3), 2*wave(2))
    return tuple(v*a for v in values)


def evaluate_poses(beat: BeatSpec, progress: float, *, mouth_open: float = 0.0) -> tuple[MotionPose, ...]:
    """Evaluate a validated beat. Coordinates remain normalized until rendering."""
    if not 0 <= progress <= 1 or not 0 <= mouth_open <= 1:
        raise ValueError('Invalid progress or mouth opening')
    result = []
    for actor in beat.actors:
        dx = dy = sx = sy = angle = 0.
        for action in beat.actions:
            if action.character != actor.character or not action.start <= progress <= action.end:
                continue
            local = (progress-action.start)/(action.end-action.start)
            x,y,u,v,r = motion_offset(action.action, local, action.intensity)
            dx += x; dy += y; sx += u; sy += v; angle += r
        clamp = lambda v,lo,hi: max(lo,min(hi,v))
        result.append(MotionPose(actor.character, actor.expression,
            clamp(actor.x+dx,0,1), clamp(actor.y+dy,0,1), actor.scale,
            (clamp(1+sx,.5,1.5),clamp(1+sy,.5,1.5)), angle,
            mouth_open if actor.character == beat.dialogue.speaker else 0.))
    return tuple(result)
