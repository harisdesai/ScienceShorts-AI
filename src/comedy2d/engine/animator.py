"""Deterministic, beat-relative sprite motion; no rendering dependencies."""
from dataclasses import dataclass, replace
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
    limbs: tuple[float, float, float, float] = (0., 0., 0., 0.)
    gesture: tuple[str, float, float] | None = None


GESTURES = ("facepalm", "point", "scratch_head")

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
    if action in GESTURES: values = (0, 0, 0, 0, 0)
    elif action == 'idle': values = (0, -.008*e, .025*wave(2), -.025*wave(2), 0)
    elif action in ('run', 'chase'): values = (.20*e, -.035*abs(wave(4)), .07*wave(4), -.07*wave(4), -12*e)
    elif action == 'jump': values = (0, -.20*e, -.10*e, .15*e, 8*wave(1))
    elif action == 'fall': values = (.05*e, .10*e, .12*e, -.18*e, 75*e)
    elif action == 'bounce': values = (0, -.10*abs(wave(2)), .12*wave(2), -.15*wave(2), 0)
    elif action == 'recoil':
        hit = math.sin(math.pi * min(1., p/.65)) if p < .65 else 0.
        values = (-.085*hit, .035*hit, .20*hit, -.24*hit, 34*hit)
    elif action == 'stumble': values = (.065*e+.035*wave(2), .055*e, .09*e, -.13*e, 38*wave(1))
    elif action == 'anticipation': values = (-.025*e, .045*e, .18*e, -.22*e, -10*e)
    elif action == 'victory_dance': values = (.045*wave(2), -.065*abs(wave(3)), .08*wave(3), -.08*wave(3), 18*wave(2))
    elif action == 'shiver': values = (.009*wave(12), 0, 0, 0, 4*wave(12))
    elif action == 'sleep': values = (0, .045*e, .04*e, -.08*e, 85*e)
    else: values = (0, -.005*abs(wave(3)), .025*wave(3), -.025*wave(3), 2*wave(2))
    return tuple(v*a for v in values)


def limb_motion(action, progress, intensity):
    """Offsets in reference pixels: left/right hands, left/right feet."""
    if action not in ACTIONS or not 0 <= progress <= 1 or not 0 <= intensity <= 1:
        raise ValueError('Invalid limb motion')
    if progress in (0, 1): return (0.,)*4
    e = math.sin(math.pi*progress)*intensity
    w = math.sin(8*math.pi*progress)*e
    if action in ('run','chase'): return (65*w,-65*w,70*w,-70*w)
    if action == 'talk': return (-35*e, -65*e+20*w,0,0)
    if action in ('jump','bounce'): return (-70*e,-70*e,-55*e,-55*e)
    if action in ('fall','recoil'): return (-85*e,-85*e,35*e,-35*e)
    if action == 'stumble': return (-70*e+25*w,-70*e-25*w,55*w,-55*w)
    if action == 'anticipation': return (25*e,25*e,-20*e,-20*e)
    if action == 'victory_dance': return (-55*e+35*w,-55*e-35*w,65*w,-65*w)
    if action == 'shiver': return (12*w,-12*w,8*w,-8*w)
    if action == 'sleep': return (30*e,30*e,0,0)
    return (0.,)*4


def evaluate_poses(beat: BeatSpec, progress: float, *, mouth_open: float = 0.0) -> tuple[MotionPose, ...]:
    """Evaluate a validated beat. Coordinates remain normalized until rendering."""
    if not 0 <= progress <= 1 or not 0 <= mouth_open <= 1:
        raise ValueError('Invalid progress or mouth opening')
    result = []
    for actor in beat.actors:
        dx = dy = sx = sy = angle = 0.
        limbs = [0.]*4
        gesture = None
        for action in beat.actions:
            if action.character != actor.character or not action.start <= progress <= action.end:
                continue
            local = (progress-action.start)/(action.end-action.start)
            # Optional eased timing keeps velocity continuous at action boundaries.
            smooth = beat.smooth_motion
            local = local + smooth * (local*local*(3-2*local)-local)
            local = max(0., min(1., local))
            if action.action in GESTURES and 0 < local < 1 and action.intensity > 0:
                gesture = (action.action, min(1., local*5, (1-local)*5)*action.intensity, local)
            x,y,u,v,r = motion_offset(action.action, local, action.intensity)
            dx += x; dy += y; sx += u; sy += v; angle += r
            limbs = [v+d for v,d in zip(limbs, limb_motion(action.action,local,action.intensity))]
        clamp = lambda v,lo,hi: max(lo,min(hi,v))
        q = progress*progress*(3-2*progress)
        base_x = actor.x + q*((actor.end_x if actor.end_x is not None else actor.x)-actor.x)
        base_y = actor.y + q*((actor.end_y if actor.end_y is not None else actor.y)-actor.y)
        base_angle = actor.angle + q*((actor.end_angle if actor.end_angle is not None else actor.angle)-actor.angle)
        result.append(MotionPose(actor.character, actor.expression,
            clamp(base_x+dx,0,1), clamp(base_y+dy,0,1), actor.scale,
            (clamp(1+sx,.5,1.5),clamp(1+sy,.5,1.5)), angle+base_angle,
            mouth_open if actor.character == beat.dialogue.speaker else 0.,
            tuple(clamp(v,-100,100) for v in limbs), gesture))
    return tuple(ground_pose(p,a.floor_y) for p,a in zip(result,beat.actors))


def ground_pose(p, floor_y):
    """Approximate rotated body bounds; clamp penetration, preserve jumps."""
    if floor_y is None: return p
    sx,sy = p.scale*p.squash[0],p.scale*p.squash[1]
    a = math.radians(p.angle_deg)
    bottom = max(-x*sx*math.sin(a)+y*sy*math.cos(a) for x in (-152,152) for y in (-455,144))
    return replace(p,y=max(0.,min(p.y,floor_y-bottom/1920)))
