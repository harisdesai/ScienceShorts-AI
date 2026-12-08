"""Pure beat-local prop transforms; no Pygame dependency."""
from dataclasses import dataclass
import math
from .schema import BeatSpec
from .animator import MotionPose

@dataclass(frozen=True)
class ResolvedProp:
    id: str
    kind: str
    state: str
    x: float
    y: float
    scale: float
    attached_to: str


def resolve_props(beat: BeatSpec, poses: tuple[MotionPose, ...], progress: float,
                  *, width: int = 1080, height: int = 1920) -> tuple[ResolvedProp, ...]:
    """Return pixel centers. Attached x/y are local offsets centered at .5.

    Offsets use reference canvas dimensions, then inherit actor scale,
    squash and rotation. Prop size inherits scale, but sprites stay upright.
    State changes are beat-local; the next beat supplies a fresh snapshot.
    """
    if not 0 <= progress <= 1 or width <= 0 or height <= 0:
        raise ValueError('Invalid progress or canvas')
    actors = {p.character: p for p in poses}
    result = []
    for prop in beat.props:
        state = prop.state
        for change in sorted(beat.prop_changes, key=lambda c: c.at):
            if change.prop_id == prop.id and change.at <= progress:
                state = change.state
        x, y, scale = prop.x * width, prop.y * height, prop.scale
        if prop.attached_to:
            actor = actors.get(prop.attached_to)
            if actor is None:
                raise ValueError(f'Missing attachment pose: {prop.attached_to}')
            dx = (prop.x - .5) * width * actor.scale * actor.squash[0]
            dy = (prop.y - .5) * height * actor.scale * actor.squash[1]
            angle = math.radians(actor.angle_deg)
            x = actor.x * width + dx * math.cos(angle) + dy * math.sin(angle)
            y = actor.y * height - dx * math.sin(angle) + dy * math.cos(angle)
            scale = max(.1, min(2., scale * actor.scale))
        result.append(ResolvedProp(prop.id, prop.kind, state, x, y, scale, prop.attached_to))
    return tuple(result)


def solve_arm(shoulder, target, length, side):
    """Equal-length two-link IK, clamped to reachable distance."""
    dx,dy = target[0]-shoulder[0],target[1]-shoulder[1]
    d = math.hypot(dx,dy)
    ux,uy = (dx/d,dy/d) if d > 1e-8 else (float(side),0.)
    reach = max(1e-6,min(d,2*length))
    h = math.sqrt(max(0.,length*length-(reach/2)**2))
    elbow = (shoulder[0]+ux*reach/2-uy*h*side,shoulder[1]+uy*reach/2+ux*h*side)
    hand = (shoulder[0]+ux*reach,shoulder[1]+uy*reach)
    return elbow,hand


def hand_targets(beat, pose, props, progress):
    """Return sprite-local targets and blend weights, before camera transforms."""
    result = {}
    for c in beat.contacts:
        if c.character != pose.character or not c.start <= progress <= c.end: continue
        p = next(p for p in props if p.id == c.prop_id)
        if p.state == 'broken': continue
        # Breaker artwork: knob (175,135 or 235), sprite center (105,180).
        dx = p.x+70*p.scale-pose.x*1080
        dy = p.y+(-45 if p.state == 'on' else 55)*p.scale-pose.y*1920
        a = math.radians(pose.angle_deg)
        u,v = dx*math.cos(a)-dy*math.sin(a),dx*math.sin(a)+dy*math.cos(a)
        q = (progress-c.start)/(c.end-c.start)
        weight = min(1.,q*5,(1-q)*5)
        result[c.hand] = (u,v,weight)
    return result
