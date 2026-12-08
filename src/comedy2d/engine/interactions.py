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
