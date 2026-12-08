"""Pure beat-local prop transforms; no Pygame dependency."""
from dataclasses import dataclass
import math
from .schema import BeatSpec
from .animator import MotionPose, evaluate_poses

@dataclass(frozen=True)
class ResolvedProp:
    id: str
    kind: str
    state: str
    x: float
    y: float
    scale: float
    attached_to: str
    lever_position: float | None = None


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
        attached = prop.attached_to
        if prop.floor_y is not None:
            half = {'computer':215,'error_popup':85,'time_machine':210,'portal':220,'sun_breaker':180,'ice_block':310,'penguin':52.5,'phone_sun':220,'ring_light':412.5,'closet_lock':400,'bunny_ears':75}[prop.kind]
            y = prop.floor_y*height-half*scale
        if prop.carrier and progress >= prop.pickup_at:
            def carry_center(actor):
                a = math.radians(actor.angle_deg)
                dx,dy = 110*actor.scale,-100*actor.scale
                return actor.x*width+dx*math.cos(a)+dy*math.sin(a), actor.y*height-dx*math.sin(a)+dy*math.cos(a)+160*scale
            q = min(progress,prop.release_at)
            actor = actors[prop.carrier] if progress < prop.release_at else next(p for p in evaluate_poses(beat,q) if p.character==prop.carrier)
            cx,cy = carry_center(actor)
            w = min(1.,(q-prop.pickup_at)/min(.12,(prop.release_at-prop.pickup_at)/2))
            x,y = x+(cx-x)*w,y+(cy-y)*w
            if progress < prop.release_at: attached = prop.carrier
            elif prop.floor_y is not None:
                drop = min(1.,(progress-prop.release_at)/.15)
                y += (prop.floor_y*height-220*scale-y)*drop*drop
        lever = None
        if prop.kind == 'sun_breaker' and state != 'broken':
            lever = 0. if state == 'on' else 1.
            previous = prop.state
            for change in sorted(beat.prop_changes, key=lambda c: c.at):
                if change.prop_id != prop.id: continue
                if previous in ('on','off') and change.state in ('on','off') and previous != change.state:
                    start = max(0., change.at-.18)
                    if start <= progress < change.at:
                        q = (progress-start)/(change.at-start)
                        q = q*q*(3-2*q)
                        lever = q if previous == 'on' else 1-q
                        break
                previous = change.state
        result.append(ResolvedProp(prop.id, prop.kind, state, x, y, scale, attached, lever))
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


def prop_anchor(prop, anchor):
    """World-space anchor shared by contact evaluation and prop artwork."""
    if prop.state in ('hidden', 'broken'): return None
    if prop.kind == 'sun_breaker' and anchor == 'handle':
        position = prop.lever_position
        if position is None: position = float(prop.state == 'off')
        dx,dy = 70., -45.+100.*position
    elif prop.kind == 'phone_sun' and anchor == 'grip': dx,dy = 0.,-160.
    elif prop.kind in ('computer','time_machine') and anchor == 'center': dx,dy = 0.,0.
    else: raise ValueError('Unsupported prop anchor')
    return prop.x+dx*prop.scale, prop.y+dy*prop.scale


def hand_targets(beat, pose, props, progress):
    """Return sprite-local targets and blend weights, before camera transforms."""
    result = {}
    for c in beat.contacts:
        if c.character != pose.character or not c.start <= progress <= c.end: continue
        p = next(p for p in props if p.id == c.prop_id)
        anchor = prop_anchor(p,c.anchor)
        if anchor is None: continue
        dx,dy = anchor[0]-pose.x*1080,anchor[1]-pose.y*1920
        a = math.radians(pose.angle_deg)
        u,v = dx*math.cos(a)-dy*math.sin(a),dx*math.sin(a)+dy*math.cos(a)
        q = (progress-c.start)/(c.end-c.start)
        weight = min(1.,q*5,(1-q)*5)
        result[c.hand] = (u,v,weight)
    for spec in beat.props:
        if spec.carrier == pose.character and spec.pickup_at <= progress < spec.release_at:
            p = next(p for p in props if p.id==spec.id)
            anchor = prop_anchor(p,'grip')
            if anchor is None: continue
            dx,dy = anchor[0]-pose.x*1080,anchor[1]-pose.y*1920
            a = math.radians(pose.angle_deg)
            result['right'] = (dx*math.cos(a)-dy*math.sin(a),dx*math.sin(a)+dy*math.cos(a),1.)
    return result
