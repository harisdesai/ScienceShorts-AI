"""Deterministic, short-lived visual accents driven by existing beat events."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Effect:
    kind: str
    x: float
    y: float
    phase: float
    strength: float


def evaluate_effects(beat, poses, props, progress, duration):
    if duration <= 0 or not 0 <= progress <= 1:
        raise ValueError('Invalid effect timing')
    result = []
    def emit(kind, x, y, at, lifetime, strength):
        age = (progress-at)*duration
        if 0 <= age < lifetime and strength > 0:
            result.append(Effect(kind,x,y,age/lifetime,strength))
    for action in beat.actions:
        pose = next((p for p in poses if p.character == action.character), None)
        if pose is None: continue
        if action.action in ('run','chase') and action.start < progress < action.end:
            phase = (progress-action.start)/(action.end-action.start)
            result.append(Effect('speed',pose.x*1080,pose.y*1920-180*pose.scale,phase,action.intensity*math.sin(math.pi*phase)))
        if action.action in ('fall','recoil','jump','bounce'):
            at = action.start+(action.end-action.start)*(.5 if action.action in ('fall','recoil') else .85)
            emit('impact',pose.x*1080,pose.y*1920-50,at,.32,action.intensity)
    for cue in beat.sfx:
        kind = {'crash':'impact','slam':'impact','thud':'impact','snap':'impact','warp':'reveal','ding':'reveal','glitch':'glitch','ice':'ice'}.get(cue.name)
        if kind:
            target = next((p for p in props if p.state != 'hidden' and p.kind in ('sun_breaker','computer','portal','phone_sun','ice_block','time_machine')),None)
            x,y = (target.x,target.y) if target else (540,800)
            emit(kind,x,y,cue.at,.38,cue.volume)
    return tuple(result[:8])


def draw_effects(surface, effects):
    import pygame
    for e in effects:
        fade = max(0.,1-e.phase)*e.strength
        x,y = int(e.x),int(e.y)
        if fade <= .01: continue
        # Small local surfaces avoid allocating a full HD alpha layer per effect.
        layer = pygame.Surface((640,640),pygame.SRCALPHA)
        c = (320,320)
        alpha = int(210*min(1,fade))
        color = (255,220,100,alpha)
        if e.kind in ('impact','reveal','ice'):
            color = (125,225,255,alpha) if e.kind in ('ice','reveal') else color
            radius = int(35+240*e.phase)
            pygame.draw.circle(layer,color,c,radius,max(1,int(8*fade)))
            for i in range(10):
                a = i*math.tau/10
                r = radius+12
                p = (int(320+math.cos(a)*r),int(320+math.sin(a)*r))
                pygame.draw.circle(layer,color,p,max(2,int(7*fade)))
        elif e.kind == 'speed':
            for i in range(7):
                yy = 100+i*65
                xx = 20+int(45*math.sin(i*2+e.phase*20))
                pygame.draw.line(layer,(235,245,255,alpha),(xx,yy),(xx+120,yy-12),4)
        elif e.kind == 'glitch':
            for i in range(5):
                pygame.draw.rect(layer,(90,240,255,alpha) if i%2 else (255,90,180,alpha),(80+(i*71)%180,150+i*65,180,9))
        surface.blit(layer,(x-320,y-320))


def active_punchlines(beat, progress, duration):
    return tuple((cue, max(0., (progress-cue.at)*duration/cue.duration))
                 for cue in getattr(beat, 'punchline_effects', ())
                 if cue.strength > 0 and 0 <= (progress-cue.at)*duration < cue.duration)


def frozen_progress(beat, progress, duration):
    return min((cue.at for cue, _ in active_punchlines(beat, progress, duration)
                if cue.kind == 'freeze'), default=progress)


def draw_punchlines(surface, cues):
    import pygame
    w,h = surface.get_size()
    for cue, phase in cues:
        if cue.kind == 'freeze': continue
        alpha = round(150*cue.strength*(1-phase))
        layer = pygame.Surface((w,h), pygame.SRCALPHA)
        if cue.kind == 'spotlight':
            layer.fill((0,0,0,alpha))
            pygame.draw.ellipse(layer,(0,0,0,0),(int(w*.08),int(h*.08),int(w*.84),int(h*.72)))
        elif cue.kind == 'impact_frame':
            layer.fill((255,240,190,alpha//3))
            for i in range(18):
                a=i*math.tau/18
                pygame.draw.line(layer,(255,240,190,alpha),(int(w/2+math.cos(a)*w),int(h/2+math.sin(a)*h)),(int(w/2+math.cos(a)*w*.35),int(h/2+math.sin(a)*h*.35)),12)
        elif cue.kind == 'shock':
            for i in range(12):
                a=i*math.tau/12
                pygame.draw.line(layer,(255,215,80,alpha),(int(w/2+math.cos(a)*w*.48),int(h*.4+math.sin(a)*h*.36)),(int(w/2+math.cos(a)*w*.38),int(h*.4+math.sin(a)*h*.28)),10)
        surface.blit(layer,(0,0))
