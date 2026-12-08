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
