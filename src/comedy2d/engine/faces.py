"""Deterministic facial motion, independent of the drawing backend."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class FacePose:
    gaze_x: float = 0.
    gaze_y: float = 0.
    openness: float = 1.
    brow: float = 0.
    nod: float = 0.


def evaluate_face(pose, poses, speaker, seconds, progress, targets=None):
    phase = {'Bro': .4, 'Dude': 1.5, 'Demon': 2.4}[pose.character]
    blink = abs((seconds + phase) % 3.7 - 1.85)
    openness = .08 + .92 * min(1., blink / .09)
    other = next((p for p in poses if p.character == speaker and p.character != pose.character), None)
    if other is None:
        other = next((p for p in poses if p.character != pose.character), None)
    dx, dy = (0., 0.) if other is None else ((other.x-pose.x)*1080, (other.y-pose.y)*1920)
    if targets:
        u,v,w = max(targets.values(), key=lambda target: target[2])
        dx = dx*(1-w)+u*w
        dy = dy*(1-w)+(v+320*pose.scale)*w
    length = max(100., math.hypot(dx,dy))
    envelope = math.sin(math.pi*progress)
    speaking = pose.character == speaker
    alarm = pose.expression in ('panic','terrified','startup')
    brow = envelope * (0.65 if alarm else .22) * (0.75 + .25*math.sin(seconds*8+phase))
    nod = envelope * math.sin(seconds*(9 if speaking else 4)+phase) * (3+5*pose.mouth_open if speaking else 2)
    return FacePose(dx/length, dy/length, openness, brow, nod)
