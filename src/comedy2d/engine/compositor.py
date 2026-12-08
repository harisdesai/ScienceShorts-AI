"""Audio-driven frame composition on the reference canvas."""
from dataclasses import dataclass
import math
from bisect import bisect_right
from .animator import evaluate_poses
from .faces import evaluate_face
from .effects import evaluate_effects, draw_effects, active_punchlines, frozen_progress, draw_punchlines
from .interactions import resolve_props, hand_targets, prop_anchor
from .camera import evaluate_camera, apply_camera
from .captions import caption_at, draw_caption

@dataclass(frozen=True)
class FrameTiming:
    beat_index: int
    progress: float
    mouth_open: float

class FrameCompositor:
    def __init__(self, episode, timeline):
        self.episode = episode
        self.timeline = timeline
        if len(episode.beats) != len(timeline.lines) or not timeline.lines:
            raise ValueError('Episode/timeline length mismatch')
        for i, (beat, line) in enumerate(zip(episode.beats, timeline.lines)):
            if (line.index, line.speaker, line.text) != (i, beat.dialogue.speaker, beat.dialogue.text):
                raise ValueError('Episode/timeline dialogue mismatch')
        self.starts = tuple(line.start_sec for line in timeline.lines)
        self.frame_count = math.ceil(timeline.total_duration_sec * timeline.fps)

    def timing_at(self, seconds):
        if not math.isfinite(seconds) or not 0 <= seconds <= self.timeline.total_duration_sec:
            raise ValueError('Time outside episode')
        i = max(0, bisect_right(self.starts, seconds)-1)
        line = self.timeline.lines[i]
        progress = max(0., min(1., (seconds-line.start_sec)/(line.beat_end_sec-line.start_sec)))
        mouth = 0.
        if line.start_sec <= seconds < line.end_sec and line.rms_envelope:
            index = min(len(line.rms_envelope)-1, int((seconds-line.start_sec)*self.timeline.fps))
            mouth = line.rms_envelope[index]
        return FrameTiming(i, progress, mouth)

    def render_frame(self, index):
        if type(index) is not int or not 0 <= index < self.frame_count:
            raise ValueError('Frame index outside episode')
        import pygame
        from .backgrounds import draw_background
        from .characters import draw_character
        from .props import draw_prop
        if not pygame.font.get_init():
            pygame.font.init()
        seconds = index/self.timeline.fps
        timing = self.timing_at(seconds)
        beat = self.episode.beats[timing.beat_index]
        line = self.timeline.lines[timing.beat_index]
        duration = line.beat_end_sec-line.start_sec
        cues = active_punchlines(beat, timing.progress, duration)
        t = frozen_progress(beat, timing.progress, duration)
        visual_seconds = line.start_sec+t*duration if t != timing.progress else seconds
        visual_mouth = self.timing_at(visual_seconds).mouth_open if t != timing.progress else timing.mouth_open
        poses = evaluate_poses(beat, t, mouth_open=visual_mouth)
        props = resolve_props(beat, poses, t)
        surface = pygame.Surface((1080,1920))
        draw_background(surface, beat.background, t=visual_seconds)
        for actor,p in zip(beat.actors,poses):
            if actor.floor_y is not None:
                shadow = pygame.Surface((round(220*p.scale),round(36*p.scale)),pygame.SRCALPHA)
                pygame.draw.ellipse(shadow,(0,0,0,85),shadow.get_rect())
                surface.blit(shadow,shadow.get_rect(center=(round(p.x*1080),round(actor.floor_y*1920))))
        def prop(p):
            draw_prop(surface, kind=p.kind, state=p.state, x=p.x, y=p.y,
                      scale=p.scale, progress=t, t=visual_seconds, lever_position=p.lever_position)
        for p in props:
            if not p.attached_to: prop(p)
        for p in poses:
            targets = hand_targets(beat,p,props,t)
            face = evaluate_face(p, poses, beat.dialogue.speaker, visual_seconds, t, targets)
            draw_character(surface, character=p.character, x=p.x*1080, y=p.y*1920,
                           scale=p.scale, expression=p.expression, squash=p.squash,
                           angle_deg=p.angle_deg, mouth_open=p.mouth_open, t=visual_seconds, limbs=p.limbs, targets=targets, face=face, gesture=p.gesture)
        for p in props:
            if p.attached_to: prop(p)
        line = self.timeline.lines[timing.beat_index]
        effects = evaluate_effects(beat, poses, props, t, line.beat_end_sec-line.start_sec)
        draw_effects(surface, effects)
        focus_points = []
        for contact in beat.contacts:
            if contact.start <= t <= contact.end:
                target = next(p for p in props if p.id == contact.prop_id)
                anchor = prop_anchor(target, contact.anchor)
                if anchor is not None:
                    focus_points.append(anchor)
        surface = apply_camera(surface, evaluate_camera(beat.camera, poses, t, focus_points=focus_points))
        draw_punchlines(surface, cues)
        draw_caption(surface, caption_at(self.timeline, seconds))
        return surface

    def frames(self):
        for index in range(self.frame_count):
            yield self.render_frame(index)
