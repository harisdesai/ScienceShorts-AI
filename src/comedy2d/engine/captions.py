"""Screen-space captions with estimated word timing (not forced alignment)."""
from dataclasses import dataclass
from functools import lru_cache
import math
from .audio_timeline import SPEAKER_CONFIG

@dataclass(frozen=True)
class Caption:
    words: tuple[str, ...]
    active: int
    speaker: str


def caption_at(timeline, seconds):
    for line in timeline.lines:
        if line.start_sec <= seconds < line.end_sec:
            words = line.text.split()
            if not words:
                return None
            weights = [max(1, len(w.strip('.,!?'))) for w in words]
            cursor = (seconds-line.start_sec)/line.duration_sec*sum(weights)
            active = 0
            while active < len(words)-1 and cursor >= weights[active]:
                cursor -= weights[active]
                active += 1
            start = active//3*3
            return Caption(tuple(words[start:start+3]), active-start, line.speaker)
    return None


@lru_cache(maxsize=32)
def _font(size):
    import pygame
    return pygame.font.SysFont('Arial', size, bold=True)


def draw_caption(surface, caption):
    if caption is None:
        return
    import pygame
    w, h = surface.get_size()
    max_width = int(w*.76)
    size = max(1, round(w*0.083))
    words = [word.upper() for word in caption.words]
    while size > 1:
        font = _font(size)
        gap = max(1, size//5)
        widths = [font.size(word)[0] for word in words]
        if sum(widths)+gap*(len(words)-1)+size//4 <= max_width:
            break
        size -= 1
    font = _font(size)
    gap = max(1,size//5)
    widths = [font.size(word)[0] for word in words]
    x = (w-sum(widths)-gap*(len(words)-1))//2
    y = int(h*.72)-font.get_height()//2
    stroke = max(1, round(size*.065))
    color = SPEAKER_CONFIG[caption.speaker][2]
    for i, word in enumerate(words):
        shadow = font.render(word, True, (10,10,16))
        for dx,dy in ((-stroke,0),(stroke,0),(0,-stroke),(0,stroke),(-stroke,-stroke),(stroke,stroke),(-stroke,stroke),(stroke,-stroke)):
            surface.blit(shadow,(x+dx,y+dy))
        surface.blit(font.render(word,True,color if i==caption.active else (255,255,255)),(x,y))
        x += widths[i]+gap
