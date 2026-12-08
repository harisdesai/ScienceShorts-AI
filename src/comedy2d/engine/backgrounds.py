"""Reusable backgrounds in the original 1080x1920 world coordinate space."""
from __future__ import annotations
import math
from types import MappingProxyType
import pygame
from .schema import BACKGROUNDS
WIDTH, HEIGHT = 1080, 1920
WHITE = (248, 250, 255)
OUTLINE = (16, 18, 28)

def _draw_dino_backdrop(surf: pygame.Surface, t: float, shake_x: int, shake_y: int) -> None:
    surf.fill((225, 118, 52))
    # Volcano cone & lava glow
    pygame.draw.polygon(surf, (92, 54, 48), [(80, 1340), (340, 480), (500, 480), (760, 1340)])
    pygame.draw.circle(surf, (255, 185, 45), (420 + int(math.sin(t * 9) * 8), 440), 55)
    # Giant cartoon T-Rex head looming on the right
    dx, dy = 820 + shake_x, 520 + int(math.sin(t * 8) * 18) + shake_y
    pygame.draw.rect(surf, (58, 175, 78), (dx - 170, dy - 120, 320, 170), border_radius=36)
    pygame.draw.rect(surf, OUTLINE, (dx - 170, dy - 120, 320, 170), 8, border_radius=36)
    # Jaw + teeth
    jaw_y = dy + 50 + int(abs(math.sin(t * 10)) * 45)
    pygame.draw.rect(surf, (48, 150, 66), (dx - 130, jaw_y, 240, 65), border_radius=18)
    pygame.draw.rect(surf, OUTLINE, (dx - 130, jaw_y, 240, 65), 7, border_radius=18)
    for tx in range(dx - 110, dx + 90, 42):
        pygame.draw.polygon(surf, WHITE, [(tx, dy + 46), (tx + 16, dy + 82), (tx + 32, dy + 46)])
    pygame.draw.circle(surf, (255, 235, 65), (dx - 65, dy - 55), 26)
    pygame.draw.circle(surf, OUTLINE, (dx - 65, dy - 55), 11)

def _draw_cyber_3000_backdrop(surf: pygame.Surface, font: pygame.font.Font, t: float) -> None:
    surf.fill((18, 12, 46))
    # Neon skyscrapers
    for bx, bw, bh, col in ((40, 170, 820, (34, 24, 92)), (240, 190, 960, (46, 22, 108)), (670, 180, 900, (34, 24, 92)), (880, 160, 780, (54, 26, 118))):
        rect = pygame.Rect(bx, 1340 - bh, bw, bh)
        pygame.draw.rect(surf, col, rect)
        pygame.draw.rect(surf, (60, 235, 255), rect, 4)
    # Flying neon hover-car zipping across
    cx = int((t * 620) % (WIDTH + 300)) - 150
    pygame.draw.rect(surf, (255, 65, 165), (cx, 310, 180, 56), border_radius=18)
    pygame.draw.rect(surf, WHITE, (cx + 25, 322, 70, 22), border_radius=6)
    badge = font.render("YEAR 3000", True, (65, 255, 230))
    surf.blit(badge, (WIDTH // 2 - badge.get_width() // 2, 150))

def _draw_bedroom(surf: pygame.Surface, clock_font: pygame.font.Font, t: float) -> None:
    """Detailed midnight bedroom with starry window, 3:00 AM clock, poster, bed, and closet."""
    surf.fill((18, 22, 42))
    # Wall wainscoting
    pygame.draw.rect(surf, (26, 30, 56), (0, 960, WIDTH, 380))
    pygame.draw.line(surf, OUTLINE, (0, 960), (WIDTH, 960), 6)

    # Starry window with moonlight beam
    win = pygame.Rect(110, 210, 290, 340)
    pygame.draw.rect(surf, (10, 14, 30), win, border_radius=12)
    pygame.draw.circle(surf, (245, 240, 190), (200, 300), 42)
    pygame.draw.circle(surf, (10, 14, 30), (218, 288), 36)  # crescent moon
    pygame.draw.rect(surf, (58, 66, 98), win, 10, border_radius=12)
    pygame.draw.line(surf, (58, 66, 98), (win.centerx, win.top), (win.centerx, win.bottom), 8)
    pygame.draw.line(surf, (58, 66, 98), (win.left, win.centery), (win.right, win.centery), 8)

    # Closet on the right
    closet = pygame.Rect(730, 340, 280, 1000)
    pygame.draw.rect(surf, (62, 46, 44), closet, border_radius=10)
    pygame.draw.rect(surf, OUTLINE, closet, 7, border_radius=10)
    pygame.draw.circle(surf, (235, 195, 70), (765, 860), 14)

    # Bed on the left/center
    pygame.draw.rect(surf, (88, 54, 40), (70, 1080, 560, 260), border_radius=18)  # bed frame
    pygame.draw.rect(surf, OUTLINE, (70, 1080, 560, 260), 7, border_radius=18)
    pygame.draw.rect(surf, (45, 125, 215), (90, 1120, 520, 175), border_radius=18)  # blanket
    pygame.draw.rect(surf, OUTLINE, (90, 1120, 520, 175), 6, border_radius=18)
    pygame.draw.ellipse(surf, WHITE, (105, 1070, 170, 75))  # pillow

    # Nightstand with glowing 3:00 AM digital clock
    pygame.draw.rect(surf, (76, 50, 42), (460, 960, 170, 140), border_radius=10)
    pygame.draw.rect(surf, OUTLINE, (460, 960, 170, 140), 6, border_radius=10)
    pygame.draw.rect(surf, (16, 20, 32), (485, 910, 120, 54), border_radius=8)
    clk = clock_font.render("3:00", True, (255, 65, 85))
    surf.blit(clk, (545 - clk.get_width() // 2, 916))

    # Floor
    pygame.draw.rect(surf, (22, 18, 32), (0, 1340, WIDTH, 580))
    pygame.draw.line(surf, OUTLINE, (0, 1340), (WIDTH, 1340), 7)

def _room(surf, font, t):
    surf.fill((20, 44, 88))
    for y in range(0, 1340, 40):
        pygame.draw.rect(surf, (20+y//100, 36+y//80, 68+y//55), (0,y,WIDTH,40))
    for x in (40, 760):
        pygame.draw.rect(surf, (14,27,48), (x,230,280,620), border_radius=18)
        for y in range(270,800,90):
            pygame.draw.rect(surf, (45,70,100), (x+20,y,240,65), border_radius=8)
            pygame.draw.circle(surf,(70,210,190),(x+45,y+32),7)
    pygame.draw.rect(surf,(45,63,91),(0,1080,WIDTH,24))
    pygame.draw.rect(surf, (18, 22, 34), (0, 1340, WIDTH, 580))
    pygame.draw.line(surf, (70, 225, 255), (0, 1340), (WIDTH, 1340), 7)

def _park_day(surf, font, t):
    surf.fill((78, 195, 250))
    pygame.draw.ellipse(surf, WHITE, (int((100+t*18)%1340)-130, 260, 260, 95))
    pygame.draw.ellipse(surf, WHITE, (int((620-t*14)%1370)-145, 340, 290, 105))
    pygame.draw.circle(surf, (255, 220, 45), (840, 240), 125)
    pygame.draw.circle(surf, OUTLINE, (840, 240), 125, 7)
    pygame.draw.ellipse(surf, (72, 185, 92), (-140, 1140, 760, 380))
    pygame.draw.ellipse(surf, (58, 165, 82), (420, 1170, 820, 360))
    pygame.draw.rect(surf, (62, 175, 86), (0, 1320, WIDTH, 600))
    pygame.draw.line(surf, OUTLINE, (0, 1320), (WIDTH, 1320), 7)

def _park_dark(surf, font, t):
    surf.fill((24, 34, 62))
    for x,y in ((90,190),(260,360),(510,140),(720,320),(980,110)):
        pygame.draw.circle(surf,(155,174,205),(x,y),4)
    pygame.draw.ellipse(surf,(36,57,83),(-140,1140,760,380))
    pygame.draw.ellipse(surf,(31,49,76),(420,1170,820,360))
    pygame.draw.rect(surf, (38, 55, 75), (0, 1320, WIDTH, 600))
    pygame.draw.line(surf, OUTLINE, (0, 1320), (WIDTH, 1320), 7)

def _era(surf, font, t):
    _draw_dino_backdrop(surf, t, 0, 0)
    _era_floor(surf)

def _cyber(surf, font, t):
    _draw_cyber_3000_backdrop(surf, font, t)
    _era_floor(surf)

def _era_floor(surf):
    pygame.draw.rect(surf, (18, 22, 34), (0, 1340, WIDTH, 580))
    pygame.draw.line(surf, (70, 225, 255), (0, 1340), (WIDTH, 1340), 7)


def _depth_details(surf, name, t):
    d = pygame.draw
    if name in ('park_day', 'park_dark'):
        night = name == 'park_dark'
        far = (43, 68, 91) if night else (105, 193, 143)
        leaf = (30, 53, 72) if night else (36, 133, 84)
        light = (47, 73, 91) if night else (68, 166, 94)
        trunk = (48, 47, 61) if night else (111, 79, 55)
        for x, y, r in ((80, 1000, 125), (420, 1080, 85), (690, 1030, 100), (1010, 990, 140)):
            d.ellipse(surf, far, (x-r, y-r, 2*r, 2*r))
        for x, y, r in ((35, 880, 170), (1045, 830, 190)):
            d.rect(surf, trunk, (x-24, y, 48, 1320-y), border_radius=14)
            for dx, dy in ((-65, 0), (65, 0), (0, -90)):
                d.circle(surf, leaf, (x+dx, y+dy), r)
                d.circle(surf, light, (x+dx-20, y+dy-35), r//2)
        path = (61, 70, 87) if night else (191, 169, 116)
        d.polygon(surf, path, [(470,1321),(610,1321),(1000,1920),(80,1920)])
        for i in range(22):
            x = (i*173+37)%1080; y = 1380+(i*97)%500
            if x < 160 or x > 920:
                d.line(surf, light, (x,y), (x-8,y-18), 4)
    elif name in ('computer_room', 'bedroom', 'cyber_3000'):
        floor = (34, 39, 54) if name != 'cyber_3000' else (38, 28, 65)
        line = (48, 54, 71) if name != 'cyber_3000' else (73, 45, 102)
        d.rect(surf, floor, (0,1350,WIDTH,570))
        for x in range(-1080, 2161, 270):
            d.line(surf, line, (540+(x-540)//8,1350),(x,1920),3)
        for y in (1400,1480,1600,1770):
            d.line(surf,line,(0,y),(WIDTH,y),3)
        if name == 'computer_room':
            for x in (70, 820):
                d.rect(surf,(30,43,62),(x,1090,190,250),border_radius=10)
                d.rect(surf,(72,92,119),(x-12,1070,214,32),border_radius=8)
                for y in (1130,1210):
                    d.line(surf,(100,120,140),(x+25,y),(x+165,y),3)
        elif name == 'cyber_3000':
            for x in (70,270,700,910):
                for y in range(570,1250,90):
                    d.rect(surf,(80,120,155),(x,y,45,12),border_radius=4)
                    d.rect(surf,(115,65,150),(x+65,y,32,12),border_radius=4)
        else:
            for x,y in ((145,245),(250,275),(350,240),(160,470),(330,480)):
                d.circle(surf,(180,190,215),(x,y),3)
            d.ellipse(surf,(47,44,66),(230,1480,620,260))
            d.ellipse(surf,(65,58,83),(250,1500,580,220),4)
    elif name == 'dino_era':
        d.rect(surf,(105,76,53),(0,1350,WIDTH,570))
        for x in (30, 1030):
            for i in range(5):
                dx=(i-2)*48
                d.polygon(surf,(52,108,65),[(x,1350),(x+dx,1150-abs(dx)//2),(x+dx+35,1240)])
        for i in range(18):
            x=(i*193+71)%1080; y=1390+(i*83)%500
            d.ellipse(surf,(133,99,68),(x,y,45,18))

BACKGROUND_REGISTRY = MappingProxyType({
    'computer_room': _room, 'park_day': _park_day, 'park_dark': _park_dark,
    'dino_era': _era, 'cyber_3000': _cyber, 'bedroom': _draw_bedroom,
})

def draw_background(surface: pygame.Surface, name: str, *, t: float = 0.0, font=None) -> None:
    """Draw an allowlisted environment; caller owns font and surface lifecycle."""
    if name not in BACKGROUND_REGISTRY:
        raise ValueError(f'Unknown background: {name}')
    if surface.get_size() != (WIDTH, HEIGHT):
        raise ValueError('Background requires a 1080x1920 world surface')
    if not math.isfinite(t) or t < 0:
        raise ValueError('Invalid background time')
    if font is None and name in ('bedroom', 'cyber_3000'):
        font = pygame.font.Font(None, 48)
    BACKGROUND_REGISTRY[name](surface, font, t)
    _depth_details(surface, name, t)
