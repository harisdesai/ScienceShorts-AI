"""Reusable procedural props. Coordinates are pixel anchors, centered on each sprite."""
from __future__ import annotations
import math
from functools import lru_cache
from types import MappingProxyType
import pygame
from .schema import PROPS, PROP_STATES
OUTLINE = (16, 18, 28)
WHITE = (248, 250, 255)

def _draw_download_computer(
    surf: pygame.Surface,
    font_title: pygame.font.Font,
    font_sub: pygame.font.Font,
    *,
    x: int,
    y: int,
    w: int,
    h: int,
    progress: float,
    mode: str,
    t: float,
) -> None:
    """Draw animated computer monitor showing Bro downloading RAM or brain deletion."""
    # Monitor stand
    pygame.draw.rect(surf, (42, 50, 74), (x + w // 2 - 28, y + h, 56, 52))
    pygame.draw.rect(surf, OUTLINE, (x + w // 2 - 28, y + h, 56, 52), 5)
    pygame.draw.rect(surf, (65, 78, 110), (x + w // 2 - 90, y + h + 46, 180, 22), border_radius=8)
    pygame.draw.rect(surf, OUTLINE, (x + w // 2 - 90, y + h + 46, 180, 22), 5, border_radius=8)

    # Monitor outer bezel
    bezel = pygame.Rect(x, y, w, h)
    pygame.draw.rect(surf, (38, 45, 68), bezel, border_radius=22)
    pygame.draw.rect(surf, OUTLINE, bezel, 8, border_radius=22)

    # Inner screen
    scr = pygame.Rect(x + 20, y + 20, w - 40, h - 40)
    bg_col = (14, 34, 64) if mode != "deleting" else (56, 14, 36)
    pygame.draw.rect(surf, bg_col, scr, border_radius=12)
    pygame.draw.rect(surf, (80, 230, 255) if mode != "deleting" else (255, 70, 110), scr, 4, border_radius=12)

    # Browser header bar
    bar = pygame.Rect(scr.x + 12, scr.y + 12, scr.w - 24, 42)
    hdr_col = (35, 130, 210) if mode != "deleting" else (210, 40, 75)
    pygame.draw.rect(surf, hdr_col, bar, border_radius=8)
    title_txt = "FREE-RAM-4-BRAIN.EXE" if mode != "deleting" else "BRAIN_CLEANER.EXE"
    surf.blit(font_sub.render(title_txt, True, WHITE), (bar.x + 14, bar.y + 8))

    # Main status text + animated progress bar
    status_txt = "64 GB RAM DOWNLOADED!" if (mode == "done" or progress >= 0.99) else ("DELETING BRAIN..." if mode == "deleting" else f"DOWNLOADING RAM... {int(progress * 100)}%")
    st_surf = font_title.render(status_txt, True, (90, 255, 165) if mode != "deleting" else (255, 95, 120))
    surf.blit(st_surf, (scr.centerx - st_surf.get_width() // 2, scr.y + 82))

    p_rect = pygame.Rect(scr.x + 36, scr.y + 142, scr.w - 72, 46)
    pygame.draw.rect(surf, (22, 26, 42), p_rect, border_radius=12)
    fill_w = max(12, int((p_rect.w - 8) * min(1.0, max(0.05, progress))))
    fill_col = (70, 255, 150) if mode != "deleting" else (255, 70, 100)
    pygame.draw.rect(surf, fill_col, (p_rect.x + 4, p_rect.y + 4, fill_w, p_rect.h - 8), border_radius=9)
    pygame.draw.rect(surf, WHITE, p_rect, 4, border_radius=12)

    # Pulsing CTA button
    btn_scale = 1.0 + 0.05 * math.sin(t * 10.0)
    bw, bh = int(260 * btn_scale), int(48 * btn_scale)
    btn = pygame.Rect(scr.centerx - bw // 2, scr.y + 206, bw, bh)
    pygame.draw.rect(surf, (255, 195, 40) if mode != "deleting" else (255, 50, 80), btn, border_radius=12)
    pygame.draw.rect(surf, OUTLINE, btn, 4, border_radius=12)
    b_txt = "100% LEGIT!" if mode != "deleting" else "UNINSTALLING..."
    bt = font_sub.render(b_txt, True, OUTLINE if mode != "deleting" else WHITE)
    surf.blit(bt, (btn.centerx - bt.get_width() // 2, btn.centery - bt.get_height() // 2))

def _draw_error_popup(surf: pygame.Surface, font: pygame.font.Font, x: int, y: int, title: str, msg: str) -> None:
    rect = pygame.Rect(x, y, 420, 160)
    pygame.draw.rect(surf, (238, 242, 252), rect, border_radius=14)
    pygame.draw.rect(surf, OUTLINE, rect, width=6, border_radius=14)
    bar = pygame.Rect(x, y, 420, 48)
    pygame.draw.rect(surf, (225, 42, 74), bar, border_top_left_radius=14, border_top_right_radius=14)
    pygame.draw.rect(surf, OUTLINE, bar, width=5, border_top_left_radius=14, border_top_right_radius=14)
    surf.blit(font.render(title, True, WHITE), (x + 16, y + 10))
    surf.blit(font.render(msg, True, OUTLINE), (x + 18, y + 78))

def _draw_cheap_time_machine(
    surf: pygame.Surface,
    font: pygame.font.Font,
    *,
    x: int,
    y: int,
    scale: float = 1.0,
    wobble: float = 0.0,
) -> None:
    """Draw a ridiculously cheap cardboard box taped to a toaster with a $1 tag."""
    w, h = int(260 * scale), int(300 * scale)
    bx, by = x - w // 2, y - h + int(wobble)
    box = pygame.Rect(bx, by, w, h)
    pygame.draw.rect(surf, (196, 148, 92), box, border_radius=12)
    pygame.draw.rect(surf, OUTLINE, box, 7, border_radius=12)

    # Duct tape X strips
    pygame.draw.line(surf, (175, 185, 195), (bx + 20, by + 22), (bx + w - 20, by + h - 22), max(8, int(14 * scale)))
    pygame.draw.line(surf, (175, 185, 195), (bx + w - 20, by + 22), (bx + 20, by + h - 22), max(8, int(14 * scale)))

    # Toaster strapped on top
    tw, th = int(140 * scale), int(90 * scale)
    toaster = pygame.Rect(x - tw // 2, by - th + 12, tw, th)
    pygame.draw.rect(surf, (210, 218, 228), toaster, border_radius=16)
    pygame.draw.rect(surf, OUTLINE, toaster, 6, border_radius=16)
    pygame.draw.rect(surf, (40, 44, 58), (toaster.x + 24, toaster.y + 18, tw - 48, 14), border_radius=4)

    # Giant red GO button + $1 price tag
    pygame.draw.circle(surf, (235, 45, 65), (x, by + int(h * 0.48)), max(16, int(28 * scale)))
    pygame.draw.circle(surf, OUTLINE, (x, by + int(h * 0.48)), max(16, int(28 * scale)), 5)

    tag = pygame.Rect(bx + w - int(95 * scale), by + 16, int(86 * scale), int(48 * scale))
    pygame.draw.rect(surf, (255, 230, 55), tag, border_radius=8)
    pygame.draw.rect(surf, OUTLINE, tag, 4, border_radius=8)
    t_surf = font.render("$1", True, OUTLINE)
    surf.blit(t_surf, (tag.centerx - t_surf.get_width() // 2, tag.centery - t_surf.get_height() // 2))

def _draw_portal(surf: pygame.Surface, cx: int, cy: int, radius: int, t: float) -> None:
    colors = ((30, 225, 255), (190, 65, 255), (255, 70, 140), (140, 255, 215))
    for idx, col in enumerate(colors):
        r = max(20, int(radius * (1.0 - idx * 0.20) + math.sin(t * 12 + idx) * 14))
        pygame.draw.circle(surf, col, (cx, cy), r, width=18)
    pygame.draw.circle(surf, WHITE, (cx, cy), max(18, int(radius * 0.24 + math.cos(t * 16) * 8)))

def _draw_sun_breaker(
    surf: pygame.Surface,
    font: pygame.font.Font,
    *,
    x: int,
    y: int,
    is_on: bool,
    snapped: bool = False,
    lever_position=None,
) -> None:
    """Draw the giant red SUN POWER breaker pedestal."""
    # Pedestal & breaker box
    pygame.draw.rect(surf, (78, 88, 112), (x - 85, y - 340, 170, 340), border_radius=16)
    pygame.draw.rect(surf, OUTLINE, (x - 85, y - 340, 170, 340), 7, border_radius=16)

    sign = pygame.Rect(x - 72, y - 322, 144, 54)
    pygame.draw.rect(surf, (255, 225, 50) if is_on else (225, 45, 70), sign, border_radius=8)
    pygame.draw.rect(surf, OUTLINE, sign, 4, border_radius=8)
    lbl = font.render("SUN: ON" if is_on else "SUN: OFF", True, OUTLINE if is_on else WHITE)
    surf.blit(lbl, (sign.centerx - lbl.get_width() // 2, sign.centery - lbl.get_height() // 2))

    # Lever slot
    pygame.draw.rect(surf, (24, 28, 42), (x - 18, y - 240, 36, 150), border_radius=10)
    if not snapped:
        knob_y = y - 215 + round(100 * (float(not is_on) if lever_position is None else lever_position))
        pygame.draw.line(surf, (190, 200, 215), (x, y - 165), (x + 75, knob_y), 14)
        pygame.draw.circle(surf, (235, 45, 65), (x + 75, knob_y), 26)
        pygame.draw.circle(surf, OUTLINE, (x + 75, knob_y), 26, 5)

def _draw_penguin(surf: pygame.Surface, x: int, y: int, t: float) -> None:
    """Visual gag helper: tiny penguin sliding past frozen Dude."""
    pygame.draw.ellipse(surf, (30, 36, 52), (x - 36, y - 95, 72, 95))
    pygame.draw.ellipse(surf, WHITE, (x - 22, y - 75, 44, 65))
    pygame.draw.polygon(surf, (255, 165, 40), [(x + 28, y - 70), (x + 56, y - 62), (x + 28, y - 54)])
    pygame.draw.circle(surf, WHITE, (x + 12, y - 74), 7)
    pygame.draw.circle(surf, OUTLINE, (x + 14, y - 74), 3)

@lru_cache(maxsize=8)
def _font(size):
    return pygame.font.Font(None, size)

def _computer(s, state, p, t):
    _draw_download_computer(s, _font(36), _font(28), x=10,y=10,w=600,h=340,
                           progress=0 if state=='idle' else p,
                           mode='deleting' if state in ('cleaning','zero_files') else 'download',t=t)
    if state in ('idle','zero_files'):
        pygame.draw.rect(s,(14,34,64),(42,108,536,48))
        label=_font(42).render('ZERO FILES FOUND' if state=='zero_files' else 'READY',True,WHITE)
        s.blit(label,label.get_rect(center=(310,132)))

def _popup(s,state,p,t):
    _draw_error_popup(s,_font(30),5,5,'SYSTEM ERROR','Something went wrong!')

def _machine(s,state,p,t):
    _draw_cheap_time_machine(s,_font(40),x=150,y=405,wobble=math.sin(t*8)*5)

def _portal(s,state,p,t):
    _draw_portal(s,220,220,185,t)

def _breaker(s,state,p,t,lever_position=None):
    _draw_sun_breaker(s,_font(28),x=100,y=350,is_on=state=='on',snapped=state=='broken',lever_position=lever_position)

def _ice(s,state,p,t):
    pygame.draw.rect(s,(110,235,255,130),(0,0,420,620),border_radius=24)
    pygame.draw.rect(s,(210,250,255,220),(0,0,420,620),8,border_radius=24)

def _penguin(s,state,p,t):
    _draw_penguin(s,40,100,t)

def _phone(s,state,p,t):
    pygame.draw.polygon(s,(45,52,78,150),[(160,90),(0,440),(320,440)])
    pygame.draw.rect(s,(30,35,50),(125,5,70,110),border_radius=12)
    pygame.draw.rect(s,(175,185,195),(90,40,140,24),border_radius=4)
    pygame.draw.circle(s,(255,250,180),(160,90),24)

def _ring(s,state,p,t):
    pygame.draw.circle(s,(235,250,255),(100,100),95,16)
    pygame.draw.line(s,(150,160,180),(100,195),(100,820),10)

def _closet(s,state,p,t):
    if state=='locked':
        pygame.draw.line(s,(150,98,52),(110,320),(10,790),16)
        pygame.draw.rect(s,(255,235,80),(110,10,210,110),border_radius=10)
        pygame.draw.rect(s,OUTLINE,(110,10,210,110),5,border_radius=10)
        label=_font(42).render('HELP ME',True,(220,35,55))
        s.blit(label,label.get_rect(center=(215,65)))

def _ears(s,state,p,t):
    for x in (5,95):
        pygame.draw.ellipse(s,(255,145,205),(x,5,52,140))
        pygame.draw.ellipse(s,OUTLINE,(x,5,52,140),6)

PROP_REGISTRY = MappingProxyType({
    'computer': ((620,430),_computer), 'error_popup': ((430,170),_popup),
    'time_machine': ((300,420),_machine), 'portal': ((440,440),_portal),
    'sun_breaker': ((210,360),_breaker), 'ice_block': ((420,620),_ice),
    'penguin': ((100,105),_penguin), 'phone_sun': ((320,440),_phone),
    'ring_light': ((200,825),_ring), 'closet_lock': ((330,800),_closet),
    'bunny_ears': ((152,150),_ears),
})

def resolve_prop_state(prop, changes, progress):
    """Resolve a beat-local snapshot; equal-time changes retain input order."""
    if not math.isfinite(progress) or not 0 <= progress <= 1:
        raise ValueError('Invalid progress')
    state=prop.state
    for change in sorted(changes,key=lambda c:c.at):
        if change.prop_id==prop.id and change.at<=progress:
            state=change.state
    if state not in PROP_STATES[prop.kind]:
        raise ValueError('Invalid prop state')
    return state

def draw_prop(dest, *, kind, state, x, y, scale=1.0, progress=0.0, t=0.0, lever_position=None):
    """Draw a prop at its center. Attachment coordinates are resolved by the caller."""
    if kind not in PROP_REGISTRY or state not in PROP_STATES[kind]:
        raise ValueError('Unknown prop or state')
    if not all(math.isfinite(v) for v in (x,y,scale,progress,t)) or not .1<=scale<=2 or not 0<=progress<=1:
        raise ValueError('Invalid prop transform')
    if state=='hidden' or (kind=='closet_lock' and state=='unlocked'):
        return None
    if not pygame.font.get_init(): pygame.font.init()
    size, draw=PROP_REGISTRY[kind]
    sprite=pygame.Surface(size,pygame.SRCALPHA)
    if kind == "sun_breaker":
        draw(sprite,state,progress,t,lever_position)
    else:
        draw(sprite,state,progress,t)
    if scale!=1:
        sprite=pygame.transform.smoothscale(sprite,tuple(max(1,round(v*scale)) for v in size))
    return dest.blit(sprite,sprite.get_rect(center=(round(x),round(y))))
