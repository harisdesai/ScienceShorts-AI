"""Original prototype character artwork, independent of episode logic."""
from __future__ import annotations
import math
from types import MappingProxyType
import pygame
from .schema import CHARACTERS, EXPRESSIONS
from .interactions import solve_arm
from .faces import FacePose

OUTLINE = (16, 18, 28)
WHITE = (248, 250, 255)

def _draw_character(
    surf: pygame.Surface,
    *,
    kind: str,
    x: int,
    y: int,
    scale: float,
    squash: tuple[float, float],
    expression: str,
    mouth_open: float,
    t: float,
    font_badge: pygame.font.Font,
    limbs=(0.,0.,0.,0.),
    targets=None,
    gesture=None,
    face=FacePose(),
) -> None:
    sx, sy = scale * squash[0], scale * squash[1]
    body_h = int(235 * sy)
    head_r = int(128 * sx)
    head_ry = int(124 * sy)
    head_cx = x
    head_cy = y - body_h - int(head_ry * 0.76) + round(face.nod*sy)

    shirt_color = (35, 205, 250) if kind == "Bro" else (255, 175, 40)
    shirt_shadow = (22, 160, 205) if kind == "Bro" else (215, 135, 25)
    skin_color = (255, 232, 204) if kind == "Bro" else (246, 218, 184)

    # Legs with shoes
    leg_spread = int(58 * sx)
    hip_y = y - int(26 * sy)
    foot_y = y + int(130 * sy)
    lw = max(7, int(13 * sx))
    for side in (-1, 1):
        stride = limbs[2 if side == -1 else 3]
        fx = x + side * leg_spread + int(stride*sx)
        fy = foot_y - int(abs(stride)*.55*sy)
        hip = (x + side * int(18*sx), hip_y)
        knee = ((hip[0]+fx)//2 + int(stride*.35*sx), (hip_y+fy)//2)
        pygame.draw.lines(surf, (105, 125, 155), False, (hip,knee,(fx,fy)), lw+6)
        pygame.draw.lines(surf, OUTLINE, False, (hip,knee,(fx,fy)), lw)
        pygame.draw.circle(surf, OUTLINE, knee, lw//2)
        shoe = pygame.Rect(fx - int(24 * sx), fy - int(10 * sy), int(48 * sx), int(24 * sy))
        pygame.draw.rect(surf, (220, 50, 65) if kind == "Bro" else (65, 75, 95), shoe, border_radius=10)
        pygame.draw.rect(surf, OUTLINE, shoe, 5, border_radius=10)

    # Hoodie torso + shading
    torso = pygame.Rect(x - int(54 * sx), y - body_h, int(108 * sx), int(215 * sy))
    pygame.draw.rect(surf, shirt_color, torso, border_radius=max(12, int(30 * sx)))
    pygame.draw.rect(surf, shirt_shadow, (torso.x, torso.y + torso.h // 2, torso.w, torso.h // 2), border_bottom_left_radius=30, border_bottom_right_radius=30)
    pygame.draw.rect(surf, OUTLINE, torso, max(6, int(9 * sx)), border_radius=max(12, int(30 * sx)))

    if kind == "Bro":
        # Hoodie drawstrings
        pygame.draw.line(surf, WHITE, (x - 12, y - body_h + 12), (x - 14, y - body_h + 62), 5)
        pygame.draw.line(surf, WHITE, (x + 12, y - body_h + 12), (x + 14, y - body_h + 62), 5)

    # Expressive arms + hands
    arm_y = y - body_h + int(42 * sy)
    wave = math.sin(t * 15.0) * 38.0 if expression in ("panic", "flex", "smug_ram") else math.sin(t * 4.0) * 8.0
    if expression == "panic":
        arm_l = (x - int(135 * sx), arm_y - int((95 + wave) * sy))
        arm_r = (x + int(135 * sx), arm_y - int((95 - wave) * sy))
    elif expression == "flex":
        arm_l = (x - int(125 * sx), arm_y - int(55 * sy))
        arm_r = (x + int(125 * sx), arm_y - int(55 * sy))
    elif expression == "smug_ram":
        arm_l = (x - int(115 * sx), arm_y + int(35 * sy))
        arm_r = (x + int(130 * sx), arm_y - int((75 + wave * 0.4) * sy))
    else:
        arm_l = (x - int(96 * sx), arm_y + int((72 + wave * 0.4) * sy))
        arm_r = (x + int(96 * sx), arm_y + int((72 - wave * 0.4) * sy))

    foreground = []
    for ax_sign, end_pt in ((-1, arm_l), (1, arm_r)):
        offset = limbs[0 if ax_sign == -1 else 1]
        end_pt = (end_pt[0], end_pt[1]+int(offset*sy))
        shoulder = (x + ax_sign * int(44*sx), arm_y)
        elbow = ((shoulder[0]+end_pt[0])//2 + ax_sign*int(20*sx), (shoulder[1]+end_pt[1])//2+int(18*sy))
        target = (targets or {}).get('left' if ax_sign == -1 else 'right')
        if gesture and ax_sign == 1 and not target:
            name, weight, progress = gesture
            if name == "facepalm": desired = (x+18*sx, head_cy-35*sy)
            elif name == "scratch_head": desired = (x+105*sx, head_cy-45*sy+12*sy*math.sin(progress*math.pi*12))
            else: desired = (x+215*sx, arm_y-20*sy)
            end_pt = tuple(round(a*(1-weight)+b*weight) for a,b in zip(end_pt,desired))
            elbow = ((shoulder[0]+end_pt[0])//2+int(20*sx),(shoulder[1]+end_pt[1])//2+int(18*sy))
            foreground.append((shoulder,elbow,end_pt,name,weight))
            continue
        if target:
            u,v,w = target
            desired = (end_pt[0]*(1-w)+(x+u)*w,end_pt[1]*(1-w)+(y+v)*w)
            ik_elbow,ik_hand = solve_arm(shoulder,desired,90*scale,ax_sign)
            elbow = tuple(round(a*(1-w)+b*w) for a,b in zip(elbow,ik_elbow))
            end_pt = tuple(round(a*(1-w)+b*w) for a,b in zip(end_pt,ik_hand))
        pygame.draw.lines(surf, shirt_shadow, False, (shoulder,elbow,end_pt), lw+8)
        pygame.draw.lines(surf, OUTLINE, False, (shoulder,elbow,end_pt), lw)
        pygame.draw.circle(surf, OUTLINE, elbow, lw//2)
        hr = max(12, int(22 * sx))
        pygame.draw.circle(surf, skin_color, end_pt, hr)
        pygame.draw.circle(surf, OUTLINE, end_pt, hr, max(4, int(6 * sx)))

    # Head (or hollow wireframe punchline skull for Bro on zero_files!)
    head_rect = pygame.Rect(head_cx - head_r, head_cy - head_ry, head_r * 2, head_ry * 2)
    if kind == "Bro" and expression == "zero_files":
        pygame.draw.ellipse(surf, (22, 32, 52), head_rect)
        pygame.draw.ellipse(surf, (80, 235, 255), head_rect, max(6, int(9 * sx)))
        zf = font_badge.render("0 FILES", True, (255, 80, 120))
        surf.blit(zf, (head_cx - zf.get_width() // 2, head_cy + int(32 * sy)))
    else:
        pygame.draw.ellipse(surf, skin_color, head_rect)
        pygame.draw.ellipse(surf, OUTLINE, head_rect, max(6, int(10 * sx)))

    # Hair / Cap
    if kind == "Bro":
        cap_rect = pygame.Rect(head_cx - int(head_r * 0.94), head_cy - int(head_ry * 1.06), int(head_r * 1.88), int(head_ry * 0.85))
        pygame.draw.arc(surf, (235, 52, 68), cap_rect, 0.0, math.pi, max(16, int(34 * sx)))
        brim = pygame.Rect(head_cx - int(head_r * 1.32), head_cy - int(head_ry * 0.50), int(head_r * 0.68), int(head_ry * 0.25))
        pygame.draw.rect(surf, (205, 34, 48), brim, border_radius=10)
        pygame.draw.rect(surf, OUTLINE, brim, max(4, int(6 * sx)), border_radius=10)
    else:
        for ox in (-48, 0, 48):
            pts = [
                (head_cx + int(ox * sx) - int(24 * sx), head_cy - int(head_ry * 0.78)),
                (head_cx + int(ox * sx), head_cy - int(head_ry * 1.28)),
                (head_cx + int(ox * sx) + int(24 * sx), head_cy - int(head_ry * 0.78)),
            ]
            pygame.draw.polygon(surf, (92, 54, 34), pts)
            pygame.draw.polygon(surf, OUTLINE, pts, max(4, int(6 * sx)))

    # Eyes
    eye_y = head_cy - int(14 * sy)
    eye_dx = int(46 * sx)
    eye_r = int((34 if expression in ("panic", "startup", "zero_files") else 28) * sx)
    for side in (-1, 1):
        ex = head_cx + side * eye_dx
        if face.openness < .35 and expression != "zero_files":
            pygame.draw.line(surf, OUTLINE, (ex-eye_r,eye_y),(ex+eye_r,eye_y),max(4,int(6*sx)))
            continue
        pygame.draw.circle(surf, WHITE, (ex, eye_y), eye_r)
        pygame.draw.circle(surf, OUTLINE, (ex, eye_y), eye_r, max(4, int(6 * sx)))
        if kind == "Bro" and expression == "zero_files":
            pygame.draw.line(surf, (255, 80, 120), (ex - 11, eye_y - 11), (ex + 11, eye_y + 11), 6)
            pygame.draw.line(surf, (255, 80, 120), (ex + 11, eye_y - 11), (ex - 11, eye_y + 11), 6)
        else:
            p_r = max(5, int((8 if expression == "panic" else 12) * sx))
            px = ex + int(math.sin(t * 18) * 6) if expression == "startup" else ex
            px += round(face.gaze_x * 9*sx)
            py = eye_y + round(face.gaze_y * 7*sx)
            pygame.draw.circle(surf, OUTLINE, (px, py), p_r)
            pygame.draw.circle(surf, WHITE, (px - 4, py - 4), max(2, p_r // 3))

    if kind == "Dude":
        pygame.draw.line(surf, OUTLINE, (head_cx - 16, eye_y), (head_cx + 16, eye_y), max(5, int(8 * sx)))

    # Eyebrows
    brow_y = eye_y - eye_r - int((14+12*face.brow) * sy)
    for side in (-1, 1):
        bx = head_cx + side * eye_dx
        tilt = (-16 if expression == "panic" else (10 if expression == "deadpan" else -6)) * side
        pygame.draw.line(surf, OUTLINE, (bx - 26, brow_y - tilt), (bx + 26, brow_y + tilt), max(5, int(9 * sx)))

    if not (kind == "Bro" and expression == "zero_files"):
        # Mouth
        mouth_y = head_cy + int(48 * sy)
        if mouth_open > 0.12 or expression == "panic":
            mh = int((22 + mouth_open * 44 + (28 if expression == "panic" else 0)) * sy)
            mw = int((44 + mouth_open * 20) * sx)
            mrect = pygame.Rect(head_cx - mw // 2, mouth_y - mh // 2, mw, mh)
            pygame.draw.ellipse(surf, (195, 42, 68), mrect)
            pygame.draw.ellipse(surf, OUTLINE, mrect, max(4, int(6 * sx)))
        elif expression == "smug_ram":
            pygame.draw.arc(surf, OUTLINE, (head_cx - 38, mouth_y - 20, 76, 38), math.pi, 2 * math.pi, max(5, int(8 * sx)))
        else:
            pygame.draw.line(surf, OUTLINE, (head_cx - 32, mouth_y), (head_cx + 32, mouth_y), max(5, int(8 * sx)))

    for shoulder, elbow, hand, name, weight in foreground:
        pygame.draw.lines(surf, shirt_shadow, False, (shoulder,elbow,hand), lw+8)
        pygame.draw.lines(surf, OUTLINE, False, (shoulder,elbow,hand), lw)
        hr = max(12,int(22*sx))
        pygame.draw.circle(surf, skin_color, hand, hr)
        pygame.draw.circle(surf, OUTLINE, hand, hr, max(4,int(6*sx)))
        if name == "point":
            tip = (hand[0]+round(42*sx*weight),hand[1])
            pygame.draw.line(surf, OUTLINE, hand, tip, max(6,int(18*sx)))
            pygame.draw.line(surf, skin_color, hand, tip, max(3,int(10*sx)))

def _draw_demon(
    surf: pygame.Surface,
    *,
    x: int,
    y: int,
    scale: float,
    mood: str,
    mouth_open: float,
    t: float,
    bunny_ears: bool = False,
    limbs=(0.,0.,0.,0.),
    face=FacePose(),
) -> None:
    """Draw original horned sleep-paralysis demon with menacing vs terrified poses."""
    bob = math.sin(t * 7.0) * 14
    cy = y + int(bob)
    # Jagged shadowy cloak body
    pts = [
        (x - int(115 * scale), cy),
        (x - int(85 * scale), cy - int(270 * scale)),
        (x + int(85 * scale), cy - int(270 * scale)),
        (x + int(115 * scale), cy),
        (x + int(55 * scale), cy - int(40 * scale)),
        (x, cy + int(15 * scale)),
        (x - int(55 * scale), cy - int(40 * scale)),
    ]
    pygame.draw.polygon(surf, (44, 18, 56), pts)
    pygame.draw.polygon(surf, OUTLINE, pts, 8)

    # Clawed arms
    arm_lift = -95 if mood == "terrified" else 20
    for side in (-1, 1):
        ax0, ay0 = x + side * int(75 * scale), cy - int(210 * scale)
        ax1, ay1 = x + side * int(155 * scale), cy - int((210 - arm_lift) * scale)
        ay1 += int(limbs[0 if side == -1 else 1]*scale)
        elbow = ((ax0+ax1)//2+side*int(18*scale),(ay0+ay1)//2+int(20*scale))
        pygame.draw.lines(surf, (44,18,56), False, ((ax0,ay0),elbow,(ax1,ay1)), max(8,int(16*scale)))
        pygame.draw.circle(surf, (195, 45, 78), (ax1, ay1), max(10, int(18 * scale)))

    # Head + curved horns
    hx, hy = x, cy - int(355 * scale) + round(face.nod*scale)
    hr = int(115 * scale)
    for side in (-1, 1):
        horn = [
            (hx + side * int(60 * scale), hy - int(80 * scale)),
            (hx + side * int(125 * scale), hy - int(185 * scale)),
            (hx + side * int(95 * scale), hy - int(55 * scale)),
        ]
        pygame.draw.polygon(surf, (195, 45, 78), horn)
        pygame.draw.polygon(surf, OUTLINE, horn, 6)

    pygame.draw.circle(surf, (62, 24, 74), (hx, hy), hr)
    pygame.draw.circle(surf, OUTLINE, (hx, hy), hr, 8)

    if bunny_ears:
        for side in (-1, 1):
            ear = pygame.Rect(hx + side * int(45 * scale) - int(26 * scale), hy - int(240 * scale), int(52 * scale), int(140 * scale))
            pygame.draw.ellipse(surf, (255, 145, 205), ear)
            pygame.draw.ellipse(surf, OUTLINE, ear, 6)

    # Glowing eyes (menacing red vs terrified wide white!)
    eye_y = hy - int(10 * scale)
    for side in (-1, 1):
        ex = hx + side * int(44 * scale)
        if face.openness < .35:
            pygame.draw.line(surf, (255,45,65), (ex-int(25*scale),eye_y),(ex+int(25*scale),eye_y),max(3,int(6*scale)))
            continue
        px = ex + round(face.gaze_x*9*scale)
        py = eye_y + round(face.gaze_y*7*scale)
        if mood == "scary":
            pygame.draw.circle(surf, (255, 45, 65), (ex, eye_y), int(26 * scale))
            pygame.draw.circle(surf, (255, 235, 80), (px, py), int(10 * scale))
            pygame.draw.line(surf, OUTLINE, (ex - 26, eye_y - 24 * side), (ex + 26, eye_y + 12 * side), 8)
        else:
            pygame.draw.circle(surf, WHITE, (ex, eye_y), int(34 * scale))
            pygame.draw.circle(surf, OUTLINE, (ex, eye_y), int(34 * scale), 6)
            pygame.draw.circle(surf, OUTLINE, (px, py), int(8 * scale))
            pygame.draw.line(surf, OUTLINE, (ex - 26, eye_y - 34 + 12 * side), (ex + 26, eye_y - 34 - 12 * side), 7)

    # Sweat drop when terrified
    if mood == "terrified":
        pygame.draw.circle(surf, (90, 215, 255), (hx + int(92 * scale), hy - int(40 * scale) + int((t * 90) % 40)), 14)

    # Mouth
    my = hy + int(48 * scale)
    if mouth_open > 0.12:
        mh = int((22 + mouth_open * 40) * scale)
        pygame.draw.ellipse(surf, (220, 35, 65), (hx - int(38 * scale), my - mh // 2, int(76 * scale), mh))
        pygame.draw.ellipse(surf, OUTLINE, (hx - int(38 * scale), my - mh // 2, int(76 * scale), mh), 5)
    else:
        pygame.draw.line(surf, OUTLINE, (hx - int(32 * scale), my), (hx + int(32 * scale), my), 6)

CHARACTER_REGISTRY = MappingProxyType({"Bro": _draw_character, "Dude": _draw_character, "Demon": _draw_demon})

def draw_character(dest, *, character, x, y, scale=1.0, squash=(1.0, 1.0), angle_deg=0.0, expression="deadpan", mouth_open=0.0, t=0.0, bunny_ears=False, font_badge=None, limbs=(0.,0.,0.,0.), targets=None, face=FacePose(), gesture=None):
    """Draw at a pixel anchor; preserve the original artwork's anchor convention.

    Demon squash is applied to its sprite; human squash uses original geometry.
    """
    if character not in CHARACTER_REGISTRY or expression not in EXPRESSIONS:
        raise ValueError("Unknown character or expression")
    if (character == "Demon") != (expression in ("scary", "terrified")):
        raise ValueError("Incompatible expression")
    if not all(math.isfinite(v) for v in (x,y,scale,*squash,angle_deg,mouth_open,t)) or not .25 <= scale <= 2 or len(squash) != 2 or not all(.5 <= v <= 1.5 for v in squash) or not 0 <= mouth_open <= 1:
        raise ValueError("Invalid character transform")
    if bunny_ears and character != "Demon":
        raise ValueError("Bunny ears currently supported only for Demon")
    if len(limbs) != 4 or not all(math.isfinite(v) and abs(v)<=100 for v in limbs):
        raise ValueError("Invalid limb offsets")
    # Symmetric transparent canvas keeps rotation centered on the anchor.
    radius = math.ceil(700 * scale * max(1, *squash) + 80)
    sprite = pygame.Surface((2*radius, 2*radius), pygame.SRCALPHA)
    if character == "Demon":
        _draw_demon(sprite,x=radius,y=radius,scale=scale,mood=expression,mouth_open=mouth_open,t=t,bunny_ears=bunny_ears,limbs=limbs,face=face)
        if squash != (1.0,1.0):
            sprite = pygame.transform.scale(sprite,(round(sprite.get_width()*squash[0]),round(sprite.get_height()*squash[1])))
    else:
        if font_badge is None:
            if not pygame.font.get_init(): pygame.font.init()
            font_badge = pygame.font.Font(None, max(12,round(44*scale)))
        _draw_character(sprite,kind=character,x=radius,y=radius,scale=scale,squash=squash,expression=expression,mouth_open=mouth_open,t=t,font_badge=font_badge,limbs=limbs,targets=targets,face=face,gesture=gesture)
    if angle_deg: sprite = pygame.transform.rotate(sprite,angle_deg)
    rect = sprite.get_rect(center=(round(x),round(y)))
    return dest.blit(sprite,rect)
