"""Pure camera planning on the reference 1080x1920 canvas."""
from dataclasses import dataclass
import math
from .schema import CameraSpec, CAMERAS
from .animator import MotionPose

@dataclass(frozen=True)
class CameraFrame:
    x: float
    y: float
    zoom: float
    flash: float = 0.

    def project(self, x, y, width=1080, height=1920):
        return ((x-self.x)*self.zoom+width/2, (y-self.y)*self.zoom+height/2)


def evaluate_camera(spec: CameraSpec, poses: tuple[MotionPose, ...], progress: float,
                    *, width=1080, height=1920, focus_points=()) -> CameraFrame:
    """Compute a bounded viewport. Apply to the composed world, before captions.

    Closeups prioritize faces; two-shots fit conservative full-body bounds.
    Near world edges framing is limited to avoid exposing blank pixels.
    """
    if spec.mode not in CAMERAS or not 0 <= progress <= 1 or not 0 <= spec.intensity <= 1 or width <= 0 or height <= 0:
        raise ValueError('Invalid camera parameters')
    by_name = {p.character:p for p in poses}
    if any(name not in by_name for name in spec.targets):
        raise ValueError('Missing camera target')
    if spec.mode in ('closeup','two_shot') and len(spec.targets) != (1 if spec.mode=='closeup' else 2):
        raise ValueError('Wrong camera target count')
    selected = [by_name[n] for n in spec.targets] if spec.targets else list(poses)
    x,y,z = width/2,height/2,1.
    a=spec.intensity
    framing_bounds = None
    if selected and spec.mode != 'wide':
        bounds=[]
        for p in selected:
            # Reference artwork anchors are near hips (humans) or cloak base (Demon).
            sx,sy=p.scale*p.squash[0],p.scale*p.squash[1]
            top,bottom=(-650,60) if p.character=='Demon' else (-520,155)
            if spec.mode=='closeup': bottom=-150
            theta=math.radians(p.angle_deg)
            corners=[(p.x*width+u*math.cos(theta)+v*math.sin(theta),p.y*height-u*math.sin(theta)+v*math.cos(theta)) for u in (-190*sx,190*sx) for v in (top*sy,bottom*sy)]
            bounds.extend(corners)
        # Include interaction anchors in group and zoom framing, not face closeups.
        if spec.mode in ('two_shot', 'zoom'):
            for px, py in focus_points:
                if math.isfinite(px) and math.isfinite(py):
                    bounds.extend(((px-60,py-60),(px+60,py+60)))
        l=min(v[0] for v in bounds); r=max(v[0] for v in bounds)
        t=min(v[1] for v in bounds); b=max(v[1] for v in bounds)
        fit=max(1.,min(width/max(1.,(r-l)*1.18),height/max(1.,(b-t)*1.18),2.6))
        strength=(.45+.55*a) if spec.mode in ('closeup','two_shot') else a*math.sin(math.pi*progress) if spec.mode=='zoom' else 0.
        z=1+(fit-1)*strength
        framing_bounds = (l, r, t, b)
        x=(l+r)/2; y=(t+b)/2 + height*.06/z
    if spec.mode=='shake':
        envelope=math.sin(math.pi*progress)
        z=1+.08*a*envelope
        x=width/2+18*a*envelope*math.sin(2*math.pi*9*progress)
        y=height/2+12*a*envelope*math.cos(2*math.pi*11*progress)
    hx,hy=width/(2*z),height/(2*z)
    if framing_bounds is not None and z > 1:
        l,r,t,b = framing_bounds
        # Keep all on-canvas target bounds inside the viewport. Off-canvas
        # artwork cannot be recovered by cropping the composed surface.
        def safe_center(center, low, high, half, extent):
            lower = max(half, min(extent, high) - half)
            upper = min(extent-half, max(0., low) + half)
            if lower <= upper:
                return max(lower, min(upper, center))
            return center
        x = safe_center(x,l,r,hx,width)
        y = safe_center(y,t,b,hy,height)
    x=max(hx,min(width-hx,x)); y=max(hy,min(height-hy,y))
    flash=a*max(0.,1-abs(progress-.15)/.15) if spec.mode=='flash' else 0.
    return CameraFrame(x,y,z,flash)


def apply_camera(surface, frame: CameraFrame):
    """Crop and rescale once, keeping asset scale validation independent of zoom."""
    import pygame
    w,h=surface.get_size()
    cw,ch=max(1,round(w/frame.zoom)),max(1,round(h/frame.zoom))
    left=max(0,min(w-cw,round(frame.x-cw/2)))
    top=max(0,min(h-ch,round(frame.y-ch/2)))
    result=pygame.transform.smoothscale(surface.subsurface((left,top,cw,ch)),(w,h))
    if frame.flash:
        overlay=pygame.Surface((w,h)); overlay.fill((255,255,255)); overlay.set_alpha(round(180*frame.flash)); result.blit(overlay,(0,0))
    return result
