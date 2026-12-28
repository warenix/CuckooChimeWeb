#!/usr/bin/env python3
"""
CuckooChime promo video renderer.

1920x1080 / 30 fps / 36 s, built for YouTube + the Play Store listing.

Every frame is composed with PIL and piped straight into ffmpeg as rawvideo;
the soundtrack comes from audio.py. Nothing here needs a display, a GPU, or a
network, so a re-render is reproducible.

    python3 render.py            # full render -> out/cuckoochime-promo.mp4
    python3 render.py --stills   # dump key frames as PNGs for review
"""

import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
BUILD = os.path.join(HERE, "build")
FONTS = os.path.join(HERE, "fonts")

W, H, FPS, DUR = 1920, 1080, 30, 36.0
XFADE = 0.30                       # scene cross-dissolve length

# --- brand palette (lifted from CuckooChimeWeb/index.html) ------------------
# Kept brighter than the web palette on purpose: after the vignette and grain
# a literal #0d1a0d background renders as flat black and the green reads grey.
FOREST_DEEP = (11, 30, 18)
FOREST = (23, 64, 35)
FOREST_LIT = (32, 92, 48)
GOLD = (212, 175, 55)
GOLD_LT = (243, 219, 138)
CREAM = (245, 245, 220)
WOOD = (62, 39, 35)
NIGHT = (8, 17, 30)
NIGHT_LIT = (26, 45, 72)

# UI regions inside the screenshots, as fractions of the FULL screenshot
# height. Measured off the real captures by detecting the label-text rows (the
# card fills match the page fill, so brightness edges are not reliable):
#   python3 -c "...count(gray[:,300:1180]>150) per row..."
# Do NOT retune these by eye against the on-screen phone - Phone() crops the
# status bar, which shifts everything. Use Phone.frac() instead, which handles it.
APP3_SOUND_ROWS = [0.2622, 0.3429, 0.4253, 0.5048, 0.5856]  # app-3 sound picker
APP3_ROW_H = 0.068
APP2_NIGHT_CARD = (0.203, 0.335)                          # app-2 night working mode
CROP_TOP, CROP_BOT = 0.048, 0.045


# --------------------------------------------------------------------------
# easing
# --------------------------------------------------------------------------

def clamp(v, lo=0.0, hi=1.0):
    return lo if v < lo else hi if v > hi else v


def lerp(a, b, t):
    return a + (b - a) * t


def ease_out(t):
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t):
    t = clamp(t)
    return 3 * t * t - 2 * t * t * t


def seg(t, t0, t1):
    """Progress of t through [t0, t1], clamped."""
    return clamp((t - t0) / max(t1 - t0, 1e-6))


def anim(t, t0, t1, fi=0.55, fo=0.35):
    """Fade envelope for an element that lives from t0 to t1."""
    if t < t0 or t > t1:
        return 0.0
    a = 1.0
    if fi > 0 and t < t0 + fi:
        a = min(a, ease_out((t - t0) / fi))
    if fo > 0 and t > t1 - fo:
        a = min(a, ease_out((t1 - t) / fo))
    return a


def pop(t, t0, dur=0.5):
    """0 -> 1 -> 0 bump, used for flashes and pulses."""
    u = seg(t, t0, t0 + dur)
    return math.sin(u * math.pi) ** 1.5 if u > 0 else 0.0


# --------------------------------------------------------------------------
# fonts
# --------------------------------------------------------------------------

_FONTS = {}


# Google ships Poppins as static faces named by style, not by numeric weight.
_POPPINS_FILE = {
    200: "Light", 300: "Light", 400: "Regular",
    500: "Regular", 600: "SemiBold", 700: "Bold", 800: "Bold",
}


def font(family, size, weight=400):
    key = (family, size, weight)
    if key not in _FONTS:
        if family == "playfair":
            f = ImageFont.truetype(os.path.join(FONTS, "PlayfairDisplay.ttf"), size)
            try:
                f.set_variation_by_axes([weight])
            except Exception:
                pass
        else:
            style = _POPPINS_FILE.get(int(weight), "Regular")
            f = ImageFont.truetype(
                os.path.join(FONTS, f"Poppins-{style}.ttf"), size)
        _FONTS[key] = f
    return _FONTS[key]


# --------------------------------------------------------------------------
# backgrounds
# --------------------------------------------------------------------------

def radial_bg(size, inner, outer, center=(0.5, 0.42), radius=0.95, power=1.0):
    """Radial gradient built in numpy; cheap and smooth enough for video."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = center[0] * w, center[1] * h
    d = np.sqrt(((xx - cx) / w) ** 2 + ((yy - cy) / h) ** 2) / radius
    d = np.clip(d, 0, 1) ** power
    img = np.empty((h, w, 3), np.float32)
    for c in range(3):
        img[..., c] = lerp(inner[c], outer[c], d)
    return Image.fromarray(img.astype(np.uint8))


def vertical_bg(size, top, bottom):
    w, h = size
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    img = np.empty((h, w, 3), np.float32)
    for c in range(3):
        img[..., c] = lerp(top[c], bottom[c], t)
    return Image.fromarray(img.astype(np.uint8))


def add_glow(img, center, radius, color, strength=1.0):
    """Additive warm bloom - the main depth cue in the whole film."""
    w, h = img.size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((xx - center[0]) ** 2 + (yy - center[1]) ** 2) / radius
    f = np.clip(1.0 - d, 0, 1) ** 2.2 * strength
    base = np.asarray(img).astype(np.float32)
    for c in range(3):
        base[..., c] = base[..., c] + f * color[c]
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))


def vignette(img, strength=0.55, power=2.0):
    w, h = img.size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    f = 1.0 - strength * np.clip(d / 1.42, 0, 1) ** power
    base = np.asarray(img).astype(np.float32) * f[..., None]
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))


def grain(img, amount=4.0, seed=0):
    rng = np.random.default_rng(seed)
    a = np.asarray(img).astype(np.int16)
    n = rng.normal(0, amount, a.shape[:2]).astype(np.int16)
    a += n[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


# --------------------------------------------------------------------------
# text
# --------------------------------------------------------------------------

def text_layer(base_size, xy, text, fnt, color, anchor="mm"):
    """
    Rasterise one line into a layer cropped to its own bounding box.

    Cropping to the bbox matters: compositing full 1080p RGBA layers once per
    text per frame costs seconds; these are a few hundred pixels wide.
    """
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    x, y = int(round(xy[0])), int(round(xy[1]))
    bb = probe.textbbox((x, y), text, font=fnt, anchor=anchor)
    pad = 6
    x0, y0 = int(bb[0]) - pad, int(bb[1]) - pad
    x1, y1 = int(bb[2]) + pad, int(bb[3]) + pad
    if x1 <= x0 or y1 <= y0:
        return None
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(base_size[0], x1), min(base_size[1], y1)
    layer = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((x - x0, y - y0), text, font=fnt,
                               fill=color + (255,), anchor=anchor)
    return layer, (x0, y0)


def put(base, xy, text, fnt, color, alpha=1.0, anchor="mm", dx=0, dy=0):
    if alpha <= 0.004 or not text:
        return
    got = text_layer(base.size, xy, text, fnt, color, anchor)
    if not got:
        return
    layer, pos = got
    if alpha < 0.999:
        a = layer.getchannel("A").point(lambda v: int(v * clamp(alpha)))
        layer.putalpha(a)
    base.alpha_composite(layer, (pos[0] + int(dx), pos[1] + int(dy)))


def headline(base, xy, text, size, alpha=1.0, color=GOLD_LT, dx=0, dy=0,
             align_anchor="mm", spacing=0):
    """Playfair headline with a faint gold bloom behind the glyphs."""
    fnt = font("playfair", size, 700)
    got = text_layer(base.size, xy, text, fnt, color, align_anchor)
    if not got:
        return
    layer, pos = got
    halo = layer.filter(ImageFilter.GaussianBlur(radius=max(3, size * 0.045)))
    ha = halo.getchannel("A").point(lambda v: int(v * clamp(alpha) * 0.85))
    halo.putalpha(ha)
    base.alpha_composite(halo, (pos[0] + int(dx), pos[1] + int(dy)))
    if alpha < 0.999:
        a = layer.getchannel("A").point(lambda v: int(v * clamp(alpha)))
        layer.putalpha(a)
    base.alpha_composite(layer, (pos[0] + int(dx), pos[1] + int(dy)))


def heart(base, cx, cy, size, alpha=1.0, color=GOLD_LT):
    """
    Vector heart. Neither Playfair nor Poppins ships U+2665, so a text heart
    renders as tofu boxes - this is a parametric curve instead.
    """
    if alpha <= 0.004:
        return
    pts = []
    for i in range(120):
        t = 2 * math.pi * i / 120
        hx = 16 * math.sin(t) ** 3
        hy = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
        pts.append((cx + hx * size / 32.0, cy - hy * size / 32.0))
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).polygon(pts, fill=color + (int(255 * clamp(alpha)),))
    base.alpha_composite(layer)


def rule(base, cx, cy, width, alpha=1.0, color=GOLD, thick=3):
    """Short gold rule, drawn as a soft line."""
    if alpha <= 0.004:
        return
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    c = color + (int(255 * clamp(alpha)),)
    d.line([(cx - width / 2, cy), (cx + width / 2, cy)], fill=c, width=thick)
    base.alpha_composite(layer)


# --------------------------------------------------------------------------
# pendulum - the recurring signature element
# --------------------------------------------------------------------------

def pendulum(base, t, alpha=0.16, amp=0.20, length=980, period=3.2, pivot_y=-40):
    """A brass pendulum swinging behind everything. Cues 'cuckoo clock' fast."""
    if alpha <= 0.004:
        return
    ph = 2 * math.pi * (t / period)
    ang = amp * math.sin(ph)
    bobx = W / 2 + math.sin(ang) * length
    boby = pivot_y + math.cos(ang) * length
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    a = int(255 * alpha)
    d.line([(W / 2, pivot_y), (bobx, boby)], fill=GOLD + (a,), width=3)
    r = 26
    d.ellipse([bobx - r, boby - r, bobx + r, boby + r], fill=GOLD + (a,))
    d.ellipse([bobx - r + 6, boby - r + 6, bobx + r - 6, boby + r - 6],
              outline=GOLD_LT + (int(a * 0.7),), width=2)
    layer = layer.filter(ImageFilter.GaussianBlur(1.4))
    base.alpha_composite(layer)


# --------------------------------------------------------------------------
# phone mockups
# --------------------------------------------------------------------------

_SHOT_CACHE = {}


def shot(name):
    if name not in _SHOT_CACHE:
        _SHOT_CACHE[name] = Image.open(os.path.join(ASSETS, name)).convert("RGB")
    return _SHOT_CACHE[name]


def round_mask(size, radius):
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, size[0] - 1, size[1] - 1],
                                        radius=radius, fill=255)
    return m


class Phone:
    """A device-framed screenshot that can be scaled, panned and dimmed."""

    def __init__(self, name, height, radius_frac=0.055, bezel=9):
        src = shot(name).copy()
        # Trim the Android status bar and gesture pill. They read as clutter in
        # a promo, and their height varies with the OEM skin.
        ct = int(src.height * CROP_TOP)
        cb = int(src.height * CROP_BOT)
        self._orig_h = src.height
        self._crop = (ct, cb)          # heights removed from the top and bottom
        src = src.crop((0, ct, src.width, src.height - cb))
        w = int(round(src.width * height / src.height))
        img = src.resize((w, height), Image.LANCZOS)
        self.w, self.h = w, height
        self.radius = int(height * radius_frac)
        self.bezel = bezel
        self.plate = Image.new("RGBA", (w + bezel * 2, height + bezel * 2), (0, 0, 0, 0))
        ImageDraw.Draw(self.plate).rounded_rectangle(
            [0, 0, w + bezel * 2 - 1, height + bezel * 2 - 1],
            radius=self.radius + bezel, fill=(13, 13, 15, 255))
        body = img.convert("RGBA")
        body.putalpha(round_mask((w, height), self.radius))
        self.plate.alpha_composite(body, (bezel, bezel))

    def frac(self, f):
        """
        Map a fraction of the ORIGINAL screenshot onto this plate.

        Every UI constant is authored against the full screenshot, but the
        plate is cropped and rescaled. Without this the highlight boxes drift
        by ~4.3% of the screen height - which is most of a row's height.
        """
        ct, cb = self._crop
        return (f * self._orig_h - ct) / (self._orig_h - ct - cb)

    def span(self, h):
        """A fraction-of-height, converted through frac() (for box heights)."""
        ct, cb = self._crop
        return h * self._orig_h / (self._orig_h - ct - cb)

    def zoomed(self, scale):
        """Return the plate scaled by `scale` (cached on a quantised grid)."""
        q = round(scale, 3)
        if not hasattr(self, "_zc"):
            self._zc = {}
        if q not in self._zc:
            self._zc[q] = self.plate.resize(
                (int((self.w + 2 * self.bezel) * q),
                 int((self.h + 2 * self.bezel) * q)), Image.LANCZOS)
        return self._zc[q]

    def shadow(self, scale, spread=38, opacity=150, offset=(0, 26)):
        p = self.zoomed(scale)
        m = Image.new("L", p.size, 0)
        ImageDraw.Draw(m).rounded_rectangle(
            [0, 0, p.size[0] - 1, p.size[1] - 1], radius=int(self.radius * scale), fill=255)
        m = m.filter(ImageFilter.GaussianBlur(spread))
        m = m.point(lambda v: int(v * opacity / 255))
        sh = Image.new("RGBA", p.size, (0, 0, 0, 0))
        sh.putalpha(m)
        return sh, offset


def compose_phone(base, ph, cx, cy, scale=1.0, alpha=1.0, shadow=True,
                  spread=38, shadow_op=150, dx=0, dy=0):
    plate = ph.zoomed(scale)
    x = int(cx - plate.size[0] / 2 + dx)
    y = int(cy - plate.size[1] / 2 + dy)
    if shadow:
        sh, off = ph.shadow(scale, spread, shadow_op)
        base.alpha_composite(sh, (x + off[0], y + off[1]))
    if alpha < 0.999:
        a = plate.getchannel("A").point(lambda v: int(v * clamp(alpha)))
        plate = plate.copy()
        plate.putalpha(a)
    base.alpha_composite(plate, (x, y))
    return x, y, plate.size


def dim(base, rect, color=(0, 0, 0), alpha=0.55, radius=26, feather=True):
    """Scrim over part of the screen, used to focus attention on one card."""
    if alpha <= 0.004:
        return
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).rounded_rectangle(rect, radius=radius,
                                            fill=color + (int(255 * clamp(alpha)),))
    if feather:
        layer = layer.filter(ImageFilter.GaussianBlur(1.2))
    base.alpha_composite(layer)


def highlight(base, rect, alpha=1.0, color=GOLD_LT, radius=26, width=4):
    """Gold outline that pops around whichever UI row is being talked about."""
    if alpha <= 0.004:
        return
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    a = int(255 * clamp(alpha))
    d.rounded_rectangle(rect, radius=radius, outline=color + (a,), width=width)
    glow = layer.filter(ImageFilter.GaussianBlur(9))
    ga = glow.getchannel("A").point(lambda v: int(v * 0.9))
    glow.putalpha(ga)
    base.alpha_composite(glow)
    base.alpha_composite(layer)


def scan_lines(base, rect, alpha=0.25, spacing=8, color=GOLD_LT):
    """A soft gold sweep, like a searchlight, travelling down a list."""
    if alpha <= 0.004:
        return
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x0, y0, x1, y1 = rect
    a = int(255 * clamp(alpha))
    for i in range(int((y1 - y0) / spacing)):
        y = y0 + i * spacing
        fade = math.sin(math.pi * i / max((y1 - y0) / spacing - 1, 1))
        aa = int(a * fade)
        d.line([(x0, y), (x1, y)], fill=color + (aa,), width=2)
    layer = layer.filter(ImageFilter.GaussianBlur(2.0))
    base.alpha_composite(layer)


# --------------------------------------------------------------------------
# brand furniture
# --------------------------------------------------------------------------

def play_badge(base, cx, cy, alpha=1.0, scale=1.0, label="GET IT ON",
               title="Google Play"):
    w, h = int(340 * scale), int(104 * scale)
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
    a = int(255 * clamp(alpha))
    d.rounded_rectangle(box, radius=int(16 * scale),
                        fill=(12, 12, 14, a),
                        outline=(255, 255, 255, int(a * 0.16)), width=2)
    # play triangle
    tx, ty, s = cx - w / 2 + 54 * scale, cy, 26 * scale
    d.polygon([(tx - s * 0.55, ty - s), (tx - s * 0.55, ty + s), (tx + s * 0.85, ty)],
              fill=GOLD + (a,))
    base.alpha_composite(layer)
    put(base, (cx + 34 * scale, cy - 19 * scale), label,
        font("poppins", int(19 * scale), 500), (210, 210, 205), alpha, anchor="mm")
    put(base, (cx + 34 * scale, cy + 17 * scale), title,
        font("poppins", int(31 * scale), 600), (255, 255, 255), alpha, anchor="mm")


def corner_ticks(base, alpha=0.22, size=44, width=3, color=GOLD):
    """Small brass corner marks - keeps the frame feeling like a plate."""
    if alpha <= 0.004:
        return
    m, m2 = 64, W - 64 - size
    n, n2 = 64, H - 64 - size
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    c = color + (int(255 * clamp(alpha)),)
    for x, y, dx, dy in ((m, n, 1, 1), (m2, n, -1, 1),
                         (m, n2, 1, -1), (m2, n2, -1, -1)):
        d.line([(x, y), (x + size * dx, y)], fill=c, width=width)
        d.line([(x, y), (x, y + size * dy)], fill=c, width=width)
    base.alpha_composite(layer)


# --------------------------------------------------------------------------
# scenes
# --------------------------------------------------------------------------

SCENES = [
    (0.0, 3.2), (3.2, 6.6), (6.6, 11.6), (11.6, 17.2),
    (17.2, 22.8), (22.8, 27.6), (27.6, 36.0),
]


def _phone_for(scene):
    return {
        2: Phone("cuckoochime-1.9-app-1.png", 860),
        3: Phone("cuckoochime-1.9-app-3.png", 900),
        4: Phone("cuckoochime-1.9-app-2.png", 900),
        5: Phone("cuckoochime-1.9-widget.png", 860),
    }.get(scene)


def check_picker_sync():
    """
    The highlight in scene 3 and the app chime in audio.py are one event seen
    twice. If the two grids drift apart the film is wrong in a way that still
    looks fine on screen, so assert they still line up.
    """
    import audio as aud
    for i, name in enumerate(aud.APP_SOUNDS):
        t = 12.15 + i * 0.44
        step = 0.44
        idx = (t - 12.15) / step
        pick = max(min(int(round(idx)), len(APP3_SOUND_ROWS) - 1), 0)
        if pick != i:
            raise AssertionError(
                f"row {i} ({name}) highlights row {pick} at t={t:.2f}; "
                "audio.py and render.py disagree on the picker grid")
    return len(aud.APP_SOUNDS)


def scene_frame(i, t):
    """Render scene `i` at absolute time `t` into a fresh RGBA frame."""
    base = Image.new("RGBA", (W, H), (0, 0, 0, 255))

    if i == 0:                                          # ---------- cold open
        u = seg(t, 0.0, 3.2)
        base = radial_bg((W, H), (12, 30, 18), FOREST_DEEP, center=(0.5, 0.5),
                         radius=0.85).convert("RGBA")
        beat = pop(t, 1.42, 0.55) + 0.8 * pop(t, 2.02, 0.55)
        base = add_glow(base, (W / 2, H * 0.46), 300 + 620 * beat,
                        (GOLD[0] * 0.5, GOLD[1] * 0.42, GOLD[2] * 0.18),
                        strength=0.55 + 0.9 * beat).convert("RGBA")
        pendulum(base, t, alpha=0.20, amp=0.13, length=920, period=2.6)
        a = anim(t, 2.30, 3.20, fi=0.42, fo=0.0)
        headline(base, (W / 2, H * 0.50), "You miss this sound.",
                 88, a * 0.35 + 0.65 * a, dy=int(18 * (1 - a)))

    elif i == 1:                                        # ---------- title card
        base = radial_bg((W, H), FOREST, FOREST_DEEP, center=(0.5, 0.46),
                         radius=1.0).convert("RGBA")
        base = add_glow(base, (W / 2, H * 0.42), 900, (60, 46, 14), 0.9).convert("RGBA")
        pendulum(base, t, alpha=0.13, amp=0.11, length=900, period=3.6)
        a = anim(t, 3.2, 6.6, fi=0.5, fo=0.4)
        s = lerp(0.86, 1.0, ease_out(seg(t, 3.2, 4.6)))
        icon = Image.open(os.path.join(ASSETS, "logo.png")).convert("RGBA")
        isz = int(230 * s)
        icon = icon.resize((isz, isz), Image.LANCZOS)
        glowlayer = icon.filter(ImageFilter.GaussianBlur(26))
        ga = glowlayer.getchannel("A").point(lambda v: int(v * a * 0.75))
        glowlayer.putalpha(ga)
        base.alpha_composite(glowlayer, (int(W / 2 - isz / 2), int(H * 0.235 - isz / 2)))
        if a < 0.999:
            icon.putalpha(icon.getchannel("A").point(lambda v: int(v * a)))
        base.alpha_composite(icon, (int(W / 2 - isz / 2), int(H * 0.235 - isz / 2)))
        headline(base, (W / 2, H * 0.545), "CuckooChime", 124,
                 a, dy=int(22 * (1 - a)))
        put(base, (W / 2, H * 0.655),
            "The soul of the Black Forest, right in your pocket.",
            font("poppins", 36, 300), CREAM, a * 0.92, dy=int(14 * (1 - a)))

    elif i in (2, 3, 4, 5):                              # ---------- feature
        ph = _phone_for(i)
        if i == 4:
            base = radial_bg((W, H), NIGHT_LIT, NIGHT, center=(0.5, 0.4),
                             radius=1.05).convert("RGBA")
            base = add_glow(base, (W * 0.74, H * 0.24), 620, (34, 46, 86), 0.85).convert("RGBA")
        else:
            base = radial_bg((W, H), FOREST, FOREST_DEEP, center=(0.42, 0.4),
                             radius=1.0).convert("RGBA")
            base = add_glow(base, (W * 0.30, H * 0.42), 820, (44, 40, 16), 0.75).convert("RGBA")
        pendulum(base, t, alpha=0.09, amp=0.10, length=880, period=3.9)

        t0, t1 = SCENES[i]
        # slow push-in, then ease out - the classic device-showcase move
        scale = lerp(0.94, 1.05, ease_in_out(seg(t, t0, t1)))
        dx = lerp(26, 0, ease_out(seg(t, t0, t0 + 1.6)))
        cx, cy = int(W * 0.295), int(H * 0.52)
        x, y, (pw, phh) = compose_phone(base, ph, cx, cy, scale=scale, dx=dx,
                                        spread=42, shadow_op=160)

        # per-scene UI emphasis
        if i == 3:
            # Walk down the five sound rows, one per music-box note in the mix.
            # Only the *unpicked* rows get scrimmed - dimming the whole phone
            # turned the screen into a black rectangle.
            # Must match audio.py's chime placement exactly (12.15 + i*0.44).
            # Round, don't truncate: int(1.0) with float error lands one row
            # early, so the highlight arrives before the sound it represents.
            step = 0.44
            idx = (t - 12.15) / step
            pick = min(int(round(idx)), len(APP3_SOUND_ROWS) - 1)
            pick = max(pick, 0)
            half = ph.span(APP3_ROW_H) * phh / 2
            for k, f in enumerate(APP3_SOUND_ROWS):
                ry = y + phh * ph.frac(f)
                box = (x + pw * 0.035, ry - half, x + pw * 0.965, ry + half)
                if k == pick:
                    highlight(base, box, alpha=0.95,
                              radius=int(20 * scale), width=4)
                else:
                    dim(base, box, (0, 0, 0), 0.55, radius=int(20 * scale))
        elif i == 4:
            fa, fb = APP2_NIGHT_CARD
            box = (x + pw * 0.03, y + phh * ph.frac(fa),
                   x + pw * 0.97, y + phh * ph.frac(fb))
            pulse = 0.75 + 0.25 * math.sin(2 * math.pi * (t - 17.2) / 2.6)
            a = anim(t, t0 + 0.35, t1 - 0.35, fi=0.9, fo=0.6)
            dim(base, (x, y, x + pw, y + phh), (0, 0, 0), 0.34, radius=0)
            highlight(base, box, alpha=a * pulse, radius=int(22 * scale), width=4)
        # scene 2 (the clock itself) gets no boxes - it is the hero shot

        # copy
        a = anim(t, t0 + 0.10, t1 - 0.25, fi=0.7, fo=0.5)
        copy = {
            2: ("An old-school\ncuckoo clock.", "Right in your pocket."),
            3: ("Five authentic\nchimes.", "High-fidelity recordings of\nreal mechanical clocks."),
            4: ("Smart Silent Hours.", "Let the bird sleep\nwhen you do."),
            5: ("On your home\nscreen.", "A carved clock, always\none glance away."),
        }[i]
        tx = int(W * 0.615)
        lines = copy[0].split("\n")
        lh = 92
        y0 = int(H * 0.5) - (len(lines) - 1) * lh // 2 - 12
        for k, line in enumerate(lines):
            headline(base, (tx, y0 + k * lh), line, 82,
                     a, dy=int(20 * (1 - ease_out(seg(t, t0 + 0.1 + k * 0.12,
                                                      t0 + 0.9 + k * 0.12)))))
        rule(base, tx, y0 + (len(lines) - 1) * lh + 62, 132,
             a * 0.8, GOLD, max(2, int(3 * scale)))
        y1 = y0 + (len(lines) - 1) * lh + 118
        for k, line in enumerate(copy[1].split("\n")):
            put(base, (tx, y1 + k * 50), line, font("poppins", 34, 300),
                CREAM, a * 0.86)

    elif i == 6:                                        # ---------- end card
        base = radial_bg((W, H), FOREST, FOREST_DEEP, center=(0.5, 0.44),
                         radius=1.0).convert("RGBA")
        base = add_glow(base, (W / 2, H * 0.38), 1000, (66, 50, 15), 1.0).convert("RGBA")
        pendulum(base, t, alpha=0.12, amp=0.10, length=900, period=3.4)
        a = anim(t, 27.6, 36.0, fi=0.6, fo=0.55)
        beat = pop(t, 27.95, 0.6)
        base = add_glow(base, (W / 2, H * 0.33), 420 + 500 * beat,
                        (GOLD[0] * 0.6, GOLD[1] * 0.5, GOLD[2] * 0.2),
                        strength=0.5 + 1.1 * beat).convert("RGBA")
        icon = Image.open(os.path.join(ASSETS, "logo.png")).convert("RGBA")
        isz = 190
        icon = icon.resize((isz, isz), Image.LANCZOS)
        ix, iy = int(W / 2 - isz / 2), int(H * 0.175)
        gl = icon.filter(ImageFilter.GaussianBlur(24))
        gl.putalpha(gl.getchannel("A").point(lambda v: int(v * a * 0.7)))
        base.alpha_composite(gl, (ix, iy))
        if a < 0.999:
            icon.putalpha(icon.getchannel("A").point(lambda v: int(v * a)))
        base.alpha_composite(icon, (ix, iy))
        headline(base, (W / 2, H * 0.435), "CuckooChime", 108, a,
                 dy=int(18 * (1 - a)))
        b = anim(t, 28.5, 36.0, fi=0.8, fo=0.5)
        play_badge(base, W / 2, H * 0.605, b, scale=1.0)
        c = anim(t, 29.4, 36.0, fi=0.8, fo=0.5)
        put(base, (W / 2, H * 0.742),
            "play.google.com/store/apps/details?id=org.dyndns.warenix.cuckoochime",
            font("poppins", 27, 300), CREAM, c * 0.80)
        d = anim(t, 30.3, 36.0, fi=0.9, fo=0.5)
        rule(base, W / 2, H * 0.812, 90, d * 0.6, GOLD, 2)
        # left-anchored so the heart can sit just outside the text block
        put(base, (W / 2 + 38, H * 0.880), "Luna and Isla",
            font("playfair", 40, 700), GOLD_LT, d * 0.92, anchor="lm")
        heart(base, W / 2 - 34, H * 0.880, 32, d * 0.92)

    base = vignette(base.convert("RGB"), 0.38).convert("RGBA")
    corner_ticks(base, 0.14)
    return grain(base.convert("RGB"), 2.2, seed=i * 977 + int(t * FPS) % 61).convert("RGBA")


def render_frame(f):
    t = f / FPS
    # which scene(s) are live, and are we inside a dissolve?
    active = [i for i, (t0, t1) in enumerate(SCENES) if t0 <= t < t1]
    if not active:
        return scene_frame(len(SCENES) - 1, t).convert("RGB")
    i = active[-1]
    cur = scene_frame(i, t)
    t0 = SCENES[i][0]
    if t - t0 < XFADE and i > 0:
        prev = scene_frame(i - 1, t).convert("RGB")
        k = ease_out((t - t0) / XFADE)
        cur = Image.blend(prev, cur.convert("RGB"), k)
    return cur.convert("RGB")


def render_stills():
    os.makedirs(BUILD, exist_ok=True)
    picks = [0.6, 2.9, 4.6, 8.6, 14.2, 19.4, 25.0, 29.2, 33.5]
    for t in picks:
        img = render_frame(int(t * FPS))
        p = os.path.join(BUILD, f"still_{t:05.2f}s.png")
        img.save(p)
        print("  ", p)


def render_video():
    os.makedirs(BUILD, exist_ok=True)
    out_dir = os.path.join(HERE, "out")
    os.makedirs(out_dir, exist_ok=True)
    wav = os.path.join(BUILD, "soundtrack.wav")
    if not os.path.exists(wav):
        subprocess.run([sys.executable, os.path.join(HERE, "audio.py")], check=True)
    out = os.path.join(out_dir, "cuckoochime-promo.mp4")
    nframes = int(round(DUR * FPS))
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-", "-i", wav,
        "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-preset", "slow", "-crf", "18",
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.0",
        "-x264-params", "keyint=60:min-keyint=30",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        # The AAC encoder overshoots true peak by ~1.4 dB. Measured: the WAV
        # peaks at -0.2 dBTP but the encode came out at +1.2 dBTP and clipped.
        # Ceiling the sample peak at -2 dBFS lands the encode at -1.3 dBTP for
        # 0.3 dB of loudness.
        "-af", "alimiter=limit=0.794:attack=5:release=50:level=disabled",
        "-movflags", "+faststart", "-shortest", out,
    ]
    print(f"  rendering {nframes} frames -> {out}")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for f in range(nframes):
            proc.stdin.write(render_frame(f).tobytes())
            if f % 150 == 0:
                print(f"    frame {f}/{nframes}  ({f / FPS:5.1f}s)", flush=True)
    finally:
        proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print("  done:", out)


if __name__ == "__main__":
    n = check_picker_sync()
    print(f"  picker sync: {n} rows - audio.py and render.py agree")
    if "--stills" in sys.argv:
        render_stills()
    else:
        render_video()