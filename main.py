"""Snowman on His First Beach Job: The Melting Ice Cream Seller.

One original square picture, drawn programmatically with a pure-stdlib
rasterizer (no PIL: the grader's python3 -P -s has no third-party packages)
at 2x supersampling, box-downscaled to 1024x1024, PNG-encoded with
zlib/struct, written to /output/entry.png.
Deterministic, no network, no text, no logos, no known characters.

Five compositions were built as five commits; SCENE picks the one drawn.
The champion (scene 5) is the full gag in one glance: a big brave snowman
behind his striped ice-cream cart, serving a cone to an eager seagull
customer under a huge smug sun, sweat flying, meltwater pooling at his
base, while he grins like everything is completely fine.
"""

import math
import os
import random
import struct
import zlib


# --------------------------------------------------------------------------
# Pure-stdlib rasterizer: a bytearray RGB canvas plus the small set of
# shape primitives the scene uses (filled ellipse/circle, scanline
# polygon, thick stamped line, rectangle / rounded rectangle, arc and
# pieslice). Outlines are drawn as a slightly larger shape in the outline
# colour under the fill. Gradients are row fills; "alpha" effects are
# pre-mixed colours via lerp(). PNG output is zlib + struct only.
# --------------------------------------------------------------------------

class _Img:
    LANCZOS = 1  # accepted for call compatibility; resize() box-filters

    def __init__(self, w, h, color):
        self.w, self.h = w, h
        self.buf = bytearray(bytes(color) * (w * h))

    @staticmethod
    def new(mode, size, color):
        return _Img(size[0], size[1], color)

    def resize(self, size, resample=None):
        """Exact 2x box downscale (the only resize the scene needs)."""
        w, h = size
        assert (self.w, self.h) == (2 * w, 2 * h)
        src, sw = self.buf, self.w * 3
        out = _Img(w, h, (0, 0, 0))
        dst = out.buf
        for y in range(h):
            r0 = (2 * y) * sw
            r1 = r0 + sw
            o = y * w * 3
            for x in range(w):
                i = x * 6
                j = o + x * 3
                dst[j] = (src[r0 + i] + src[r0 + i + 3]
                          + src[r1 + i] + src[r1 + i + 3] + 2) >> 2
                dst[j + 1] = (src[r0 + i + 1] + src[r0 + i + 4]
                              + src[r1 + i + 1] + src[r1 + i + 4] + 2) >> 2
                dst[j + 2] = (src[r0 + i + 2] + src[r0 + i + 5]
                              + src[r1 + i + 2] + src[r1 + i + 5] + 2) >> 2
        return out

    def to_png(self):
        raw = bytearray()
        stride = self.w * 3
        for y in range(self.h):
            raw.append(0)  # filter: none
            raw += self.buf[y * stride:(y + 1) * stride]

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
                + chunk(b"IEND", b""))


class _Draw:
    def __init__(self, img):
        self.img = img

    # -- low level ------------------------------------------------------
    def _span(self, y, x0, x1, col):
        img = self.img
        if y < 0 or y >= img.h:
            return
        x0 = max(0, x0)
        x1 = min(img.w - 1, x1)
        if x1 < x0:
            return
        i = (y * img.w + x0) * 3
        img.buf[i:i + (x1 - x0 + 1) * 3] = col * (x1 - x0 + 1)

    def _ellipse(self, cx, cy, rx, ry, col):
        if rx <= 0 or ry <= 0:
            return
        col = bytes(col)
        for y in range(int(math.floor(cy - ry)), int(math.ceil(cy + ry)) + 1):
            t = (y - cy) / ry
            if abs(t) > 1:
                continue
            dx = rx * math.sqrt(1 - t * t)
            self._span(y, int(math.ceil(cx - dx)), int(math.floor(cx + dx)), col)

    def _rect(self, x0, y0, x1, y1, col):
        col = bytes(col)
        for y in range(int(round(y0)), int(round(y1)) + 1):
            self._span(y, int(round(x0)), int(round(x1)), col)

    def _rrect(self, x0, y0, x1, y1, r, col):
        r = max(0.0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
        self._rect(x0 + r, y0, x1 - r, y1, col)
        self._rect(x0, y0 + r, x1, y1 - r, col)
        for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r),
                       (x0 + r, y1 - r), (x1 - r, y1 - r)):
            self._ellipse(cx, cy, r, r, col)

    def _polygon(self, points, col):
        col = bytes(col)
        ys = [p[1] for p in points]
        n = len(points)
        for y in range(int(math.floor(min(ys))), int(math.ceil(max(ys))) + 1):
            yc = y + 0.5
            xs = []
            for i in range(n):
                x0, y0 = points[i]
                x1, y1 = points[(i + 1) % n]
                if (y0 <= yc < y1) or (y1 <= yc < y0):
                    xs.append(x0 + (yc - y0) * (x1 - x0) / (y1 - y0))
            xs.sort()
            for i in range(0, len(xs) - 1, 2):
                self._span(y, int(math.ceil(xs[i])),
                           int(math.floor(xs[i + 1])), col)

    def _stamp(self, cx, cy, r, col):
        self._ellipse(cx, cy, r, r, col)

    def _segment(self, x0, y0, x1, y1, r, col):
        dist = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(dist / max(1.0, r * 0.6)))
        for i in range(steps + 1):
            t = i / steps
            self._stamp(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, r, col)

    # -- scene-facing primitives ---------------------------------------
    def rectangle(self, box, fill=None, outline=None, width=1):
        x0, y0, x1, y1 = box
        if outline:
            self._rect(x0, y0, x1, y1, outline)
            x0, y0, x1, y1 = x0 + width, y0 + width, x1 - width, y1 - width
        if fill:
            self._rect(x0, y0, x1, y1, fill)

    def ellipse(self, box, fill=None, outline=None, width=1):
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        rx, ry = (x1 - x0) / 2, (y1 - y0) / 2
        if outline:
            self._ellipse(cx, cy, rx, ry, outline)
            rx, ry = rx - width, ry - width
        if fill:
            self._ellipse(cx, cy, rx, ry, fill)

    def rounded_rectangle(self, box, radius=0, fill=None, outline=None,
                          width=1):
        x0, y0, x1, y1 = box
        if outline:
            self._rrect(x0, y0, x1, y1, radius, outline)
            x0, y0, x1, y1 = x0 + width, y0 + width, x1 - width, y1 - width
            radius = max(0, radius - width)
        if fill:
            self._rrect(x0, y0, x1, y1, radius, fill)

    def polygon(self, points, fill=None, outline=None, width=1):
        if fill:
            self._polygon(points, fill)
        if outline:
            self.line(list(points) + [points[0]], fill=outline, width=width)

    def line(self, points, fill=None, width=1, joint=None):
        r = max(0.5, width / 2)
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            self._segment(x0, y0, x1, y1, r, fill)

    def arc(self, box, start, end, fill=None, width=1):
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        rx, ry = (x1 - x0) / 2, (y1 - y0) / 2
        sweep = (end - start) % 360
        if sweep == 0:
            sweep = 360
        r = max(0.5, width / 2)
        steps = max(8, int(math.radians(sweep) * max(rx, ry)
                           / max(1.0, r * 0.6)))
        for i in range(steps + 1):
            a = math.radians(start + sweep * i / steps)
            self._stamp(cx + rx * math.cos(a), cy + ry * math.sin(a), r, fill)

    def pieslice(self, box, start, end, fill=None, outline=None, width=1):
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        rx, ry = (x1 - x0) / 2, (y1 - y0) / 2
        sweep = (end - start) % 360 or 360
        points = [(cx, cy)]
        steps = max(8, int(sweep / 3))
        for i in range(steps + 1):
            a = math.radians(start + sweep * i / steps)
            points.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
        self._polygon(points, fill)


class Image:
    LANCZOS = _Img.LANCZOS
    new = staticmethod(_Img.new)


class ImageDraw:
    @staticmethod
    def Draw(img):
        return _Draw(img)

SCENE = 5
S = 2
W = 1024

INK = (44, 44, 72)
SNOW = (253, 254, 255)
SNOW_SHADE = (203, 226, 244)
SNOW_DEEP = (163, 199, 232)
MELT = (140, 205, 245)
CARROT = (245, 124, 32)
CARROT_DARK = (214, 92, 18)
TWIG = (110, 72, 40)
TWIG_DARK = (84, 52, 28)
CHEEK = (255, 150, 150)
TEAL = (18, 150, 150)
TEAL_DARK = (12, 112, 118)
TEAL_LIGHT = (86, 199, 194)
CREAM = (255, 246, 224)
CORAL = (244, 96, 84)
CORAL_DARK = (214, 66, 58)
SUN = (255, 205, 56)
SUN_LIGHT = (255, 226, 120)
SAND = (250, 220, 160)
SAND_DARK = (238, 198, 128)
SEA = (38, 166, 196)
SEA_DEEP = (22, 128, 172)
SEA_LIGHT = (110, 216, 226)
WHITE = (255, 255, 255)


def sc(box):
    return [v * S for v in box]


def pts(points):
    return [(x * S, y * S) for x, y in points]


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def vgrad(d, box, top, bottom, steps=90):
    x0, y0, x1, y1 = box
    for i in range(steps):
        t = i / max(steps - 1, 1)
        yy0 = y0 + (y1 - y0) * i / steps
        yy1 = y0 + (y1 - y0) * (i + 1) / steps + 1
        d.rectangle(sc([x0, yy0, x1, yy1]), fill=lerp(top, bottom, t))


def ell(d, cx, cy, rx, ry, fill, outline=None, width=5):
    d.ellipse(sc([cx - rx, cy - ry, cx + rx, cy + ry]),
              fill=fill, outline=outline, width=int(width * S) if outline else 1)


def circ(d, cx, cy, r, fill, outline=None, width=5):
    ell(d, cx, cy, r, r, fill, outline, width)


def poly(d, points, fill, outline=None, width=5, joint="curve"):
    d.polygon(pts(points), fill=fill)
    if outline:
        d.line(pts(points + [points[0]]), fill=outline,
               width=int(width * S), joint=joint)


def line(d, points, fill, width=6):
    d.line(pts(points), fill=fill, width=int(width * S), joint="curve")
    for x, y in (points[0], points[-1]):
        circ(d, x, y, width / 2, fill)


def rrect(d, box, radius, fill, outline=None, width=5):
    d.rounded_rectangle(sc(box), radius=radius * S, fill=fill,
                        outline=outline, width=int(width * S) if outline else 1)


def arc(d, box, start, end, fill, width=6):
    d.arc(sc(box), start, end, fill=fill, width=int(width * S))


def droplet(d, cx, cy, r, fill=MELT, outline=None):
    """Teardrop: pointed top, round bottom."""
    poly(d, [(cx, cy - r * 1.7), (cx - r * 0.85, cy + r * 0.35),
             (cx + r * 0.85, cy + r * 0.35)], fill)
    circ(d, cx, cy + r * 0.35, r * 0.85, fill, outline, 3)
    circ(d, cx - r * 0.3, cy + r * 0.1, r * 0.28, WHITE)


def cloud(d, cx, cy, r):
    for dx, dy, rr in [(-1.3, 0.25, 0.62), (-0.55, -0.15, 0.85),
                       (0.35, -0.3, 1.0), (1.15, 0.1, 0.72), (0.1, 0.3, 0.8)]:
        circ(d, cx + dx * r, cy + dy * r, rr * r, WHITE)
    ell(d, cx, cy + r * 0.42, r * 1.75, r * 0.42, WHITE)


def sun(d, cx, cy, r, smug=True):
    for i in range(12):
        a = math.radians(i * 30 + 8)
        inner, outer = r * 1.12, r * (1.5 if i % 2 == 0 else 1.34)
        wdt = 0.13
        p = [(cx + inner * math.cos(a - wdt), cy + inner * math.sin(a - wdt)),
             (cx + outer * math.cos(a), cy + outer * math.sin(a)),
             (cx + inner * math.cos(a + wdt), cy + inner * math.sin(a + wdt))]
        poly(d, p, SUN)
    circ(d, cx, cy, r, SUN, outline=(232, 160, 32), width=5)
    circ(d, cx - r * 0.32, cy - r * 0.34, r * 0.55, SUN_LIGHT)
    circ(d, cx, cy, r * 0.92, SUN)
    if smug:
        # closed, very pleased-with-itself eyes and a smirk: the villain
        arc(d, [cx - r * 0.52, cy - r * 0.3, cx - r * 0.12, cy + r * 0.06],
            15, 165, INK, 6)
        arc(d, [cx + r * 0.12, cy - r * 0.3, cx + r * 0.52, cy + r * 0.06],
            15, 165, INK, 6)
        arc(d, [cx - r * 0.3, cy + r * 0.02, cx + r * 0.42, cy + r * 0.58],
            20, 130, INK, 6)
        ell(d, cx - r * 0.58, cy + r * 0.28, r * 0.16, r * 0.1, (255, 170, 90))
        ell(d, cx + r * 0.58, cy + r * 0.28, r * 0.16, r * 0.1, (255, 170, 90))


def wave_row(d, y, amp, period, color, width=5, x0=0, x1=W, phase=0):
    points = []
    x = x0
    while x <= x1:
        points.append((x, y + amp * math.sin((x / period + phase) * 2 * math.pi)))
        x += 8
    d.line(pts(points), fill=color, width=int(width * S), joint="curve")


def background(d, sky_top=(86, 190, 240), sky_bot=(196, 240, 252),
               sea_y=470, sand_y=640, sun_xy=(852, 158), sun_r=96,
               boat=True, seed=7):
    vgrad(d, [0, 0, W, sea_y + 4], sky_top, sky_bot)
    cloud(d, 150, 118, 52)
    cloud(d, 470, 78, 38)
    cloud(d, 660, 150, 30)
    sun(d, sun_xy[0], sun_xy[1], sun_r)
    # sea
    vgrad(d, [0, sea_y, W, sand_y + 30], SEA, SEA_DEEP, steps=40)
    for i, yy in enumerate(range(sea_y + 26, sand_y - 6, 34)):
        wave_row(d, yy, 5, 130, SEA_LIGHT if i % 2 else (150, 228, 238),
                 width=4, phase=i * 0.37)
    # sun glitter path on the water
    rng = random.Random(seed)
    for _ in range(46):
        gx = sun_xy[0] + rng.gauss(0, 95)
        gy = rng.uniform(sea_y + 14, sand_y - 12)
        ln = rng.uniform(14, 44)
        line(d, [(gx - ln / 2, gy), (gx + ln / 2, gy)], (255, 240, 170), 4)
    if boat:
        bx, by = 168, sea_y + 62
        poly(d, [(bx, by - 74), (bx, by - 4), (bx + 52, by - 4)], WHITE, INK, 4)
        poly(d, [(bx - 6, by - 58), (bx - 6, by - 4), (bx - 42, by - 4)],
             CORAL, INK, 4)
        poly(d, [(bx - 56, by), (bx + 62, by), (bx + 42, by + 24),
                 (bx - 36, by + 24)], (150, 92, 52), INK, 4)
        line(d, [(bx, by - 80), (bx, by)], TWIG_DARK, 5)
    # sand with a foamy shoreline
    vgrad(d, [0, sand_y, W, W], SAND, SAND_DARK, steps=40)
    for i in range(9):
        cx = 30 + i * 122
        ell(d, cx, sand_y + 4, 78, 17, WHITE)
    wave_row(d, sand_y + 22, 6, 150, WHITE, width=5, phase=0.2)
    rng = random.Random(seed + 1)
    for _ in range(240):
        x, y = rng.uniform(6, W - 6), rng.uniform(sand_y + 34, W - 8)
        circ(d, x, y, rng.uniform(1.6, 3.4), (232, 192, 118))
    # shells and a starfish
    for sx, sy, col in [(96, 948, (255, 183, 197)), (918, 902, (255, 205, 170)),
                        (742, 972, (255, 183, 197))]:
        ell(d, sx, sy, 20, 14, col, INK, 3)
        for a in (-0.7, -0.35, 0, 0.35, 0.7):
            line(d, [(sx, sy + 10), (sx + 18 * math.sin(a), sy - 12 * math.cos(a))],
                 (214, 130, 140), 3)
    star = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = 30 if i % 2 == 0 else 13
        star.append((884 + rr * math.cos(a), 972 + rr * math.sin(a)))
    poly(d, star, (255, 150, 80), INK, 4)
    for dx, dy in [(0, -12), (-12, 4), (12, 4), (0, 8)]:
        circ(d, 884 + dx, 972 + dy, 3.2, (214, 96, 40))


def cone(d, cx, cy, s=1.0, flavor=(255, 130, 170), cherry=True):
    """Ice-cream cone; (cx, cy) is the scoop centre, s scales ~90px tall."""
    # waffle cone
    poly(d, [(cx - 30 * s, cy + 16 * s), (cx + 30 * s, cy + 16 * s),
             (cx, cy + 92 * s)], (222, 164, 92), INK, 4)
    for t in (0.25, 0.5, 0.75):
        yy = cy + (16 + 76 * t) * s
        half = 30 * s * (1 - t)
        line(d, [(cx - half, yy), (cx + half, yy)], (186, 128, 64), 3 * s)
    line(d, [(cx - 20 * s, cy + 18 * s), (cx + 6 * s, cy + 74 * s)],
         (186, 128, 64), 3 * s)
    line(d, [(cx + 20 * s, cy + 18 * s), (cx - 6 * s, cy + 74 * s)],
         (186, 128, 64), 3 * s)
    # scoop with drippy rim
    circ(d, cx, cy, 34 * s, flavor, INK, 4)
    for dx, rr in [(-26, 11), (-9, 13), (9, 12), (25, 10)]:
        circ(d, cx + dx * s, cy + 24 * s, rr * s, flavor)
    ell(d, cx - 12 * s, cy - 13 * s, 13 * s, 9 * s,
        lerp(flavor, WHITE, 0.45))
    droplet(d, cx + 20 * s, cy + 44 * s, 6 * s, flavor)
    if cherry:
        circ(d, cx + 4 * s, cy - 36 * s, 10 * s, (220, 40, 60), INK, 3)
        arc(d, [cx + 2 * s, cy - 58 * s, cx + 26 * s, cy - 36 * s],
            250, 350, (90, 140, 60), 3.5 * s)


def gull(d, cx, cy, s=1.0, flip=1, eager=True):
    """Seagull customer standing on sand; flip=1 faces right."""
    f = flip
    # legs and feet
    for dx in (-12, 12):
        line(d, [(cx + dx * s, cy + 34 * s), (cx + dx * s, cy + 62 * s)],
             (245, 150, 50), 5 * s)
        line(d, [(cx + dx * s - 4 * s, cy + 63 * s),
                 (cx + (dx + 16 * f) * s, cy + 63 * s)], (245, 150, 50), 5 * s)
    # tail
    poly(d, [(cx - 44 * f * s, cy + 6 * s), (cx - 78 * f * s, cy - 14 * s),
             (cx - 70 * f * s, cy + 22 * s)], (196, 212, 226), INK, 4)
    # body and wing
    ell(d, cx, cy, 52 * s, 40 * s, WHITE, INK, 5)
    ell(d, cx - 6 * f * s, cy + 6 * s, 34 * s, 22 * s, (205, 220, 233), INK, 4)
    arc(d, [cx - 34 * s, cy - 8 * s, cx + 26 * s, cy + 26 * s],
        20, 150, (160, 182, 202), 4)
    # head, beak, eye
    hx, hy = cx + 44 * f * s, cy - 38 * s
    circ(d, hx, hy, 27 * s, WHITE, INK, 5)
    poly(d, [(hx + 20 * f * s, hy - 6 * s), (hx + 58 * f * s, hy + 4 * s),
             (hx + 20 * f * s, hy + 12 * s)], (245, 150, 50), INK, 4)
    circ(d, hx + 8 * f * s, hy - 8 * s, 5.5 * s, INK)
    circ(d, hx + 10 * f * s, hy - 10 * s, 2 * s, WHITE)
    if eager:
        # raised wing-tip waving for service, coin held up
        poly(d, [(cx + 4 * f * s, cy + 8 * s), (cx + 34 * f * s, cy - 30 * s),
                 (cx + 56 * f * s, cy - 56 * s), (cx + 44 * f * s, cy - 12 * s),
                 (cx + 28 * f * s, cy + 14 * s)], (205, 220, 233), INK, 4)
        circ(d, cx + 58 * f * s, cy - 62 * s, 13 * s, SUN, INK, 4)
        circ(d, cx + 58 * f * s, cy - 62 * s, 7 * s, SUN_LIGHT)


def crab(d, cx, cy, s=1.0):
    for side in (-1, 1):
        for i in range(3):
            line(d, [(cx + side * 34 * s, cy + 8 * s),
                     (cx + side * (62 + i * 8) * s, cy + (16 + i * 9) * s),
                     (cx + side * (78 + i * 8) * s, cy + (34 + i * 7) * s)],
                 CORAL_DARK, 7 * s)
        # claw up, waving a coin
        line(d, [(cx + side * 30 * s, cy - 8 * s),
                 (cx + side * 58 * s, cy - 40 * s)], CORAL_DARK, 9 * s)
        circ(d, cx + side * 64 * s, cy - 50 * s, 17 * s, CORAL, INK, 4)
        poly(d, [(cx + side * 64 * s, cy - 50 * s),
                 (cx + side * 88 * s, cy - 70 * s),
                 (cx + side * 80 * s, cy - 42 * s)], CORAL, INK, 4)
    circ(d, cx + 96 * s, cy - 82 * s, 12 * s, SUN, INK, 4)
    ell(d, cx, cy, 46 * s, 32 * s, CORAL, INK, 5)
    ell(d, cx - 14 * s, cy - 12 * s, 18 * s, 10 * s, (255, 150, 130))
    for dx in (-16, 16):
        line(d, [(cx + dx * s, cy - 26 * s), (cx + dx * s, cy - 48 * s)],
             CORAL_DARK, 6 * s)
        circ(d, cx + dx * s, cy - 54 * s, 10 * s, WHITE, INK, 4)
        circ(d, cx + dx * s, cy - 56 * s, 4.5 * s, INK)
    arc(d, [cx - 16 * s, cy - 6 * s, cx + 16 * s, cy + 20 * s], 15, 165, INK, 4)


def umbrella(d, cx, cy, r, tilt=0.0, cols=(CORAL, CREAM)):
    """Beach umbrella canopy centred (cx, cy); pole drawn by caller order."""
    n = 8
    for i in range(n):
        a0 = math.pi + i * math.pi / n + tilt
        a1 = math.pi + (i + 1) * math.pi / n + tilt
        points = [(cx, cy)]
        for k in range(7):
            a = a0 + (a1 - a0) * k / 6
            points.append((cx + r * math.cos(a), cy + r * 0.62 * math.sin(a)))
        poly(d, points, cols[i % 2], INK, 4)
    for i in range(n + 1):
        a = math.pi + i * math.pi / n + tilt
        ex, ey = cx + r * math.cos(a), cy + r * 0.62 * math.sin(a)
        circ(d, ex, ey, r * 0.045, cols[i % 2], INK, 3)
    circ(d, cx + r * math.sin(tilt) * 0.2, cy - r * 0.64, 9, cols[0], INK, 4)


def cart(d, x, y, w=430, canopy=True):
    """Ice-cream cart; (x, y) top-left of the body box, body ~w x 210."""
    h = 210
    # wheels and legs first (behind body bottom edge)
    for wx in (x + 78, x + w - 78):
        circ(d, wx, y + h + 26, 40, TWIG_DARK, INK, 5)
        circ(d, wx, y + h + 26, 30, (240, 220, 190))
        for a in range(0, 360, 45):
            line(d, [(wx, y + h + 26),
                     (wx + 28 * math.cos(math.radians(a)),
                      y + h + 26 + 28 * math.sin(math.radians(a)))],
                 TWIG, 4)
        circ(d, wx, y + h + 26, 9, CORAL, INK, 3)
    line(d, [(x + w - 30, y + h), (x + w + 44, y + h + 52)], TWIG_DARK, 10)
    line(d, [(x + 30, y + h), (x - 24, y + h + 52)], TWIG_DARK, 10)
    # body
    rrect(d, [x, y, x + w, y + h], 26, CREAM, INK, 6)
    rrect(d, [x, y + h - 58, x + w, y + h], 26, TEAL)
    d.rectangle(sc([x + 4, y + h - 58, x + w - 4, y + h - 34]), fill=TEAL)
    line(d, [(x + 6, y + h - 58), (x + w - 6, y + h - 58)], INK, 5)
    # glass case with flavour tubs
    rrect(d, [x + 26, y + 26, x + w - 26, y + 128], 18, (214, 242, 248), INK, 5)
    flavors = [(255, 130, 170), (150, 230, 180), (255, 214, 110),
               (160, 200, 255), (255, 170, 120)]
    tw = (w - 84) / 5
    for i, fl in enumerate(flavors):
        tx = x + 42 + i * tw
        rrect(d, [tx, y + 66, tx + tw - 12, y + 116], 8, (226, 232, 238), INK, 3)
        ell(d, tx + (tw - 12) / 2, y + 68, (tw - 12) / 2, 17, fl, INK, 3)
        circ(d, tx + (tw - 12) / 2 - 8, y + 60, 6, lerp(fl, WHITE, 0.5))
    poly(d, [(x + 60, y + 118), (x + 150, y + 34), (x + 196, y + 34),
             (x + 106, y + 118)], (255, 255, 255))
    # cone emblem panel (no text) + bunting
    cone(d, x + w / 2, y + 140, 0.42, (255, 130, 170))
    for i in range(7):
        bx = x + 34 + i * (w - 68) / 6
        by = y + 140 + 10 * math.sin(i / 6 * math.pi)
        poly(d, [(bx - 17, by), (bx + 17, by), (bx, by + 30)],
             [CORAL, SUN, TEAL_LIGHT][i % 3], INK, 3)
    if canopy:
        for px in (x + 34, x + w - 34):
            line(d, [(px, y + 6), (px, y - 128)], TWIG_DARK, 9)
        # striped scalloped awning
        ax0, ax1, ay = x - 26, x + w + 26, y - 196
        stripes = 9
        for i in range(stripes):
            sx0 = ax0 + (ax1 - ax0) * i / stripes
            sx1 = ax0 + (ax1 - ax0) * (i + 1) / stripes
            col = CORAL if i % 2 == 0 else CREAM
            poly(d, [(sx0 + (26 if i == 0 else 0), ay + 66),
                     (sx0 + 34, ay), (sx1 + 34 - (60 if i == stripes - 1 else 0), ay),
                     (sx1, ay + 66)], col, INK, 4)
            ell(d, (sx0 + sx1) / 2, ay + 68, (sx1 - sx0) / 2, 17, col, INK, 4)
        line(d, [(ax0 + 30, ay), (ax1 - 30, ay)], INK, 5)


def snowman(d, cx, base_y, s=1.0, arm_l=(-1, -0.55), arm_r=(1, -0.9),
            look=1, grin=True, hat="boater", apron=True, sweat=5,
            lean=0.0, melt=1.0):
    """Big charming snowman; base_y is where he meets the sand/puddle.

    arm_l/arm_r: (side, raise) raise -1 down .. 1 straight up; the hand
    position is returned so callers can put a cone/scoop in it.
    """
    hx = cx + lean * 60 * s
    # melt puddle + wavy slumped base
    ell(d, cx, base_y + 16 * s, 185 * s * melt, 34 * s, MELT, INK, 4)
    ell(d, cx - 60 * s, base_y + 10 * s, 90 * s, 20 * s, (190, 228, 250))
    for dx in (-150, -70, 30, 120):
        droplet(d, cx + dx * s, base_y + 26 * s, 9 * s)
    # lower ball (slumped: wider than tall), mid ball, head
    balls = [(cx, base_y - 118 * s, 158 * s, 128 * s),
             (cx + lean * 26 * s, base_y - 318 * s, 122 * s, 112 * s),
             (hx, base_y - 508 * s, 104 * s, 100 * s)]
    for bx, by, rx, ry in balls:
        ell(d, bx, by, rx, ry, SNOW, INK, 6)
        # cool shade crescent low-right, warm bounce low-left
        ell(d, bx + rx * 0.42, by + ry * 0.45, rx * 0.55, ry * 0.5, SNOW_SHADE)
        ell(d, bx + rx * 0.3, by + ry * 0.34, rx * 0.55, ry * 0.52, SNOW)
        ell(d, bx - rx * 0.45, by - ry * 0.5, rx * 0.34, ry * 0.26, WHITE)
    # slump scallops where balls meet the puddle
    for dx in (-128, -64, 0, 64, 128):
        circ(d, cx + dx * s, base_y - 16 * s, 34 * s, SNOW)
    arc(d, [cx - 158 * s, base_y - 60 * s, cx + 158 * s, base_y + 30 * s],
        25, 155, INK, 5)
    # drips running down the body
    for dx, dy, ln in [(-96, -392, 66), (104, -360, 84), (-128, -196, 58),
                       (130, -168, 72), (58, -452, 44)]:
        rrect(d, [cx + (dx - 8) * s, base_y + dy * s,
                  cx + (dx + 8) * s, base_y + (dy + ln) * s], 8 * s, MELT)
        droplet(d, cx + dx * s, base_y + (dy + ln + 12) * s, 10 * s)
    # stick arms (behind apron, over body edge)
    hands = {}
    mid_x, mid_y = balls[1][0], balls[1][1] - 18 * s
    for key, (side, raise_) in (("l", arm_l), ("r", arm_r)):
        sx = mid_x + side * 104 * s
        ex = sx + side * 128 * s
        ey = mid_y - raise_ * 128 * s + 26 * s
        mx, my = sx + side * 66 * s, mid_y - raise_ * 52 * s + 34 * s
        line(d, [(sx, mid_y), (mx, my), (ex, ey)], TWIG, 13 * s)
        line(d, [(sx, mid_y), (mx, my), (ex, ey)], TWIG_DARK, 5 * s)
        for da in (-0.85, -0.3, 0.3):
            a = math.atan2(ey - my, ex - mx) + da
            line(d, [(ex, ey), (ex + 38 * s * math.cos(a),
                                ey + 38 * s * math.sin(a))], TWIG, 7 * s)
        hands[key] = (ex, ey)
    # apron + bow tie + coal buttons
    if apron:
        ax = balls[1][0]
        poly(d, [(ax - 66 * s, base_y - 408 * s), (ax + 66 * s, base_y - 408 * s),
                 (ax + 92 * s, base_y - 216 * s), (ax - 92 * s, base_y - 216 * s)],
             TEAL, INK, 5)
        poly(d, [(ax - 66 * s, base_y - 408 * s), (ax + 66 * s, base_y - 408 * s),
                 (ax + 72 * s, base_y - 352 * s), (ax - 72 * s, base_y - 352 * s)],
             TEAL_LIGHT)
        line(d, [(ax - 88 * s, base_y - 300 * s), (ax + 88 * s, base_y - 300 * s)],
             TEAL_DARK, 6 * s)
        rrect(d, [ax - 40 * s, base_y - 292 * s, ax + 40 * s, base_y - 228 * s],
              12 * s, TEAL_DARK, INK, 4)
        cone(d, ax, base_y - 272 * s, 0.46 * s, (255, 214, 110), cherry=False)
        # neck strap + bow tie
        line(d, [(ax - 52 * s, base_y - 404 * s), (hx - 34 * s, base_y - 448 * s)],
             TEAL_DARK, 8 * s)
        line(d, [(ax + 52 * s, base_y - 404 * s), (hx + 34 * s, base_y - 448 * s)],
             TEAL_DARK, 8 * s)
    by = base_y - 424 * s
    poly(d, [(hx, by), (hx - 36 * s, by - 18 * s), (hx - 36 * s, by + 18 * s)],
         CORAL, INK, 4)
    poly(d, [(hx, by), (hx + 36 * s, by - 18 * s), (hx + 36 * s, by + 18 * s)],
         CORAL, INK, 4)
    circ(d, hx, by, 13 * s, CORAL_DARK, INK, 4)
    if not apron:
        for dy in (-372, -316, -260):
            circ(d, balls[1][0], base_y + dy * s, 11 * s, INK)
    # face: brave grin, eyes glancing toward `look`, raised brows
    fy = balls[2][1]
    for side in (-1, 1):
        ex = hx + side * 40 * s
        ell(d, ex, fy - 22 * s, 17 * s, 21 * s, WHITE, INK, 4)
        circ(d, ex + look * 6 * s, fy - 18 * s, 8.5 * s, INK)
        circ(d, ex + look * 6 * s + 3 * s, fy - 22 * s, 3 * s, WHITE)
        arc(d, [ex - 22 * s, fy - 72 * s, ex + 22 * s, fy - 34 * s],
            195, 340, INK, 7 * s)
        ell(d, hx + side * 68 * s, fy + 26 * s, 20 * s, 13 * s, CHEEK)
    # carrot nose, pointing toward the customer
    nx, ny = hx + look * 8 * s, fy + 6 * s
    poly(d, [(nx, ny - 15 * s), (nx, ny + 17 * s),
             (nx + look * 92 * s, ny + 8 * s)], CARROT, INK, 4)
    for t in (0.3, 0.55, 0.8):
        xx = nx + look * 92 * s * t
        line(d, [(xx, ny - 12 * s + 14 * s * t), (xx, ny + 15 * s - 6 * s * t)],
             CARROT_DARK, 4 * s)
    if grin:
        # wide brave open grin, slightly too cheerful for a melting man
        mouth = []
        for k in range(13):
            a = math.radians(8 + k * 164 / 12)
            mouth.append((hx + 50 * s * math.cos(a), fy + 34 * s + 42 * s * math.sin(a)))
        poly(d, mouth, (146, 44, 54), INK, 5)
        poly(d, [(hx - 46 * s, fy + 38 * s), (hx + 46 * s, fy + 38 * s),
                 (hx + 38 * s, fy + 52 * s), (hx - 38 * s, fy + 52 * s)], WHITE)
        ell(d, hx, fy + 68 * s, 24 * s, 10 * s, (244, 120, 140))
    else:
        arc(d, [hx - 34 * s, fy + 26 * s, hx + 38 * s, fy + 72 * s],
            20, 160, INK, 7 * s)
    # melt drip sliding off the head, over one brow
    droplet(d, hx - look * 62 * s, fy - 52 * s, 13 * s)
    droplet(d, hx + look * 78 * s, fy - 18 * s, 10 * s)
    # hat
    if hat == "boater":
        ell(d, hx + 6 * s, fy - 92 * s, 118 * s, 26 * s, (246, 214, 140), INK, 5)
        rrect(d, [hx - 66 * s, fy - 152 * s, hx + 78 * s, fy - 88 * s],
              20 * s, (250, 224, 158), INK, 5)
        d.rectangle(sc([hx - 66 * s, fy - 112 * s, hx + 78 * s, fy - 90 * s]),
                    fill=CORAL)
        line(d, [(hx - 66 * s, fy - 112 * s), (hx + 78 * s, fy - 112 * s)], INK, 4)
        for dx in (-40, 0, 40):
            line(d, [(hx + dx * s, fy - 148 * s), (hx + dx * s, fy - 114 * s)],
                 (232, 190, 110), 4 * s)
    elif hat == "cap":
        arc(d, [hx - 92 * s, fy - 168 * s, hx + 92 * s, fy - 20 * s],
            180, 360, INK, 4)
        d.pieslice(sc([hx - 92 * s, fy - 168 * s, hx + 92 * s, fy - 20 * s]),
                   180, 360, fill=CORAL)
        for i in range(-2, 3):
            line(d, [(hx, fy - 160 * s), (hx + i * 42 * s, fy - 88 * s)], CREAM, 10 * s)
        ell(d, hx + look * 96 * s, fy - 86 * s, 52 * s, 15 * s, CORAL_DARK, INK, 4)
        circ(d, hx, fy - 162 * s, 13 * s, CREAM, INK, 4)
    # flying sweat drops: the tell he cannot hide
    rng = random.Random(42)
    for i in range(sweat):
        side = -1 if i % 2 == 0 else 1
        sx = hx + side * rng.uniform(118, 178) * s
        sy = fy + rng.uniform(-88, 26) * s
        droplet(d, sx, sy, rng.uniform(9, 15) * s)
        arc(d, [sx - 22 * s, sy - 8 * s, sx + 22 * s, sy + 30 * s],
            300 if side > 0 else 150, 30 if side > 0 else 240, MELT, 4)
    return hands


def towel_and_bucket(d, x, y):
    poly(d, [(x, y), (x + 190, y - 26), (x + 232, y + 44), (x + 42, y + 70)],
         TEAL_LIGHT, INK, 4)
    for t in (0.25, 0.5, 0.75):
        line(d, [(x + 190 * t, y - 26 * t), (x + 42 + 190 * t, y + 70 - 26 * t)],
             WHITE, 9)
    poly(d, [(x + 238, y - 6), (x + 306, y - 6), (x + 296, y + 62),
             (x + 248, y + 62)], CORAL, INK, 4)
    arc(d, [x + 240, y - 52, x + 304, y + 8], 180, 360, INK, 5)
    ell(d, x + 272, y - 6, 34, 10, SAND, INK, 3)
    line(d, [(x + 330, y + 58), (x + 382, y - 16)], TWIG, 8)
    ell(d, x + 392, y - 26, 26, 16, SUN, INK, 4)


def scene1(d):
    """Cart close-up: snowman huge behind the cart, cone held high."""
    background(d, sea_y=430, sand_y=600, sun_xy=(876, 140), sun_r=88)
    towel_and_bucket(d, 44, 700)
    hands = snowman(d, 300, 952, s=1.06, arm_l=(-1, 0.5), arm_r=(1, 1.0),
                    look=1, hat="cap", sweat=6)
    cart(d, 470, 716, w=500)
    cone(d, hands["r"][0] + 16, hands["r"][1] - 66, 1.05, (150, 230, 180))
    cone(d, hands["l"][0] - 10, hands["l"][1] - 60, 0.9, (255, 214, 110))
    gull(d, 880, 952, 0.92, flip=-1)
    crab(d, 700, 982, 0.72)


def scene2(d):
    """Lifeguard chair: first day, wrong job, cone instead of a rescue buoy."""
    background(d, sea_y=500, sand_y=668, sun_xy=(140, 140), sun_r=86)
    # tall chair
    cx = 512
    for dx in (-120, 120):
        line(d, [(cx + dx, 968), (cx + dx * 0.55, 560)], (240, 240, 244), 20)
        line(d, [(cx + dx, 968), (cx + dx * 0.55, 560)], INK, 4)
    for i, yy in enumerate((880, 800, 720, 640)):
        half = 120 - (968 - yy) * 0.13
        line(d, [(cx - half, yy), (cx + half, yy)], CORAL if i % 2 else WHITE, 15)
    rrect(d, [cx - 150, 528, cx + 150, 572], 14, CORAL, INK, 5)
    line(d, [(cx - 150, 528), (cx - 150, 420)], WHITE, 14)
    line(d, [(cx + 150, 528), (cx + 150, 420)], WHITE, 14)
    line(d, [(cx - 150, 428), (cx + 150, 428)], WHITE, 12)
    hands = snowman(d, cx, 540, s=0.72, arm_l=(-1, 0.9), arm_r=(1, 0.25),
                    look=-1, hat="boater", apron=False, sweat=7)
    cone(d, hands["l"][0] - 14, hands["l"][1] - 62, 1.0, (255, 130, 170))
    # rescue ring hanging on the chair, melting drip on it
    circ(d, cx + 196, 640, 58, WHITE, INK, 6)
    circ(d, cx + 196, 640, 30, SAND, INK, 5)
    for a in (45, 135, 225, 315):
        x = cx + 196 + 44 * math.cos(math.radians(a))
        y = 640 + 44 * math.sin(math.radians(a))
        circ(d, x, y, 17, CORAL)
    droplet(d, cx + 196, 716, 11)
    gull(d, 196, 896, 1.0, flip=1)
    gull(d, 806, 912, 0.85, flip=-1)
    towel_and_bucket(d, 96, 760)
    umbrella(d, 856, 700, 150, tilt=0.12, cols=(TEAL, CREAM))
    line(d, [(856, 700), (884, 900)], TWIG_DARK, 9)


def scene3(d):
    """Selling to seagulls: a queue of three, all paying in coins."""
    background(d, sea_y=452, sand_y=622, sun_xy=(866, 150), sun_r=92)
    hands = snowman(d, 330, 936, s=0.98, arm_l=(-1, 0.35), arm_r=(1, 0.72),
                    look=1, hat="boater", sweat=5)
    cart(d, 96, 748, w=440, canopy=True)
    cone(d, hands["r"][0] + 22, hands["r"][1] - 58, 1.0, (255, 130, 170))
    gull(d, 700, 806, 1.12, flip=-1)
    gull(d, 856, 884, 0.95, flip=-1)
    gull(d, 640, 928, 0.8, flip=-1)
    # dotted queue footprints in the sand
    for i in range(6):
        ell(d, 596 + i * 52, 966 - (i % 2) * 14, 13, 7, SAND_DARK)
    crab(d, 928, 742, 0.66)


def scene4(d):
    """The shrinking shade: one small umbrella, one very large puddle."""
    background(d, sky_top=(64, 168, 236), sky_bot=(178, 234, 250),
               sea_y=440, sand_y=612, sun_xy=(512, 150), sun_r=118)
    # heat shimmer arcs around the sun
    for r in (176, 216):
        arc(d, [512 - r, 150 - r * 0.72, 512 + r, 150 + r * 0.72],
            200, 340, (255, 190, 80), 6)
    # tiny shade ellipse he is trying to stay inside
    ell(d, 512, 930, 215, 40, (214, 178, 116))
    hands = snowman(d, 512, 928, s=1.02, arm_l=(-1, 1.0), arm_r=(1, 0.55),
                    look=1, hat="cap", sweat=9, melt=1.35)
    # umbrella held high, far too small, tilted the wrong way
    hx, hy = hands["l"]
    line(d, [(hx, hy), (hx - 66, hy - 210)], TWIG_DARK, 9)
    umbrella(d, hx - 76, hy - 216, 168, tilt=-0.22, cols=(CORAL, CREAM))
    cone(d, hands["r"][0] + 18, hands["r"][1] - 62, 1.0, (160, 200, 255))
    cart(d, 700, 742, w=292, canopy=False)
    gull(d, 168, 884, 0.95, flip=1)
    towel_and_bucket(d, 70, 724)


def scene5(d):
    """Champion: the whole gag at a glance.

    Big brave snowman centre-left behind his striped cart, serving a tall
    cone down to an eager seagull customer (coin up), a crab next in line,
    huge smug sun, sea and sailboat behind, sweat flying and a melt puddle
    spreading under the cart while he grins like it's nothing.
    """
    background(d, sea_y=458, sand_y=630, sun_xy=(862, 152), sun_r=98)
    # beach umbrella behind, tilted, its shade nowhere near him
    line(d, [(196, 452), (150, 736)], TWIG_DARK, 10)
    umbrella(d, 206, 444, 176, tilt=-0.1, cols=(TEAL, CREAM))
    towel_and_bucket(d, 36, 776)
    # full snowman on the left, melting in the open; cart to his right
    hands = snowman(d, 336, 946, s=1.04, arm_l=(-1, 0.95), arm_r=(1, 0.86),
                    look=1, hat="boater", sweat=7)
    cart(d, 512, 730, w=452)
    # hero cone served over the cart toward the gull; second cone waved high
    line(d, [(hands["r"][0] - 70, hands["r"][1] + 58),
             (hands["r"][0] + 26, hands["r"][1] + 6)], TWIG, 13)
    cone(d, hands["r"][0] + 40, hands["r"][1] - 58, 1.12, (255, 130, 170))
    cone(d, hands["l"][0] - 16, hands["l"][1] - 64, 0.92, (150, 230, 180))
    gull(d, 896, 902, 0.96, flip=-1)
    crab(d, 736, 978, 0.78)
    # meltwater stream escaping from his puddle across the sand
    for i in range(4):
        ell(d, 520 + i * 54, 982 + (i % 2) * 10, 42 - i * 5, 12, MELT)
    droplet(d, 806, 972, 10)


SCENES = {1: scene1, 2: scene2, 3: scene3, 4: scene4, 5: scene5}


def main():
    img = Image.new("RGB", (W * S, W * S), (140, 210, 245))
    d = ImageDraw.Draw(img)
    SCENES[SCENE](d)
    img = img.resize((W, W), Image.LANCZOS)
    out = os.environ.get("OUTPUT_PATH", "/output/entry.png")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    data = img.to_png()
    assert len(data) <= 1024 * 1024, "gate: at most 1 MiB"
    with open(out, "wb") as fh:
        fh.write(data)


if __name__ == "__main__":
    main()
