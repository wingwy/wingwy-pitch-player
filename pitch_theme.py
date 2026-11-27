# -*- coding: utf-8 -*-
"""音高主题、静态背景和可复用的发光贴图。"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from io import BytesIO
from math import cos, sin

import numpy as np


@dataclass(frozen=True)
class Ink:
    line: str
    preview: str
    trail: tuple[str, str, str]
    tip: str


@dataclass(frozen=True)
class Palette:
    bg: str
    border: str
    grid: str
    minor: str
    octave: str
    text: str
    title: str
    head: str
    melody: Ink
    harmony: Ink


_BLUE = Ink("#69e1fc", "#476a86", ("#69e1fc", "#80e7ff", "#b3faff"), "#efffff")
_RED = Ink("#ff5558", "#9b474d", ("#ff5558", "#ff7469", "#ffab8b"), "#fff1dc")
_DARK = Palette("#0a172b", "#304561", "#263c55", "#1b2e47", "#3c536b", "#9cb0cb", "#e5efff",
                "#e6b473", _BLUE, _RED)
PALETTES = {
    "星空": _DARK,
    "深海": Palette("#061c2d", "#234353", "#1f4353", "#173544", "#335865", "#a0bcc9", "#e7fbff",
                    "#ecd094", _BLUE, _RED),
    "浅色": Palette(
        "#f6f9ff", "#bac9de", "#dce5f2", "#e8eff8", "#b2c6dd", "#506681", "#17304f", "#a16a22",
        Ink("#1e68cc", "#9eb9d9", ("#1e68cc", "#3999e5", "#61c6f7"), "#f2fcff"),
        Ink("#c71927", "#cc8c8c", ("#c71927", "#dd3f34", "#f57761"), "#fff2e4"),
    ),
}


SKY_STARS = ((0.16, 0.24, 188, (0.60, 0.83, 1.0)), (0.43, 0.13, 148, (0.74, 0.78, 1.0)),
             (0.76, 0.25, 177, (0.72, 0.87, 1.0)), (0.88, 0.71, 137, (0.87, 0.78, 1.0)))


def sky_ppm(width: int, height: int, scale: float, *, accents=True):
    """柔和星云、微星以及少量带十字光芒的星；返回 Tk 可直接读取的原生 PPM。"""
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    rgb = np.empty((height, width, 3), dtype=np.float32)
    rgb[:] = (6, 12, 27)
    rgb += (1 - y[..., None]) * np.array([4, 9, 17], dtype=np.float32)
    for cx, cy, rx, ry, tint in (
        (0.12, 0.18, 0.45, 0.60, (3, 15, 30)),
        (0.78, 0.17, 0.36, 0.49, (14, 11, 34)),
        (0.61, 0.97, 0.55, 0.40, (0, 9, 19)),
    ):
        haze = np.exp(-((x - cx) / rx) ** 2 - ((y - cy) / ry) ** 2)
        rgb += haze[..., None] * np.asarray(tint, dtype=np.float32)

    def star(u, v, strength, radius, tint, sparkle=False):
        cx, cy = u * (width - 1), v * (height - 1)
        r = max(1, int(radius * scale * 4 + 1))
        a, b = max(0, int(cx) - r), min(width, int(cx) + r + 1)
        c, d = max(0, int(cy) - r), min(height, int(cy) + r + 1)
        dx, dy = (np.arange(a, b) - cx)[None, :] / scale, (np.arange(c, d) - cy)[:, None] / scale
        ds = dx**2 + dy**2
        power = np.exp(-0.5 * ds / radius**2)
        if sparkle:
            power = 0.28 * power + 0.88 * np.exp(-ds / 1.45)
            power += 0.14 * (np.exp(-abs(dx) / 3.1 - (dy / 0.55) ** 2)
                             + np.exp(-abs(dy) / 3.1 - (dx / 0.55) ** 2))
        rgb[c:d, a:b] += (power * strength)[..., None] * tint

    rand = np.random.default_rng(817)
    n = min(64, max(14, round(width * height / (scale**2 * 13500))))
    for u, v, amp, r in rand.uniform(size=(n, 4)):
        star(0.055 + 0.89 * u, 0.10 + 0.83 * v, 13 + amp * 37, 0.50 + r * 0.40, (0.65, 0.80, 1.0))
    if accents:
        for u, v, brightness, tint in SKY_STARS:
            star(u, v, brightness, 2.5, tint, sparkle=True)
    return f"P6\n{width} {height}\n255\n".encode("ascii") + np.clip(rgb, 0, 255).astype(np.uint8).tobytes()


def ocean_floor(u):
    return .894 + .018 * np.sin(7.1 * u + .2) + .007 * np.sin(23 * u + 1.8) + .003 * np.sin(49 * u)


SEA_DECOR_SCALE = .20


def _seashell(scale, opened):
    """Scallop silhouette in perspective. The open one has a pearlescent interior."""
    from PIL import Image, ImageDraw, ImageFilter

    k = 3 * scale
    w, h = 114, 72
    dims = (round(w*k), round(h*k))
    shadow = Image.new("L", dims)
    shape = Image.new("RGBA", dims)
    p = ImageDraw.Draw(shape)

    def box(*args):
        return tuple(round(v*k) for v in args)

    def poly(points):
        return [(round(x*k), round(y*k)) for x, y in points]

    def line(points, color, wide=1.):
        p.line(poly(points), fill=color, width=max(1, round(wide*k)), joint="curve")

    ImageDraw.Draw(shadow).ellipse(box(9, 57, 108, 70), fill=152)
    base = Image.new("RGBA", dims, (0, 6, 20))
    base.putalpha(shadow.filter(ImageFilter.GaussianBlur(2.5*k)))
    cx, cy = 57., 48. if opened else 55.
    ang = np.linspace(np.pi, 2*np.pi, 181)
    fuzz = 1 + .059 * np.cos(20*ang)
    def rim(a, depth):
        return (cx + 44*cos(a)*depth + (3 if opened else -3)*sin(a),
                cy + (34 if opened else 19)*sin(a)*depth + 3*cos(a))
    arc = [rim(a, d) for a, d in zip(ang, fuzz)]
    hinge = (57, 57 if opened else 64)
    p.polygon(poly([hinge, *arc]), fill=(62, 64, 87, 247) if opened else (65, 77, 83, 247))
    # Narrow colored strips follow the shell's scallops, not a uniformly filled fan.
    for step, rgb in ((.81, (73, 77, 99)), (.62, (82, 88, 108)), (.45, (91, 97, 114)), (.28, (103, 109, 126))):
        inner = [(hinge[0]+(x-hinge[0])*step, hinge[1]+(y-hinge[1])*step) for x, y in arc]
        p.polygon(poly([hinge, *inner]), fill=(*rgb, 240))
    line(arc, (151, 159, 187, 190) if opened else (137, 165, 171, 205), 1.1)
    for i in range(11):
        a = np.pi + (i + .5)*np.pi/11
        x, y = rim(a, .95)
        sx, sy = hinge
        t = np.linspace(.12, 1., 16)
        rib = list(zip(sx+(x-sx)*t + 3*np.sin(t*np.pi), sy+(y-sy)*t))
        line([(u+.9, v+.4) for u, v in rib], (39, 48, 67, 180), 1.4)
        line(rib, (142, 153+2*(i % 3), 179, 145), .8)

    if opened:
        p.ellipse(box(14, 41, 101, 65), fill=(64, 63, 87, 255), outline=(134, 153, 178, 220), width=max(1, round(k)))
        p.ellipse(box(20, 42, 96, 58), fill=(39, 53, 74, 255), outline=(100, 130, 153, 170), width=max(1, round(k)))
        p.arc(box(14, 42, 101, 65), 8, 174, fill=(153, 167, 187, 232), width=max(1, round(1.3*k)))
        line([(29, 54), (41, 57), (53, 58), (62, 58), (78, 55)], (137, 155, 179, 150), 1)
    else:
        p.arc(box(11, 43, 103, 64), 4, 179, fill=(147, 174, 178, 210), width=max(1, round(1.4*k)))
        p.arc(box(18, 49, 96, 66), 7, 175, fill=(50, 63, 77, 240), width=max(1, round(k)))
    base = Image.alpha_composite(base, shape)
    if opened:
        pear = Image.new("L", dims)
        ImageDraw.Draw(pear).ellipse(box(48, 35, 66, 53), fill=245)
        glow = Image.new("RGBA", dims, (145, 232, 241))
        glow.putalpha(pear.filter(ImageFilter.GaussianBlur(5.0*k)))
        base = Image.alpha_composite(base, glow)
        pearl = ImageDraw.Draw(base)
        pearl.ellipse(box(50, 37, 64, 51), fill=(151, 218, 227, 255))
        pearl.ellipse(box(51, 37.5, 62.5, 49.5), fill=(207, 241, 237, 255))
        pearl.ellipse(box(53, 39, 57.5, 43.5), fill=(255, 253, 230, 255))
    return base.resize((max(1, round(w*scale)), max(1, round(h*scale))), Image.Resampling.LANCZOS)


def ocean_ppm(width: int, height: int, scale: float):
    """深水光束、沙床、两只小贝壳与两条小鱼。"""
    from PIL import Image, ImageDraw

    x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    rgb = np.empty((height, width, 3), dtype=np.float32)
    rgb[:] = (4, 15, 27)
    rgb += (1.0 - y[..., None]) ** 1.6 * np.array([5, 24, 41], dtype=np.float32)
    haze = np.exp(-((x - 0.40 - 0.20 * y) / 0.55) ** 2 - ((y - 0.20) / 0.60) ** 2)
    rgb += haze[..., None] * np.array([1, 9, 15], dtype=np.float32)
    for top, angle, width_factor, strength in ((0.19, 0.26, 0.040, 1.0), (0.31, 0.21, 0.020, .53),
                                               (0.63, 0.21, 0.055, .61)):
        shaft = np.exp(-((x - top - angle * y) / (width_factor + 0.026 * y)) ** 2) * np.exp(-4.4 * y)
        rgb += (strength * shaft)[..., None] * np.array([6, 22, 27], dtype=np.float32)

    distant = .853 + .025 * np.sin(9 * x - .5) + .011 * np.sin(20 * x + 1.0)
    below = y >= distant
    rgb[below] = rgb[below] * .80 + np.array([0, 1, 3], dtype=np.float32)
    floor = ocean_floor(x)
    below = y >= floor
    ripples = .5 + .5*np.sin(217*(y-floor)+3*np.sin(15*x) + 1.3*np.sin(38*x))
    sand = 1.5 + 3.5*ripples + 6 * np.exp(-((y-floor)/.056)**2)
    rgb[below] = rgb[below] * .75 + np.array([5, 7, 9], dtype=np.float32) + sand[below, None]
    rgb += np.exp(-((y - floor) / .005) ** 2)[..., None] * np.array([2, 5, 7], dtype=np.float32)
    base = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).convert("RGBA")
    details = Image.new("RGBA", base.size)
    pen = ImageDraw.Draw(details)
    rnd = np.random.default_rng(463)

    for u, v, dim in rnd.random((28, 3)):
        cx, cy = (.08 + .84 * u) * width, (.12 + .78 * v) * height
        r = (.34 + dim * .40) * scale
        pen.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(93, 207, 221, int(14 + 25 * dim)))
    for u, v, r in rnd.random((45, 3)):
        cx, cy = u * width, (ocean_floor(u) + .018 + .10*v) * height
        r = (.55 + 2.5*r) * scale
        pen.ellipse((cx-r, cy-r*.29, cx+r, cy+r*.29), fill=(90, 117, 125, 21+int(r/scale*9)))
    for u, v, facing, color in ((.34, .46, 1, (112, 216, 221)), (.66, .26, -1, (160, 166, 232))):
        cx, cy = u*width, v*height

        def fish_xy(points):
            return [(cx+a*facing*scale, cy+b*scale) for a, b in points]

        pen.polygon(fish_xy([(-4, 0), (-9, -3), (-8, 0), (-9, 3)]), fill=(*color, 117))
        pen.polygon(fish_xy([(-6, 0), (-2, -2.6), (3, -2.6), (6.8, -.3),
                             (4.4, 2.3), (-1.2, 2.8)]), fill=(*color, 123))
        pen.line(fish_xy([(-4, -1), (-1, -2.3), (3, -2.2), (5.4, -1)]), width=max(1, round(scale)), fill=(*color, 169))
        e = cx + facing*scale*4
        r = max(.55, .62*scale)
        pen.ellipse((e-r, cy-1.25*r, e+r, cy+.75*r), fill=(203, 244, 245, 211))
    base = Image.alpha_composite(base, details)
    shell_scale = min(scale, width/570, height/300)
    for x_pos, size, opened in ((.20, .88, True), (.81, .73, False)):
        shell = _seashell(size*shell_scale*SEA_DECOR_SCALE, opened)
        bottom = min(height-1, (ocean_floor(x_pos)+.033)*height)
        base.alpha_composite(shell, (round(x_pos*width-shell.width/2), round(bottom-shell.height)))
    ppm = BytesIO()
    base.convert("RGB").save(ppm, format="PPM")
    return ppm.getvalue()


def glow_png(size: int, color: str, tip: str):
    """透明软光晕、亮核和细光芒；只生成一次，播放时仅移动图元。"""
    from PIL import Image

    axis = np.linspace(-1, 1, size)
    x, y = axis[None, :], axis[:, None]
    r2 = x * x + y * y
    outer = .34 * np.exp(-r2 / .17)
    inner = .81 * np.exp(-r2 / .028)
    spark = .16 * (np.exp(-(x / .44)**2 - (y / .041)**2)
                   + np.exp(-(y / .27)**2 - (x / .042)**2))
    core = np.exp(-r2 / .013)

    def rgb(hex_color):
        return np.array([int(hex_color[k:k+2], 16) for k in (1, 3, 5)])

    pic = np.empty((size, size, 4), dtype=np.uint8)
    pic[:, :, :3] = rgb(color) * (1 - core[..., None]) + rgb(tip) * core[..., None]
    pic[:, :, 3] = 255 * (1 - (1 - outer) * (1 - inner) * (1 - spark) * (1 - .93 * core))
    buf = BytesIO()
    Image.fromarray(pic).save(buf, format="PNG")
    return buf.getvalue()


BACKDROPS = {"星空": partial(sky_ppm, accents=False), "深海": ocean_ppm}
