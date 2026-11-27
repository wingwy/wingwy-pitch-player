# -*- coding: utf-8 -*-
"""Independent, low-rate ambient animation behind the pitch canvas grid."""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageTk

from pitch_theme import SEA_DECOR_SCALE, SKY_STARS, ocean_floor

INTERVALS = {"星空": (50., 70.), "深海": (50., 70.)}
LEVELS = 20
JELLIES = ((.20, .245, 1.00, (114, 219, 233)), (.51, .365, .85, (174, 155, 234)),
           (.812, .218, .92, (105, 223, 204)))


def _star(scale, strength, tint):
    r = max(5, round(13*scale))
    axis = np.arange(-r, r + 1, dtype=float)/scale
    x, y = axis[None, :], axis[:, None]
    rho2 = x*x+y*y
    power = .27*np.exp(-rho2/16.) + .9*np.exp(-rho2/1.5)
    power += .16*(np.exp(-np.abs(x)/3.9-(y/.6)**2) + np.exp(-np.abs(y)/3.-(x/.6)**2))
    pic = np.empty((2*r+1, 2*r+1, 4), dtype=np.uint8)
    pic[..., :3] = np.clip(53 + 202*np.asarray(tint), 0, 255)
    pic[..., 3] = np.clip(strength*power, 0, 255)
    return Image.fromarray(pic)


def _jelly(scale, tint):
    """Translucent bell, scalloped rim and tapered blue/violet filaments."""
    k = 3 * scale
    w, h = 82, 87
    dims = round(w*k), round(h*k)
    ink = Image.new("RGBA", dims)
    emission = Image.new("L", dims)
    p, light = ImageDraw.Draw(ink), ImageDraw.Draw(emission)

    def coords(points):
        return [(round(x*k), round(y*k)) for x, y in points]

    def line(points, rgba, width):
        p.line(coords(points), fill=rgba, width=max(1, round(width*k)), joint="curve")

    t = np.linspace(0, 1, 37)
    for j, (u, length, wiggle) in enumerate(((-18, 28, 5.), (-12, 35, 6.2), (-6, 29, 4.4), (1, 37, 5.8),
                                            (7, 32, 5.), (13, 29, 4.), (18, 23, 3.9))):
        xs = 41 + u + t*(u*.20 + (6 if j % 2 else 1)) + wiggle*np.sin((t*(1.3+j*.045)+j*.13)*math.tau)*t
        ys = 34.5 + length*t
        path = list(zip(xs, ys))
        for start, stop, alpha, stroke in ((0, 14, 115, 1.05), (13, 25, 79, .77), (24, 37, 38, .57)):
            line(path[start:stop], (*tint, alpha), stroke)

    ang = np.linspace(math.pi, math.tau, 63)
    dome = list(zip(41 + 26*np.cos(ang), 31 + 19*np.sin(ang) + 1.2*np.cos(ang)))
    u = np.linspace(-1., 1., 45)
    rim = list(zip(41+26*u, 31 + 7*(1-u*u) + 1.65*np.cos(4.5*math.pi*u)+1.2*u))
    p.polygon(coords([*dome, *reversed(rim)]), fill=(*tint, 39))
    for r, alpha in ((.80, 61), (.60, 81), (.40, 96)):
        arch = [(41+(x-41)*r, 33+(y-33)*r) for x, y in dome]
        line(arch[7:56], (*tint, alpha), 1.1)
    line(dome[2:-2], (*tint, 188), 1.3)
    line(dome[8:29], (195, 247, 253, 191), .7)
    line(rim, (*tint, 179), 1.2)
    line([(x, y+2.4) for x,y in rim[4:-4]], (*tint, 66), .8)
    light.line(coords(dome), fill=145, width=max(1, round(4*k)), joint="curve")
    light.line(coords(rim), fill=140, width=max(1, round(4*k)), joint="curve")
    halo = Image.new("RGBA", dims, tint)
    halo.putalpha(emission.filter(ImageFilter.GaussianBlur(3.3*k)))
    return Image.alpha_composite(halo, ink).resize((round(w*scale), round(h*scale)), Image.Resampling.LANCZOS)


def _meteor(scale, angle, length):
    """A tapered, transparent plume pointing back up-right. Origin is the head."""
    c, s = math.cos(angle), math.sin(angle)
    pad = 13
    x0, y0 = -math.ceil(pad*scale), -math.ceil((s*length+pad)*scale)
    x = np.arange(x0, math.ceil((c*length+pad)*scale)+1)[None, :]/scale
    y = np.arange(y0, math.ceil(pad*scale)+1)[:, None]/scale
    u, v = c*x-s*y, s*x+c*y
    fade = np.maximum(0., 1-u/length) * (u >= 0.)
    breadth = .45 + 2.05*fade
    plume = fade**1.65*(.61*np.exp(-.5*(v/breadth)**2) + .17*np.exp(-.5*(v/(2.9*breadth))**2))
    r2 = x*x+y*y
    light = .44 * np.exp(-r2/28) + .55*np.exp(-r2/7.)
    white = np.clip(.70*np.exp(-.5*(v/.88)**2)*fade**2 + .89*np.exp(-r2/8.7), 0., 1.)
    rgb = np.array([124, 166, 245]) + white[..., None]*np.array([126, 85, 10])
    return Image.fromarray(np.dstack((rgb, 255*np.minimum(1., plume+light))).astype(np.uint8)), (x0, y0)


def _bubble(scale, radius):
    extent = math.ceil((radius + 6)*scale)
    xs = np.arange(-extent, extent+1, dtype=np.float32)/scale
    x, y = xs[None, :], xs[:, None]
    r, theta = np.hypot(x, y), np.arctan2(y, x)
    gleam = np.maximum(0, np.cos(theta + 2.12))**6
    opposite = np.maximum(0, np.cos(theta - .70))**5
    rim = np.exp(-.5*((r-radius)/.65)**2)
    tint = .15*np.exp(-((r-radius)/2.3)**2) + rim*(.22+.43*gleam+.17*opposite)
    glint = .45*np.exp(-((x+.45*radius)**2 + (y+.60*radius)**2)/1.6)
    pic = np.empty((2*extent+1, 2*extent+1, 4), dtype=np.uint8)
    pic[..., :3] = np.array([104, 211, 240]) + glint[..., None]*np.array([150, 44, 15])
    pic[..., 3] = 255*np.minimum(1., tint+glint)
    return Image.fromarray(pic), (-extent, -extent)


@dataclass
class _Lamp:
    item: int
    position: tuple[float, float]
    frames: tuple
    period: float
    phase: float
    level: int = -1


@dataclass
class _Flight:
    kind: str
    item: int
    sprite: ImageTk.PhotoImage  # keep the Tk image alive for the whole pass
    offset: tuple[int, int]
    born: float
    lifetime: float
    start: tuple[float, float]
    vector: tuple[float, float]
    sway: float = 0.

    def point(self, progress):
        p = progress if self.kind == "meteor" else .71*progress + .29*progress**1.55
        return (self.start[0]+p*self.vector[0]+self.sway*math.sin(1.7*math.tau*progress),
                self.start[1]+p*self.vector[1])


class AmbientScene:
    """Breathing uses wall time; fleeting events use accumulated rendered audio time."""
    def __init__(self, canvas, *, clock=time.monotonic, rng=None):
        self.canvas = canvas
        self.clock = clock
        self.playback = lambda: (False, 0.)
        self.rng = random.Random() if rng is None else rng
        self.theme, self.size = None, None
        self._timer = None
        self.epoch = clock()
        self.next_at = None
        self.lamps = []
        self.flight = None
        self._frames = {}
        canvas.bind("<Map>", self._wake, add="+")
        canvas.bind("<Unmap>", self._sleep, add="+")
        canvas.bind("<Destroy>", self._destroy, add="+")

    def set_playback(self, read_position):
        """Assign a reader returning (is_playing, accumulated played seconds), not song position."""
        self.playback = read_position

    def transport_changed(self):
        if not self.playback()[0]:
            self._clear_flight()
        elif self.theme in INTERVALS and self.canvas.winfo_ismapped():
            self.step(self.clock())

    def _photo(self, image):
        return ImageTk.PhotoImage(image, master=self.canvas)

    def _brightness_frames(self, image, low):
        a = image.getchannel("A")
        frames = []
        for i in range(LEVELS):
            strength = low + (1-low)*i/(LEVELS-1)
            image.putalpha(a.point([round(p*strength) for p in range(256)]))
            frames.append(self._photo(image))
        return tuple(frames)

    def layout(self, theme, width, height, scale):
        old_size = self.size
        size = (width, height, scale)
        if theme != self.theme or (old_size and scale != old_size[2]):
            self._sleep()
            self.canvas.delete("ambient")
            self.lamps.clear()
            self._frames.clear()
            self.theme = theme
        if theme not in INTERVALS:
            self.size = None
            return
        self.size = size
        now = self.clock()
        if not self.lamps:
            self._make_lamps(theme, scale)
        if size != old_size:
            self._clear_flight()
            for lamp in self.lamps:
                u, v = lamp.position
                self.canvas.coords(lamp.item, width*u, height*v)
        # New items must be below every grid line but above the raster background.
        self.canvas.tag_lower("ambient")
        self.canvas.tag_lower("backdrop")
        if self.canvas.winfo_ismapped():
            self.step(now)
            self._schedule()

    def _make_lamps(self, theme, scale):
        if theme == "星空":
            specs = [(u, v, self._brightness_frames(_star(scale, a, tint), .26), "star")
                     for u, v, a, tint in SKY_STARS]
        else:
            specs = [(u, v, self._brightness_frames(_jelly(scale*mult*SEA_DECOR_SCALE, tint), .40), "jelly")
                     for u, v, mult, tint in JELLIES]
        w, h, _ = self.size
        for i, (u, v, frames, name) in enumerate(specs):
            item = self.canvas.create_image(w*u, h*v, image=frames[0], tags=("ambient", f"ambient-{name}"))
            self.lamps.append(_Lamp(item, (u, v), frames, (5.2, 6.7, 4.7, 7.4)[i], .72 + i*1.77))

    def _schedule(self):
        if self._timer is None and self.theme in INTERVALS and self.canvas.winfo_ismapped():
            delay = 33 if self.flight else 90
            self._timer = self.canvas.after(delay, self._tick)

    def _tick(self):
        self._timer = None
        if self.canvas.winfo_ismapped() and self.theme in INTERVALS:
            self.step(self.clock())
            self._schedule()

    def _wake(self, _event=None):
        if self.theme in INTERVALS:
            self.step(self.clock())
            self._schedule()

    def _cancel_timer(self):
        if self._timer is not None:
            self.canvas.after_cancel(self._timer)
            self._timer = None

    def _sleep(self, _event=None):
        self._cancel_timer()
        self._clear_flight()

    def _destroy(self, _event=None):
        self._cancel_timer()
        # Tk 已回收画布图元，此时不能再发 canvas delete。
        self.flight = None
        self.lamps.clear()
        self._frames.clear()

    def _clear_flight(self):
        if self.flight is not None:
            self.canvas.delete(self.flight.item)
            self.flight = None

    def _spawn(self, now):
        w, h, scale = self.size
        if self.theme == "星空":
            kind = "meteor"
            a = math.radians(self.rng.uniform(20, 30))
            c, s = math.cos(a), math.sin(a)
            length = min(self.rng.uniform(106, 146), w/scale*.29)
            image, offset = _meteor(scale, a, length)
            x, y = w + 13*scale, h*self.rng.uniform(.035, .155)
            distance = min((x + (length*c+14)*scale)/c, (h-y+(length*s+14)*scale)/s)
            vector, life, sway = (-distance*c, distance*s), self.rng.uniform(1.78, 2.48), 0.
        else:
            kind = "bubble"
            u = self.rng.uniform(.14, .86)
            radius = self.rng.randint(7, 11)
            if radius not in self._frames:
                image, offset = _bubble(scale, radius)
                self._frames[radius] = (self._photo(image), offset)
            x, y = u*w, min(h, float(ocean_floor(u))*h + 4*scale)
            photo, offset = self._frames[radius]
            vector, life, sway = (0., -y+offset[1]-1), self.rng.uniform(3.65, 4.85), self.rng.uniform(6., 13.)*scale
        if kind == "meteor":
            photo = self._photo(image)
        item = self.canvas.create_image(x+offset[0], y+offset[1], image=photo, anchor="nw",
                                        tags=("ambient", f"ambient-{kind}"))
        self.canvas.tag_lower(item, self.lamps[0].item)
        self.flight = _Flight(kind, item, photo, offset, now, life, (x, y), vector, sway)

    def step(self, now):
        if self.theme not in INTERVALS:
            return
        for lamp in self.lamps:
            wave = .5 + .5*math.sin(math.tau*((now-self.epoch)/lamp.period) + lamp.phase)
            level = round((LEVELS-1)*wave)
            if level != lamp.level:
                self.canvas.itemconfigure(lamp.item, image=lamp.frames[level])
                lamp.level = level
        playing, elapsed = self.playback()
        if not playing:
            self._clear_flight()
            return
        if self.next_at is None:
            self.next_at = elapsed + self.rng.uniform(*INTERVALS[self.theme])
        elif elapsed >= self.next_at:
            self._clear_flight()
            self._spawn(elapsed)
            self.next_at = elapsed + self.rng.uniform(*INTERVALS[self.theme])
        if self.flight is not None:
            motion = self.flight
            progress = max(0., (elapsed-motion.born)/motion.lifetime)
            if progress >= 1.:
                self._clear_flight()
            else:
                x, y = motion.point(progress)
                self.canvas.coords(motion.item, x+motion.offset[0], y+motion.offset[1])
