# -*- coding: utf-8 -*-
"""Ten-band playback EQ; filter states belong to the audio callback, not Tk."""
from __future__ import annotations

import math

import numpy as np

BANDS = (31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)
EQ_LIMIT = 12.0
FLAT = (0.0,) * len(BANDS)
CUSTOM = "自定义"
PRESETS = {
    "原声": FLAT,
    "人声": (-2, -2, -1, -2, -.5, 1.5, 3, 1, 1, 1),
    "低音": (4.5, 4, 2.5, .5, 0, 0, 0, 0, 0, 0),
    "明亮": (0, 0, 0, 0, 0, 0, .5, 1, 3, 3.5),
    "柔和": (1.5, 2, 1, .5, 0, 0, 0, -.5, -2, -2.5),
    "流行": (0, 1, 2.5, 2, .5, 1.5, 2, 1, 0, .5),
    "摇滚": (3, 3.5, 2.5, 0, -1.5, 0, 1.5, 3.5, 3, 2),
    "爵士": (1.5, 3, 2, 1, 0, 0, .5, 1.5, 2, 2.5),
    "古典": (2, 1, 0, 0, 0, -1, -1, 0, 1.5, 2.5),
}


def clean_gains(values):
    gains = tuple(float(v) for v in values)
    if len(gains) != len(BANDS) or not all(math.isfinite(v) for v in gains):
        raise ValueError("均衡器需要十个有限的增益值")
    return tuple(max(-EQ_LIMIT, min(EQ_LIMIT, v)) for v in gains)


def _sections(gains, sr):
    """RBJ peaking filters, approximately an octave apart; omit bands above Nyquist."""
    rows = []
    for f, gain in zip(BANDS, gains):
        if not gain or f >= .49 * sr:
            continue
        a = 10.0 ** (gain / 40.)
        w = 2 * math.pi * f / sr
        alpha = math.sin(w) / (2 * 1.35)
        b1 = -2 * math.cos(w)
        a0 = 1 + alpha / a
        rows.append(((1 + alpha * a) / a0, b1 / a0, (1 - alpha * a) / a0,
                     1., b1 / a0, (1 - alpha / a) / a0))
    return np.asarray(rows, dtype=np.float64).reshape(-1, 6)


def _response(sos, hz, sr):
    if not len(sos):
        return np.ones_like(hz, dtype=float)
    from scipy.signal import sosfreqz

    return np.abs(sosfreqz(sos, worN=np.minimum(hz, .49999 * sr), fs=sr)[1])


def transfer_db(gains, hz, sr=44100):
    """Relative EQ response (before automatic clipping headroom)."""
    return 20 * np.log10(np.maximum(1e-8, _response(_sections(gains, sr), np.asarray(hz), sr)))


class _Filter:
    def __init__(self, gains, sr, channels):
        self.sos = _sections(gains, sr)
        self.preamp = 1.
        if len(self.sos):
            from scipy.signal import sosfilt

            self.run = sosfilt
            self.zi = np.zeros((len(self.sos), 2, channels), dtype=np.float64)
            hz = np.r_[np.geomspace(max(1., sr / 50000), .499 * sr, 384),
                       [f for f in BANDS if f < .49 * sr]]
            self.preamp = 1 / max(1., float(np.max(_response(self.sos, hz, sr))))

    def process(self, audio):
        if not len(self.sos):
            return audio
        y, self.zi = self.run(self.sos, audio, axis=0, zi=self.zi)
        return (y * self.preamp).astype(np.float32, copy=False)


class LiveEQ:
    """Compile off the audio thread and crossfade parameter changes without seeking."""
    def __init__(self, gains, sr, channels):
        self.sr, self.channels = sr, channels
        self._gains = gains
        self.active = self.target = _Filter(gains, sr, channels)

    def request(self, gains):
        if gains != self._gains:
            self.target = _Filter(gains, self.sr, self.channels)
            self._gains = gains

    def process(self, audio):
        active, wanted = self.active, self.target
        if wanted is active:
            return active.process(audio)
        new = wanted.process(audio)
        n = min(len(audio), max(1, round(.018 * self.sr)))
        if n > 1:
            a = np.linspace(0., 1., n, dtype=np.float32)[:, None]
            old = active.process(audio[:n])
            new = new.copy() if new is audio else new
            new[:n] = (1 - a) * old + a * new[:n]
        self.active = wanted
        return new
