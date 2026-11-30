# -*- coding: utf-8 -*-
"""Conservative, read-only evidence of a copied source at a harmony pitch."""
from __future__ import annotations

from contextlib import ExitStack

import numpy as np
import soundfile as sf

from pitch_file import FRAME_SEC
from pitch_separation import SEP_SR

ROLES = ("harmony", "instrumental", "lead")
_FFT = 4096
_TILE = 192
_HARMONICS = np.arange(1, 9)
_OFFSETS = np.arange(-5, 6)
_HALF = 10             # local comparison on either side, never across a rest
_MIN_CONTEXT = 14
_MIN_RUN = 14          # 140 ms of sustained evidence; never dilate a suspect segment
_WINDOW = np.hanning(_FFT).astype(np.float32)
_WINDOW /= _WINDOW.sum()


def _spectrum(wav, centers):
    first = int(centers[0]) - _FFT // 2
    last = int(centers[-1]) - _FFT // 2 + _FFT
    start, stop = max(0, first), min(wav.frames, last)
    audio = np.zeros((last - first, wav.channels), dtype=np.float32)
    if stop > start:
        wav.seek(start)
        audio[start - first:stop - first] = wav.read(stop - start, dtype="float32", always_2d=True)
    frames = np.lib.stride_tricks.sliding_window_view(audio, _FFT, axis=0)[centers - centers[0]]
    return np.fft.rfft(frames * _WINDOW, axis=-1)


def _limits(rows, midi):
    """Bound a comparison window to one continuous candidate, including in short tiles."""
    idx = np.arange(rows.size)
    cut = np.r_[0, np.flatnonzero((np.diff(rows) > 1) | (np.abs(np.diff(midi)) > 1.5)) + 1, rows.size]
    run = np.repeat(np.arange(cut.size - 1), np.diff(cut))
    return np.maximum(cut[run], idx - _HALF), np.minimum(cut[run + 1], idx + _HALF + 1)


def _sum_window(data, a, b):
    integral = np.concatenate((np.zeros_like(data[:1], dtype=np.float64), np.cumsum(data, axis=0, dtype=np.float64)))
    return integral[b] - integral[a]


def _matched(h, power_h, bands, ref, a, b):
    # A single positive gain must explain the *complex* spectrum across several
    # partials, both channels and the local time window. Matching nominal pitch,
    # matching beat or having a similar amplitude envelope alone won't suffice.
    power_ref = np.sum((ref.real**2 + ref.imag**2) * bands, axis=(1, 3))
    dot = np.sum((h.real * ref.real + h.imag * ref.imag) * bands, axis=(1, 3))
    hp = power_h.sum(axis=1)
    rp, cross = power_ref.sum(axis=1), dot.sum(axis=1)
    hsum = _sum_window(power_h, a, b)
    rsum = _sum_window(power_ref, a, b)
    csum = _sum_window(dot, a, b)
    htot, rtot, ctot = hsum.sum(axis=1), rsum.sum(axis=1), csum.sum(axis=1)
    # Require a much stronger reference and support from multiple distinct
    # harmonics. If an independent voice contributes appreciably, keep it.
    active = hsum >= 0.02 * htot[:, None]
    shared = active & (csum > 0.90 * np.sqrt(hsum * rsum)) & (rsum >= 2.0 * hsum)
    return ((b - a >= _MIN_CONTEXT) & (hp >= 1e-7) & (rp >= 2.0 * hp)
            & (cross > 0.88 * np.sqrt(hp * rp)) & (rtot >= 4.0 * htot)
            & (ctot > 0.96 * np.sqrt(htot * rtot)) & (shared.sum(axis=1) >= 3)
            & ((hsum * shared).sum(axis=1) >= 0.88 * htot))


def suspect_frames(paths, midi, cancelled=lambda: False):
    """Return a 10 ms boolean paint mask for aligned separator WAVs (or None if cancelled).

    This is evidence of clear leakage, not a singing-voice classifier. In particular
    an isolated synth, uncertain pitches, and weak/short matches are left alone.
    No samples, pitch arrays, caches, or caller-owned inputs are changed.
    """
    midi = np.asarray(midi, dtype=np.float64)
    if midi.ndim != 1:
        raise ValueError("和声音高不是一维序列。")
    mask = np.zeros(midi.size, dtype=bool)
    if cancelled():
        return None
    if not midi.size:
        return mask
    with ExitStack() as stack:
        files = [stack.enter_context(sf.SoundFile(paths[role])) for role in ROLES]
        samples = files[0].frames
        if (any(f.frames != samples or f.samplerate != SEP_SR or f.channels != 2 for f in files)
                or abs(round(samples / SEP_SR / FRAME_SEC) - midi.size) > 1):
            raise ValueError("分轨与和声音高的长度、采样率或声道不对齐。")
        for first in range(0, midi.size, _TILE):
            if cancelled():
                return None
            last = min(midi.size, first + _TILE)
            x0, x1 = max(0, first - _HALF), min(midi.size, last + _HALF)
            voiced = midi[x0:x1]
            rows = np.flatnonzero(np.isfinite(voiced) & (voiced >= 24) & (voiced <= 108)) + x0
            if rows.size < _MIN_CONTEXT:
                continue
            notes = midi[rows]
            a, b = _limits(rows, notes)
            # Only frequencies near the candidate's harmonics can contribute.
            # Keep the bands narrow and non-overlapping even on low notes.
            base = (440.0 * np.exp2((notes - 69.0) / 12.0)) * (_FFT / SEP_SR)
            expected = base[:, None] * _HARMONICS
            width = np.minimum(base[:, None] * 0.40, np.maximum(1.6, expected * 0.013))
            bins = np.rint(expected).astype(int)[..., None] + _OFFSETS
            use = (np.abs(bins - expected[..., None]) <= width[..., None]) & (bins > 0) & (bins <= _FFT // 2)
            bands = use[:, None, :, :]
            bins = np.clip(bins, 0, _FFT // 2)
            centers = np.rint(rows * (FRAME_SEC * SEP_SR)).astype(int)
            take = np.arange(rows.size)[:, None, None, None]
            channels = np.arange(2)[None, :, None, None]

            def partials(wav):
                return _spectrum(wav, centers)[take, channels, bins[:, None, :, :]]

            h = partials(files[0])
            power_h = np.sum((h.real**2 + h.imag**2) * bands, axis=(1, 3))
            match = _matched(h, power_h, bands, partials(files[1]), a, b)
            if cancelled():
                return None
            match |= _matched(h, power_h, bands, partials(files[2]), a, b)
            mask[rows[match & (rows >= first) & (rows < last)]] = True
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a < _MIN_RUN:
            mask[a:b] = False
    return None if cancelled() else mask
