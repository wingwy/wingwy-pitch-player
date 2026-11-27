# -*- coding: utf-8 -*-
"""In-memory, tempo-preserving streaming transpose using Rubber Band 4's live C API."""
from __future__ import annotations

import ctypes as C
from functools import lru_cache


import numpy as np

from config import TOOL_DIR

LIMIT = 12


def key_label(semitones):
    return f"{semitones:+d}key" if semitones else "0key"


KEY_VALUES = tuple(key_label(n) for n in range(-LIMIT, LIMIT+1))
LIBRARY_DIR = TOOL_DIR / "rubberband"
_FLOAT_PTR = C.POINTER(C.c_float)
_BUFFER_PTR = C.POINTER(_FLOAT_PTR)


@lru_cache(maxsize=1)
def load_library():
    path = LIBRARY_DIR / "librubberband-3.dll"
    lib = C.CDLL(str(path), winmode=0x00000100 | 0x00001000)  # app DLL folder + safe Windows defaults
    for name, result, args in (
        ("new", C.c_void_p, (C.c_uint, C.c_uint, C.c_int)),
        ("delete", None, (C.c_void_p,)),
        ("set_pitch_scale", None, (C.c_void_p, C.c_double)),
        ("get_start_delay", C.c_uint, (C.c_void_p,)),
        ("get_block_size", C.c_uint, (C.c_void_p,)),
        ("shift", None, (C.c_void_p, _BUFFER_PTR, _BUFFER_PTR)),
    ):
        f = getattr(lib, "rubberband_live_"+name)
        f.restype, f.argtypes = result, args
    return lib


class AlignedShift:
    """Fixed pitch, fixed tempo. Look ahead in the loaded PCM and discard startup delay."""
    def __init__(self, audio, sr, start, steps):
        self.lib = load_library()
        self.source = audio
        channels = audio.shape[1]
        # This is the whole mix, not isolated speech: formant correction can pump
        # the level of instruments, especially at the two octave endpoints.
        opts = 0x10000000 if channels == 2 else 0  # keep stereo linked
        self.handle = self.lib.rubberband_live_new(sr, channels, opts)
        if not self.handle:
            raise RuntimeError("无法初始化 Rubber Band 移调")
        self.lib.rubberband_live_set_pitch_scale(self.handle, 2 ** (steps / 12.))
        self.block = self.lib.rubberband_live_get_block_size(self.handle)
        delay = self.lib.rubberband_live_get_start_delay(self.handle)
        self.inbuf = np.empty((channels, self.block), dtype=np.float32)
        self.outbuf = np.empty_like(self.inbuf)
        self.src_ptrs = (_FLOAT_PTR * channels)(*(row.ctypes.data_as(_FLOAT_PTR) for row in self.inbuf))
        self.dst_ptrs = (_FLOAT_PTR * channels)(*(row.ctypes.data_as(_FLOAT_PTR) for row in self.outbuf))
        self.read_at = max(0, start - round(.065*sr))
        self.cursor = self.read_at-delay
        self.index = self.block
        self._transfer(start-self.cursor)

    def __del__(self):
        handle = getattr(self, "handle", None)
        if handle:
            self.lib.rubberband_live_delete(handle)

    def _refill(self):
        data = self.source[self.read_at:self.read_at+self.block]
        n = len(data)
        self.inbuf[:, :n] = data.T
        if n < self.block:
            self.inbuf[:, n:] = 0.
        self.lib.rubberband_live_shift(self.handle, self.src_ptrs, self.dst_ptrs)
        self.read_at += self.block
        self.index = 0

    def _transfer(self, count, out=None):
        copied = 0
        while copied < count:
            if self.index == self.block:
                self._refill()
            n = min(count-copied, self.block-self.index)
            if out is not None:
                out[copied:copied+n] = self.outbuf[:, self.index:self.index+n].T
            copied += n
            self.index += n
        self.cursor += count

    def render(self, start, n):
        if start < self.cursor:
            raise RuntimeError("移调的样点顺序已改变；定位时应重新初始化播放流")
        if start > self.cursor:
            self._transfer(start-self.cursor)
        out = np.empty((n, self.source.shape[1]), dtype=np.float32)
        self._transfer(n, out)
        return out


class LivePitch:
    """Prepare aligned replacement off the callback, switch with a short crossfade."""
    def __init__(self, audio, sr, start, steps):
        self.audio, self.sr, self.steps = audio, sr, steps
        self.active = self.target = self._make(start, steps)
        self.retired = []
        self.ramp = (.5 - .5*np.cos(np.linspace(0., np.pi, max(2, round(sr*.020))))).astype(np.float32)[:, None]

    def _make(self, start, steps):
        return AlignedShift(self.audio, self.sr, start, steps) if steps else None

    def request(self, start, steps):
        if steps == self.steps:
            return
        # Called on the control thread. Publication is one Python reference assignment.
        target = self._make(start, steps)
        self.retired.clear()
        self.target = target
        self.steps = steps

    def process(self, start, dry):
        old, new = self.active, self.target
        n = len(dry)
        if old is new:
            return dry if new is None else new.render(start, n)
        length = min(n, len(self.ramp))
        mix = self.ramp if length == len(self.ramp) else np.linspace(0., 1., length, dtype=np.float32)[:, None]
        first = dry[:length] if old is None else old.render(start, length)
        result = dry.copy() if new is None else new.render(start, n)
        result[:length] = first*(1-mix) + result[:length]*mix
        if old is not None:
            self.retired.append(old)
        self.active = new
        return result
