# -*- coding: utf-8 -*-
"""sounddevice 播放、试听移调、均衡器和原曲时间轴。"""
from __future__ import annotations

import threading

import numpy as np
from audio_eq import FLAT, LiveEQ, clean_gains
from pitch_shift import LIMIT, LivePitch, load_library

try:
    import sounddevice as sd
except Exception:          # 没有声卡/驱动时仍允许启动界面
    sd = None


class AudioPlayer:
    def __init__(self):
        self.data = None
        self._original = None
        self.sr = 44100
        self.duration = 0.0
        self.playing = False
        self.ok = False
        self.load_error = ""
        self.volume = 0.8
        self.eq_enabled = False
        self.eq_gains = FLAT
        self.transpose = 0
        self.listened_seconds = 0.0
        self._stream = None
        self._cursor = 0
        self._pos0 = 0.0
        self._chain = None
        self._pitch = None
        self._lock = threading.Lock()

    # -- 载入 -------------------------------------------------------------
    def unload(self):
        self.stop()
        self.data = self._original = None
        self.duration = 0.0
        self.ok = False
        self.load_error = ""

    def load(self, path) -> bool:
        self.load_error = ""
        try:
            from audio_decode import readable_path
            import soundfile as sf
            data, sr = sf.read(readable_path(path), dtype="float32", always_2d=True)
            self.data = np.ascontiguousarray(data, dtype=np.float32)
            self.sr = int(sr)
            self._original = self.data, self.sr
            self.duration = len(data) / float(sr)
            self.ok = self.duration > 0
            if not self.ok:
                self.load_error = "音频没有可播放的采样。"
            self._pos0 = 0.0
            return self.ok
        except Exception as exc:
            self.ok = False
            self.load_error = str(exc) or type(exc).__name__
            self.data = None
            self._original = None
            self.duration = 0.0
            return False

    def switch_source(self, path=None):
        """切至对齐的分轨（或原曲），保留时间位置及播放 / 暂停状态。"""
        if not self.ok or self._original is None:
            return False
        if path is None:
            samples, rate = self._original
        else:
            import soundfile as sf
            try:
                samples, rate = sf.read(path, dtype="float32", always_2d=True)
            except (RuntimeError, OSError, ValueError):
                return False
        duration = len(samples) / rate
        if not len(samples) or abs(duration - self.duration) > 0.02:
            return False
        was_playing, pos = self.playing, self.position()
        old = self.data, self.sr, self.duration
        self.pause()
        self.data, self.sr, self.duration = samples, rate, duration
        self._pos0 = min(pos, duration)
        if was_playing and not self.play(self._pos0):
            self.data, self.sr, self.duration = old
            self._pos0 = pos
            self.play(pos)
            return False
        return True

    # -- 播放控制 ---------------------------------------------------------
    def _close_stream(self):
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        self._chain = None
        self._pitch = None

    def play(self, offset=0.0) -> bool:
        if not self.ok or self.data is None:
            return False
        if sd is None:
            return False
        offset = max(0.0, min(float(offset), max(0.0, self.duration - 0.02)))
        start = int(offset * self.sr)
        if start >= len(self.data):
            return False
        with self._lock:
            self._close_stream()
            self._cursor = start
            channels = self.data.shape[1] if self.data.ndim > 1 else 1
            try:
                self._chain = LiveEQ(self.eq_gains if self.eq_enabled else FLAT, self.sr, channels)
                self._pitch = LivePitch(self.data, self.sr, start, self.transpose)
                self._stream = sd.OutputStream(
                    samplerate=self.sr, channels=channels, dtype="float32",
                    blocksize=1024, callback=self._callback)
                self._stream.start()
            except Exception:
                self._close_stream()
                self.playing = False
                return False
        self.playing = True
        return True

    def _callback(self, outdata, frames, _time_info, _status):
        if self._cursor >= len(self.data):
            outdata.fill(0.0)
            raise sd.CallbackStop
        n = min(frames, len(self.data) - self._cursor)
        chunk = self.data[self._cursor:self._cursor + n]
        if self._pitch is not None:
            chunk = self._pitch.process(self._cursor, chunk)
        chain = self._chain
        if chain is not None:
            chunk = chain.process(chunk)
        outdata[:n] = chunk * self.volume
        np.clip(outdata[:n], -1., 1., out=outdata[:n])
        if n < frames:
            outdata[n:] = 0.0
        self._cursor += n
        self.listened_seconds += n / self.sr

    def pause(self):
        if not self.playing:
            return
        self._pos0 = self.position()
        with self._lock:
            self._close_stream()
        self.playing = False

    def stop(self):
        with self._lock:
            self._close_stream()
        self.playing = False
        self._pos0 = 0.0

    def seek_to(self, t) -> bool:
        t = max(0.0, min(float(t), self.duration))
        if self.playing:
            return self.play(t)
        self._pos0 = t
        return True

    def position(self) -> float:
        if self.playing:
            return min(self.duration, self._cursor / float(self.sr))
        return self._pos0

    # -- 音量与音效 -------------------------------------------------------
    def set_volume(self, value):
        self.volume = max(0.0, min(1.0, float(value)))

    def set_transpose(self, semitones):
        """Apply a pitch-only change to the current stream. 0 bypasses the pitch processor."""
        steps = max(-LIMIT, min(LIMIT, int(semitones)))
        if steps:
            load_library()
        if self._pitch is not None:
            self._pitch.request(self._cursor, steps)
        self.transpose = steps

    def set_equalizer(self, enabled, gains):
        self.eq_enabled, self.eq_gains = bool(enabled), clean_gains(gains)
        if self._chain is not None:
            self._chain.request(self.eq_gains if self.eq_enabled else FLAT)
