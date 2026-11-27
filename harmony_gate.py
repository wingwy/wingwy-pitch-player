# -*- coding: utf-8 -*-
"""和声曲线的可逆显示门限，不改原始音高、播放音量或导出的音轨。"""
from __future__ import annotations

import numpy as np

WINDOW_SEC = 0.070
FRAME_SEC = 0.010
FLOOR_DBFS = -50.0
LEVEL_CHOICES = ("不过滤", "-24 dB", "-21 dB", "-18 dB", "-15 dB", "-12 dB")
DEFAULT_LEVEL = "-18 dB"


def frame_db(audio, sr, frame_count):
    """每帧为居中 70 ms 的立体声 RMS（dBFS）；静音记为 -120 dBFS。"""
    power = np.square(audio, dtype=np.float64).mean(axis=1)
    integrated = np.r_[0.0, np.cumsum(power)]
    center = np.rint(np.arange(frame_count) * FRAME_SEC * sr).astype(int)
    half = max(1, round(WINDOW_SEC * sr / 2))
    left = np.clip(center - half, 0, len(power))
    right = np.clip(center + half, 0, len(power))
    mean = (integrated[right] - integrated[left]) / np.maximum(1, right - left)
    return (10 * np.log10(np.maximum(mean, 1e-12))).astype(np.float32)


def filter_harmony(midi, lead_db, harmony_db, setting):
    if setting == "不过滤":
        return midi.copy()
    ratio = float(setting.removesuffix(" dB"))
    # Keep this a level gate. Both curves use the same adjustable duration
    # filter downstream rather than silently enforcing an 80 ms harmony floor.
    keep = (np.isfinite(midi) & (harmony_db >= FLOOR_DBFS) & (harmony_db - lead_db >= ratio))
    return np.where(keep, midi, np.nan)
