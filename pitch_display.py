# -*- coding: utf-8 -*-
"""F0 的显示层：抗短毛刺、保留换音边界、不填音高空白。"""
from __future__ import annotations

import numpy as np

STYLES = ("原始", "平滑", "趋势")
# 时间尺度（秒）、表达细节混合量。先看连续音高证据，再决定哪里是换音。
STYLE_PARAMS = {"平滑": (0.13, 0.023, 0.60), "趋势": (0.19, 0.045, 0.16)}
JUMP_ST = 0.85
MIN_FRAGMENT_SEC = 0.060


def _odd_window(seconds, step):
    return max(3, 2 * int(seconds / (2 * step)) + 1)


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def contour(midi, style, frame_sec=0.01, *, max_support_sec=None):
    """用持续证据提炼音符中心、保留滑音/短音；不改 F0、时间坐标或无声掩码。"""
    raw = np.asarray(midi, dtype=float)
    if style not in STYLE_PARAMS or raw.size < 3:
        return raw
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter, minimum_filter1d

    display = raw.copy()
    step = max(0.001, frame_sec)
    window, width, detail = STYLE_PARAMS[style]
    if max_support_sec is not None:
        window = min(window, max_support_sec)
    support_window = _odd_window(window, step)
    stable_window = _odd_window(0.11, step)
    min_stable = max(3, round(0.08 / step))
    taper = max(1, round(0.04 / step))

    for start, end in _runs(np.isfinite(raw)):
        section = raw[start:end]
        if len(section) < 3:
            continue
        # 一次跨半音/八度的异常不足以立刻换音；新音持续才会移动参考中心。
        reference = median_filter(section, size=support_window, mode="nearest")
        clean = np.where(np.abs(section - reference) <= 0.65, section, reference)
        cut = np.r_[0, np.flatnonzero(np.abs(np.diff(reference)) >= JUMP_ST) + 1, len(section)]
        for left, right in zip(cut[:-1], cut[1:]):
            level = reference[left:right]
            if len(level) < 3:
                display[start + left:start + right] = level
                continue
            center = gaussian_filter1d(level, width / step, mode="nearest", truncate=2.5)
            # 只有相邻帧确实围绕固定水平才收向音符中心；不把长滑音或微分音吸附到半音格。
            stable = (maximum_filter1d(center, stable_window) - minimum_filter1d(center, stable_window)) <= 0.32
            for a, b in _runs(stable):
                note = center[a:b]
                if len(note) >= min_stable and np.ptp(note) <= 0.48:
                    middle = float(np.median(note))
                    i = np.arange(1, len(note) + 1)
                    w = np.minimum(1.0, np.minimum(i, i[::-1]) / taper)
                    note += (middle - note) * w * 0.80
            expressive = gaussian_filter1d(clean[left:right], 0.020 / step, mode="nearest", truncate=2.5)
            display[start + left:start + right] = (1.0 - detail) * center + detail * expressive
    return display


def display_track(midi, style, frame_sec=0.01):
    """正常视图不画缺乏连续支撑的点/短段；先判全轨再裁视窗，不误伤边缘。"""
    track = contour(midi, style, frame_sec)
    if style not in STYLE_PARAMS or not track.size:
        return track
    if len(track) < 3:  # contour 此时可能与原数组共用内存
        track = track.copy()
    voiced = np.flatnonzero(np.isfinite(track))
    if voiced.size:
        gaps = (np.diff(voiced) != 1) | (np.abs(np.diff(track[voiced])) >= JUMP_ST)
        count = max(2, int(np.ceil(MIN_FRAGMENT_SEC / frame_sec - 1e-8)))
        for run in np.split(voiced, np.flatnonzero(gaps) + 1):
            if len(run) < count:
                track[run] = np.nan
    return track


def pixel_median(xs, ys):
    """全曲缩小时取每像素的中位；不像最大/最小的中点那样容易被一个尖峰拉走。"""
    column = xs.astype(int)
    starts = np.r_[0, np.flatnonzero(np.diff(column)) + 1]
    stops = np.r_[starts[1:], len(xs)]
    order = np.lexsort((ys, column))
    a, b = (starts + stops - 1) // 2, (starts + stops) // 2
    return (xs[(starts + stops - 1) // 2], (ys[order[a]] + ys[order[b]]) * 0.5)
