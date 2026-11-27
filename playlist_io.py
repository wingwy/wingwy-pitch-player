# -*- coding: utf-8 -*-
"""本地 M3U8 播放列表，不包含音频数据，不读取网络地址。"""
from __future__ import annotations

import os
from pathlib import Path
import random
import tempfile

from config import DATA_ROOT

LAST_PLAYLIST = DATA_ROOT / "playlist.m3u8"


class ShuffleQueue:
    """不动可见列表；随机遍历本轮，上一首/下一首可沿已经播放的历史往返。"""

    def __init__(self, rng=None):
        self.rng = rng if rng is not None else random.Random()
        self.clear()

    def clear(self):
        self.members = frozenset()
        self.history = []
        self.pending = []
        self.cursor = -1

    def move(self, paths, current, delta=1, repeat=False):
        members = frozenset(paths)
        if not members:
            return None
        if members != self.members:
            self.clear()
            self.members = members
            self.pending = [p for p in paths if p != current]
            self.rng.shuffle(self.pending)
        actual = self.history[self.cursor] if self.cursor >= 0 else None
        if current in members and current != actual:
            # 用户手选歌曲，记为已播；前进不会又随机选到它。
            del self.history[self.cursor + 1:]
            self.history.append(current)
            self.cursor += 1
            if current in self.pending:
                self.pending.remove(current)
        if delta < 0:
            if self.cursor <= 0:
                return None
            self.cursor -= 1
            return self.history[self.cursor]
        if self.cursor + 1 < len(self.history):
            self.cursor += 1
            return self.history[self.cursor]
        if not self.pending:
            if not repeat:
                return None
            self.pending = list(paths)
            self.rng.shuffle(self.pending)
            if len(self.pending) > 1 and self.pending[-1] == current:
                self.pending[-1], self.pending[0] = self.pending[0], self.pending[-1]
        item = self.pending.pop()
        self.cursor += 1
        self.history.append(item)
        return item


def save_playlist(path, paths, *, portable_only=False):
    p = Path(path).absolute()
    rows = ["#EXTM3U"]
    for track in paths:
        absolute = Path(os.path.abspath(track))
        try:
            val = str(absolute.relative_to(p.parent)) if portable_only else os.path.relpath(absolute, p.parent)
        except ValueError:  # Windows 不同盘符
            val = str(absolute)
        val = val.replace(os.sep, "/")
        rows.append("./" + val if val.startswith("#") else val)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", delete=False,
                                         suffix=".tmp", dir=p.parent) as f:
            tmp = Path(f.name)
            f.write("\n".join(rows) + "\n")
        tmp.replace(p)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def read_playlist(path):
    p = Path(path).absolute()
    rows = p.read_text(encoding="utf-8-sig").splitlines()
    tracks = []
    seen = set()
    for row in rows:
        row = row.strip()
        if not row or row.startswith("#") or "://" in row:
            continue
        value = os.path.abspath(p.parent / row)
        case = os.path.normcase(value)
        if case not in seen:
            tracks.append(value)
            seen.add(case)
    return tracks
