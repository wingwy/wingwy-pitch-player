# -*- coding: utf-8 -*-
"""Local, timestamped LRC sidecars; no network lookup or changes to the source."""
from __future__ import annotations

from bisect import bisect_right
import codecs
from dataclasses import dataclass
from pathlib import Path
import re

_TIMETAG = re.compile(r"\[(\d{1,4}):(\d{1,2})(?:[.:](\d{1,3}))?\]")
_OFFSET = re.compile(r"\[offset\s*:\s*([+-]?\d{1,8})\s*\]", re.I)
_WORD_TIME = re.compile(r"<\d{1,4}:\d{1,2}(?:[.:]\d{1,3})?>")
_LIMIT = 1024 * 1024


@dataclass(frozen=True)
class LyricTimeline:
    times_ms: tuple[int, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()

    def at(self, seconds):
        """Active line, then translation at the same timestamp or the next line."""
        i = bisect_right(self.times_ms, seconds*1000. + 1e-6) - 1
        next_line = self.rows[i+1][0] if i+1 < len(self.rows) else ""
        if i < 0:
            return "", next_line
        current = self.rows[i]
        return current[0], (" / ".join(current[1:]) if len(current) > 1 else next_line)


def parse_lrc(text):
    times = {}
    offset = 0
    for raw in text.splitlines():
        line = raw.lstrip("\ufeff \t")
        adj = _OFFSET.fullmatch(line.strip())
        if adj:
            offset = int(adj[1])
            continue
        stamps, end = [], 0
        while tag := _TIMETAG.match(line, end):
            m, s = int(tag[1]), int(tag[2])
            if s < 60:
                stamps.append(60_000*m + 1000*s + int((tag[3] or "").ljust(3, "0")))
            end = tag.end()
        if not stamps:
            continue
        lyric = " ".join(_WORD_TIME.sub("", line[end:]).split())
        for stamp in stamps:
            times.setdefault(stamp, {})[lyric] = None
    marks, rows = [], []
    for stamp, group in sorted(times.items()):
        # In LRC, a positive offset advances the text relative to the audio.
        marks.append(stamp-offset)
        rows.append(tuple(s for s in group if s) or ("",))
    return LyricTimeline(tuple(marks), tuple(rows))


def read_sidecar(audio):
    if not audio:
        return LyricTimeline()
    path = Path(audio).with_suffix(".lrc")
    try:
        with path.open("rb") as stream:
            data = stream.read(_LIMIT + 1)
    except FileNotFoundError:
        return LyricTimeline()
    if len(data) > _LIMIT:
        raise ValueError("LRC 文件超过 1 MiB")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        text = data.decode("utf-16")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("gb18030")
    return parse_lrc(text)
