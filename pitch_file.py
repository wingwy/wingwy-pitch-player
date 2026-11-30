# -*- coding: utf-8 -*-
"""Pitch Player's single-file curve cache and portable .pch sidecar (no audio/pickle)."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile
import zlib

import numpy as np

from config import AUDIO_EXT, PITCH_MODES
from file_identity import file_id, file_stamp

EXT = ".pch"
FRAME_US = 10_000
FRAME_SEC = FRAME_US / 1_000_000
_MAGIC = b"PPCH\r\n\x1a\n"
_PREFIX = struct.Struct("<8sI")
_DTYPE = np.dtype("<f8")
_MAX_META = 4096
_MAX_FRAMES = 2_160_000  # six hours at 100 Hz
_ANY = object()


@dataclass(frozen=True)
class PitchRecord:
    audio_name: str
    sha256: str
    duration: float
    mode: str
    lead: np.ndarray
    harmony: np.ndarray | None = None
    levels: tuple[np.ndarray, np.ndarray] | None = None
    suspects_filtered: bool = False

    @property
    def frames(self):
        return self.lead.size

    @property
    def halo(self):
        return None if self.harmony is None else (self.harmony, *(self.levels or ()))

    def matches(self, digest, duration):
        return self.sha256 == digest and abs(self.duration - duration) <= 0.02


def valid_audio_name(name):
    # A file name only, never a path or a Windows device alias.
    return (isinstance(name, str) and 0 < len(name) <= 255 and not name.endswith((' ', '.'))
            and not re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
            and not re.fullmatch(r'CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³]',
                                 name.split('.', 1)[0].rstrip(), re.IGNORECASE))


def _check_meta(meta):
    if not isinstance(meta, dict) or type(meta.get("version")) is not int or meta["version"] != 1:
        raise ValueError("不支持的 PCH 版本。")
    count, duration = meta.get("frames"), meta.get("duration")
    if (type(count) is not int or not 0 < count <= _MAX_FRAMES or type(duration) not in (int, float)
            or not 0 < duration <= (_MAX_FRAMES + 1) * FRAME_SEC or not math.isfinite(duration)
            or abs(max(1, round(duration / FRAME_SEC)) - count) > 1
            or meta.get("frame_us") != FRAME_US):
        raise ValueError("PCH 的时长或采样时间轴无效。")
    name, digest, mode, meters = (meta.get(k) for k in ("audio", "sha256", "mode", "meters"))
    if (not valid_audio_name(name) or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest) or not isinstance(mode, str)
            or mode not in PITCH_MODES or type(meters) is not bool or (meters and mode != "precise")):
        raise ValueError("PCH 的曲目信息或轨道类型无效。")
    filtered = meta.get("suspects_filtered", False)
    if type(filtered) is not bool or (filtered and mode != "precise"):
        raise ValueError("PCH 的疑似串音筛选标记无效。")
    return 1 + (mode == "precise") + 2 * meters, count


def _check_arrays(data, meters):
    pitch = data[:-2] if meters else data
    # Guard the renderer against non-finite or implausibly large note positions.
    if np.isinf(pitch).any() or (pitch < -128).any() or (pitch > 256).any():
        raise ValueError("PCH 中有无效的音高值。")
    if meters and not np.isfinite(data[-2:]).all():
        raise ValueError("PCH 中有无效的音量数据。")


def read_pitch(path):
    with Path(path).open("rb") as f:
        prefix = f.read(_PREFIX.size)
        if len(prefix) != _PREFIX.size:
            raise ValueError("PCH 文件不完整。")
        magic, length = _PREFIX.unpack(prefix)
        if magic != _MAGIC or not 0 < length <= _MAX_META:
            raise ValueError("不是有效的音高播放器 PCH 文件。")
        encoded = f.read(length)
        if len(encoded) != length:
            raise ValueError("PCH 文件头不完整。")
        try:
            meta = json.loads(encoded.decode("utf-8"))
        except (ValueError, RecursionError) as exc:
            raise ValueError("PCH 文件头损坏。") from exc
        channels, count = _check_meta(meta)
        size = channels * count * _DTYPE.itemsize
        cap = size + 65_536  # zlib may expand incompressible float data slightly
        payload = f.read(cap + 1)
    if len(payload) > cap:
        raise ValueError("PCH 数据超过允许的长度。")
    try:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(payload, size + 1)
    except zlib.error as exc:
        raise ValueError("PCH 压缩数据损坏。") from exc
    if len(raw) != size or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("PCH 的音高数据长度不符。")
    data = np.frombuffer(raw, dtype=_DTYPE).reshape(channels, count)
    _check_arrays(data, meta["meters"])
    return PitchRecord(meta["audio"], meta["sha256"], meta["duration"], meta["mode"], data[0],
                       data[1] if channels > 1 else None, (data[2], data[3]) if meta["meters"] else None,
                       meta.get("suspects_filtered", False))


def write_pitch(path, record, *, audio_name=None, expected=_ANY):
    """Atomic replacement. expected is an optional previous file stamp (or None if absent)."""
    path = Path(path)
    meta = {"version": 1, "audio": record.audio_name if audio_name is None else audio_name,
            "sha256": record.sha256, "duration": record.duration, "mode": record.mode,
            "frame_us": FRAME_US, "frames": record.frames, "meters": record.levels is not None}
    if record.suspects_filtered:
        meta["suspects_filtered"] = True  # Optional field; v1 readers can still open these curves.
    channels, count = _check_meta(meta)
    data = np.asarray((record.lead, *(record.halo or ())), dtype=_DTYPE, order="C")
    if data.shape != (channels, count):
        raise ValueError("PCH 轨道的样点数不一致。")
    _check_arrays(data, meta["meters"])
    info = json.dumps(meta, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(info) > _MAX_META:
        raise ValueError("PCH 文件头太长。")
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pitch-", suffix=".tmp", delete=False) as f:
            tmp = Path(f.name)
            f.write(_PREFIX.pack(_MAGIC, len(info)))
            f.write(info)
            f.write(zlib.compress(memoryview(data).cast("B"), level=6))
        if expected is None:
            if os.name == "nt":
                tmp.rename(path)  # Windows rename fails rather than replacing a racing file.
            else:
                os.link(tmp, path)
        else:
            if expected is not _ANY and file_stamp(path) != expected:
                raise OSError("音高文件已被其他程序更改，没有覆盖。")
            tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return path


def matching_audio(pch, record):
    """Match only adjacent local audio; a moved/renamed pair can still match by SHA-256."""
    pch = Path(pch)
    named = pch.parent / record.audio_name
    candidates = [named] if named.suffix.lower() in AUDIO_EXT else []
    candidates.extend(p for p in sorted(pch.parent.iterdir()) if p != named
                      and p.stem.casefold() == pch.stem.casefold() and p.suffix.lower() in AUDIO_EXT)
    for candidate in candidates:
        try:
            if candidate.is_file() and file_id(candidate) == record.sha256:
                return candidate
        except OSError:
            continue
    return None
