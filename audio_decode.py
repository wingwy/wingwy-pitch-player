# -*- coding: utf-8 -*-
"""统一音频读取；MP3 和 soundfile 不支持的格式由项目自带 FFmpeg 解码。"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
import re
import subprocess
import tempfile

from config import DATA_ROOT, TOOL_DIR

FFMPEG = os.path.join(TOOL_DIR, "ffmpeg.exe")
DECODE_DIR = os.path.join(DATA_ROOT, "output", "decoded")
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _key(path: str) -> str:
    try:
        s = os.stat(path)
        stamp = f"{s.st_size}_{s.st_mtime_ns}"
    except OSError:
        stamp = ""
    return hashlib.md5((os.path.abspath(path) + stamp).encode("utf-8")).hexdigest()[:16]


def readable_path(path: str) -> str:
    """返回 soundfile 能读的路径；必要时用 ffmpeg 转成缓存 wav。"""
    return _resolve_source(path)[0]


def _resolve_source(path):
    import soundfile as sf

    path = os.fspath(path)
    mp4 = path.lower().endswith(".mp4")
    header = None
    if not mp4:  # A video container is never sent to the playback or pitch engine.
        try:
            header = sf.info(path)
        except (OSError, RuntimeError, ValueError):
            pass
    is_mp3 = header.format == "MP3" if header is not None else path.lower().endswith(".mp3")
    if header is not None and not is_mp3:
        return path, header
    # libsndfile 的 MP3 解码有时会被偏小的估算长度截断。用同一份完整 PCM 给播放和测音。
    os.makedirs(DECODE_DIR, exist_ok=True)
    out = os.path.join(DECODE_DIR, _key(path) + ("_mp3pcm.wav" if is_mp3 else ".wav"))
    if os.path.isfile(out) and os.path.getsize(out) > 44:
        return out, header
    if not os.path.isfile(FFMPEG):
        raise RuntimeError("当前格式需要 FFmpeg；可在 设置 → 运行环境 安装播放组件。")
    with tempfile.TemporaryDirectory(prefix="decode-", dir=DECODE_DIR) as tmp:
        pending = os.path.join(tmp, "audio.wav")
        pcm_args = ["-c:a", "pcm_f32le"] if is_mp3 else ["-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le"]
        cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", path,
               "-vn", "-sn", "-dn", *pcm_args, pending]
        proc = subprocess.run(cmd, capture_output=True, creationflags=CREATE_NO_WINDOW, check=False)
        if proc.returncode != 0 or not (os.path.isfile(pending) and os.path.getsize(pending) > 44):
            if mp4:
                raise RuntimeError("无法提取 MP4 音轨：视频可能没有可用的音频流，或音轨损坏。")
            raise RuntimeError("ffmpeg 解码失败，文件可能损坏或格式不支持。")
        if not os.path.isfile(out) or os.path.getsize(out) <= 44:
            try:
                os.replace(pending, out)
            except PermissionError:
                if not os.path.isfile(out) or os.path.getsize(out) <= 44:
                    raise
    return out, header


@dataclass(frozen=True)
class DecodedSource:
    """一份音源对应一个长度；压缩格式若只报估算值，就用实际解出的帧数。"""

    path: str
    samplerate: int
    frames: int
    header_frames: int
    pcm: object = None

    @classmethod
    def open(cls, path):
        import soundfile as sf

        source, header = _resolve_source(path)
        with sf.SoundFile(source) as stream:
            n, sr = stream.frames, stream.samplerate
            # WAV/FLAC 等有样点计数，缓存命中时免读整曲；其他流式格式用实际解码结果。
            exact_header = stream.format in {"WAV", "WAVEX", "RF64", "W64", "FLAC", "AIFF"}
            data = None if exact_header else stream.read(dtype="float32", always_2d=True)
        return cls(source, sr, n if data is None else len(data), header.frames if header is not None else n, data)

    def read(self):
        if self.pcm is not None:
            return self.pcm
        import soundfile as sf
        data, sr = sf.read(self.path, dtype="float32", always_2d=True)
        if len(data) != self.frames or sr != self.samplerate:
            raise ValueError(f"音频头与实际解码不符：预计 {self.frames} 帧/{self.samplerate} Hz，"
                             f"解码 {len(data)} 帧/{sr} Hz。请检查文件是否完整。")
        return data


def read_audio(path: str):
    """读取为 (float32 mono, sr)。"""
    import soundfile as sf
    data, sr = sf.read(readable_path(path), dtype="float32", always_2d=True)
    return np_mean(data), int(sr)


def np_mean(data):
    import numpy as np
    return np.asarray(data, dtype=np.float32).mean(axis=1)


def probe_duration(path: str) -> float:
    """取时长：优先 soundfile，否则 ffprobe 式解析 ffmpeg 输出。"""
    import soundfile as sf
    if os.fspath(path).lower().endswith(".mp4"):
        # Playlist scans must not extract all videos. Use an existing audio
        # cache if possible; otherwise the container duration is just an estimate.
        cached = os.path.join(DECODE_DIR, _key(os.fspath(path)) + ".wav")
        try:
            return float(sf.info(cached).duration)
        except (OSError, RuntimeError, ValueError):
            pass
    try:
        return float(sf.info(path).duration)
    except Exception:
        pass
    if not os.path.isfile(FFMPEG):
        return 0.0
    proc = subprocess.run([FFMPEG, "-hide_banner", "-i", path],
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", creationflags=CREATE_NO_WINDOW)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not m:
        return 0.0
    h, minute, sec = m.groups()
    return int(h) * 3600 + int(minute) * 60 + float(sec)
