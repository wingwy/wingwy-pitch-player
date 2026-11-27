# -*- coding: utf-8 -*-
"""短期分轨工作区、旧缓存只读复用和用户明确保存的 WAV。"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import threading

import numpy as np
import soundfile as sf

from config import DATA_ROOT
from pitch_separation import CONTEXT_SEC, CROSSFADE_SEC, SEP_SR, resample_audio

STEMS_OUT = DATA_ROOT / "output" / "stems"
LABELS = {"mix": "原曲", "instrumental": "伴奏", "vocals": "人声", "lead": "主唱", "harmony": "和声"}
ROLES = {"mdx": ("instrumental", "vocals"), "precise": ("instrumental", "vocals", "lead", "harmony")}


class StemWorkspace:
    """One active song. Switching/closing retires it after active workers release it."""
    def __init__(self):
        self._lock = threading.Lock()
        self._tmp = None
        self._users = 0
        self._closed = False

    def acquire(self):
        with self._lock:
            if self._closed:
                raise InterruptedError("当前分轨工作区已关闭。")
            self._users += 1

    def release(self):
        with self._lock:
            self._users -= 1
            self._cleanup()

    @contextmanager
    def use(self):
        self.acquire()
        try:
            yield
        finally:
            self.release()

    def directory(self, *, create=False):
        with self._lock:
            if create and self._tmp is None:
                if self._closed:
                    raise InterruptedError("当前分轨工作区已关闭。")
                root = Path(STEMS_OUT).parent / "stem-work"
                root.mkdir(parents=True, exist_ok=True)
                self._tmp = tempfile.TemporaryDirectory(prefix="song-", dir=root, ignore_cleanup_errors=True)
            return Path(self._tmp.name) if self._tmp is not None else None

    def close(self):
        with self._lock:
            self._closed = True
            self._cleanup()

    def _cleanup(self):
        if self._closed and not self._users and self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None


def _blend(stem, left, past, past_left, start, stop, boundary, fade):
    tile = stem[start - left:stop - left].copy()
    if past is not None:
        a, b = max(start, past_left), min(stop, past_left + len(past), boundary + fade)
        if a < b:
            t = np.clip((np.arange(a, b) - boundary) / max(1, fade), 0, 1)
            w = (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)[:, None]
            tile[a - start:b - start] *= w
            tile[a - start:b - start] += past[a - past_left:b - past_left] * (1 - w)
    return tile


class StemBundle:
    def __init__(self, digest, signature, mode, samples, workspace):
        self.workspace = workspace
        self.relative = Path(digest) / signature
        self.mode = mode
        self.samples = samples
        self.roles = ROLES[mode]
        self.manifest = {"mode": mode, "samples": samples, "sample_rate": SEP_SR}

    def paths(self):
        directory = self.workspace.directory()
        current = self._paths(directory / self.relative) if directory is not None else {}
        return current or self._paths(Path(STEMS_OUT) / self.relative)  # never change old caches

    def _paths(self, folder):
        try:
            if json.loads((folder / "ready.json").read_text(encoding="utf-8")) != self.manifest:
                return {}
            paths = {key: folder / f"{key}.wav" for key in self.roles}
            for p in paths.values():
                info = sf.info(p)
                if (info.frames, info.samplerate, info.channels, info.subtype) != (self.samples, SEP_SR, 2, "FLOAT"):
                    return {}
            return paths
        except (OSError, RuntimeError, ValueError):
            return {}

    def build(self, source, settings, step, f0_context, log, stop_check, on_tile):
        from pitch_separation import StemSeparator

        audio = source.read()
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        elif audio.shape[1] > 2:
            audio = audio[:, :2]
        audio = resample_audio(audio, source.samplerate, SEP_SR)
        if len(audio) != self.samples:
            raise ValueError(f"分轨重采样长度不符：预计 {self.samples}，实际 {len(audio)} 样点。")
        if stop_check():
            return {}
        folder = self.workspace.directory(create=True) / self.relative
        context = max(f0_context, int(CONTEXT_SEC * SEP_SR))
        fade = int(CROSSFADE_SEC * SEP_SR)
        folder.parent.mkdir(parents=True, exist_ok=True)
        total_blocks = (self.samples + step - 1) // step
        with tempfile.TemporaryDirectory(prefix="writing-", dir=folder.parent) as tmp:
            tmp = Path(tmp)
            bundle_dir = tmp / "bundle"
            bundle_dir.mkdir()
            scratch = tmp / "model_io"
            scratch.mkdir()
            separator = StemSeparator(settings, scratch, log, stop_check=stop_check)
            try:
                with ExitStack() as stack:
                    fmt = "RF64" if self.samples * 8 > 4_000_000_000 else "WAV"
                    outputs = {key: stack.enter_context(sf.SoundFile(bundle_dir / f"{key}.wav", mode="w",
                                    samplerate=SEP_SR, channels=2, format=fmt, subtype="FLOAT")) for key in self.roles}
                    past, past_left = {}, 0
                    for index, pos in enumerate(range(0, self.samples, step)):
                        if stop_check():
                            return {}
                        end = min(self.samples, pos + step)
                        left = max(0, pos - context)
                        streams = separator.run(audio[left:min(self.samples, end + context)])
                        if streams is None or stop_check():
                            return {}
                        x0, x1 = max(0, pos - f0_context), min(self.samples, end + f0_context)
                        tiles = {role: _blend(streams[role], left, past.get(role), past_left, x0, x1, pos, fade)
                                 for role in self.roles}
                        for role, file in outputs.items():
                            file.write(tiles[role][pos - x0:end - x0])
                        on_tile(index, x0, tiles)
                        log(f"[分轨] {index + 1}/{total_blocks} 块")
                        past_left = max(left, end - f0_context)
                        past = {role: stem[past_left - left:end + fade - left].copy() for role, stem in streams.items()}
            finally:
                separator.close()
            if stop_check():
                return {}
            (bundle_dir / "ready.json").write_text(json.dumps(self.manifest), encoding="utf-8")
            if not self._paths(folder):
                if folder.exists():
                    folder.rename(tmp / "invalid-session-bundle")
                bundle_dir.rename(folder)
        paths = self._paths(folder)
        if not paths:
            raise RuntimeError("分轨写入后未通过长度或采样率检查。")
        return paths


def _same_wav(source, output):
    try:
        if not output.is_file() or source.stat().st_size != output.stat().st_size:
            return False
        with source.open("rb") as a, output.open("rb") as b:
            return hashlib.file_digest(a, "sha256").digest() == hashlib.file_digest(b, "sha256").digest()
    except OSError:
        return False


def export_stems(paths, folder, source_name):
    """Write a matching set, using one shared suffix on collisions without overwriting."""
    parent = Path(folder)
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", Path(source_name).stem).strip(" .")[:120] or "曲目"
    roles = {"instrument": paths["instrumental"], "main": paths.get("lead") or paths["vocals"]}
    if "harmony" in paths:
        roles["second"] = paths["harmony"]
    for i in range(1, 10_001):
        prefix = name if i == 1 else f"{name}_{i}"
        targets = {role: parent / f"{prefix}_{role}.wav" for role in roles}
        if any(p.exists() or p.is_symlink() for p in targets.values()):
            if all(_same_wav(roles[role], p) for role, p in targets.items()):
                return tuple(targets.values())
            continue
        created = []
        try:
            for role, path in roles.items():
                out = targets[role]
                with path.open("rb") as data, out.open("xb") as f:
                    created.append(out)
                    shutil.copyfileobj(data, f, length=1024 * 1024)
                if out.stat().st_size != path.stat().st_size:
                    raise OSError(f"{out.name} 未完整写入。")
            return tuple(targets.values())
        except FileExistsError:  # different player instances can save into the same folder
            for out in created:
                out.unlink(missing_ok=True)
        except Exception:
            for out in created:
                out.unlink(missing_ok=True)
            raise
    raise OSError("分轨文件名重复，无法安全保存。请换一个目录。")
