# -*- coding: utf-8 -*-
"""后台分块测音：渐进显示，完成后只保存一个按内容索引的 PCH。"""
from __future__ import annotations

from contextlib import ExitStack
import os
from pathlib import Path
import threading
from zipfile import BadZipFile

import numpy as np
import soundfile as sf

from audio_decode import DecodedSource
from config import DEFAULTS, MODE_MODELS, PITCH_OUT, model_path, model_setting, signature
import f0_engine
from file_identity import file_id, file_stamp
from harmony_gate import frame_db
from pitch_file import PitchRecord
from pitch_store import PitchStore, duration_ms
from pitch_separation import SEP_SR, config_for
from stem_cache import StemBundle, StemWorkspace


_F0 = ("method", "fmin", "fmax", "smooth", "octave")


def pitch_store():
    return PitchStore(PITCH_OUT)


def _stamp(path):
    try:
        s = os.stat(path)
        return s.st_size, s.st_mtime_ns
    except OSError:
        return None


def _frame(samples, sr):
    return int(round(samples / float(sr) / f0_engine.FRAME_SEC))


class AnalysisJob:
    def __init__(self, path, params, log=None, chunk_sec=20.0, overlap_sec=1.5, *, stems_only=False, force=False,
                 workspace=None, include_sidecar=False):
        self.path = os.path.abspath(path)
        self.mode = params.get("pitch_mode", "quick")
        self.recipe = "precise" if self.mode == "precise" else "mdx"
        self.models = {k: params.get(k, DEFAULTS[k]) for k in MODE_MODELS[self.recipe]}
        self.params = {k: params[k] for k in (*_F0, "start", "end") if k in params}
        self.log = log or (lambda _s: None)
        self.chunk_sec = max(0.01, float(chunk_sec))
        self.overlap_sec = max(0.0, float(overlap_sec))
        self.stems_only, self.force = stems_only, force
        self.include_sidecar = include_sidecar
        self.stopped = False
        self.stems = {}
        self.workspace = workspace if workspace is not None else StemWorkspace()
        self.result = None
        self.cache_file = None
        self.cache_error = None
        self.update_sidecar = None
        self.total_blocks = self.total_frames = self.hits = 0
        self.source_stamp = _stamp(self.path)
        self.source_identity_stamp = file_stamp(self.path) if self.source_stamp is not None else None
        base = {"chunk": self.chunk_sec, "overlap": self.overlap_sec}
        files = []
        for value in self.models.values():
            weight = model_path(value)
            for p in (weight, config_for(weight)):
                files.append((str(p), _stamp(p)))
        model_set = [(model_setting(path), stamp) for path, stamp in files]
        self.recipe_sig = signature({**base, "mode": self.recipe, "models": model_set, "version": 1})
        self.curve_sig = signature({**base, "params": self.params, "mode": self.mode,
                                    "stems": self.recipe_sig if self.mode != "quick" else None, "version": 2})
        self.sig = signature({"input": self.path, "stamp": self.source_identity_stamp, "curve": self.curve_sig})
        prior = {**base, "input": self.path, "stamp": self.source_stamp, "params": self.params,
                 "mode": self.mode, "version": 1}
        if self.mode != "quick":
            prior["models"] = files
        stem = Path(self.path).stem
        self.legacy_dirs = [Path(PITCH_OUT) / f"{stem}_{signature(prior)}"]
        if self.mode == "quick":
            self.legacy_dirs.append(Path(PITCH_OUT) / f"{stem}_{signature({'path': self.path, **self.params})}")
        self.cache_dir = None

    def stop(self):
        self.stopped = True

    def start(self, on_chunk, on_done):
        # Allow a cancelled worker to close its WAVs and remove temporary files after the GUI exits.
        threading.Thread(target=self.run, args=(on_chunk, on_done), name="pitch-analysis", daemon=False).start()

    def run(self, on_chunk, on_done):
        try:
            with self.workspace.use():
                if not self.stopped:
                    self._analyze(on_chunk)
        except Exception as exc:
            if not self.stopped:
                on_done(False, str(exc) or type(exc).__name__)
                return
        on_done(not self.stopped, "已手动停止" if self.stopped else "")

    def _read_legacy(self, index, start, end):
        if self.force:
            return None
        name = f"{index:04d}.npz"
        for directory in (self.cache_dir, *self.legacy_dirs):
            path = directory / name
            try:
                if directory != self.cache_dir and path.stat().st_mtime_ns < self.source_stamp[1]:
                    continue
                with np.load(path, allow_pickle=False) as z:
                    if int(z["total_frames"]) != self.total_frames or int(z["start_frame"]) != start:
                        continue
                    main = z["midi"]
                    halo = (z["harmony"],) if self.mode == "precise" else None
                    if halo is not None and "lead_db" in z and "harmony_db" in z:
                        halo += (z["lead_db"], z["harmony_db"])
                    if any(a.shape != (end - start,) or a.dtype.kind != "f" or np.isinf(a).any()
                           for a in (main, *(halo or ()))):
                        continue
                    return main, halo
            except (OSError, ValueError, KeyError, EOFError, BadZipFile):
                continue
        return None

    def _analyze(self, on_chunk):
        store = pitch_store()
        digest = None

        def get_digest():
            nonlocal digest
            if digest is None:
                digest = file_id(self.path, refresh=True)
            return digest

        try:
            source = DecodedSource.open(self.path)
            if source.frames <= 0:
                raise ValueError("文件没有音频样点")
            duration = source.frames / source.samplerate
        except (OSError, RuntimeError, ValueError) as exc:
            raise RuntimeError(f"读取音频失败：{exc}") from exc
        found = None
        if not self.force and not self.stems_only:
            try:
                found = store.find(self.path, duration, get_digest=get_digest)
            except (OSError, ValueError) as exc:
                self.log(f"[音高] PCH 缓存不可用：{exc}")
            if self.include_sidecar and (found is None or found[2].mode != "precise"):
                sidecar = store._read(Path(self.path).with_suffix(".pch"))
                if (sidecar is not None and (found is None or sidecar[2].mode == "precise")
                        and duration_ms(sidecar[2].duration) == duration_ms(duration)
                        and sidecar[2].sha256 == get_digest()):
                    found = sidecar
        digest = get_digest()
        if file_stamp(self.path) != self.source_identity_stamp:
            raise OSError("文件已更改，请重新载入。")
        self.cache_dir = Path(PITCH_OUT) / "by-content" / digest / self.curve_sig
        if source.header_frames != source.frames:
            self.log(f"[解码] 文件头估算 {source.header_frames:,} 帧，实际 {source.frames:,} 帧，按实际对齐。")
        samples = max(1, round(source.frames * SEP_SR / source.samplerate))
        sr, length = ((source.samplerate, source.frames) if self.mode == "quick" and not self.stems_only
                      else (SEP_SR, samples))
        step = max(1, int(self.chunk_sec * sr))
        self.total_blocks = (length + step - 1) // step
        self.total_frames = max(1, _frame(length, sr))
        bundle = StemBundle(digest, self.recipe_sig, self.recipe, samples, self.workspace)
        self.stems = bundle.paths()
        if self.stopped:
            return
        context = int(self.overlap_sec * sr)
        if self.stems_only:
            if not self.stems:
                self.stems = bundle.build(source, {**self.models, "pitch_mode": self.recipe}, step, context,
                                          self.log, lambda: self.stopped, lambda *_: None)
            return

        if not self.force:
            if found is not None:
                path, stamp, record = found
                self.cache_file = (path, stamp)
            else:
                record = store.legacy_pitch(digest, duration)
            if record is not None and not self.stopped:
                if file_stamp(self.path) != self.source_identity_stamp:
                    raise OSError("文件已更改，请重新载入。")
                self.hits = self.total_blocks
                self.total_frames = record.frames
                self.result = record
                if self.cache_file is None:
                    self._save_result(overwrite=False)
                on_chunk(self.total_blocks - 1, 0, record.lead, record.halo, record.frames, True)
                self.log("[音高] 读取单文件 PCH 缓存，跳过测音。")
                return

        lead = np.full(self.total_frames, np.nan)
        harmony_track = np.full_like(lead, np.nan) if self.mode == "precise" else None
        meters = (np.full_like(lead, -120.), np.full_like(lead, -120.)) if harmony_track is not None else None
        emitted = set()

        def bounds(i):
            pos, end = i * step, min((i + 1) * step, length)
            return min(self.total_frames, _frame(pos, sr)), self.total_frames if end == length else _frame(end, sr)

        def emit(i, start, midi, harmony):
            if self.stopped:
                return
            left, right = bounds(i)
            if start != left:
                raise RuntimeError("测音块的起点与原曲时间轴不一致。")
            n = min(right - left, len(midi))
            lead[left:left+n] = midi[:n]
            if harmony is not None:
                for track, values in zip((harmony_track, *meters), harmony):
                    track[left:right] = values
            emitted.add(i)
            on_chunk(i, start, lead[left:right].copy(), harmony, self.total_frames, i == self.total_blocks - 1)

        i = 0
        # 旧分块只读。完整命中亦可合并成 PCH，不须重新测音或分离。
        while i < self.total_blocks and not self.stopped:
            start, end = bounds(i)
            hit = self._read_legacy(i, start, end)
            if hit is None or (hit[1] is not None and len(hit[1]) != 3):
                break
            self.hits += 1
            emit(i, start, *hit)
            i += 1
        first_missing = i
        options = {k: self.params[k] for k in _F0}
        if self.stopped:
            return
        if self.mode == "quick":
            if i < self.total_blocks:
                def accept(i, start, midi, _total, _last):
                    current = self._read_legacy(i, *bounds(i))
                    if current is not None:
                        self.hits += 1
                    emit(i, start, current[0] if current is not None else midi, None)
                f0_engine.analyze(source.read().mean(axis=1), sr, **options,
                                  chunk_sec=self.chunk_sec, overlap_sec=self.overlap_sec,
                                  start_block=i, stop_check=lambda: self.stopped, on_chunk=accept)
        elif i < self.total_blocks:
            primary = "lead" if self.mode == "precise" else "vocals"

            def on_tile(i, x0, tile):
                if i < first_missing or self.stopped:
                    return
                start, end = bounds(i)
                offset = start - _frame(x0, sr)
                count = end - start
                hit = self._read_legacy(i, start, end)
                if hit is not None and (hit[1] is None or len(hit[1]) == 3):
                    self.hits += 1
                    emit(i, start, *hit)
                    return

                def select(values, empty):
                    ans = np.full(count, empty, dtype=values.dtype)
                    part = values[offset:offset + count]
                    ans[:len(part)] = part
                    return ans

                def infer(role):
                    return select(f0_engine.infer_midi(tile[role].mean(axis=1), sr, **options,
                                                      preserve_unvoiced=True), np.nan)

                midi = hit[0] if hit is not None else infer(primary)
                halo = None
                if self.mode == "precise":
                    raw = hit[1][0] if hit is not None else infer("harmony")
                    nf = max(1, _frame(len(tile[primary]), sr))
                    halo = (raw, select(frame_db(tile[primary], sr, nf), -120.0),
                            select(frame_db(tile["harmony"], sr, nf), -120.0))
                if hit is not None:
                    self.hits += 1
                emit(i, start, midi, halo)

            if not self.stems:
                self.stems = bundle.build(source, {**self.models, "pitch_mode": self.recipe}, step, context,
                                          self.log, lambda: self.stopped, on_tile)
            else:
                with ExitStack() as stack:
                    expected = (primary, "harmony") if self.mode == "precise" else (primary,)
                    inputs = {role: stack.enter_context(sf.SoundFile(self.stems[role])) for role in expected}
                    for k in range(i, self.total_blocks):
                        if self.stopped:
                            break
                        x0, x1 = max(0, k * step - context), min(length, (k + 1) * step + context)
                        tile = {}
                        for role, f in inputs.items():
                            f.seek(x0)
                            tile[role] = f.read(x1 - x0, dtype="float32", always_2d=True)
                        on_tile(k, x0, tile)
        if self.stopped:
            return
        if len(emitted) != self.total_blocks or file_stamp(self.path) != self.source_identity_stamp:
            raise OSError("未得到完整的音高曲线，或原音频已更改。")
        self.result = PitchRecord(Path(self.path).name, digest, duration, self.mode, lead, harmony_track, meters)
        self._save_result(overwrite=self.force)
        self.log(f"[音高] {self.mode} 缓存命中 {self.hits}/{self.total_blocks} 块")

    def _save_result(self, *, overwrite):
        try:
            self.cache_file = pitch_store().save(self.result, audio_name=Path(self.path).name,
                                                 overwrite=overwrite, previous=self.update_sidecar)
        except (OSError, ValueError) as exc:
            self.cache_error = str(exc)
            self.log(f"[音高] PCH 缓存写入失败：{exc}")
