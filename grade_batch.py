# -*- coding: utf-8 -*-
"""Serial, cancellable playlist update, independent of the playback transport."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock

from config import DEFAULT_NOTE_MS, PITCH_MODES
from file_identity import file_stamp
from grade_store import GradeStore, playlist_pitch
from pitch_analysis import AnalysisJob
from pitch_store import read_stamped_pitch
from stem_cache import StemWorkspace, export_stems


@dataclass
class BatchSummary:
    matched: int = 0
    measured: int = 0
    ungraded: int = 0
    failed: int = 0
    cancelled: bool = False


class GradeBatch:
    def __init__(self, store, tracks, params, chunk_sec, *, minimum_ms=DEFAULT_NOTE_MS, save_stems=False, log):
        self.store = store
        self.tracks = tuple(tracks)
        self.params = {**params, "pitch_mode": "precise", "start": 0.0, "end": 0.0}
        self.chunk_sec = chunk_sec
        self.minimum_ms = minimum_ms
        self.save_stems = save_stems
        self.log = log
        self.stopping = Event()
        self._lock = Lock()
        self._job = None

    def cancel(self):
        self.stopping.set()
        with self._lock:
            if self._job is not None:
                self._job.stop()

    def run(self, progress, found):
        summary = BatchSummary()
        db = GradeStore(self.store.directory, self.minimum_ms)
        for index, (audio, duration) in enumerate(self.tracks):
            if self.stopping.is_set():
                break
            name = Path(audio).name
            progress(index, "匹配缓存")
            try:
                entry, stamp = playlist_pitch(self.store, audio, duration)
                measured = False
                if entry is None and not self.stopping.is_set():
                    entry, stamp, measured = self._measure(audio, lambda text: progress(index, text))
                if self.stopping.is_set():
                    break
                if file_stamp(audio) != stamp or file_stamp(entry[0]) != entry[1]:
                    raise OSError("原音频或音高文件已更改，请重新更新列表。")
                record = entry[2]
                grade = db.for_record(record, require_save=True)
            except (OSError, ValueError, RuntimeError) as exc:
                if self.stopping.is_set():
                    break
                summary.failed += 1
                self.log(f"[更新等级] {name} · 失败：{exc}")
                continue
            if measured:
                summary.measured += 1
            else:
                summary.matched += 1
            action = "新测" if measured else "匹配"
            if grade is None:
                summary.ungraded += 1
                detail = ("有效主旋律不足" if record.mode == "precise" else
                          f"已有{PITCH_MODES[record.mode]}，不重复测音；等级需要精细记录")
            else:
                detail = f"{grade.letters} · {grade.male.text} / {grade.female.text}"
            self.log(f"[更新等级] {name} · {action} · {detail}")
            found(index, entry, stamp, grade)
        summary.cancelled = self.stopping.is_set()
        return summary

    def _measure(self, audio, progress):
        workspace = StemWorkspace()
        try:
            job = AnalysisJob(audio, self.params, log=self.log, chunk_sec=self.chunk_sec,
                              workspace=workspace, include_sidecar=True)
            with self._lock:
                if self.stopping.is_set():
                    raise OSError("已停止更新")
                self._job = job
            finished = []

            def chunk(index, _start, _midi, _halo, _total, _last):
                progress(f"精测 {index + 1}/{job.total_blocks} 块")

            progress("准备精细测音")
            job.run(chunk, lambda ok, error: finished.append((ok, error)))
            ok, error = finished[0]
            if not ok or job.result is None or job.cache_error is not None or job.cache_file is None:
                raise OSError(error or job.cache_error or "未得到可保存的完整 PCH")
            if self.stopping.is_set():
                raise OSError("已停止更新")
            entry = read_stamped_pitch(job.cache_file[0])
            if (entry[1] != job.cache_file[1] or entry[2].sha256 != job.result.sha256
                    or entry[2].mode != job.result.mode):
                raise OSError("音高文件已被其他程序更改，请重新更新列表。")
            if file_stamp(audio) != job.source_identity_stamp:
                raise OSError("原音频已更改，请重新更新列表。")
            measured = job.result.mode == "precise" and job.hits < job.total_blocks
            if measured and self.save_stems and job.stems:
                source = Path(audio)
                try:
                    export_stems(job.stems, source.parent, source.name)
                except (OSError, ValueError) as exc:
                    self.log(f"[更新等级] {source.name} · 已测音，分轨 WAV 未能保存：{exc}")
            return entry, job.source_identity_stamp, measured
        finally:
            with self._lock:
                self._job = None
            workspace.close()
