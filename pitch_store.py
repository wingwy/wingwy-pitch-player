# -*- coding: utf-8 -*-
"""Local pitch library: audio basename, decoded milliseconds and original-byte SHA-256."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import re
import tempfile

from file_identity import file_id, file_stamp
from pitch_file import EXT, read_pitch, valid_audio_name, write_pitch

LIST_NAME = 'pitch_store.list'
_SHA256 = re.compile(r'[a-f0-9]{64}')
_MS = re.compile(r'[0-9]{1,8}')


def duration_ms(seconds):
    return round(seconds * 1000)


def read_stamped_pitch(path):
    path = Path(path).absolute()
    stamp = file_stamp(path)
    record = read_pitch(path)
    if file_stamp(path) != stamp:
        raise OSError('音高文件正在被修改，请稍后打开。')
    return path, stamp, record


class PitchStore:
    def __init__(self, directory):
        self.directory = Path(directory).absolute()
        self.index = self.directory / LIST_NAME

    def rows(self):
        try:
            text = self.index.read_text(encoding='utf-8-sig', errors='replace')
        except FileNotFoundError:
            return []
        rows = []
        for line in text.split('\n'):
            fields = line.split('\t')
            if len(fields) != 3:
                continue
            name, ms, sha = fields
            if valid_audio_name(name) and _MS.fullmatch(ms) and _SHA256.fullmatch(sha):
                rows.append((name, int(ms), sha))
        return rows

    def _paths(self, name, sha):
        filename = Path(name).stem + EXT
        return self.directory / filename, self.directory / 'by-sha256' / sha / filename

    @staticmethod
    def _read(path):
        try:
            return read_stamped_pitch(path)
        except (OSError, ValueError):
            return None

    def find(self, audio, duration, *, get_digest=None, index_rows=None, repair=True, estimate_ms=0):
        """Prefilter by duration, then require the full original-byte SHA. Estimates are playlist-only."""
        ms = duration_ms(duration)
        rows = [(name, length, sha) for name, length, sha in (self.rows() if index_rows is None else index_rows)
                if abs(length - ms) <= estimate_ms]
        digest = None
        if get_digest is None:
            def get_digest():
                return file_id(audio, refresh=True)
        if rows:
            digest = get_digest()
            for name, length, sha in rows:
                if sha != digest:
                    continue
                for path in self._paths(name, sha):
                    entry = self._read(path)
                    if entry and entry[2].sha256 == digest and duration_ms(entry[2].duration) == length:
                        return entry
        # A copied PCH or a crash between writing the PCH and the catalogue must
        # not lose a same-name result. Treat the list as an index, not the data.
        direct = self._read(self.directory / (Path(audio).stem + EXT))
        if direct and abs(duration_ms(direct[2].duration) - ms) <= estimate_ms:
            if digest is None:
                digest = get_digest()
            if direct[2].sha256 == digest:
                if repair:
                    try:
                        self.save(direct[2], audio_name=Path(audio).name, overwrite=False)
                    except (OSError, ValueError):
                        pass  # Valid curve; the index may be temporarily read-only.
                return direct
        return None

    def legacy_pitch(self, digest, duration):
        """Recover a complete earlier single-file cache, regardless of the current preset."""
        candidates = []
        directory = self.directory / 'by-content' / digest
        for path in directory.glob('*/curve.pch'):
            try:
                candidates.append((path.stat().st_mtime_ns, path))
            except OSError:
                continue
        for _, path in sorted(candidates, reverse=True):
            entry = self._read(path)
            if entry and entry[2].sha256 == digest and duration_ms(entry[2].duration) == duration_ms(duration):
                return entry[2]
        return None

    @contextmanager
    def _lock(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / '.pitch_store.lock').open('a+b') as guard:
            if os.name == 'nt':
                import msvcrt
                guard.seek(0)
                msvcrt.locking(guard.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(guard, fcntl.LOCK_EX)
            yield  # closing the handle releases the OS lock

    def _write_index(self, rows):
        ordered = sorted(set(rows), key=lambda row: (row[1], row[0].casefold(), row[0], row[2]))
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n', dir=self.directory,
                                             prefix='.pitch-list-', suffix='.tmp', delete=False) as f:
                tmp = Path(f.name)
                f.writelines(f'{name}\t{ms}\t{sha}\n' for name, ms, sha in ordered)
            tmp.replace(self.index)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def save(self, record, *, audio_name=None, overwrite=True, previous=None):
        """Publish the curve first, then its three-column entry. Never replace a different song."""
        name = record.audio_name if audio_name is None else audio_name
        sha = record.sha256
        ms = duration_ms(record.duration)
        if not valid_audio_name(name) or not _SHA256.fullmatch(sha) or not _MS.fullmatch(str(ms)):
            raise ValueError('无效的音高库条目。')
        with self._lock():
            rows = self.rows()
            if previous is not None and self.contains(previous[0]) and file_stamp(previous[0]) != previous[1]:
                raise OSError('音高文件已被其他程序更改，没有覆盖。')
            indexed = [n for n, _, s in rows if s == sha]
            existing = None
            for original in dict.fromkeys((*indexed, name)):
                for path in self._paths(original, sha):
                    entry = self._read(path)
                    if entry and entry[2].sha256 == sha:
                        name, existing = original, entry
                        break
                if existing is not None:
                    break
            if existing is None:
                path = next((p for p in self._paths(name, sha) if not p.exists()), None)
                if path is None:
                    raise OSError('同名音高文件已存在，没有覆盖。')
                path.parent.mkdir(parents=True, exist_ok=True)
                write_pitch(path, record, audio_name=name, expected=None)
            else:
                path, stamp, old = existing
                if overwrite or duration_ms(old.duration) != ms:
                    write_pitch(path, record, audio_name=name, expected=stamp)
            wanted = (name, ms, sha)
            if [row for row in rows if row[2] == sha] != [wanted]:
                self._write_index([row for row in rows if row[2] != sha] + [wanted])
            return path, file_stamp(path)

    def contains(self, path):
        return Path(path).resolve().is_relative_to(self.directory.resolve())
