# -*- coding: utf-8 -*-
"""Versioned scores alongside the PCH library, without touching curves or its three-column index."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
from threading import Lock

import numpy as np

from config import DEFAULT_NOTE_MS
from file_identity import file_id, file_stamp
from pitch_store import duration_ms
from song_overview import FIRST_NOTE, LAST_NOTE, RATING_VERSION, Difficulty, SongGrade, lead_for_rating, rate_melody

DB_NAME = "store.db"
# MP3/M4A header estimates are only a prefilter; the full audio SHA is always required.
PLAYLIST_ESTIMATE_MS = 1000
_DB_GUARD = Lock()
_COLUMNS = ("male_tenths, female_tenths, male_grade, female_grade, supported_low, supported_high, "
            "male_low_share, male_high_share, female_low_share, female_high_share")
PROFILE_TABLE = "song_grade_profiles"  # Keep the older song_grades table and rows intact.
_WHERE = "version=? AND minimum_ms=? AND audio_sha256=? AND duration_ms=? AND lead_sha256=?"
_CREATE = f"""CREATE TABLE IF NOT EXISTS {PROFILE_TABLE} (
    version INTEGER NOT NULL,
    minimum_ms INTEGER NOT NULL,
    audio_sha256 TEXT NOT NULL,
    duration_ms INTEGER NOT NULL,
    lead_sha256 TEXT NOT NULL,
    audio_name TEXT NOT NULL,
    male_tenths INTEGER, female_tenths INTEGER,
    male_grade TEXT, female_grade TEXT,
    supported_low INTEGER, supported_high INTEGER,
    male_low_share REAL, male_high_share REAL, female_low_share REAL, female_high_share REAL,
    PRIMARY KEY (version, minimum_ms, audio_sha256, duration_ms, lead_sha256)
)"""


def _unpack(row):
    if row == (None,) * 10:
        return None
    m, f, mg, fg, lo, hi, ml, mh, fl, fh = row
    if not (50 <= m <= 100 and 50 <= f <= 100 and FIRST_NOTE <= lo <= hi <= LAST_NOTE
            and all(0. <= s <= 1. for s in (ml, mh, fl, fh))):
        raise ValueError("invalid cached rating")
    grade = SongGrade(Difficulty(m, ml, mh), Difficulty(f, fl, fh), lo, hi)
    if grade.letters != mg + fg:
        raise ValueError("invalid cached grade letters")
    return grade


class GradeStore:
    def __init__(self, directory, minimum_ms=DEFAULT_NOTE_MS):
        self.path = Path(directory) / DB_NAME
        self.minimum_ms = minimum_ms

    def for_record(self, record, *, require_save=False, prepared=None):
        if record.mode != "precise":
            return None
        gated_lead = lead_for_rating(record)
        # The same F0 with different near-silence evidence need not have the same grade.
        lead_sha = sha256(np.ascontiguousarray(gated_lead, dtype="<f8")).hexdigest()
        key = RATING_VERSION, self.minimum_ms, record.sha256, duration_ms(record.duration), lead_sha
        if prepared is not None and prepared.minimum_ms != self.minimum_ms:
            raise ValueError("音符时长门限与评分缓存不一致。")
        source = prepared if prepared is not None else gated_lead
        calculated = False
        grade = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with _DB_GUARD, closing(sqlite3.connect(self.path, timeout=.35)) as db, db:
                db.execute(_CREATE)
                row = db.execute(f"SELECT {_COLUMNS} FROM {PROFILE_TABLE} WHERE {_WHERE}", key).fetchone()
                if row is not None:
                    try:
                        return _unpack(row)
                    except (TypeError, ValueError, IndexError):
                        pass  # A damaged cache row is derived data; rebuild only this key.
                grade = rate_melody(source, minimum_ms=self.minimum_ms)
                calculated = True
                if grade is None:
                    values = (None,) * 10
                else:
                    m, f = grade.male, grade.female
                    values = (m.tenths, f.tenths, m.level, f.level, grade.low, grade.high,
                              m.low_share, m.high_share, f.low_share, f.high_share)
                names = "version, minimum_ms, audio_sha256, duration_ms, lead_sha256, audio_name, " + _COLUMNS
                db.execute(f"INSERT OR REPLACE INTO {PROFILE_TABLE} ({names}) VALUES ({','.join(['?'] * 16)})",
                           (*key, record.audio_name, *values))
        except (OSError, sqlite3.Error) as exc:
            if require_save:
                raise OSError(f"无法保存歌曲等级：{exc}") from exc
            if not calculated:
                grade = rate_melody(source, minimum_ms=self.minimum_ms)
        return grade


def playlist_pitch(store, audio, duration, rows=None, *, fingerprint=None):
    """Validate a PCH using a duration prefilter and full audio identity; never decode audio here."""
    folder = Path(audio)
    stamp = file_stamp(folder)
    digest = None

    def audio_sha():
        nonlocal digest
        if digest is None:
            digest = (fingerprint or (lambda p: file_id(p, refresh=True)))(folder)
        return digest

    slop = PLAYLIST_ESTIMATE_MS if folder.suffix.casefold() in {".mp3", ".m4a", ".aac", ".ogg", ".opus", ".mp4", ".wma"} else 0
    entry = store.find(folder, duration, get_digest=audio_sha, index_rows=rows, repair=False, estimate_ms=slop)
    if entry is None or entry[2].mode != "precise":
        sidecar = store._read(folder.with_suffix(".pch"))
        if (sidecar is not None and (entry is None or sidecar[2].mode == "precise")
                and abs(duration_ms(sidecar[2].duration) - duration_ms(duration)) <= slop
                and sidecar[2].sha256 == audio_sha()):
            entry = sidecar
    if entry is None or file_stamp(folder) != stamp or file_stamp(entry[0]) != entry[1]:
        return None, stamp
    return entry, stamp


def playlist_grade(store, db, audio, duration, rows, *, fingerprint=None):
    entry, stamp = playlist_pitch(store, audio, duration, rows, fingerprint=fingerprint)
    return (db.for_record(entry[2]) if entry is not None else None), stamp
