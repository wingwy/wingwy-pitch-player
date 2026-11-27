# -*- coding: utf-8 -*-
"""本地内容指纹：文件未变时只查元数据，新路径对完整文件做一次 SHA-256。"""
from __future__ import annotations

from contextlib import closing
import hashlib
import os
from pathlib import Path
import sqlite3
import re

from config import DATA_ROOT

INDEX_PATH = DATA_ROOT / "output" / "file_ids.sqlite3"


def file_stamp(value):
    s = os.stat(value) if isinstance(value, (str, os.PathLike)) else value
    return s.st_size, s.st_mtime_ns, getattr(s, "st_birthtime_ns", s.st_ctime_ns), s.st_dev, s.st_ino


def file_id(path, refresh=False):
    """返回完整 SHA-256；SQLite 写不了时仍可根据文件内容使用现成缓存。"""
    path = os.path.realpath(path)
    key = os.path.normcase(path)
    stamp = file_stamp(path)
    stamp_str = ":".join(map(str, stamp))
    try:
        # 使用紧凑文本存储文件标识：Windows inode 可能超过 SQLite INTEGER 的范围。
        INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(INDEX_PATH, timeout=3)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, stamp TEXT NOT NULL, sha256 TEXT NOT NULL)")
            hit = None if refresh else db.execute("SELECT sha256 FROM files WHERE path=? AND stamp=?",
                                                  (key, stamp_str)).fetchone()
        if hit and re.fullmatch(r"[0-9a-f]{64}", hit[0]):
            return hit[0]
    except (OSError, sqlite3.Error):
        pass
    with open(path, "rb") as stream:
        if file_stamp(os.fstat(stream.fileno())) != stamp:
            raise OSError("音频正在被修改，请稍后重试。")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if file_stamp(os.fstat(stream.fileno())) != stamp or file_stamp(path) != stamp:
            raise OSError("音频在读取时发生变化，请稍后重试。")
    try:
        with closing(sqlite3.connect(INDEX_PATH, timeout=3)) as db, db:
            db.execute("INSERT INTO files VALUES (?, ?, ?) ON CONFLICT(path) DO UPDATE SET "
                       "stamp=excluded.stamp, sha256=excluded.sha256", (key, stamp_str, digest))
    except (OSError, sqlite3.Error):
        pass
    return digest
