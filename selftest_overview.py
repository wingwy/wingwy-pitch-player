# -*- coding: utf-8 -*-
"""Exercise whole-song scoring, completion, PCH reuse and the responsive Tk layout."""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
from threading import Event
import tkinter as tk
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

import audio_decode
import config as cfg
import file_identity
import pitch_analysis
import playlist_io
from grade_store import PROFILE_TABLE, GradeStore, playlist_grade
from harmony_gate import filter_harmony
from pitch_file import PitchRecord, read_pitch, write_pitch
from pitch_player import App
from pitch_store import PitchStore
from pitch_theme import PALETTES
from player_options import PROJECT_URL
from player_ui import GRADE_GOLD
from selftest import pump
from song_overview import (Difficulty, LEAD_SILENCE_DBFS, RATING_LEGEND, RATING_VERSION,
                           lead_for_rating, prepare_track, rate_melody, summarize)


def check_scores():
    plain = np.repeat([59, 60, 62], 300)
    s = summarize(plain)
    assert s.lead.range_text == 'B3–D4' and s.male.text == s.female.text == '5.0分（D）'
    assert (s.male.low_share, s.male.high_share, s.female.low_share, s.female.high_share) == (0.,)*4
    for i, level in ((50, 'D'), (59, 'D'), (60, 'C'), (69, 'C'), (70, 'B'),
                     (79, 'B'), (80, 'A'), (81, 'A'), (89, 'A'), (90, 'S'), (100, 'S')):
        assert Difficulty(i, 0., 0.).level == level
    edge = summarize(np.repeat([52, 60, 65, 67, 72], [100, 300, 100, 200, 100]))
    assert (edge.male.low_share, edge.male.high_share) == (1/8, 4/8)  # F4 is included.
    assert (edge.female.low_share, edge.female.high_share) == (1/8, 1/8)
    assert summarize(np.full(300, 57.)).female.low_share == 1.0
    assert summarize(np.full(600, 67.)).male.tenths == 71  # G4 also had the calibration anchor's old 6.9.
    assert summarize(np.full(600, 69.)).male.level == 'A'  # A4 when sung continuously
    assert summarize(np.full(600, 71.)).male.tenths == 91  # Sustained B4, not a passing note.
    assert summarize(np.full(600, 67.)).female.tenths == 50
    assert summarize(np.full(600, 49.)).male.tenths > summarize(np.full(600, 52.)).male.tenths
    assert summarize(np.repeat([41, 84, 88], 300)).male.tenths == summarize(np.repeat([41, 84, 88], 300)).female.tenths == 100
    held = summarize(np.repeat([60, 74], [3000, 200]))
    intermittent = summarize(np.tile(np.repeat([60, 74], [600, 40]), 5))
    assert held.lead == intermittent.lead and held.female.tenths > intermittent.female.tenths
    gaps = np.r_[np.full(3000, 60.), np.tile(np.r_[np.full(15, 76.), np.nan], 4)]
    assert summarize(gaps).male.tenths < summarize(gaps[np.isfinite(gaps)]).male.tenths
    track = np.r_[np.repeat([59., 60., 61.], [25, 50, 25]), np.nan, np.inf, -np.inf, 11.9, 108.1]
    original = track.copy()
    s = summarize(track, np.r_[np.repeat([74, 76], [20, 10]), np.nan])
    assert s.lead.voiced == 100 and s.lead.range_text == 'B3–C♯4' and s.harmony.range_text == 'D5–E5'
    assert [s.lead.fraction(note) for note in (59, 60, 61)] == [.25, .50, .25]
    assert s.harmony.fraction(74) == 2/3 and s.harmony.fraction(76) == 1/3
    np.testing.assert_array_equal(track, original)
    assert summarize(np.full(49, 62.)).male is None and summarize(np.full(50, 62.)).male.tenths == 50
    assert summarize([np.nan, np.inf]).lead is None
    # Isolated artefacts must not determine either the displayed range or the score.
    outlier = summarize(np.r_[plain, 95])
    assert outlier.lead.highest == 62 and outlier.male.tenths == outlier.female.tenths == 50
    longest = np.full(25000, 62.)
    assert summarize(np.r_[longest, np.full(20, 72.)]).male.level == 'B'
    assert summarize(np.r_[longest, np.full(20, 76.)]).male.level == 'A'
    # An inherently demanding pitch can reach the score boundary in 0.5 s.
    # Both profiles map that score to S without the previous time veto.
    assert summarize(np.r_[longest, np.full(50, 76.)]).male.level == 'S'
    assert summarize(np.r_[longest, np.full(50, 41.)]).female.level == 'S'
    assert summarize(np.r_[longest, np.full(110, 72.)]).male.level == 'S'
    assert summarize(np.r_[longest, np.full(110, 76.)]).male.level == 'S'
    faint = np.r_[longest, np.full(20, 47.), 46., 41., 40.]
    assert summarize(faint).lead.lowest == 62 and summarize(faint).female.level == 'D'
    assert summarize(np.r_[longest, np.full(40, 47.)]).female.level == 'A'
    assert summarize(np.r_[longest, np.full(110, 47.)]).female.level == 'S'
    repeats = np.r_[np.full(20, 47.), longest, np.full(20, 47.)]
    assert summarize(repeats).grade.low == 47 and summarize(repeats).female.level != 'S'
    fragments = np.r_[longest, np.full(23, 47.), 48., np.full(23, 47.)]
    assert summarize(fragments).lead.lowest == 62
    assert summarize(np.tile(np.r_[np.full(100, 50.), np.full(10, 48.)], 6)).lead.lowest == 48
    assert summarize(np.r_[longest, np.full(3, 72.)]).male.level == 'D'
    repeated = np.tile(np.r_[np.full(100, 62.), np.full(40, 72.)], 10)
    assert summarize(repeated).male.level == 'S'  # difficult notes recur rather than forming one long note

    short = np.r_[np.full(60, 62.), np.full(9, 76.), np.full(60, 62.), np.nan,
                  np.full(10, 67.), np.nan, np.full(6, 69.), np.nan, np.full(6, 69.)]
    before = short.copy()
    prepared = prepare_track(short)
    expected = np.isfinite(short) & (short != 76.) & (short != 69.)
    for style in ('原始', '平滑', '趋势'):
        np.testing.assert_array_equal(np.isfinite(prepared.view(short, style)), expected)
    assert summarize(prepared).lead.voiced == 130 and summarize(prepared).grade.high == 67
    assert summarize(short, minimum_ms=80).grade.high == 76
    assert summarize(short, minimum_ms=120).grade.high == 62
    np.testing.assert_array_equal(prepare_track(short, 0).view(short, '原始'), before)
    np.testing.assert_array_equal(short, before)
    step = np.r_[np.full(60, 62.), np.full(4, 63.), np.full(60, 62.)]
    assert np.isnan(prepare_track(step).view(step, '原始')[60:64]).all()
    print('[趋势评分] 90/100 ms 边界、间断不误合并、短音/持续音分档及原始数据不变')


def check_male_high_register():
    mid, gap = np.full(3000, 62.), np.full(10, np.nan)
    c5, b4 = np.full(75, 72.), np.full(75, 71.)
    repeated = np.r_[c5, gap, c5, gap, c5]
    brief = rate_melody(np.r_[mid, np.full(20, 72.)]).male
    held = rate_melody(np.r_[mid, np.full(90, 72.)]).male
    upper = rate_melody(np.r_[mid, repeated]).male
    assert brief.tenths < held.tenths < upper.tenths and brief.level != 'S'
    assert rate_melody(np.r_[mid, np.tile(np.r_[b4, gap], 3)]).male.tenths < upper.tenths
    fragments = np.tile(np.r_[np.full(25, 72.), gap], 9)
    fragmented = rate_melody(np.r_[mid, fragments]).male
    assert fragmented.high_share == upper.high_share and fragmented.tenths < upper.tenths
    e4 = rate_melody(np.r_[mid[:1400], np.full(1600, 64.), repeated]).male
    f4 = rate_melody(np.r_[mid[:1400], np.full(1600, 65.), repeated]).male
    assert e4.high_share == upper.high_share < f4.high_share and e4.tenths < f4.tenths
    print('[男声高音] 同最高音比累计与持续、同时长比峰值、同峰值比 F4+；短碰 C5 不自动进 S')


def check_female_high_register():
    gap = np.full(20, np.nan)

    def phrase(note, lengths, middle=64.):
        return summarize(np.r_[np.full(6000, middle), gap,
                               *(part for n in lengths for part in (np.full(n, note), gap))])

    # Same comfort zone, varied height, longest hold, and cumulative duration.
    for note, expected in ((71., (53, 57, 57)), (72., (55, 61, 62)), (74., (57, 64, 66)),
                           (76., (60, 71, 76)), (79., (66, 87, 89)), (81., (73, 93, 95))):
        scores = tuple(phrase(note, lengths).female.tenths for lengths in ((20,), (90,)*3, (300,)*4))
        assert scores == expected, (note, scores, expected)
    held, chopped = phrase(74., (270,)), phrase(74., (30,)*9)
    assert held.lead == chopped.lead and held.female.high_share == chopped.female.high_share
    assert held.female.tenths > chopped.female.tenths
    assert phrase(70., (90,)*3).female.high_share == 0.
    assert np.isclose(phrase(71., (90,)*3).female.high_share, 270 / 6270)
    assert phrase(77., (9,)).female.tenths == 50 < phrase(77., (10,)).female.tenths < 60
    low = phrase(69., (60,)*3, middle=52.).female
    assert low.tenths == 68 and low.high_share == 0.
    print('[女声高音] B4 起，音高／累计／连续时长对照通过；保留短音门限及低音负担')


def check_cache(work):
    store = PitchStore(work / 'cache-unit')
    db = GradeStore(store.directory)
    store.directory.mkdir()
    with closing(sqlite3.connect(db.path)) as conn, conn:
        conn.execute('CREATE TABLE existing_data (content TEXT)')
        conn.execute('INSERT INTO existing_data VALUES (?)', ('preserved',))
        conn.execute('CREATE TABLE song_grades (content TEXT)')
        conn.execute('INSERT INTO song_grades VALUES (?)', ('legacy',))
    src = work / 'cache.mp3'  # Its bytes act as an identity fixture, not decoded audio.
    src.write_bytes(b'grade identity A')
    stamp = file_identity.file_id(src)
    lead = np.repeat([60., 72., 76.], [150, 142, 8])
    record = PitchRecord(src.name, stamp, 3., 'precise', lead, np.full_like(lead, 53.))
    target, _ = store.save(record)
    curve_before, index_before = target.read_bytes(), store.index.read_bytes()
    assert db.for_record(record).male.level == 'S'
    renamed = work / 'renamed.mp3'
    shutil.copyfile(src, renamed)
    with patch('grade_store.rate_melody', side_effect=AssertionError('score cache miss')) as inference:
        assert db.for_record(replace(record, audio_name=renamed.name, harmony=lead-2)).male.level == 'S'
        assert playlist_grade(store, db, renamed, 3.21, store.rows())[0].male.level == 'S'
        assert store.find(renamed, 3.21) is None  # Playback retains an exact decoded-length contract.
        renamed.write_bytes(b'grade identity B')
        assert playlist_grade(store, db, renamed, 3.21, store.rows())[0] is None
        inference.assert_not_called()
    changed = replace(record, lead=np.full_like(lead, 62.))
    assert db.for_record(changed).letters == 'DD'
    short_db = GradeStore(store.directory, 80)
    assert db.for_record(record).high == 72 and short_db.for_record(record).high == 76
    with patch('grade_store.rate_melody', side_effect=AssertionError('different thresholds should both hit')):
        assert db.for_record(record).high == 72 and short_db.for_record(record).high == 76
    lead_db = np.repeat([-18., LEAD_SILENCE_DBFS - 8.], [150, 150])
    harmony_db = np.full_like(lead_db, -20.)
    quiet = replace(record, levels=(lead_db, harmony_db))
    gated = lead_for_rating(quiet)
    assert np.isnan(gated[150:]).all() and np.isfinite(quiet.lead).all()
    assert db.for_record(quiet).high == 60  # Same F0/audio, different effective input to scoring.
    audible = replace(quiet, levels=(np.maximum(lead_db, LEAD_SILENCE_DBFS), harmony_db))
    with patch('grade_store.rate_melody', side_effect=AssertionError('same gated F0 should hit')):
        assert db.for_record(audible) == db.for_record(record)
    authored = np.zeros_like(lead, dtype=bool)
    authored[150:292] = True
    amended = lead.copy()
    amended[200] = np.nan  # A user's erasure is still a break.
    prepared = prepare_track(lead_for_rating(quiet, amended, authored=authored), authored=authored)
    assert np.isnan(prepared.trend[200]) and rate_melody(prepared).high == 72
    assert target.read_bytes() == curve_before and store.index.read_bytes() == index_before
    with closing(sqlite3.connect(db.path)) as conn, conn:
        assert conn.execute('SELECT content FROM existing_data').fetchone() == ('preserved',)
        assert conn.execute('SELECT content FROM song_grades').fetchone() == ('legacy',)
        assert conn.execute(f'SELECT minimum_ms, count(*) FROM {PROFILE_TABLE} WHERE version=? '
                            'GROUP BY minimum_ms ORDER BY minimum_ms', (RATING_VERSION,)).fetchall() == [(80, 1), (100, 3)]
        conn.execute(f'UPDATE {PROFILE_TABLE} SET version=?, female_tenths=69, female_grade=?',
                     (RATING_VERSION - 1, 'C'))
    assert db.for_record(changed).letters == 'DD'  # old formula is not accepted as a cache hit
    print('[评分库] 旧表保留；改名、时长粗筛、SHA 防错配、评分版本、音量/时长门限与手动改音通过')


def texts(canvas, tag):
    return [canvas.itemcget(i, 'text') for i in canvas.find_withtag(tag) if canvas.type(i) == 'text']


def box(widget):
    x, y = widget.winfo_rootx(), widget.winfo_rooty()
    return x, y, x + widget.winfo_width(), y + widget.winfo_height()


def check_layout(app, placement):
    chart, canvas = app.pitch_distribution, app.pitch_canvas
    assert app._overview_layout == placement and chart.winfo_viewable(), (app._overview_layout, box(chart), box(app._voice_bar))
    x, y, r, b = box(chart)
    bx, by, br, bb = box(app._voice_bar)
    assert bx <= x < r == br == box(canvas)[2] and by <= y < b <= bb, (box(chart), box(app._voice_bar))
    assert chart._bins is not None and texts(chart, 'distribution-caption')[0] == '音符时长占比'
    lx, ly, lr, lb = box(chart.track_buttons['lead'])
    hx, hy, hr, hb = box(chart.track_buttons['harmony'])
    assert x < lx < lr < hx < hr < r and y < ly == hy < lb == hb <= y + chart._bins[4]
    assert chart.bbox('distribution-caption')[2] + x < lx
    overlaps = lambda a, b: a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]
    for w in (app.stem_bar, app.save_stems_toggle, app._voice_exports):
        assert w.winfo_viewable() and not overlaps(box(chart), box(w)), (box(chart), box(w))
        assert box(w)[2] <= br, (w, box(w), br)
    assert box(app.save_stems_toggle)[0] == bx
    assert box(app._voice_exports)[0] - box(app.save_stems_toggle)[2] == cfg.px(10)
    assert not overlaps(box(chart), box(canvas))
    for bar in (app.library_tools, app.order_bar):
        visible = [w for w in bar.winfo_children() if w.winfo_ismapped()]
        assert len(visible) == (7 if bar == app.library_tools else 5)
        assert len({box(button)[1::2] for button in visible}) == 1
        assert box(visible[-1])[2] == box(bar)[2] == box(app._library_tree_frame)[2]
        for button in visible:
            assert box(button)[2] <= box(bar)[2] and button.winfo_width() >= button.winfo_reqwidth(), button
        if bar == app.library_tools:
            widths = [widget.winfo_width() for widget in visible]
            assert visible[-1] is app.btn_grade_update and max(widths) - min(widths) <= cfg.px(3)
    lead = chart.summary.lead
    loudest = max(range(lead.lowest, lead.highest+1), key=lead.fraction)
    segments = [chart.coords(i) for i in chart.find_withtag(f'note-{loudest}')]
    assert len(segments) >= 2 and all(y1 < y2 and x2-x1 > cfg.px(2) for x1,y1,x2,y2 in segments), segments
    assert all(lower[1] > upper[3] for lower, upper in zip(segments, segments[1:])), segments
    top_tags = ('plot-title', 'song-range', 'song-rating', 'trace-key')
    items = [canvas.bbox(item) for tag in top_tags for item in canvas.find_withtag(tag)]
    for i, rect in enumerate(items):
        assert 0 <= rect[0] < rect[2] < canvas.winfo_width() and 0 <= rect[1] < rect[3] < canvas._margins()[2], rect
        assert not any(overlaps(rect, other) for other in items[:i]), (rect, items)
    print(f'[布局] {placement}: chart {chart.winfo_width()}x{chart.winfo_height()}, plot {canvas.winfo_width()}x{canvas.winfo_height()}')


def check_playlist(app, work):
    store = PitchStore(pitch_analysis.PITCH_OUT)
    songs = [work / f'{name}.wav' for name in ('未测', '高音', '低音')]
    for i, song in enumerate(songs):
        sf.write(song, .2*np.sin(2*np.pi*(240+i*40)*np.arange(24000)/8000), 8000)
    for song, note in zip(songs[1:], (72., 47.)):
        lead = np.repeat([62., note], [180, 120])
        r = PitchRecord(song.name, file_identity.file_id(song), 3., 'precise', lead, lead-5.)
        store.save(r)
    names = list(map(str, songs))
    root, tree = app.root, app.tree
    app.clear_list(save=False)
    app.add_paths(songs, autoplay=False)
    assert pump(root, 8., lambda: not app._grade_running)
    assert app.job is None and app.current_path == names[0] and tree.set(names[0], 'grade') == ''
    assert tree.set(names[0], 'no') == '▶'
    assert tree.set(names[1], 'grade').startswith('S') and tree.set(names[2], 'grade').endswith('S')
    assert tuple(tree.cget('columns')) == ('no', 'title', 'grade', 'dur')
    male, female = app.grade_choices['grade_male'], app.grade_choices['grade_female']
    assert male.cget('style') == 'Order.Selected.TButton' and female.cget('style') == 'Order.TButton'
    app.btn_sort_grade.invoke()
    assert app.track_order() == [names[1], names[2], names[0]]
    male.invoke()
    assert app.track_order() == [names[2], names[1], names[0]]
    female.invoke()
    assert app.track_order() == [names[2], names[1], names[0]]
    assert female.cget('style') == 'Order.Selected.TButton' and male.cget('style') == 'Order.TButton'
    app.btn_sort_grade.invoke()
    assert app.track_order() == [names[1], names[2], names[0]]
    root.update()
    assert tree._grade_font.cget('slant') == 'italic'
    chip = next(w for w in tree._grade_labels if w.winfo_ismapped() and w.cget('text') == tree.set(names[1], 'grade'))
    assert chip.cget('foreground') == GRADE_GOLD
    times = dict(x=3, y=3, rootx=chip.winfo_rootx()+3, rooty=chip.winfo_rooty()+3)
    chip.event_generate('<ButtonPress-1>', time=1000, **times)
    chip.event_generate('<ButtonRelease-1>', time=1040, **times)
    root.update()
    assert tree.selection() == (names[1],)
    with patch.object(app, 'on_tree_activate') as activate:
        chip.event_generate('<ButtonPress-1>', time=1080, **times)
        chip.event_generate('<ButtonRelease-1>', time=1110, **times)
        root.update()
        activate.assert_called_once()
    order = app.track_order()
    app.shuffle_toggle.invoke()
    assert app.v['shuffle'].get() and app.shuffle_toggle.master == app.library_tools and app.track_order() == order
    app.shuffle_toggle.invoke()
    with patch('grade_store.rate_melody', side_effect=AssertionError('playlist recalculated cached score')) as calculate:
        app.clear_list(save=False)
        app.add_paths(songs, autoplay=False, save=False)
        assert pump(root, 8., lambda: not app._grade_running)
        app.load_track(names[1], autoplay=False, prepare=False)
        assert app._record_grade is not None and app._record_grade.male.level == 'S'
        calculate.assert_not_called()
    print('[等级列表] 未播放曲目读等级；男女分别排序、原生选择和双击、随机图标、重开缓存通过')


def check_batch(app, work):
    store = pitch_analysis.pitch_store()
    tested, unmeasured, rough = (work / f'{name}.wav' for name in ('原样匹配', '可取消测音', '既有粗测'))
    paths = [str(p) for p in (tested, unmeasured, rough)]
    signal = .2*np.sin(2*np.pi*240*np.arange(24000)/8000)
    for i, p in enumerate((tested, unmeasured, rough)):
        sf.write(p, np.roll(signal, i*7), 8000)
    lead = np.full(300, 62.)
    # Same-dir PCH is matched, and an existing quick result is never overwritten.
    sidecar = tested.with_suffix('.pch')
    write_pitch(sidecar, PitchRecord(tested.name, file_identity.file_id(tested), 3., 'precise', lead, lead-5))
    coarse, _ = store.save(PitchRecord(rough.name, file_identity.file_id(rough), 3., 'quick', lead))
    snapshot = {p: p.read_bytes() for p in (sidecar, coarse, store.index)}
    app.clear_list(save=False)
    app.add_paths([rough, tested, unmeasured], autoplay=False, save=False)
    root = app.root
    assert pump(root, 8., lambda: not app._grade_running)
    assert app.tree.set(paths[0], 'grade') == 'DD' and app.tree.set(paths[2], 'grade') == ''

    started = Event()
    ended = Event()

    class CancellableJob:
        def __init__(self, path, params, **kwargs):
            assert path == paths[1] and params['pitch_mode'] == 'precise' and params['start'] == params['end'] == 0.
            self.cancelled = Event()

        def run(self, _chunk, done):
            started.set()
            assert self.cancelled.wait(8.), 'stop did not reach the active analysis'
            done(False, '已手动停止')
            ended.set()

        def stop(self):
            self.cancelled.set()

    with patch('grade_batch.AnalysisJob', CancellableJob):
        app.btn_grade_update.invoke()
        assert pump(root, 8., started.is_set)
        assert app.current_path == str(rough) and app.job is None
        app.btn_grade_update.invoke()
        assert pump(root, 8., lambda: app._grade_update is None) and ended.is_set()
        assert '已停止 2/3 · 匹配 2 · 新测 0 · 无等级 1 · 失败 0' == app.lbl_status.cget('text')
        assert app.tree.set(str(unmeasured), 'grade') == '' and not app.btn_grade_update.instate(['disabled'])

    # An unreadable target is counted, while the other exact matches remain valid.
    unmeasured.unlink()
    with patch('grade_batch.AnalysisJob', side_effect=AssertionError('existing pitches should only be matched')):
        app.btn_grade_update.invoke()
        assert pump(root, 8., lambda: app._grade_update is None)
        assert '更新完成 3/3 · 匹配 2 · 新测 0 · 无等级 1 · 失败 1' == app.lbl_status.cget('text')
    assert {p: p.read_bytes() for p in snapshot} == snapshot
    print('[批量更新] 同目录 PCH、粗测不重跑、停止传播、独立失败计数及文件保护通过')


def run_gui(work, pch, capture, scale, playlist=None):
    cfg.SETTINGS_FILE = work / 'settings.json'
    playlist_io.LAST_PLAYLIST = work / 'playlist.m3u8'
    pitch_analysis.PITCH_OUT = work / 'pitch'
    file_identity.INDEX_PATH = work / 'file_ids.sqlite3'
    audio_decode.DECODE_DIR = work / 'decoded'
    os.environ['PLAYER_SMOKE'] = '1'
    cfg.enable_dpi_awareness()
    cfg.SCALE = scale
    root = tk.Tk()
    root.attributes('-alpha', 0.)
    callback_errors = []
    root.report_callback_exception = lambda t, v, tb: callback_errors.append(f'{t.__name__}: {v}')
    app = App(root)
    wide_w = min(root.winfo_screenwidth() - cfg.px(30), cfg.px(1540))
    wide_h = min(root.winfo_screenheight() - cfg.px(80), cfg.px(750))
    try:
        root.geometry(f'{wide_w}x{wide_h}+20+24')
        app.v['auto'].set(False)
        app.v['pitch_mode'].set('precise')
        root.update()
        assert not app.pitch_distribution.winfo_ismapped() and not texts(app.pitch_canvas, 'song-range')
        path = work / '独立测试曲.pch'
        lead = np.repeat([50., 52., 59., 62., 67., np.nan], [80, 80, 160, 160, 80, 240])
        harmony = np.repeat([55., 60., 62., np.nan], [100, 100, 120, 480])
        lead_db = np.full_like(lead, -12.)
        harmony_db = np.repeat([-42., -22., -22., -120.], [100, 100, 120, 480])
        lead[625:633] = 76.
        lead[700:735] = 72.
        lead_db[700:735] = LEAD_SILENCE_DBFS - 8.  # A long enough but inaudible note must not count.
        harmony[650:657] = 80.
        harmony_db[650:657] = -22.  # passes the dB gate, but below the default duration floor
        record = PitchRecord('测试曲.wav', '1'*64, 8., 'precise', lead, harmony, (lead_db, harmony_db))
        write_pitch(path, record, expected=None)
        untouched = path.read_bytes()
        app.current_path = str(work / record.audio_name)
        job = SimpleNamespace(path=app.current_path, stopped=False, mode='precise', stems_only=False,
                              sig='test-only', cache_file=None, result=record, hits=0, total_blocks=2,
                              force=False, update_sidecar=None, cache_error=None, stems={})
        app.job = job
        for i, sl in enumerate((slice(0, 400), slice(400, 800))):
            app.on_chunk_ui(job, i, i*400, lead[sl], tuple(m[sl] for m in record.halo), 800, i == 1)
            root.update()
            assert app.pitch_canvas.song_overview is None and not app.pitch_distribution.winfo_ismapped()
        app.on_analysis_done(job, True, '')
        root.update()
        chart, plot = app.pitch_distribution, app.pitch_canvas
        s = chart.summary
        assert s is plot.song_overview and (s.lead.range_text, s.harmony.range_text) == ('D3–G4', 'C4–D4')
        assert s.lead.voiced == 560 and s.harmony.voiced == 220
        assert s.male and s.female and texts(plot, 'song-rating') == [f'男生 {s.male.text}', f'女生 {s.female.text}']
        assert plot._rating_font.cget('slant') == 'italic'
        assert all(plot.itemcget(i, 'fill') == GRADE_GOLD for i in plot.find_withtag('song-rating'))
        assert texts(plot, 'song-range') == ['主旋律 D3–G4', '和声 C4–D4']
        if scale == 1.:
            check_layout(app, 'inline')
        lead_choice, harmony_choice = (chart.track_buttons[k] for k in ('lead', 'harmony'))
        assert chart.track.get() == 'lead' and lead_choice.cget('foreground') == chart.palette.melody.line
        harmony_choice.invoke()
        root.update()
        assert chart.track.get() == 'harmony' and chart.stats is s.harmony
        assert harmony_choice.cget('foreground') == chart.palette.harmony.line
        assert lead_choice.cget('foreground') == chart.palette.text
        assert {chart.itemcget(i, 'fill') for i in chart.find_withtag('distribution-line')} == {chart.palette.harmony.line}
        lo, _, left, _, top, base, step = chart._bins
        chart._motion(SimpleNamespace(x=left+(62-lo+.5)*step, y=(top+base)/2))
        assert texts(chart, 'distribution-hover') == ['D4  ·  54.5%'] and harmony_choice.winfo_viewable()
        chart.set_overview(replace(s, harmony=None))
        assert texts(chart, 'distribution-empty') == ['未检出可统计的和声音符']
        chart.set_overview(s)
        assert chart.stats is s.harmony and not chart.find_withtag('distribution-empty') and app._record_grade == s.grade
        assert app.check_lead.winfo_viewable() and app.check_harmony.winfo_viewable()
        assert box(app.check_lead)[2] < box(app.check_harmony)[0]
        assert plot.find_withtag('melody') and plot.find_withtag('harmony')
        app.check_harmony.invoke()
        root.update()
        assert plot.find_withtag('melody') and not plot.find_withtag('harmony')
        assert cfg.load_settings()['show_harmony'] is False
        app.check_lead.invoke()
        root.update()
        assert not plot.find_withtag('curve') and chart.winfo_viewable() and chart.track.get() == 'harmony'
        app.check_harmony.invoke()
        root.update()
        assert plot.find_withtag('harmony') and not plot.find_withtag('melody')
        assert texts(plot, 'song-range') == ['和声 C4–D4'] and not texts(plot, 'song-rating')
        assert app._record_grade == s.grade and cfg.load_settings()['show_lead'] is False
        app.check_lead.invoke()
        root.update()
        assert chart.winfo_viewable() and plot.song_overview == s
        app.v['harmony_gate'].set('不过滤')
        app.on_harmony_gate()
        assert chart.summary.harmony.range_text == 'G3–D4' and chart.summary.harmony.voiced == 320
        assert chart.track.get() == 'harmony' and chart.find_withtag('note-55')
        assert chart.summary.male == s.male and chart.summary.female == s.female and chart.summary.lead == s.lead
        np.testing.assert_array_equal(plot.midi, lead)
        np.testing.assert_array_equal(plot.harmony, harmony)
        np.testing.assert_array_equal(record.harmony, harmony)
        app.v['harmony_gate'].set('-18 dB')
        app.on_harmony_gate()
        assert chart.summary == s and not chart.find_withtag('note-55')
        lead_choice.invoke()
        assert chart.track.get() == 'lead' and lead_choice.cget('foreground') == chart.palette.melody.line
        for theme, curve_style in (('深海', '原始'), ('浅色', '平滑'), ('星空', '趋势')):
            app.v['plot_theme'].set(theme)
            app.on_plot_theme()
            app.v['curve_style'].set(curve_style)
            app.on_display_style()
            root.update()
            assert chart.palette == PALETTES[theme] == plot.palette and chart.summary == s
            assert np.isnan(plot._curves[0][625:633]).all() and np.isnan(plot._curves[1][650:657]).all()
            assert np.isnan(plot._curves[0][700:735]).all()
            colors = {chart.itemcget(i, 'fill') for i in chart.find_withtag('distribution-line')}
            assert colors == {chart.palette.melody.line}
        for i in chart.find_withtag('note-62'):
            assert chart.type(i) == 'rectangle' and chart.coords(i)[1] < chart.coords(i)[3]
        lo, _, left, _, top, base, step = chart._bins
        chart._motion(SimpleNamespace(x=left+(62-lo+.5)*step, y=(top+base)/2))
        assert texts(chart, 'distribution-hover') == ['D4  ·  28.6%']
        chart._leave()
        assert not chart.find_withtag('distribution-hover')
        with patch.object(app, '_new_job', side_effect=AssertionError('opening PCH must not measure')) as no_job:
            app.open_pitch_file(path, autoplay=False)
            assert not app.player.ok and app.job is None and chart.summary == s
            app.open_settings('view')
            root.update()
            duration = app._settings_win.note_length_combo
            popup = app._settings_win
            assert popup.rating_legend.winfo_viewable() and popup.rating_legend.cget('text') == RATING_LEGEND
            assert box(popup.rating_legend)[2] <= box(popup)[2] and box(popup.rating_legend)[3] < box(popup.close_button)[1]
            assert duration.winfo_viewable() and not duration.instate(['disabled'])
            assert duration.get() == '100 ms'
            assert duration.grid_info()['row'] == app._harmony_combo.grid_info()['row']
            assert box(duration)[0] > box(app._harmony_combo)[2]
            duration.set('60 ms')
            duration.event_generate('<<ComboboxSelected>>')
            assert cfg.load_settings()['note_length'] == '60 ms'
            assert chart.summary.lead.voiced == s.lead.voiced + 8
            assert chart.summary.harmony.voiced == s.harmony.voiced + 7
            assert chart.summary.male.tenths > s.male.tenths
            duration.set('100 ms')
            duration.event_generate('<<ComboboxSelected>>')
            assert chart.summary == s
            popup.select('about')
            root.update()
            assert popup.project_link.winfo_viewable() and popup.project_link.cget('text') == PROJECT_URL + ' ↗'
            assert box(popup.project_link)[2] <= box(popup)[2] and box(popup.project_link)[3] < box(popup.close_button)[1]
            with patch('player_options.webbrowser.open') as requested:
                popup.project_link.invoke()
                requested.assert_called_once_with(PROJECT_URL)
            app.close_settings()
            app.set_transpose('+4key')
            assert app.transpose_combo.get() == '+4key'
            app.pitch_canvas.set_view(1., 7.)
            root.update()
            assert chart.summary is plot.song_overview and chart.summary == s
            app.set_transpose(0)
            assert app.transpose_combo.get() == '0key'
            assert path.read_bytes() == untouched
            minw, minh = root.minsize()
            root.geometry(f'{minw}x{minh}')
            root.update()
            check_layout(app, 'below')
            app._set_pitch_record(replace(record, mode='quick', harmony=None, levels=None))
            root.update()
            assert not chart.winfo_ismapped() and not texts(plot, 'song-range') and not texts(plot, 'song-rating')
            assert not app.check_lead.winfo_manager() and not app.check_harmony.winfo_manager()
            app.open_settings('view')
            assert app._settings_win.note_length_combo.instate(['disabled'])
            app.close_settings()
            app._discard_analysis()
            assert chart.summary is None
            print('[精细显示] 蓝/红分布独立切换、悬停与空白、评分/链接可见；不触发测音')
            root.geometry(f'{wide_w}x{wide_h}+20+24')
            root.update()
            check_playlist(app, work)
            check_batch(app, work)
            if pch:
                sample = work / pch.name
                shutil.copyfile(pch, sample)
                cached = sample.read_bytes()
                sample_record = read_pitch(sample)
                assert sample_record.mode == 'precise'
                app.clear_list(save=False)
                if playlist:
                    pitch_analysis.PITCH_OUT = work / 'existing-pch'
                    shutil.copytree(pch.parent, pitch_analysis.PITCH_OUT,
                                    ignore=lambda directory, names: [n for n in names if Path(n).suffix not in ('.pch', '.list')])
                    app.load_playlist(playlist, restore=True)
                    assert pump(root, 15., lambda: not app._grade_running)
                    wanted = next(t['path'] for t in app.tracks if Path(t['path']).name == sample_record.audio_name)
                    assert all(app.tree.set(t['path'], 'grade') for t in app.tracks if Path(t['path']).suffix.lower() in ('.mp3','.m4a')
                               and Path(t['path']).stem.casefold() in {'andy', 'melody'})
                    app.load_track(wanted, autoplay=False, prepare=False)
                else:
                    app.open_pitch_file(sample, autoplay=False)
                actual = summarize(lead_for_rating(sample_record), filter_harmony(*sample_record.halo, '-18 dB')
                                   if sample_record.levels is not None else sample_record.harmony)
                assert chart.summary == actual, (chart.summary, actual)
                if capture:
                    from PIL import ImageGrab
                    root.geometry(f'{wide_w}x{wide_h}+20+24')
                    root.attributes('-alpha', 1.)
                    root.lift()
                    root.update()
                    root.update_idletasks()
                    check_layout(app, 'inline')
                    view = plot.midi
                    n = int(30 / .01)
                    if view.size > n:
                        active = np.isfinite(view).astype(int) + 2*np.isfinite(plot.harmony).astype(int)
                        cumulative = np.r_[0, active.cumsum()]
                        begin = int((cumulative[n:]-cumulative[:-n]).argmax()) * .01
                        plot.set_view(begin, begin+30.)
                        app.seek(begin+15.)
                    root.update()
                    im = ImageGrab.grab(window=root.winfo_id(), include_layered_windows=True).convert('RGB')
                    assert im.size == (root.winfo_width(), root.winfo_height()) and im.getcolors(90) is None
                    im.save(capture, optimize=True)
                    print('[截图]', capture, im.size)
                assert sample.read_bytes() == cached
                print('[整曲缓存]', pch.name, actual.lead.range_text,
                      actual.harmony.range_text if actual.harmony else '未检出', actual.male.text, actual.female.text)
            no_job.assert_not_called()
        assert not callback_errors, callback_errors
    finally:
        app.on_close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pch', type=Path, help='optional existing precise PCH for a no-inference test')
    parser.add_argument('--capture', type=Path, help='actual Tk window PNG, requires --pch and standard DPI')
    parser.add_argument('--playlist', type=Path, help='optional existing playlist for a cache-only score preview')
    parser.add_argument('--scale', type=float, default=1.)
    args = parser.parse_args()
    if args.capture and not args.pch:
        parser.error('--capture requires --pch')
    check_scores()
    check_male_high_register()
    check_female_high_register()
    with tempfile.TemporaryDirectory(prefix='pitch-overview-') as td:
        work = Path(td)
        file_identity.INDEX_PATH = work / 'file_ids.sqlite3'
        check_cache(work)
        run_gui(work, args.pch, args.capture, args.scale, args.playlist)
    print('SONG OVERVIEW SELFTEST OK')
