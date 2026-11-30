# -*- coding: utf-8 -*-
"""Real PCH export/readback, Tk editing, and FFmpeg -> pYIN on a generated MP4."""
from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import tkinter as tk
from unittest.mock import patch

import numpy as np
import soundfile as sf

import audio_decode
import config as cfg
import file_identity
import pitch_analysis
from pitch_edit import HISTORY_LIMIT, PitchEdits, export_record
from pitch_file import FRAME_SEC, PitchRecord, read_pitch, write_pitch
from pitch_player import App
from selftest import pump
from song_overview import _male_tenths, lead_for_rating, rate_melody
import playlist_io
import stem_cache


def make_record():
    lead, harmony = (np.full(600, np.nan) for _ in range(2))
    for dest, intervals in ((lead, ((40, 120, 60.125), (150, 155, 61.5), (250, 310, 63.125),
                                    (350, 410, 65.125), (450, 500, 66.125))),
                            (harmony, ((40, 120, 72.125), (150, 155, 73.125), (180, 230, 74.125),
                                       (250, 310, 75.125), (350, 410, 76.125)))):
        for a, b, note in intervals:
            dest[a:b] = note
    meters = np.full(600, -12.), np.full(600, -30.)
    meters[1][180:230] = -48.
    return PitchRecord("编辑对照.wav", "0" * 64, 6., "precise", lead, harmony, meters)


def check_model(record):
    x = PitchEdits(record)
    assert not x.erase(0, (51, 71), (70, 73))  # Only the other track lies inside this box.
    assert x.erase(0, (70, 72), (51, 55))  # Reverse drag, both pitches in the box.
    assert np.isnan(x.tracks[0][51:71]).all() and x.tracks[0][50] == 60.125
    np.testing.assert_array_equal(x.tracks[1], record.harmony)
    assert x.undo() and not x.dirty and x.redo() and x.dirty
    assert x.pencil(0, [(54, 63), (62, 64), (56, 68)])
    np.testing.assert_allclose(x.tracks[0][56:63], np.linspace(68., 64., 7), rtol=0, atol=1e-12)
    assert x.undo() and x.pencil(0, [(54, 64)]) and not x.redo()
    assert x.swap((345, 75), (405, 77)) == (False, 56)
    assert x.swap((345, 64), (420, 77)) == (True, 0)
    assert x.tracks[0][360] == 76.125 and x.tracks[1][360] == 65.125
    assert x.swap((444, 66), (510, 67)) == (True, 0)
    assert np.isnan(x.tracks[0][470]) and x.tracks[1][470] == 66.125
    x = PitchEdits(record)
    for i in range(HISTORY_LIMIT + 5):
        assert x.pencil(1, [(440 + i, 68)])
    assert all(x.undo() for _ in range(HISTORY_LIMIT)) and not x.undo()
    assert np.isfinite(x.tracks[1][440:445]).all() and np.isnan(x.tracks[1][445:465]).all()
    assert all(x.redo() for _ in range(HISTORY_LIMIT)) and not x.redo()
    assert HISTORY_LIMIT == 20
    mask = np.zeros(record.frames, dtype=bool)
    mask[256:306] = True  # The short remainders still belong in a raw export.
    out = export_record(record, None, suspect=mask)
    assert out.levels is None and out.frames == record.frames and out.suspects_filtered
    np.testing.assert_array_equal(out.lead, record.lead)
    np.testing.assert_array_equal(out.harmony, np.where(mask, np.nan, record.harmony))
    raw = export_record(record, None)
    assert not raw.suspects_filtered
    np.testing.assert_array_equal(raw.lead, record.lead)
    np.testing.assert_array_equal(raw.harmony, record.harmony)
    stroke = PitchEdits(record)
    assert stroke.pencil(1, [(160., 68.1), (165., 73.3), (172., 78.8)])
    assert stroke.pencil(1, [(238., 68.3), (245., 75.4)])
    mask[160:173] = True
    saved = export_record(record, stroke, suspect=mask)
    np.testing.assert_array_equal(saved.harmony[160:173], stroke.tracks[1][160:173])
    np.testing.assert_array_equal(saved.harmony[238:246], stroke.tracks[1][238:246])
    mapped = [_male_tenths(i) for i in range(50, 101)]
    assert sorted(mapped) == mapped and all(0 <= k-i <= 2 for i, k in enumerate(mapped, 50))
    assert mapped[19] == 71 and mapped[25:] == list(range(75, 101))
    print("编辑数据：每帧仅一个音高、分轨擦除、框选冲突保护、20 步撤销和重做；导出保留原值和短笔迹。", flush=True)


def check_editor(app, root, folder, record, song):
    raw_path = song.with_suffix(".pch")
    write_pitch(raw_path, record)
    orig = raw_path.read_bytes()
    app.v["auto"].set(False)
    app.v["pitch_mode"].set("precise")
    app.open_pitch_file(raw_path, autoplay=False)
    root.update()
    assert app._pitch_record is not None and app.player.ok
    canvas = app.pitch_canvas
    chart = app.pitch_distribution
    chart.track_buttons["harmony"].invoke()
    app.v["curve_style"].set("平滑")
    app.on_display_style()
    app.v["harmony_gate"].set("-24 dB")
    app.on_harmony_gate()
    app.v["note_length"].set("100 ms")
    app.on_note_length()
    before = chart.summary
    assert chart.stats.fraction(75) > 0 and chart.stats.fraction(74) == 0.
    mask = np.zeros(record.frames, dtype=bool)
    mask[256:306] = True
    app._suspect_mask = mask
    app.v["hide_suspect_harmony"].set(True)
    app.on_hide_suspect_harmony()
    assert np.isnan(canvas.harmony[260]) and canvas.harmony[252] == 75.125
    assert np.isnan(canvas._curves[1][250:310]).all()
    assert chart.summary is canvas.song_overview and chart.summary.grade is before.grade
    assert chart.stats.fraction(75) == 0. and chart.stats.fraction(72) == 80 / chart.stats.voiced
    assert chart.stats.voiced == before.harmony.voiced - 60
    app.v["hide_suspect_harmony"].set(False)
    app.on_hide_suspect_harmony()
    assert chart.stats == before.harmony
    app.v["hide_suspect_harmony"].set(True)
    app.on_hide_suspect_harmony()
    assert chart.stats.fraction(75) == 0.
    app.edit_toggle.invoke()
    root.update()
    normal = root.geometry()
    w, h = root.minsize()
    root.geometry(f"{w}x{h}")
    root.update()
    bar = app.edit_bar
    assert bar.winfo_ismapped() and bar.master is app.edit_toggle.master is app._curve_toolbar
    y_centers = {b.winfo_rooty() + b.winfo_height()//2 for b in app._edit_buttons.values()}
    assert len(y_centers) == 1 and abs(y_centers.pop() - (app.edit_toggle.winfo_rooty() + app.edit_toggle.winfo_height()//2)) <= 2
    for b in app._edit_buttons.values():
        assert b.winfo_ismapped() and b.winfo_width() >= b.winfo_reqwidth()
        assert b.winfo_x() + b.winfo_width() <= bar.winfo_width()
        assert b.winfo_y() + b.winfo_height() <= bar.winfo_height()
    root.geometry(normal)
    root.update()
    assert canvas._curves[1][260] == 75.125  # Edit mode exposes raw data for corrections.
    canvas.set_view(0., 6., 53., 86.)

    def gesture(key, *coords):
        app._edit_buttons[key].invoke()
        root.update()
        xy = [(round(canvas._tx(t)), round(canvas._ty(m))) for t, m in coords]
        canvas.event_generate("<ButtonPress-1>", x=xy[0][0], y=xy[0][1])
        for x, y in xy[1:]:
            canvas.event_generate("<Motion>", x=x, y=y, state=0x0100)
        if key.startswith("erase") or key == "swap":
            guide = canvas.find_withtag("edit-guide")
            assert len(guide) == 1 and canvas.type(guide[0]) == "rectangle"
            assert canvas.coords(guide[0]) == [min(xy[0][0], xy[-1][0]), min(xy[0][1], xy[-1][1]),
                                              max(xy[0][0], xy[-1][0]), max(xy[0][1], xy[-1][1])]
        canvas.event_generate("<ButtonRelease-1>", x=xy[-1][0], y=xy[-1][1])
        root.update()

    gesture("erase_lead", (.64, 56.), (.78, 75.))
    edits = app._pitch_edits
    assert np.isnan(edits.tracks[0][65:77]).all() and edits.tracks[1][70] == 72.125
    gesture("erase_harmony", (1.06, 75.), (.93, 57.))
    assert np.isnan(edits.tracks[1][94:105]).all() and edits.tracks[0][100] == 60.125
    gesture("pencil_lead", (1.61, 61.13), (1.72, 62.47), (1.84, 61.75))
    blue = edits.tracks[0][163:182].copy()
    assert np.isfinite(blue).all() and blue[9] > blue[0] + .5 and blue[9] > blue[-1] + .4
    assert np.any(np.abs(blue - np.rint(blue)) > .1)
    gesture("pencil_harmony", (1.95, 76.17), (2.05, 79.32), (2.13, 77.64))
    red = edits.tracks[1][196:212].copy()
    assert np.isfinite(red).all() and red[9] > red[0] + 1.5 and red[9] > red[-1] + .8
    assert np.any(np.abs(red - np.rint(red)) > .1)
    gesture("pencil_lead", (4.31, 62.17), (4.36, 63.47))  # Shorter than the 100 ms chart gate.
    gesture("pencil_harmony", (2.84, 71.25), (2.99, 71.68))  # Manual edit overlaps a suspect mask.
    gesture("swap", (3.45, 75.), (4.15, 78.))
    assert edits.tracks[0][370] == 65.125 and "框外" in app.lbl_status.cget("text")
    gesture("swap", (3.45, 64.), (4.15, 78.))
    assert edits.tracks[0][370] == 76.125 and edits.tracks[1][370] == 65.125
    app._edit_buttons["undo"].invoke()
    assert edits.tracks[0][370] == 65.125
    app._edit_buttons["redo"].invoke()
    assert edits.tracks[1][370] == 65.125
    with patch("pitch_player.messagebox.askyesno", return_value=False) as confirm:
        assert not app.clear_list()
        confirm.assert_called_once()
    app.edit_toggle.invoke()
    assert not app.edit_bar.winfo_manager() and edits.dirty
    app.on_display_style()
    np.testing.assert_array_equal(canvas._curves[0][163:182], blue)
    np.testing.assert_array_equal(canvas._curves[1][196:212], red)
    assert np.isnan(canvas._curves[0][432:435]).all() and np.isfinite(edits.tracks[0][432:435]).all()
    assert np.isfinite(canvas._curves[1][286:295]).all()
    assert chart.stats.fraction(71) > 0.
    app.v["show_harmony"].set(False)  # Cosmetic toggle must not drop the entire saved red track.
    app.on_track_visibility()
    path = folder / "实际导出.pch"
    with (patch("pitch_player.filedialog.asksaveasfilename", return_value=str(path)) as dialog,
          patch("pitch_player.messagebox.askyesno", side_effect=AssertionError("export asked for confirmation"))):
        app.btn_export_pitch.invoke()
        assert dialog.call_args.kwargs["initialfile"].endswith("_导出.pch")
    result = read_pitch(path)
    assert not edits.dirty and raw_path.read_bytes() == orig
    assert result.audio_name == record.audio_name and result.sha256 == record.sha256
    assert result.levels is None and result.frames == record.frames and result.duration == 6. and result.suspects_filtered
    assert np.isnan(result.lead[65:77]).all() and np.isnan(result.harmony[94:105]).all()
    np.testing.assert_array_equal(result.lead, edits.tracks[0])
    np.testing.assert_array_equal(result.harmony, np.where(mask & ~edits.authored[1], np.nan, edits.tracks[1]))
    np.testing.assert_array_equal(result.lead[150:155], record.lead[150:155])
    np.testing.assert_array_equal(result.harmony[150:155], record.harmony[150:155])
    np.testing.assert_array_equal(result.harmony[180:194], record.harmony[180:194])
    np.testing.assert_array_equal(result.harmony[196:212], red)
    np.testing.assert_array_equal(result.lead[163:182], blue)
    assert result.harmony[252] == 75.125 and np.isnan(result.harmony[260]) and result.lead[270] == 63.125
    assert result.harmony[55] == 72.125 and result.lead[55] == 60.125
    assert (result.lead[370], result.harmony[370]) == (76.125, 65.125)
    app.v["curve_style"].set("趋势")
    app.on_display_style()
    app.v["harmony_gate"].set("-12 dB")
    app.on_harmony_gate()
    app.v["note_length"].set("250 ms")
    app.on_note_length()
    other_settings = folder / "不同画法与门限.pch"
    with patch("pitch_player.filedialog.asksaveasfilename", return_value=str(other_settings)):
        app.btn_export_pitch.invoke()
    assert other_settings.read_bytes() == path.read_bytes()
    alone = folder / "offline"
    alone.mkdir()
    shutil.copyfile(path, alone / "孤立.pch")
    app.open_pitch_file(alone / "孤立.pch", autoplay=False)
    assert not app.player.ok and app.btn_export_pitch.instate(["!disabled"])
    assert app.v["hide_suspect_harmony"].get() and "已保存" in app.suspect_status.get()
    app.v["note_length"].set("不按时长过滤")
    app.on_note_length()
    path2 = alone / "离线重导出.pch"
    with (patch("pitch_player.filedialog.asksaveasfilename", return_value=str(path2)),
          patch("pitch_player.messagebox.askyesno", side_effect=AssertionError("filtered PCH asked again"))):
        app.btn_export_pitch.invoke()
    np.testing.assert_array_equal(read_pitch(path2).harmony, result.harmony)
    print("Tk：红线与分布联动；手绘和擦除正确；PCH 导出在不同画法、音量门限和时长门限下逐字节一致。", flush=True)


def check_mp4(app, root, folder):
    video = folder / "音频短于画面.MP4"
    mute = folder / "无音轨.mp4"
    base = [str(audio_decode.FFMPEG), "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
            "color=c=black:s=96x64:r=20:d=3.6"]
    subprocess.run([*base, "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=2.1",
                    "-c:v", "mpeg4", "-c:a", "aac", str(video)], check=True, timeout=15)
    subprocess.run([*base, "-an", "-c:v", "mpeg4", str(mute)], check=True, timeout=15)
    original = video.read_bytes()
    estimate = audio_decode.probe_duration(video)
    assert 3.5 < estimate < 3.8, estimate
    app.v["pitch_mode"].set("quick")
    app.v["method"].set("pyin")
    app.open_inputs([video], autoplay=False)
    app.load_track(video, autoplay=False, prepare=False)
    assert app.player.ok and 2.05 < app.player.duration < 2.2, app.player.load_error
    source = audio_decode.DecodedSource.open(video)
    assert source.path.lower().endswith(".wav") and source.samplerate == 44100
    assert audio_decode.probe_duration(video) == app.player.duration == source.frames / source.samplerate
    with patch("audio_decode.subprocess.run", side_effect=AssertionError("existing PCM should not decode again")):
        assert audio_decode.DecodedSource.open(video).path == source.path
    app.start_analysis()
    assert pump(root, 40, lambda: app.job is None and app._pitch_record is not None), app._log_buf
    record = app._pitch_record
    assert record.mode == "quick" and record.audio_name == video.name
    assert 68.7 < np.nanmedian(record.lead) < 69.3 and record.harmony is None
    assert record.sha256 == file_identity.file_id(video, refresh=True) and video.read_bytes() == original
    app.edit_toggle.invoke()
    assert app._edit_buttons["erase_harmony"].instate(["disabled"]) and app._edit_buttons["swap"].instate(["disabled"])
    app.edit_toggle.invoke()
    try:
        audio_decode.DecodedSource.open(mute)
    except RuntimeError as exc:
        assert "MP4" in str(exc) and "音轨" in str(exc)
    else:
        raise AssertionError("silent MP4 accepted")
    print(f"MP4：实测画面 {estimate:.2f}s、音频 {record.duration:.3f}s，pYIN 中位 MIDI {np.nanmedian(record.lead):.2f}；缓存复用、无音轨提示通过。", flush=True)


def main(folder, ffmpeg, anchor):
    cfg.SETTINGS_FILE = folder / "settings.json"
    audio_decode.DECODE_DIR = str(folder / "decoded")
    audio_decode.FFMPEG = str(ffmpeg)
    file_identity.INDEX_PATH = folder / "index.sqlite3"
    playlist_io.LAST_PLAYLIST = folder / "playlist.m3u8"
    pitch_analysis.PITCH_OUT = folder / "pitch"
    stem_cache.STEMS_OUT = folder / "old-stems"
    os.environ["PLAYER_SMOKE"] = "1"
    song = folder / "编辑对照.wav"
    sf.write(song, np.zeros(6 * 44100, dtype=np.float32), 44100)
    record = replace(make_record(), sha256=file_identity.file_id(song, refresh=True))
    check_model(record)
    if anchor:
        pch = read_pitch(anchor)
        grade = rate_melody(lead_for_rating(pch))
        assert (grade.male.tenths, grade.female.tenths) == (71, 60), grade
        print(f"{anchor.name}：男 {grade.male.value:.1f}，女 {grade.female.value:.1f}", flush=True)
    root = tk.Tk()
    root.attributes("-alpha", 0.)
    errors = []
    root.report_callback_exception = lambda t, v, tb: errors.append(str(v))
    app = App(root)
    try:
        check_editor(app, root, folder, record, song)
        check_mp4(app, root, folder)
        assert not errors, errors
    finally:
        with patch("pitch_player.messagebox.askyesno", return_value=True):
            app.on_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, default=Path(audio_decode.FFMPEG))
    parser.add_argument("--anchor", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="pitch-edit-", dir=args.work_dir) as tmp:
        main(Path(tmp), args.ffmpeg.resolve(strict=True), args.anchor)
