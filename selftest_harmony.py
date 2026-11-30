# -*- coding: utf-8 -*-
"""Deterministic synthetic and real Tk checks for the reversible harmony switch."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shutil
import tempfile
from threading import Event
import tkinter as tk
from unittest.mock import patch

import numpy as np
import soundfile as sf

import audio_decode
import config as cfg
import file_identity
from harmony_suspect import ROLES, suspect_frames
import pitch_analysis
from pitch_display import STYLES
from pitch_file import FRAME_SEC, PitchRecord, read_pitch, write_pitch
from pitch_player import App
from pitch_separation import SEP_SR
import playlist_io
from selftest import pump
import stem_cache


def fixture(folder):
    """Two copied sources and four decoys: independent, weak, blended, one partial."""
    n = SEP_SR * 2
    t = np.arange(n) / SEP_SR
    fade = np.minimum(1., np.maximum(0., np.minimum(t - .18, 1.82 - t) * 10))
    p = 2 * np.pi * 440 * t
    q = p + 1.6 * np.sin(2 * np.pi * 4.7 * t) + .8
    synth = (.19 * np.sin(p) + .10 * np.sin(2 * p + .8) + .074 * np.sin(3 * p + .3)
             + .043 * np.sin(4 * p + 1.5)) * fade
    other = (.13 * np.sin(q) + .054 * np.sin(2 * q + 2) + .026 * np.sin(3 * q + .9)) * fade
    single = .2 * np.sin(p) * fade
    quiet = np.zeros_like(t)
    tracks = {
        "instrumental": (synth, synth, quiet, .14 * synth, synth, single),
        "lead": (quiet, quiet, synth, quiet, quiet, quiet),
        "harmony": (.23 * synth, .37 * other, .20 * synth, synth, .23 * synth + .51 * other, .23 * single),
    }
    paths = {role: folder / f"{role}.wav" for role in ROLES}
    streams = {}
    for role, sections in tracks.items():
        wav = np.concatenate(sections).astype(np.float32)
        streams[role] = np.column_stack((wav, .78 * wav))
        sf.write(paths[role], streams[role], SEP_SR, subtype="FLOAT")
    vocals = streams["lead"] + streams["harmony"]
    sf.write(folder / "vocals.wav", vocals, SEP_SR, subtype="FLOAT")
    song = folder / "合成对照片段.wav"
    sf.write(song, vocals + streams["instrumental"], SEP_SR, subtype="FLOAT")
    midi = np.tile(np.r_[np.full(21, np.nan), np.full(158, 69.), np.full(21, np.nan)], len(tracks["lead"]))
    lead = np.where(np.isfinite(midi), 57., np.nan)
    frames = len(midi)
    rec = PitchRecord(song.name, file_identity.file_id(song, refresh=True), frames * FRAME_SEC, "precise", lead, midi)
    write_pitch(song.with_suffix(".pch"), rec)
    return song, rec, paths


def check_detector(rec, paths):
    before = rec.harmony.copy()
    mask = suspect_frames(paths, rec.harmony)
    groups = mask.reshape(6, -1).sum(axis=1).tolist()
    assert groups[0] >= 135 and groups[2] >= 135 and all(groups[i] == 0 for i in (1, 3, 4, 5)), groups
    assert not mask[~np.isfinite(rec.harmony)].any()
    assert suspect_frames(paths, rec.harmony, lambda: True) is None
    np.testing.assert_array_equal(rec.harmony, before)
    try:
        suspect_frames(paths, rec.harmony[:-4])
    except ValueError:
        pass
    else:
        raise AssertionError("incorrect PCH timebase was accepted")
    print("合成分轨遮罩帧数（伴奏串音、同音独立、主唱残留、弱参考、混合、单一泛音）：", groups, flush=True)
    return mask


def check_window(folder, song, rec, expected):
    os.environ["PLAYER_SMOKE"] = "1"
    root = tk.Tk()
    root.attributes("-alpha", 0.)
    errors = []
    root.report_callback_exception = lambda t, v, tb: errors.append(str(v))
    app = App(root)
    try:
        app.v["auto"].set(False)
        app.v["pitch_mode"].set("precise")
        app.v["note_length"].set("不按时长过滤")  # Isolate the leakage mask; selftest_edit covers combined filters.
        app.load_track(str(song), autoplay=False, prepare=False)
        app.open_settings("view")
        root.update()
        canvas = app.pitch_canvas
        check = app._settings_win.suspect_check
        assert check.cget("text") == "去除疑似和声" and not app.v["hide_suspect_harmony"].get()
        assert check.instate(["!disabled"])
        chart = app.pitch_distribution
        chart.track.set("harmony")
        prepared, summary = app._prepared_tracks, chart.summary
        assert chart.stats is summary.harmony
        filtered = np.where(expected, np.nan, rec.harmony)
        inputs = [song, song.with_suffix(".pch"), *folder.glob("*.wav")]
        payload = {p: p.read_bytes() for p in inputs}
        with patch.object(pitch_analysis.AnalysisJob, "start", side_effect=AssertionError("toggle triggered separation")):
            recipe = app._new_job(stems_only=True).recipe_sig
            bundle = stem_cache.StemBundle(rec.sha256, recipe, "precise", SEP_SR * round(rec.duration), app._stem_workspace)
            cache = stem_cache.STEMS_OUT / bundle.relative
            cache.mkdir(parents=True)
            for role in bundle.roles:
                shutil.copyfile(folder / f"{role}.wav", cache / f"{role}.wav")
            (cache / "ready.json").write_text(json.dumps(bundle.manifest), encoding="utf-8")
            check.invoke()
            assert pump(root, 10, lambda: app._suspect_job is None), app.suspect_status.get()
            assert cfg.load_settings()["hide_suspect_harmony"] is True
            np.testing.assert_array_equal(app._suspect_mask, expected)
            np.testing.assert_array_equal(canvas.harmony, filtered)
            assert app._prepared_tracks[0] is prepared[0] and app._prepared_tracks[1] is not prepared[1]
            assert chart.summary is canvas.song_overview and chart.summary.lead == summary.lead
            assert chart.summary.grade is summary.grade
            assert chart.stats.voiced == summary.harmony.voiced - expected.sum()
            assert chart.stats.fraction(69) == 1.
            np.testing.assert_array_equal(canvas.midi, rec.lead)
            for style in STYLES:
                canvas.set_display_style(style)
                visible = lambda role: np.concatenate([tr.times for tr in canvas._traces if tr.role == role])
                processed = visible("harmony")
                assert not expected[np.rint(processed / FRAME_SEC).astype(int)].any(), style
                # Neither preview nor playback may draw a bridge over the suppressed time.
                for tr in canvas._traces:
                    if tr.role == "harmony":
                        a, b = np.rint(tr.times[[0, -1]] / FRAME_SEC).astype(int)
                        assert not expected[a:b+1].any(), style
                blue = visible("melody").copy()
                check.invoke()
                assert chart.stats == summary.harmony and visible("harmony").size > processed.size, style
                np.testing.assert_array_equal(canvas.harmony, rec.harmony)
                np.testing.assert_array_equal(visible("melody"), blue)
                check.invoke()
                assert chart.stats.voiced == summary.harmony.voiced - expected.sum() and app._suspect_job is None
                np.testing.assert_array_equal(canvas.harmony, filtered)
            assert all(path.read_bytes() == data for path, data in payload.items())
            alone = folder / "alone" / "曲线.pch"
            alone.parent.mkdir()
            shutil.copyfile(song.with_suffix(".pch"), alone)
            app.open_pitch_file(alone, autoplay=False)
            assert not app.player.ok and pump(root, 10, lambda: app._suspect_job is None), app.suspect_status.get()
            np.testing.assert_array_equal(canvas.harmony, filtered)
            shutil.rmtree(cache)  # Remove this test's cache to exercise a truly offline raw PCH.
            app.open_pitch_file(alone, autoplay=False)
            assert pump(root, 10, lambda: app._suspect_job is None), app.suspect_status.get()
            assert app._suspect_mask is None and "缺少原音频" in app.suspect_status.get()
            np.testing.assert_array_equal(canvas.harmony, rec.harmony)
            with (patch("pitch_player.filedialog.asksaveasfilename") as dialog,
                  patch("pitch_player.messagebox.askyesno", side_effect=AssertionError("unexpected export prompt"))):
                app.btn_export_pitch.invoke()
                dialog.assert_not_called()
                assert "未导出" in app.lbl_status.cget("text")
        assert not errors, errors
        print("Tk：三种画法和和声分布一起去除／恢复；主旋律与评分不变；离线 PCH 可复用分轨。", flush=True)
    finally:
        app.on_close()


def check_automatic_export(folder, song, rec, expected, *, cuda=False):
    cfg.SETTINGS_FILE = folder / "auto-settings.json"
    stem_cache.STEMS_OUT = folder / "auto-test" / "old-stems"
    root = tk.Tk()
    root.attributes("-alpha", 0.)
    errors = []
    root.report_callback_exception = lambda t, v, tb: errors.append(str(v))
    app = App(root)
    release = Event()
    seen = []

    class TestSeparator:
        def __init__(self, settings, directory, log, *, stop_check):
            assert settings["pitch_mode"] == "precise"
            seen.append(settings["pitch_mode"])

        def run(self, audio):
            assert release.wait(12), "test did not allow the worker to proceed"
            assert len(audio) == round(rec.duration * SEP_SR)
            return {role: sf.read(folder / f"{role}.wav", dtype="float32", always_2d=True)[0]
                    for role in ("instrumental", "vocals", "lead", "harmony")}

        def close(self):
            pass

    mock_split = nullcontext() if cuda else patch("pitch_separation.StemSeparator", TestSeparator)
    try:
        app.v["auto"].set(False)
        app.v["pitch_mode"].set("quick")  # Loaded precise PCH still needs precise, not MDX, stems.
        app.v["note_length"].set("不按时长过滤")
        app.load_track(str(song), autoplay=False, prepare=False)
        app.open_settings("view")
        root.update()
        raw = song.with_suffix(".pch").read_bytes()
        out = folder / "自动筛选后导出.pch"
        with (mock_split, patch("f0_engine.infer_midi", side_effect=AssertionError("pitch rerun")) as f0,
              patch("pitch_player.filedialog.asksaveasfilename", return_value=str(out)) as picker,
              patch("pitch_player.messagebox.askyesno", side_effect=AssertionError("unexpected export prompt"))):
            app._settings_win.suspect_check.invoke()
            app.btn_export_pitch.invoke()
            picker.assert_called_once()
            assert app._pending_pitch_export is not None and not out.exists()
            assert pump(root, 10, lambda: app._suspect_split is not None), app.suspect_status.get()
            job = app._suspect_split
            assert job.stems_only and job.recipe == "precise"
            release.set()
            assert pump(root, 135 if cuda else 12, lambda: out.exists() or bool(app._suspect_problem)), app._log_buf
            assert out.is_file(), (app.suspect_status.get(), app._log_buf)
            assert job.stems and app._pending_pitch_export is None and app._suspect_mask is not None
            if not cuda:
                assert seen == ["precise"]
                np.testing.assert_array_equal(app._suspect_mask, expected)
            result = read_pitch(out)
            assert result.suspects_filtered and result.sha256 == rec.sha256
            np.testing.assert_array_equal(result.harmony, np.where(app._suspect_mask, np.nan, rec.harmony))
            np.testing.assert_array_equal(result.lead, rec.lead)
            f0.assert_not_called()
        assert song.with_suffix(".pch").read_bytes() == raw and not errors, errors
        print(("真实 CUDA 分轨" if cuda else "合成分轨") + "：勾选自动准备，保存只选文件名，筛选就绪自动写并读回 PCH；不重测音高。", flush=True)
    finally:
        release.set()
        app.on_close()


def run(folder, with_ui, cuda=False):
    cfg.SETTINGS_FILE = folder / "settings.json"
    audio_decode.DECODE_DIR = str(folder / "decoded")
    file_identity.INDEX_PATH = folder / "index.sqlite3"
    playlist_io.LAST_PLAYLIST = folder / "playlist.m3u8"
    pitch_analysis.PITCH_OUT = folder / "pitch"
    stem_cache.STEMS_OUT = folder / "old-stems"
    song, rec, paths = fixture(folder)
    mask = check_detector(rec, paths)
    if with_ui:
        check_window(folder, song, rec, mask)
        check_automatic_export(folder, song, rec, mask, cuda=cuda)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--detector-only", action="store_true")
    parser.add_argument("--cuda", action="store_true", help="exercise both installed BS-RoFormer stages on the synthetic input")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="pitch-harmony-", dir=args.work_dir) as temp:
        run(Path(temp), not args.detector_only, args.cuda)
