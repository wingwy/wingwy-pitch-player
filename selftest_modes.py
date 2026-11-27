# -*- coding: utf-8 -*-
"""用真实歌曲片段测试三个入口、模型路径、双线和缓存。需要可用的 CUDA。"""
from __future__ import annotations

import argparse
from contextlib import closing
import os
from pathlib import Path
import shutil
import subprocess
import sqlite3
import tempfile
import time
import tkinter as tk
from tkinter import ttk
from unittest.mock import patch

import numpy as np
import soundfile as sf

import audio_decode
import config as CFG
import f0_engine
import file_identity
import pitch_analysis
import pitch_separation
import playlist_io
import stem_cache
from pitch_file import read_pitch
from pitch_player import App, HAS_DND
from selftest import pump


def descendants(widget):
    for child in widget.winfo_children():
        yield child
        yield from descendants(child)


def run(original, start, directory, *, compare_crepe=False):
    CFG.SETTINGS_FILE = directory / "settings.json"
    pitch_analysis.PITCH_OUT = directory / "pitch"
    file_identity.INDEX_PATH = directory / "file_ids.sqlite3"
    stem_cache.STEMS_OUT = directory / "stems"
    playlist_io.LAST_PLAYLIST = directory / "playlist.m3u8"
    audio_decode.DECODE_DIR = directory / "decoded"
    song = directory / "实测 音乐.wav"
    seconds = 16
    subprocess.run([audio_decode.FFMPEG, "-v", "error", "-ss", str(start), "-i", str(original),
                    "-t", str(seconds), "-ar", "48000", "-ac", "2", str(song)], check=True)
    alternate = directory / "备选 人声.onnx"
    shutil.copyfile(CFG.model_path(CFG.DEFAULTS["mdx_model"]), alternate)

    if HAS_DND:
        from tkinterdnd2 import TkinterDnD
        root = TkinterDnD.Tk()
    else:
        root = tk.Tk()
    root.attributes("-alpha", 0.0)
    app = App(root)
    assert not app.v["save_stems"].get()
    app.on_volume(0)
    app.v["loop_mode"].set("单曲循环")  # 不切到其他音频，使用真实声卡但静音。
    app.v["reveal"].set(False)
    app.v["chunk"].set("10")
    app.open_settings()
    root.update()
    radios = {str(w.cget("value")): w for w in descendants(app._settings_win) if isinstance(w, ttk.Radiobutton)}
    assert set(radios) == set(CFG.PITCH_MODES)
    assert app.lbl_harmony.cget("text") == "和声（开启精细测音后显示）"
    assert all(w.instate(["disabled"]) for group in app._model_controls.values() for w in group)
    browse = app._model_controls["mdx_model"][1]
    with patch("pitch_player.filedialog.askopenfilename", return_value=str(alternate)) as picker:
        browse.invoke()
        picker.assert_not_called()
        radios["mdx"].invoke()
        assert browse.instate(["!disabled"])
        browse.invoke()
        picker.assert_called_once()
    radios["quick"].invoke()
    assert browse.instate(["disabled"]) and CFG.load_settings()["mdx_model"] == str(alternate)
    assert not app.stem_buttons["harmony"].winfo_manager()
    canvas = app.pitch_canvas

    def done(mode):
        return app.job is None and app._auto_timer is None and app._pending_job is None and (
            bool(app._done_sig) or f"{CFG.PITCH_MODES[mode]}失败" in app.lbl_status.cget("text"))

    def require_done(mode, since):
        assert pump(root, 150, until=lambda: done(mode)), (app.lbl_status.cget("text"), app._log_buf)
        assert app._done_sig, (app.lbl_status.cget("text"), app._log_buf)
        assert not any("回调错误" in line for line in app._log_buf), app._log_buf
        assert len(canvas.times) == 1600 and canvas.times[1000] == 10.0
        voiced = int(np.isfinite(canvas.midi).sum())
        harmony = int(np.isfinite(canvas.harmony).sum())
        assert voiced > 200
        if mode == "precise":
            mask = np.isfinite(canvas.harmony) & np.isfinite(canvas.midi)
            assert harmony > 20 and (np.abs(canvas.harmony[mask] - canvas.midi[mask]) > 0.9).sum() > 10
            items = canvas.find_withtag("harmony")
            assert items and all(canvas.itemcget(i, "fill") == canvas.palette.harmony.line for i in items)
        else:
            assert not harmony and not canvas.find_withtag("harmony")
        print(f"[{mode}] {time.perf_counter() - since:.2f}s, {voiced} lead / {harmony} harmony voiced frames", flush=True)

    t = time.perf_counter()
    app.add_paths([str(song)])
    require_done("quick", t)
    assert not app._stem_paths, "快速测音不应自动分离"
    quick_sig = app._done_sig
    assert app._new_job(stems_only=True).models == {"mdx_model": str(alternate)}
    app.seek(0.5)
    app.stem_buttons["instrumental"].invoke()
    assert pump(root, 120, until=lambda: app.job is None and app._stem_role == "instrumental"), app.lbl_status.cget("text")
    assert set(app._stem_paths) == {"instrumental", "vocals"} and app._done_sig == quick_sig
    assert not list(directory.glob(f"{song.stem}_*.wav")) and not stem_cache.STEMS_OUT.exists()
    assert all(p.is_relative_to(directory / "stem-work") for p in app._stem_paths.values())
    assert app.player.playing and app.player.position() > 0.5
    app.stem_buttons["mix"].invoke()
    assert app.player.sr == 48000
    print("[quick] 模型栏禁用；试听沿用去背景页保存的模型，不改快速音高")

    app.seek(0.5)
    if not app.player.playing:
        app.toggle_play()
    t = time.perf_counter()
    radios["mdx"].invoke()
    assert not app._model_controls["mdx_model"][1].instate(["disabled"])
    assert app._model_controls["harmony_model"][1].instate(["disabled"])
    pump(root, 0.30)
    assert app.player.playing and app.player.position() > 0.6, "切换模式中断了原声播放"
    assert app.job is None and app._pitch_record.mode == "quick"
    with patch.object(pitch_separation, "StemSeparator", side_effect=AssertionError("没有复用已生成的 MDX 分轨")):
        app.btn_remeasure.invoke()
        require_done("mdx", t)
    mdx_sig = app._done_sig

    t = time.perf_counter()
    radios["precise"].invoke()
    app.save_stems_toggle.invoke()
    assert CFG.load_settings()["save_stems"] is True and not app._stem_paths
    assert app._pitch_record.mode == "mdx" and app.job is None
    assert all(not app._model_controls[k][1].instate(["disabled"]) for k in ("vocal_model", "harmony_model"))
    stage1 = []
    real = pitch_separation.StemSeparator._run_stage

    def trace_stage(self, stage, audio, input_name):
        if input_name == "mix.wav":
            assert stage is self.stages[0]
            result = real(self, stage, audio, input_name)
            stage1.append(result[0].copy())
        else:
            assert stage is self.stages[1] and input_name == "stage1_vocals.wav"
            np.testing.assert_array_equal(stage1.pop(), audio)
            result = real(self, stage, audio, input_name)
        return result

    with patch.object(pitch_separation.StemSeparator, "_run_stage", trace_stage):
        app.btn_remeasure.invoke()
        require_done("precise", t)
    assert pump(root, 10, until=lambda: not app._saving_stems and "已保存 3 条" in app.lbl_status.cget("text"))
    automatically_saved = {p.name: p for p in directory.glob(f"{song.stem}_*.wav")}
    assert set(automatically_saved) == {f"{song.stem}_{role}.wav" for role in ("instrument", "main", "second")}
    app.save_stems_toggle.invoke()
    assert CFG.load_settings()["save_stems"] is False and all(p.is_file() for p in automatically_saved.values())
    assert not stage1 and app.stem_buttons["harmony"].winfo_manager()
    precise_sig = app._done_sig
    assert precise_sig != mdx_sig
    lead, harmony = canvas.midi.copy(), canvas.harmony.copy()
    app.v["harmony_gate"].set("不过滤")
    app.on_harmony_gate()
    raw_count = np.isfinite(canvas.harmony).sum()
    assert 20 < np.isfinite(harmony).sum() < raw_count and app.job is None
    app.v["harmony_gate"].set("-18 dB")
    app.on_harmony_gate()
    np.testing.assert_array_equal(harmony, canvas.harmony)

    app.seek(2.0)
    app.stem_buttons["harmony"].invoke()
    assert app._stem_role == "harmony" and app.player.playing and abs(app.player.position() - 2.0) < 0.30
    dest = directory / "试听导出"
    dest.mkdir()
    with patch("pitch_player.filedialog.askdirectory", return_value=str(dest)):
        app.btn_export_stems.invoke()
    assert pump(root, 10, until=lambda: "已导出 3 条" in app.lbl_status.cget("text")), app.lbl_status.cget("text")
    expected = {f"{song.stem}_{name}.wav": app._stem_paths[role]
                for name, role in (("instrument", "instrumental"), ("main", "lead"), ("second", "harmony"))}
    assert {p.name for p in dest.iterdir()} == set(expected)
    for name, temp in expected.items():
        p = dest / name
        i = sf.info(p)
        assert (i.samplerate, i.frames, i.channels, i.subtype) == (44100, 705600, 2, "FLOAT"), name
        assert p.read_bytes() == temp.read_bytes() == automatically_saved[name].read_bytes()
    a, sr = sf.read(song, always_2d=True, dtype="float32")
    a = pitch_separation.resample_audio(a, sr, 44100)
    b, _ = sf.read(dest / f"{song.stem}_instrument.wav", dtype="float32")
    v, _ = sf.read(app._stem_paths["vocals"], dtype="float32")
    np.testing.assert_allclose(a, b + v, rtol=0, atol=2.0e-6)
    assert not list(Path(pitch_analysis.PITCH_OUT).rglob("*.npz"))
    assert list(Path(pitch_analysis.PITCH_OUT).rglob("*.pch")) == [Path(pitch_analysis.PITCH_OUT) / song.with_suffix('.pch').name]
    assert pitch_analysis.pitch_store().rows() == [(song.name, 16000, file_identity.file_id(song))]
    print(f"[precise] 自动保存和手动导出的 3 条 WAV 逐字节一致；原始/过滤后和声 {raw_count}/{np.isfinite(harmony).sum()}")

    app.player.pause()
    with patch.object(pitch_separation, "StemSeparator", side_effect=AssertionError("缓存命中仍加载了模型")):
        radios["quick"].invoke()
        assert app.job is None and app._pitch_record.mode == "precise" and app.check_harmony.winfo_manager()
        radios["precise"].invoke()
        require_done("precise", time.perf_counter())
        assert app._done_sig == precise_sig
        np.testing.assert_array_equal(lead, canvas.midi)
        np.testing.assert_array_equal(harmony, canvas.harmony)

        with patch.object(f0_engine, "infer_midi", wraps=f0_engine.infer_midi) as infer:
            app.btn_remeasure.invoke()
            require_done("precise", time.perf_counter())
            assert infer.call_count == 4, infer.call_count
        assert "重新测音（跳过音高缓存）" in app.log_text.get("1.0", "end-1c")
        if compare_crepe:
            saved_curve, saved_sig = app._pitch_record, app._done_sig
            app._method_combo.current(1)  # The real precise-mode CREPE entry.
            assert app.params()["method"] == "crepe"
            assert app._pitch_record is saved_curve and app._done_sig == saved_sig and app.job is None
            with patch.object(f0_engine, "infer_midi", wraps=f0_engine.infer_midi) as infer:
                app.btn_remeasure.invoke()
                require_done("precise", time.perf_counter())
                assert [c.kwargs["method"] for c in infer.call_args_list] == ["crepe"] * 4
            assert app._done_sig != saved_sig and app._pitch_record.mode == "precise"
            print("[CREPE Full] 主唱和和声均使用 CREPE；切换算法保留原曲线，点击重测才更新 PCH")
        recomputed = canvas.midi.copy()
        work = app._stem_workspace.directory()
        duplicate = directory / "改名后的同一文件.wav"
        shutil.copyfile(song, duplicate)
        app.add_paths([str(duplicate)], autoplay=False)
        with patch.object(f0_engine, "infer_midi", side_effect=AssertionError("改名后还在重新测音")):
            app.load_track(str(duplicate), autoplay=False)
            require_done("precise", time.perf_counter())
            assert "已读取音高缓存" in app.lbl_status.cget("text")
        assert not work.exists() and not app._stem_paths and all(p.is_file() for p in automatically_saved.values())
        np.testing.assert_array_equal(recomputed, canvas.midi)
        with closing(sqlite3.connect(file_identity.INDEX_PATH)) as db:
            rows = db.execute("SELECT sha256 FROM files").fetchall()
        assert len(rows) == 2 and rows[0] == rows[1] and len(rows[0][0]) == 64
        saved = duplicate.with_suffix(".pch")
        with patch("pitch_player.filedialog.asksaveasfilename", return_value=str(saved)):
            app.btn_export_pitch.invoke()
        record = read_pitch(saved)
        np.testing.assert_array_equal(record.lead, canvas.midi)
        np.testing.assert_array_equal(record.harmony, app._raw_harmony[0])
        assert record.levels is not None and record.audio_name == duplicate.name
        saved.unlink()  # export does not change the authoritative library record
        assert app._pitch_file[0] == Path(pitch_analysis.PITCH_OUT) / song.with_suffix('.pch').name
        print("[cache] 换名走单文件缓存，无分离/重测；临时分轨已清理，双曲线 PCH 可无损导出")

    app.v["tick_ms"].set("4MS")
    app.on_view_setting()
    assert CFG.load_settings()["tick_ms"] == "4 ms"
    assert app.pitch_canvas.frame_dt == 0.004
    assert CFG.load_settings()["pitch_mode"] == "precise"

    # 全曲的抽稀和缩放逻辑：真实空白不连接，两种曲线共享揭示边界。
    times = np.arange(24000) * 0.01
    y = np.full(times.size, 62.0)
    z = np.full(times.size, 57.0)
    z[8000:12000] = np.nan
    canvas.set_data(times, y, 240.0, reveal_from=None, harmony=z)
    canvas.reset_view(full=True)
    assert len(canvas.find_withtag("melody")) == 1 and len(canvas.find_withtag("harmony")) == 2
    canvas.set_preview(False)
    canvas.set_reveal(75.0, force=True)
    assert len(canvas.find_withtag("harmony")) == 1
    assert all(max(canvas.coords(i)[::2]) <= canvas._tx(75.0) + 2
               for i in canvas.find_withtag("played"))
    canvas.set_preview(True)

    # 错误不能被误报为快速测音，也不能挂住后续任务。
    radios["mdx"].invoke()
    app.v["mdx_model"].set(str(directory / "不存在.onnx"))
    previous = app._pitch_record.lead.copy()
    app.btn_remeasure.invoke()
    assert pump(root, 10, until=lambda: done("mdx"))
    assert app._done_sig and "找不到" in app.lbl_status.cget("text")
    np.testing.assert_array_equal(canvas.midi, previous)
    radios["quick"].invoke()
    app.btn_remeasure.invoke()
    require_done("quick", time.perf_counter())
    playlist = directory / "手动保存.m3u8"
    ordered = app.track_order()
    with patch("pitch_player.filedialog.asksaveasfilename", return_value=str(playlist)):
        app.export_playlist()
    assert playlist_io.read_playlist(playlist) == ordered == playlist_io.read_playlist(playlist_io.LAST_PLAYLIST)
    app.on_close()
    root = tk.Tk()
    root.attributes("-alpha", 0.0)
    restored = App(root)
    assert restored.track_order() == ordered and not restored.player.playing and restored.job is None
    restored.on_close()
    print("MODES SELFTEST OK (三模式 / 试听导出 / 和声门限 / 内容缓存 / 手动重测 / 播放列表)", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PLAYER_SMOKE", "1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="带主唱、和声、伴奏的参考音频")
    parser.add_argument("--start", type=float, default=0.0, help="起点，秒；后边至少有 16 秒音频")
    parser.add_argument("--compare-crepe", action="store_true", help="额外用 CREPE Full 测主唱和和声，对照 RMVPE")
    args = parser.parse_args()
    parent = Path(os.environ.get("PLAYER_TEST_TMP", str(Path(__file__).parent / "output")))
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="player-modes-", dir=parent) as work:
        run(args.audio, args.start, Path(work), compare_crepe=args.compare_crepe)
