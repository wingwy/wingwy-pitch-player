# -*- coding: utf-8 -*-
"""端到端自测：分块分析 -> 播放列表 -> 渐进曲线 -> 缩放跟随 -> 排序。"""
from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import subprocess

import numpy as np
import tkinter as tk

BASE = os.path.dirname(os.path.abspath(__file__))

import soundfile as sf

import audio_decode
import config as CFG
from config import note_to_hz
from audio_eq import BANDS, CUSTOM, FLAT, PRESETS, LiveEQ, transfer_db
from audio_player import AudioPlayer
from lyrics_lrc import parse_lrc, read_sidecar
from pitch_shift import KEY_VALUES, AlignedShift, LivePitch
import file_identity
import f0_engine
import pitch_analysis
from pitch_canvas import DRAG_GRACE_SEC, INITIAL_VIEW_SEC, MIN_ZOOM_SEC, TRACE_WIDTH
from pitch_display import contour, display_track, pixel_median
import playlist_io
import stem_cache
from pitch_player import App, HAS_DND
from pitch_scenery import INTERVALS
from pitch_theme import ocean_floor
from player_options import ABOUT_RELATION, OPEN_SOURCE, PARAM_HELP, STUDIO_URL
from player_ui import DISABLED, DOCK, PANEL
from runtime_env import PROFILES
if HAS_DND:
    from tkinterdnd2 import TkinterDnD


def make_wav(path, notes, dur_each=0.5, sr=22050):
    seg = int(sr * dur_each)
    y = np.zeros(len(notes) * seg, dtype=np.float32)
    tt = np.arange(seg) / sr
    for i, name in enumerate(notes):
        y[i * seg:(i + 1) * seg] = (0.22 * np.sin(2 * np.pi * note_to_hz(name) * tt)).astype(np.float32)
    sf.write(path, y, sr)
    return path


def pump(root, seconds, until=None):
    end = time.time() + seconds
    while time.time() < end:
        root.update()
        if until and until():
            return True
        time.sleep(0.02)
    return False


def check_eq_dsp():
    sr = 44100
    time_axis = np.arange(sr * 2) / sr
    tones = np.sin(2 * np.pi * time_axis[:, None] * [125, 2000])
    stereo = np.column_stack((.38 * tones.sum(axis=1), .23 * tones[:, 1])).astype(np.float32)
    player = AudioPlayer()
    player.data = stereo
    player.set_volume(1.)
    player._chain = LiveEQ(FLAT, sr, 2)
    out = np.empty((1024, 2), np.float32)
    player._callback(out, len(out), None, None)
    np.testing.assert_array_equal(out, stereo[:1024])
    gains = [0] * len(BANDS)
    gains[BANDS.index(125)] = 8
    player.set_equalizer(True, gains)
    blocks = []
    while player._cursor < len(stereo):
        n = min(len(out), len(stereo) - player._cursor)
        player._callback(out, n, None, None)
        blocks.append(out[:n].copy())
    np.testing.assert_array_equal(blocks[0][0], stereo[1024])  # 切换从上一响应平滑过渡
    tail = np.concatenate(blocks, axis=0)[-sr:]
    peak = float(np.max(np.abs(tail)))
    amp = np.abs(tail[:, 0] @ np.exp(-2j * np.pi * time_axis[-sr:, None] * [125, 2000]))
    measured = 20 * np.log10(amp[0] / amp[1])
    assert np.isfinite(tail).all() and peak < 1 and abs(measured - 8) < .2, (measured, peak)
    player.set_equalizer(False, PRESETS["摇滚"])
    player._cursor = 0
    player._callback(out, len(out), None, None)
    player._callback(out, len(out), None, None)
    np.testing.assert_array_equal(out, stereo[1024:2048])
    assert np.isfinite(transfer_db((12,) * len(BANDS), np.asarray(BANDS), 8000)).all()
    print(f"[EQ] 试听回调实测 125 Hz 相对 2 kHz {measured:+.2f} dB；增益有余量、旁路样本一致")


def check_live_pitch():
    sr = 44100
    t = np.arange(3*sr)/sr
    chords = np.sin(2*np.pi*t[:, None]*[440., 550.])
    audio = np.ascontiguousarray(.23*chords, dtype=np.float32)
    original = audio.copy()
    actual = []
    for key in (-12, -5, 3, 12):
        player = AudioPlayer()
        player.data = audio
        player.set_volume(1.)
        player._pitch = LivePitch(audio, sr, 0, 0)
        block = np.empty((1024, 2), dtype=np.float32)
        player._callback(block, 1024, None, None)
        np.testing.assert_array_equal(block, original[:1024])
        player.set_transpose(key)
        written = [block.copy()]
        while player._cursor < len(audio):
            n = min(len(block), len(audio)-player._cursor)
            player._callback(block, n, None, None)
            written.append(block[:n].copy())
        result = np.concatenate(written, axis=0)
        n_hz = np.abs(np.fft.rfft(result[sr:2*sr], axis=0)).argmax(axis=0)
        expected = np.array([440., 550.])*2**(key/12.)
        np.testing.assert_allclose(n_hz, expected, rtol=0, atol=1.8)
        gain = np.sqrt(np.mean(result[sr:2*sr]**2, axis=0) / np.mean(original[sr:2*sr]**2, axis=0))
        np.testing.assert_allclose(gain, 1., atol=.15, rtol=0)
        np.testing.assert_array_equal(result[1024], original[1024])  # fade begins on the dry sample
        assert result.shape == audio.shape and np.isfinite(result).all()
        assert abs(player.listened_seconds-3.) < 1e-6
        actual.append(tuple(map(int, n_hz)))

    env = sum(np.exp(-.5*((t-x)/.055)**2) for x in (.45, 1.18, 1.97, 2.56))
    pulses = np.ascontiguousarray(audio * env[:, None], dtype=np.float32)
    # Locate in the middle of a song. The short pre-roll must not appear in output.
    start = sr//4
    end = len(t)
    for key in (-12, 12):
        shifter = AlignedShift(pulses, sr, start, key)
        y = shifter.render(start, end-start)
        hops = np.arange(0, len(y)-441, 220)
        energy = np.array([np.mean(y[i:i+441]**2) for i in hops])
        ref = (hops+start+220)/sr
        for center in (.45, 1.18, 1.97, 2.56):
            window = abs(ref-center)<.16
            measured = np.average(ref[window], weights=energy[window])
            assert abs(measured-center) < .025, (key, center, measured)
    np.testing.assert_array_equal(audio, original)
    print(f"[移调] -12/-5/+3/+12 双声道频率 {actual}；长度守恒，定位后节拍对齐")


def check_lrc_parser(test_dir):
    p = Path(test_dir)/"编码校验.wav"
    sidecar = p.with_suffix(".lrc")
    text = "[ti:不显示元数据]\n[offset:+150]\n[00:02.05][00:04.300]星光\n[00:02.050]Starlight\n[00:06]\n"
    for encoding in ("utf-8-sig", "utf-16", "gb18030"):
        sidecar.write_bytes(text.encode(encoding))
        lrc = read_sidecar(p)
        assert lrc.times_ms == (1900, 4150, 5850), (encoding, lrc)
        assert lrc.at(1.899) == ("", "星光") and lrc.at(1.9) == ("星光", "Starlight")
        assert lrc.at(4.150) == ("星光", "") and lrc.at(6.0) == ("", "")
    assert parse_lrc("[00:00.1]<00:00.100>歌词[保留]").at(.1) == ("歌词[保留]", "")
    assert read_sidecar(Path(test_dir)/"没有歌词.wav").at(100) == ("", "")


def check_contour():
    track = np.r_[np.full(100, 60.37), np.full(70, 61.42), np.full(15, np.nan), np.linspace(62, 66, 100)]
    track[50] += 12  # 单帧倍频毛刺
    track[65:70] -= 3  # 短暂误锁邻音，不是一次真正的换音
    exact = track.copy()
    for style in ("平滑", "趋势"):
        shown = contour(track, style)
        np.testing.assert_array_equal(np.isnan(shown), np.isnan(track))
        np.testing.assert_allclose(shown[49:52], 60.37, atol=1e-7)
        np.testing.assert_allclose(shown[65:70], 60.37, atol=1e-7)
        np.testing.assert_allclose(shown[99:101], [60.37, 61.42], atol=1e-7)
        np.testing.assert_allclose(shown[-60:-30], track[-60:-30], atol=1e-6)
    np.testing.assert_array_equal(track, exact)
    np.testing.assert_array_equal(contour(track, "原始"), exact)
    vib = 60.37 + 0.35 * np.sin(2 * np.pi * 5 * np.arange(400) / 100)
    before = np.ptp(vib[50:350])
    mild = np.ptp(contour(vib, "平滑")[50:350])
    trend = np.ptp(contour(vib, "趋势")[50:350])
    assert 0 < trend < 0.35 * before < 0.55 * before < mild < before
    _, representatives = pixel_median(np.array([1.2, 1.3, 1.4, 1.5, 1.7]), np.array([10, 10, 180, 10, 11]))
    np.testing.assert_array_equal(representatives, [10])

    sparse = np.full(120, np.nan)
    sparse[10] = 77
    sparse[31:35] = 72
    sparse[50:58] = 60.2  # 一个独立但连续的 80 ms 真短音
    sparse[75:111] = 62.3
    untouched = sparse.copy()
    for style in ("平滑", "趋势"):
        shown = display_track(sparse, style)
        assert np.isnan(shown[10]) and np.isnan(shown[31:35]).all()
        np.testing.assert_array_equal(np.flatnonzero(np.isfinite(shown)), np.r_[50:58, 75:111])
    np.testing.assert_array_equal(display_track(sparse, "原始"), untouched)
    np.testing.assert_array_equal(sparse, untouched)


def check_view(canvas):
    t = np.arange(4000) * .01
    melody = np.full(t.size, 63.2)
    harmony = np.full(t.size, 58.8)
    melody[480:530] = np.nan
    harmony[480:530] = np.nan
    melody[500], harmony[503:506] = 70, 54  # 在静音中插入离散点，正常视图不应显示
    canvas.set_theme("深海")
    canvas.set_data(t, melody, 40, reveal_from=1.0, harmony=harmony)
    assert (canvas.x0, canvas.x1) == (0, INITIAL_VIEW_SEC)
    canvas.reset_view(full=True)
    assert (canvas.x0, canvas.x1) == (0, 40)
    canvas._on_double(None)
    assert (canvas.x0, canvas.x1) == (0, INITIAL_VIEW_SEC)
    canvas.set_view(0.0, 10.0, 48.0, 72.0)
    p = canvas.palette
    for side in ("left", "right"):
        labels = {canvas.itemcget(i, "text"): canvas.tk.splitlist(canvas.itemcget(i, "font"))
                  for i in canvas.find_withtag(f"note-{side}")}
        assert all(f"{n.replace('#', '♯')}4" in labels for n in CFG.NOTE_NAMES)
        assert all(0 < -int(f[1]) <= CFG.px(10) for f in labels.values())
    ghosts = canvas.find_withtag("preview")
    backdrop = canvas._backdrop
    assert len(ghosts) == 4
    assert {canvas.itemcget(i, "fill") for i in ghosts} == {p.melody.preview, p.harmony.preview}
    marks = canvas.find_withtag("played")
    assert len(marks) == 2 and {float(canvas.itemcget(i, "width")) for i in (*marks, *ghosts)} == {CFG.px(TRACE_WIDTH)}
    assert {canvas.itemcget(i, "fill") for i in marks} == {p.melody.line, p.harmony.line}
    red, green, blue = canvas.winfo_rgb(p.harmony.line)
    assert red > 2.5 * max(green, blue)
    tail = canvas.find_withtag("meteor-melody")
    assert len(tail) == 4 and not canvas.find_withtag("glow")
    assert float(canvas.itemcget(tail[0], "width")) == CFG.px(TRACE_WIDTH)
    tip = tail[-1]
    photo = canvas._tip_images["melody"]
    assert canvas.type(tip) == "image" and canvas.itemcget(tip, "image") == str(photo)
    assert photo.transparency_get(0, 0) and not photo.transparency_get(photo.width() // 2, photo.height() // 2)
    np.testing.assert_allclose(canvas.coords(tip), [canvas._tx(1.0), canvas._ty(63.2)], atol=1e-6)
    assert abs(canvas.coords(tail[0])[-2] - canvas._tx(1.0)) < 1e-5
    canvas.set_reveal(5.0)
    assert all(canvas.itemcget(i, "state") == "hidden" for i in canvas.find_withtag("meteor"))
    canvas.set_reveal(6.233)
    assert canvas.find_withtag("preview") == ghosts, "推进进度不应重建淡线"
    assert canvas._backdrop is backdrop and canvas.find_withtag("meteor-melody") == tail
    canvas.set_playhead(6.233)
    assert canvas.find_all().index(tip) > canvas.find_all().index(canvas._ph_id)
    np.testing.assert_allclose(canvas.coords(tip), [canvas._tx(6.233), canvas._ty(63.2)], atol=1e-6)
    assert abs(canvas.coords(tail[0])[-2] - canvas._tx(6.233)) < 1e-5
    assert canvas._tx(6.233) - min(canvas.coords(tail[0])[::2]) <= CFG.px(57) + 1e-5
    assert min(canvas.coords(tail[0])[::2]) > canvas._tx(5.3), "拖尾跨过了静音段"
    assert len(canvas.find_withtag("played")) == 4
    assert abs(max(max(canvas.coords(i)[::2]) for i in canvas.find_withtag("played")) - canvas._tx(6.233)) < 1e-5
    canvas.set_reveal(0.5)
    assert canvas.find_withtag("preview") == ghosts and len(canvas.find_withtag("played")) == 2
    canvas.set_preview(False)
    assert not canvas.find_withtag("preview") and len(canvas.find_withtag("played")) == 2
    canvas.set_reveal(None)
    assert len(canvas.find_withtag("plain")) == 4 and not canvas.find_withtag("played") and not canvas.find_withtag("meteor")
    canvas.set_preview(True)

    # 鼠标滚轮究竟能放大多少由用户输入限制，短音频适合全长，Shift 仍缩放音高。
    canvas.reset_view()
    ml, mt, w, h = canvas._plot_box()
    event = SimpleNamespace(x=ml + w // 2, y=mt + h // 2, delta=120, state=0)
    for _ in range(25):
        assert canvas._on_wheel(event) == "break"
    assert abs(canvas.x1 - canvas.x0 - MIN_ZOOM_SEC) < 1e-7
    old_y = canvas.y1 - canvas.y0
    event.state = 1
    canvas._on_wheel(event)
    assert canvas.y1 - canvas.y0 < old_y and abs(canvas.x1 - canvas.x0 - MIN_ZOOM_SEC) < 1e-7
    for follow_mode in ("翻页", "实时"):
        canvas.set_follow(True)
        canvas.set_follow_mode(follow_mode)
        canvas.set_view(4.0, 14.0)
        canvas.set_playhead(5.0)
        begin = SimpleNamespace(x=ml + w * 0.8, y=mt + h // 2)
        finish = SimpleNamespace(x=ml + w * 0.2, y=mt + h // 2)
        with patch("pitch_canvas.time.perf_counter", return_value=100.0) as clock:
            canvas._on_press(begin)
            canvas._on_motion(finish)
            assert abs(canvas.x0 - 10.0) < 1e-7 and canvas.auto_follow
            assert not canvas.follow(5.1), "拖动期间不应抢走视图"
            canvas._on_release(finish)
            clock.return_value += DRAG_GRACE_SEC - 0.05
            assert not canvas.follow(6.9), "应保留刚浏览的范围"
            clock.return_value += 0.1
            assert canvas.follow(7.0) and canvas.x0 <= 7.0 <= canvas.x1, follow_mode
            clock.return_value += 0.1
            assert canvas.follow(canvas.x1 + 0.1), "恢复后仍应继续翻页/滚动"
            canvas.set_follow(False)
            canvas.reset_view()
            canvas.set_view(10., 20.)
            clock.return_value += 1.0
            assert not canvas.auto_follow and not canvas.follow(8.0), "手动关闭跟随不能自行打开"
    canvas.set_follow(True)
    canvas.set_data(t[:350], melody[:350], 3.5, reveal_from=None)
    event.state = 0
    canvas._on_wheel(event)
    assert (canvas.x0, canvas.x1) == (0, 3.5)


def check_ambient(canvas):
    scene = canvas.ambient
    clock = scene.clock
    playback, saved_deadline = scene.playback, scene.next_at
    scene._sleep()
    try:
        for theme, stationary, flight, count in (("星空", "star", "meteor", 4), ("深海", "jelly", "bubble", 3)):
            now = 1000.
            listening, played = False, 0.
            scene.next_at = None
            scene.clock = lambda: now
            scene.set_playback(lambda: (listening, played))
            canvas.set_theme(theme)
            lamps = canvas.find_withtag(f"ambient-{stationary}")
            assert len(lamps) == count and len(canvas.find_withtag("ambient")) == count
            if stationary == "jelly":
                assert max(item.frames[0].width() for item in scene.lamps) <= CFG.px(18)
            coords = [canvas.coords(i) for i in lamps]
            base = canvas.find_withtag("backdrop")
            px_image = canvas._backdrop
            # Waiting for minutes without playing does not start the countdown.
            now += 427.
            scene.step(now)
            assert scene.next_at is None and scene.flight is None
            listening = True
            scene.transport_changed()
            scheduled = scene.next_at
            lo, hi = INTERVALS[theme]
            assert (lo, hi) == (50., 70.) and lo <= scheduled <= hi and scene._timer is not None
            first_photo = canvas.itemcget(lamps[0], "image")
            now += scene.lamps[0].period / 2
            scene.step(now)
            assert canvas.itemcget(lamps[0], "image") != first_photo
            assert [canvas.coords(i) for i in lamps] == coords
            played = scheduled-.005
            listening = False
            now += 60.
            scene.step(now)
            assert scene.next_at == scheduled and scene.flight is None
            listening = True
            scene.step(now)
            assert not canvas.find_withtag(f"ambient-{flight}")
            played = scheduled
            scene.step(now)
            motion = scene.flight
            assert motion.kind == flight and len(canvas.find_withtag(f"ambient-{flight}")) == 1
            assert lo <= scene.next_at-played <= hi
            w, h, scale = scene.size
            x, y = motion.start
            dx, dy = motion.vector
            if flight == "meteor":
                angle = math.degrees(math.atan2(dy, -dx))
                assert x > w and y < h*.20 and dx < 0 and dy > 0 and 20 <= angle <= 30
            else:
                assert math.isclose(y, min(h, ocean_floor(x/w)*h+4*scale)) and motion.point(1.)[1] < 0
            old = canvas.coords(motion.item)
            now += .45*motion.lifetime
            played += .45*motion.lifetime
            scene.step(now)
            assert canvas.coords(motion.item) != old
            canvas.redraw()
            assert canvas._backdrop is px_image and canvas.find_withtag("backdrop") == base
            assert canvas.find_withtag(f"ambient-{stationary}") == lamps and scene.flight is motion
            order = canvas.find_all()
            assert order[0] == base[0] and order.index(motion.item) < order.index(canvas.find_withtag("note-left")[0])
            listening = False
            next_at = scene.next_at
            scene.transport_changed()
            assert scene.flight is None and not canvas.find_withtag(f"ambient-{flight}")
            assert scene.next_at == next_at
        canvas.set_theme("浅色")
        assert scene._timer is None and not canvas.find_withtag("ambient")
    finally:
        scene.clock = clock
        scene.set_playback(playback)
        scene.next_at = saved_deadline
        canvas.set_theme("星空")


def check_settings_chrome(app):
    skin = app.skin.style
    for name, background in (("TButton", PANEL), ("Ghost.TButton", PANEL), ("Accent.TButton", PANEL),
                             ("Play.TButton", DOCK), ("Transport.TButton", DOCK), ("Dock.Accent.TButton", DOCK)):
        for state in ([], ["active"], ["pressed", "active"], ["focus"], ["disabled"]):
            assert skin.lookup(name, "background", state) == background
    assert int(skin.lookup("TRadiobutton", "indicatorsize")) >= CFG.px(14)
    assert skin.lookup("TRadiobutton", "indicatorsize") == skin.lookup("TCheckbutton", "indicatorsize")
    radio = app.skin.images["Nebula.Radio.indicator"]
    check = app.skin.images["Nebula.Check.indicator"]
    assert {(img.width(), img.height()) for img in (*radio, *check)} == {(CFG.px(16) + CFG.px(8), CFG.px(16))}
    app.root.update()
    assert app.btn_runtime.winfo_ismapped() and app.btn_runtime.cget("text") == "请检测运行环境"
    app.open_settings()
    popup = app._settings_win
    app.root.update()
    tabs = popup.tabs
    y = CFG.px(18)

    def close_fit():
        btn = popup.close_button
        assert btn.winfo_viewable() and btn.winfo_height() >= btn.winfo_reqheight()
        assert btn.winfo_width() >= btn.winfo_reqwidth()
        assert btn.winfo_rooty() >= tabs.winfo_rooty() + tabs.winfo_height()
        assert btn.winfo_rooty() + btn.winfo_height() < popup.winfo_rooty() + popup.winfo_height()

    close_fit()

    def positions():
        points = [[] for _ in popup.pages]
        for x in range(tabs.winfo_width()):
            try:
                idx = tabs.index(f"@{x},{y}")
            except tk.TclError:
                continue
            points[idx].append(x)
        # Both width and height stay the same for each tab as it is selected.
        return [(xs[0], xs[-1], tuple(i for i in range(CFG.px(55)) if tabs.identify(xs[len(xs)//2], i)))
                for xs in points]

    expected = positions()
    assert list(popup.pages) == ["pitch", "view", "eq", "runtime", "about"]
    assert [tabs.tab(p, "text") for p in tabs.tabs()] == ["测音", "显示与播放", "均衡器", "运行环境", "关于音高播放器"]
    with patch.object(popup.runtime, "show") as show:
        app.btn_runtime.invoke()
        app.root.update()
        assert tabs.select() == str(popup.pages["runtime"])
        show.assert_called_once()
        assert positions() == expected
        panel = popup.runtime
        for button, name in ((panel.download, "安装模块"), (panel.download_all, "安装所有模块")):
            assert button.winfo_viewable() and button.winfo_width() >= button.winfo_reqwidth()
            assert button.cget("text") == name and button.instate(["!disabled" if panel.task.base else "disabled"])
        assert str(panel.profile.cget("state")) == "readonly"
        assert tuple(panel.profile.cget("values")) == tuple(n for n, _ in PROFILES.values())
        assert "推荐" not in PROFILES["quick"][0] and "推荐" in PROFILES["cuda"][0]
        with patch.object(panel.task, "base", Path("python.exe")), patch.object(panel.task, "needs_restart", return_value=False), \
                patch.object(panel.task, "start") as install, patch("player_environment.messagebox.askyesno", return_value=True) as confirm:
            panel.refresh()
            panel.profile.current(tuple(PROFILES).index("mdx"))
            panel.download.invoke()
            install.assert_called_once_with("mdx")
            panel.download_all.invoke()
            install.assert_called_with("all")
            assert "CUDA" in confirm.call_args.args[1] and "CPU" in confirm.call_args.args[1]
            panel.task.running = "install"
            try:
                panel.refresh()
                assert panel.download.instate(["disabled"]) and panel.download_all.instate(["disabled"])
                assert panel.cancel.instate(["!disabled"])
            finally:
                panel.task.running = ""
        panel.refresh()
        for page in ("view", "eq", "about", "pitch"):
            popup.select(page)
            app.root.update()
            assert positions() == expected, f"页签选中后改变大小：{page}"
            close_fit()

    assert not any(tabs.tab(pane, "image") for pane in popup.pages.values())
    markers = popup.help.markers
    assert set(markers) == set(PARAM_HELP) | {f"band_{hz}" for hz in BANDS}
    assert skin.lookup("Muted.TLabel", "foreground", ["disabled"]) == DISABLED
    for mode in ("quick", "mdx", "precise", "quick"):
        app.v["pitch_mode"].set(mode)
        assert tuple(app._method_combo.cget("values")) == (CFG.PRECISE_METHODS if mode == "precise" else CFG.F0_METHODS)
        assert all(w.instate(["disabled" if key not in CFG.MODE_MODELS[mode] else "!disabled"])
                   for key, widgets in app._model_controls.items() for w in widgets)
    standard = app.v["method"].get()
    app.v["method"].set("pyin")
    app.v["pitch_mode"].set("precise")
    assert app.v["method"].get() == "rmvpe"
    app._method_combo.current(1)
    assert app.params()["method"] == "crepe" and CFG.load_settings()["precise_method"] == "crepe"
    app.v["pitch_mode"].set("quick")
    assert app.v["method"].get() == "pyin"
    app.v["pitch_mode"].set("precise")
    assert app.v["method"].get() == "crepe"
    app.v["method"].set("rmvpe")
    app.v["pitch_mode"].set("quick")
    app.v["method"].set(standard)

    visible = set()
    for page, keys in (("pitch", ("quick", "mdx", "precise", "method", "mdx_model")),
                       ("view", ("tick_ms", "harmony_gate")), ("eq", ("eq_enabled", "band_16000"))):
        popup.select(page)
        app.root.update()
        visible.update(k for k, w in markers.items() if w.winfo_ismapped())
        for key in keys:
            marker = markers[key]
            assert marker.winfo_ismapped(), key
            marker.event_generate("<Enter>")
            assert pump(app.root, 1.3, lambda: popup.help.tip is not None and popup.help.tip.winfo_ismapped()), key
            shown = popup.help.tip.winfo_children()[0].cget("text")
            if key == "band_16000":
                assert "16 kHz" in shown and "±12 dB" in shown
            else:
                assert shown == PARAM_HELP[key], key
            marker.event_generate("<Leave>")
            assert popup.help.tip is None and popup.help.timer is None
    assert visible == set(markers)
    assert all(name in PARAM_HELP["method"] for name in ("RMVPE", "FCPE", "pYIN", "CREPE"))
    markers["band_16000"].event_generate("<Enter>")
    assert popup.help.timer is not None

    popup.select("about")
    app.root.update()
    assert popup.help.tip is None and popup.help.timer is None
    nodes, by_text = [popup.pages["about"]], {}
    while nodes:
        node = nodes.pop()
        if "text" in node.keys():
            by_text[node.cget("text")] = node
        nodes.extend(node.winfo_children())
    assert all(by_text[t].winfo_ismapped() for t in (f"版本 {CFG.APP_VERSION}", "Pitch Player  ·  作者：wingwy",
                                                  "开源致谢", ABOUT_RELATION, "RVC ↗", "Applio ↗"))
    with patch("player_options.webbrowser.open") as opened:
        for label, _, url in OPEN_SOURCE:
            by_text[f"{label} ↗"].invoke()
            opened.assert_called_with(url)
        by_text["wingwy 一键翻唱工作台 ↗"].invoke()
        opened.assert_called_with(STUDIO_URL)

    app._runtime_checked({"rows": {k: {"ok": True} for k in ("core", "ffmpeg", "transpose", "pyin")}})
    app.root.update()
    assert not app.btn_runtime.winfo_ismapped() and CFG.load_settings()["runtime_check_state"] == "ready"
    app._runtime_checked(None)
    app.root.update()
    assert app.btn_runtime.winfo_ismapped() and app.btn_runtime.cget("text") == "请检测运行环境"
    popup.geometry(f"{popup.minsize()[0]}x{popup.minsize()[1]}")
    app.root.update()
    close_fit()
    popup.close_button.invoke()
    assert app._settings_win is None and not popup.winfo_exists()

    assert app.library_help.markers["grade-sort"] == app.btn_sort_grade
    assert all(app.library_help.markers[key] == button for key, button in app.grade_choices.items())
    buttons = {key: widget for key, widget in app.library_help.markers.items() if widget.master == app.library_tools}
    assert set(buttons) == {"file-add", "open-folder", "save", "cross", "trash", "shuffle", "refresh"}
    assert buttons["refresh"] is app.btn_grade_update and buttons["refresh"].instate(["disabled"])
    assert all(b.winfo_ismapped() and b.cget("image") and str(b.cget("compound")) == "image" for b in buttons.values())
    assert len({b.winfo_y() for b in buttons.values()}) == 1
    with patch("pitch_player.filedialog.askopenfilenames", return_value=()) as picker:
        buttons["file-add"].invoke()
        picker.assert_called_once()
    with patch("pitch_player.filedialog.askopenfilename", return_value="") as opener, \
            patch("pitch_player.filedialog.asksaveasfilename", return_value="") as saver:
        buttons["open-folder"].invoke()
        buttons["save"].invoke()
        opener.assert_called_once()
        saver.assert_called_once()
    buttons["cross"].event_generate("<Enter>")
    assert pump(app.root, 1.2, lambda: app.library_help.tip is not None)
    assert "不删除文件" in app.library_help.tip.winfo_children()[0].cget("text")
    buttons["cross"].event_generate("<Leave>")


def check_monitor_and_lyrics(app):
    app.stop_play()
    app.on_volume(0)
    assert app.root.title() == f"{CFG.APP_NAME} V{CFG.APP_VERSION}" and app.header._subtitle == "Pitch Player"
    assert app.btn_lyrics.winfo_x() > app.mode_badge.winfo_x()
    assert app.transpose_combo.winfo_rootx() < app.theme_combo.winfo_rootx()
    assert tuple(app.transpose_combo.cget("values")) == KEY_VALUES and len(KEY_VALUES) == 25
    app.seek(1.25)
    assert app.header.lyric_lines == ("第二句", "第三句")
    assert app.header.find_withtag("lyric-line-0") and app.header.bbox("header-lyrics")[2] < app.mode_badge.winfo_x()
    app.btn_lyrics.invoke()
    assert app.btn_lyrics.cget("text") == "显示歌词" and not app.header.find_withtag("header-lyrics")
    assert CFG.load_settings()["show_lyrics"] is False
    app.seek(2.4)
    assert not app.header.find_withtag("header-lyrics")
    app.btn_lyrics.invoke()
    assert CFG.load_settings()["show_lyrics"] is True and app.header.lyric_lines == ("第三句", "")
    app.seek(.24)
    assert app.header.lyric_lines == ("第一句", "第二句")
    waited = app.player.listened_seconds
    pump(app.root, .10)
    assert waited == app.player.listened_seconds

    app.toggle_play()
    assert app.player.playing
    player = app.player
    assert app.tree.set(app.current_path, "no") == "▶" and "playing" in app.tree.item(app.current_path, "tags")
    stream, dsp, before, signature = player._stream, player._pitch, player.position(), app._done_sig
    f0, length = app.pitch_canvas.midi.copy(), player.duration
    for expected, text in ((12, "+12key"), (-12, "-12key"), (0, "0key")):
        app.transpose_combo.set(text)
        app.transpose_combo.event_generate("<<ComboboxSelected>>")
        assert player.transpose == expected and player.playing and player._stream is stream
        assert pump(app.root, .5, until=lambda: dsp.active is dsp.target)
    app.btn_key_up.invoke()
    assert player.transpose == 1 and app.transpose_combo.get() == "+1key"
    app.btn_key_down.invoke()
    assert player.transpose == 0 and app.transpose_combo.get() == "0key"
    assert pump(app.root, .6, until=lambda: player.position() > before+.14)
    assert player.duration == length and app._done_sig == signature and app.job is None
    np.testing.assert_array_equal(app.pitch_canvas.midi, f0)
    app.toggle_play()
    paused = app.player.listened_seconds
    app.seek(3.2)
    assert paused == app.player.listened_seconds and app.header.lyric_lines == ("第三句", "")


def check_dropdown_playing(app):
    root, c, player = app.root, app.pitch_canvas, app.player
    errors = []
    report = root.report_callback_exception
    root.report_callback_exception = lambda *detail: errors.append(detail)
    app.on_volume(0)
    try:
        app.stop_play()
        app.seek(.1)
        app.toggle_play()
        assert player.playing
        stream = player._stream
        for combo in (app.curve_style_combo, app.theme_combo, app.transpose_combo):
            combo.focus_force()
            combo.event_generate("<ButtonPress-1>", x=combo.winfo_width()-6, y=combo.winfo_height()//2)
            popdown = root.tk.call("ttk::combobox::PopdownWindow", combo._w)
            try:
                root.update()
                assert root.tk.call("winfo", "ismapped", popdown)
                assert str(root.tk.call("focus")).startswith(f"{popdown}."), "应让 Tcl 下拉列表取得焦点"
                head, bar = c.playhead, app.scale_pos.get()
                moving = lambda: c.playhead >= head+.20 and app.scale_pos.get() >= bar+.20
                assert pump(root, .95, until=moving), (combo._w, head, c.playhead, bar, app.scale_pos.get(), errors)
                assert player.playing and player._stream is stream and app._tick_id and not errors, errors
            finally:
                root.tk.call("ttk::combobox::Unpost", combo._w)
        after = c.playhead
        assert pump(root, .95, until=lambda: c.playhead > after+.15) and not errors, errors
    finally:
        root.report_callback_exception = report
        app.stop_play()


def check_transport(app):
    def space(widget):
        widget.focus_force()
        app.root.update()
        assert app.root.focus_get() == widget
        widget.event_generate("<KeyPress-space>")
        widget.event_generate("<KeyRelease-space>")

    app.player.set_volume(0)
    app.seek(0.7)
    app.tree.selection_set(app.current_path)
    loop = app.v["loop_mode"].get()
    space(app.tree)
    assert app.player.playing
    space(app.btn_loop)
    paused_at = app.player.position()
    assert not app.player.playing and paused_at >= 0.69
    assert app.v["loop_mode"].get() == loop, "空格误触发循环按钮"
    assert app.tree.selection() == (app.current_path,)
    pump(app.root, 0.12)
    assert paused_at == app.player.position() == app.pitch_canvas.playhead
    space(app.log_text)
    assert not app.player.playing, "文本控件的空格不应开始播放"
    space(app.btn_play)
    assert pump(app.root, 1.0, until=lambda: app.player.position() > paused_at + 0.03)
    space(app.tree)
    assert not app.player.playing


def check_eq_ui(app):
    app.stop_play()
    app.on_volume(0)
    app.btn_eq.invoke()
    app.root.update()
    w = app._settings_win
    eq = w.eq
    assert w.tabs.select() == str(w.pages["eq"]) and len(eq.sliders) == len(BANDS)
    assert all(s.winfo_ismapped() for s in eq.sliders)
    assert set(eq.presets.cget("values")) == set(PRESETS) and eq.state_label.cget("text") == "旁路"
    assert app.player.play(0.25)
    app._start_tick()
    stream = app.player._stream
    job_sig = app._done_sig
    midi = app.pitch_canvas.midi.copy()
    eq.presets.set("摇滚")
    eq.presets.event_generate("<<ComboboxSelected>>")
    assert app.player.eq_enabled and app.player.eq_gains == PRESETS["摇滚"]
    band = BANDS.index(125)
    slider = eq.sliders[band]
    x, y = slider._point(PRESETS["摇滚"][band])
    _, target = slider._point(8.5)
    slider.event_generate("<ButtonPress-1>", x=round(x), y=round(y))
    slider.event_generate("<B1-Motion>", x=round(x), y=round(target))
    slider.event_generate("<ButtonRelease-1>", x=round(x), y=round(target))
    assert app.v["eq_preset"].get() == CUSTOM and slider.get() == 8.5
    assert eq.readouts[band].cget("text") == "+8.5" and app.player.eq_gains[band] == 8.5
    assert pump(app.root, 1.0, until=lambda: CFG.load_settings().get("eq_preset") == CUSTOM)
    assert CFG.load_settings()["eq_gains"][band] == 8.5
    eq.enable_button.invoke()
    assert not app.player.eq_enabled and eq.state_label.cget("text") == "旁路" and slider.get() == 8.5
    assert app.player.playing and app.player._stream is stream, "调 EQ 不应重开播放流"
    np.testing.assert_array_equal(app.pitch_canvas.midi, midi)
    assert app._done_sig == job_sig and app.job is None
    app.close_settings()
    app.btn_eq.invoke()
    assert app._settings_win.eq.sliders[band].get() == 8.5
    app._settings_win.eq.reset_button.invoke()
    assert app.player.eq_gains == FLAT and CFG.load_settings()["eq_preset"] == "原声"
    app.close_settings()


def check_playlist_controls(app):
    before = app.track_order()
    app.tree.selection_set(app.current_path)
    assert app.btn_loop.master == app.btn_sort_name.master == app.btn_sort_grade.master == app.order_bar
    assert app.shuffle_toggle.master == app.library_tools and app.btn_sort_grade.winfo_ismapped()
    assert app.order_bar.winfo_rootx() < app.pitch_canvas.winfo_rootx()
    app.btn_sort_name.invoke()
    named = sorted(before, key=lambda p: os.path.basename(p).lower())
    assert app.tree.get_children() == tuple(named)
    app.btn_sort_name.invoke()
    named.reverse()
    assert app.tree.get_children() == tuple(named)
    assert playlist_io.read_playlist(playlist_io.LAST_PLAYLIST) == named
    assert app.tree.selection() == (app.current_path,)
    app.sort_by("no")
    assert app.track_order() == before

    app.v["auto"].set(False)  # 后续只测试播放顺序，不触发新的测音作业
    app.btn_loop.invoke()
    assert app.v["loop_mode"].get() == "单曲循环"
    first = app.current_path
    assert app.player.play(app.player.duration - 0.02)
    app._start_tick()
    assert app.current_path == first and app.player.playing and app.player.position() < 0.5
    app.stop_play()
    app.btn_loop.invoke()
    assert app.v["loop_mode"].get() == "不循环"
    app.shuffle_toggle.invoke()
    saved = CFG.load_settings()
    assert saved["shuffle"] is True and saved["loop_mode"] == "不循环"
    assert app.shuffle_toggle.cget("style") == "Library.ShuffleOn.TButton"

    visited = [first]
    for _ in before[1:]:
        app.next_track(autoplay=False, finished=True)
        visited.append(app.current_path)
    assert sorted(visited) == sorted(before), f"随机本轮有重复或漏播：{visited}"
    last = app.current_path
    app.next_track(autoplay=False, finished=True)
    assert app.current_path == last and app.lbl_status.cget("text") == "播放列表已播完"
    app.prev_track(autoplay=False)
    assert app.current_path == visited[-2]
    app.next_track(autoplay=False)
    assert app.current_path == last
    app.btn_loop.invoke()
    assert app.v["loop_mode"].get() == "列表循环"
    app.next_track(autoplay=False, finished=True)
    assert app.current_path != last
    assert app.tree.get_children() == tuple(before) == tuple(playlist_io.read_playlist(playlist_io.LAST_PLAYLIST))
    app.shuffle_toggle.invoke()
    assert CFG.load_settings()["shuffle"] is False


def main(test_dir):
    CFG.SETTINGS_FILE = Path(test_dir) / "settings.json"
    pitch_analysis.PITCH_OUT = os.path.join(test_dir, "pitch")
    file_identity.INDEX_PATH = Path(test_dir) / "file_ids.sqlite3"
    playlist_io.LAST_PLAYLIST = Path(test_dir) / "playlist.m3u8"
    stem_cache.STEMS_OUT = Path(test_dir) / "stems"
    audio_decode.DECODE_DIR = os.path.join(test_dir, "decoded")
    wav1 = make_wav(os.path.join(test_dir, "selftest_scale.wav"),
                    ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"])
    wav2 = make_wav(os.path.join(test_dir, "selftest_low.wav"),
                    ["C3", "E3", "G3", "C4"], dur_each=0.7)
    Path(wav1).with_suffix(".lrc").write_text("[00:00]第一句\n[00:01]第二句\n[00:02]第三句\n", encoding="utf-8-sig")
    print(f"[1] 测试音频：{os.path.basename(wav1)}、{os.path.basename(wav2)}")

    m4a = os.path.join(test_dir, "selftest_scale.m4a")
    subprocess.run([audio_decode.FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", wav1, "-c:a", "aac", "-b:a", "128k", m4a], check=False)
    assert os.path.isfile(m4a), "ffmpeg 未能生成 m4a 测试文件"
    dur_m4a = audio_decode.probe_duration(m4a)
    mono, sr_m4a = audio_decode.read_audio(m4a)
    assert dur_m4a > 3.5 and len(mono) / sr_m4a > 3.5, f"m4a 解码异常：{dur_m4a}s"
    probe_player = AudioPlayer()
    assert probe_player.load(m4a) and probe_player.duration > 3.5, "m4a 播放加载失败"
    print(f"[1b] m4a 解码与播放加载正常：{dur_m4a:.2f}s / {sr_m4a}Hz")

    for label, mode in (("CBR", ["-b:a", "128k"]), ("VBR", ["-q:a", "0"])):
        mp3 = os.path.join(test_dir, f"无索引 {label}.mp3")
        subprocess.run([audio_decode.FFMPEG, "-v", "error", "-i", wav1, "-ar", "48000",
                        "-c:a", "libmp3lame", *mode, "-write_xing", "0", mp3], check=True)
        s = audio_decode.DecodedSource.open(mp3)
        assert s.samplerate == 48000 and 3.99 < s.frames / s.samplerate < 4.10, (label, s.frames)
        assert probe_player.load(mp3) and len(probe_player.data) == s.frames
        print(f"[1c] {label} MP3：估算 {s.header_frames}、实际 {s.frames}，播放与测音对齐")
    check_contour()
    print("[1d] 显示保留颤音、半音换音/连续滑音与静音，抑制孤立毛刺和缩放尖峰")
    check_eq_dsp()
    check_live_pitch()
    check_lrc_parser(test_dir)

    audio, sr2 = sf.read(wav1, dtype="float32", always_2d=True)
    chunks = []
    midi = f0_engine.analyze(
        audio.mean(axis=1), sr2, method="pyin",
        fmin=note_to_hz("C2"), fmax=note_to_hz("C6"), smooth=3, octave=False,
        chunk_sec=1.0, overlap_sec=0.2,
        on_chunk=lambda i, s, m, total, last: chunks.append((i, s, len(m), last)),
    )
    assert len(chunks) >= 4 and np.sum(~np.isnan(midi)) > 100, f"分块推理异常：{chunks}"
    print(f"[2] 分块推理：{len(chunks)} 块，块边界 {[c[1] for c in chunks]}，有声 {int(np.sum(~np.isnan(midi)))} 帧")

    root = TkinterDnD.Tk() if HAS_DND else tk.Tk()
    root.attributes("-alpha", 0.0)
    app = App(root)
    assert app.pitch_canvas.theme == "星空" and app.lbl_harmony.cget("text") == "和声（开启精细测音后显示）"
    assert app.pitch_canvas.display_style == app.curve_style_combo.get() == "趋势"
    assert (app.pitch_canvas.x0, app.pitch_canvas.x1) == (0, INITIAL_VIEW_SEC)
    check_settings_chrome(app)
    print("[UI] 设置关闭按钮不裁切；列表工具图标及悬停、测音参数和关于页通过")
    app.on_volume(0)  # 测试真实播放时钟，不向扬声器输出音阶
    app.v["method"].set("pyin")
    app.v["smooth"].set(3)
    app.v["octave"].set(False)
    app.v["chunk"].set("10")
    app.add_paths([wav1, wav2, m4a])
    assert len(app.tracks) == 3, "播放列表未添加三首"
    assert app.current_path == wav1, "未自动载入第一首"
    assert [t["dur"] for t in app.tracks if t["path"] == m4a][0] > 3.5, "m4a 时长未读到"
    print("[3] 播放列表添加三首（含 m4a）并自动选中第一首")

    t0 = time.time()
    while app.job is not None and time.time() - t0 < 60:
        pump(root, 0.05)
    assert app._done_sig and app.pitch_canvas.times.size > 0
    assert int(np.sum(~np.isnan(app.pitch_canvas.midi))) > 100
    print(f"[4] 分块分析完成：{app.pitch_canvas.times.size} 帧，{int(np.sum(~np.isnan(app.pitch_canvas.midi)))} 帧有声")

    pump(root, 0.6)
    pos = app.player.position()
    revealed = app.pitch_canvas.reveal_t
    assert revealed is not None and 0.2 < revealed <= pos + 0.2, f"揭示未跟随：{revealed} vs {pos}"
    print(f"[5] 播放 {pos:.2f}s，曲线揭示到 {revealed:.2f}s")

    c = app.pitch_canvas
    ev = SimpleNamespace(x=c.winfo_width() // 2, y=c.winfo_height() // 2,
                         delta=120, state=0)
    c._on_wheel(ev)
    assert c.auto_follow, "缩放后自动跟随被关闭了"

    # 核心回归：实时模式 + 放大到 0.5 秒视野，播放时视图必须跟着播放头连续右移
    app.v["follow_mode"].set("实时")
    app.apply_view_settings()
    c.set_view(max(0.0, c.playhead - 0.25), c.playhead + 0.25)
    assert abs((c.x1 - c.x0) - 0.5) < 0.01, f"视野未缩小：{c.x1 - c.x0}"
    x0_before = c.x0
    pump(root, 0.9)
    pos2 = app.player.position()
    assert c.x0 > x0_before + 0.05, f"放大后视图没跟随：x0 {x0_before:.2f} -> {c.x0:.2f}"
    assert c.x0 - 0.05 <= pos2 <= c.x1 + 0.05, f"播放头跑出视野：{pos2:.2f} 不在 [{c.x0:.2f},{c.x1:.2f}]"
    print(f"[6] 实时模式，0.5s 视野跟随正常：x0 {x0_before:.2f}->{c.x0:.2f}，播放头 {pos2:.2f}")

    # 静音段必须断开，不能连成一条直线
    # 注意：先停掉播放计时，否则 _tick 会按真实播放位置把 reveal_t 拉回 1.6s，
    # 把第二条曲线裁掉，断言就会误判。
    app.v["reveal"].set(False)
    app.player.pause()
    if app._tick_id:
        app.root.after_cancel(app._tick_id)
        app._tick_id = None
    root.update()
    times = np.arange(400) * 0.01
    midi = np.concatenate([np.linspace(60, 64, 100), np.full(100, np.nan),
                           np.linspace(65, 67, 100), np.full(100, np.nan)])
    c.set_data(times, midi, 4.0, reveal_from=None)
    root.update()
    assert len(c.find_withtag("curve")) >= 2, "静音段被连成了一条线"

    # 跟随滚动不应触发全量重绘
    app.v["reveal"].set(False)
    c.set_view(0.0, 0.5)
    counts = {"redraw": 0}
    orig_redraw = c.redraw

    def counted():
        counts["redraw"] += 1
        orig_redraw()

    c.redraw = counted
    app.player.play(0.0)
    app._start_tick()
    pump(root, 0.8)
    assert counts["redraw"] <= 2, f"跟随期间仍在全量重绘：{counts['redraw']} 次"
    print(f"[6b] 静音断线正常；跟随 0.8s 仅全量重绘 {counts['redraw']} 次")

    # 曲线不能叠加：视图滚动后旧曲线若残留在原屏幕位置，会变成满屏交叉线。
    # 这里主动反复平移视图（模拟缩放/滚动），每帧曲线数必须保持稳定。
    app.player.pause()
    if app._tick_id:
        app.root.after_cancel(app._tick_id)
        app._tick_id = None
    root.update()
    n_max = 0
    for k in range(6):
        vx = 0.02 + k * 0.15
        c.set_view(vx, vx + 0.4)
        c.refresh_curve()
        root.update()
        n = len(c.find_withtag("curve"))
        n_max = max(n_max, n)
        assert n <= 2, f"曲线在叠加：视图 {vx:.2f}s 处有 {n} 段曲线"
    coords = [c.coords(i) for i in c.find_withtag("curve")]
    xs_all = [v for seg in coords for v in seg[0::2]]
    ml, _mt, w, _h = c._plot_box()
    assert xs_all and min(xs_all) >= ml - 20 and max(xs_all) <= ml + w + 20, \
        f"曲线跑出视野：{min(xs_all):.0f}~{max(xs_all):.0f} / {ml}~{ml + w}"
    print(f"[6c] 连续平移 6 次，曲线始终不超过 {n_max} 段，坐标都在视野内")

    assert app.btn_remeasure.winfo_ismapped() and app.log_panel.winfo_ismapped()
    assert int(app.log_text.cget("height")) == 5 and app.log_text.cget("state") == "disabled"
    c.set_view(0.05, 0.95, 53, 71)
    c.set_playhead(0.5)
    snapshot = (c.x0, c.x1, c.y0, c.y1, c.playhead, app._done_sig)
    for style in ("趋势", "原始", "平滑"):
        app.curve_style_combo.set(style)
        app.curve_style_combo.event_generate("<<ComboboxSelected>>")
        root.update()
        assert c.display_style == style and CFG.load_settings()["curve_style"] == style
        assert (c.x0, c.x1, c.y0, c.y1, c.playhead, app._done_sig) == snapshot
        assert app.job is None
        np.testing.assert_array_equal(c.midi, midi)
    for theme in ("浅色", "星空", "深海"):
        app.theme_combo.set(theme)
        app.theme_combo.event_generate("<<ComboboxSelected>>")
        root.update()
        assert c.theme == CFG.load_settings()["plot_theme"] == theme
        assert bool(c.find_withtag("backdrop")) == (theme != "浅色")
        assert (c.x0, c.x1, c.y0, c.y1, c.playhead, app._done_sig) == snapshot and app.job is None
    app.log_checkbox.invoke()
    assert not app.log_panel.winfo_manager() and CFG.load_settings()["show_log"] is False
    assert app.log_text.get("1.0", "end-1c")
    app.log_checkbox.invoke()
    app._log("\n".join(f"滚动自测 {j:02d}" for j in range(20)))
    root.update()
    app.log_text.yview_moveto(0)
    root.update()
    app.log_text.tag_add("sel", "1.0", "1.end")
    app._log("日志新消息")
    assert app.log_text.yview()[0] == 0 and app.log_text.tag_ranges("sel")
    assert "日志新消息" in app.log_text.get("1.0", "end-1c") and app.log_text.yview()[1] < 1.0
    print("[6g] 显示切换不重测、五行日志可开关/滚动/选中，新日志不抢滚动位置")

    # 翻页模式（默认）：竖线在页内不动，越过右边界才整页跳到左侧
    app.v["follow_mode"].set("翻页")
    app.apply_view_settings()
    c.set_view(0.0, 0.5)
    c._last_follow = 0.0
    assert c.follow(0.30) is False and abs(c.x0) < 1e-9, "翻页模式在页内不该移动视图"
    c._last_follow = 0.0
    assert c.follow(0.56) is True, "竖线越过右边界应翻页"
    assert abs(c.x0 - 0.56) < 1e-6, f"翻页后竖线应落在最左侧：x0={c.x0:.3f}"
    assert abs((c.x1 - c.x0) - 0.5) < 1e-6, "翻页后视野宽度应保持不变"
    # 翻页模式下播放也要能正常翻页，且竖线不越界
    app.v["reveal"].set(True)
    c.set_view(0.0, 0.5)
    app.player.play(0.0)
    app._start_tick()
    pump(root, 0.9)
    pos3 = app.player.position()
    assert c.x0 - 0.02 <= pos3 <= c.x1 + 0.02, f"翻页模式竖线跑出视野：{pos3:.2f} 不在 [{c.x0:.2f},{c.x1:.2f}]"
    print(f"[6e] 翻页模式：页内不动、越界整页跳回左侧（播放中 x0={c.x0:.2f}，竖线 {pos3:.2f}）")

    # 刷新间隔可自定义，非法输入回落到默认值
    app.v["tick_ms"].set("4")
    assert app.tick_ms() == 4
    app.v["tick_ms"].set(" 4 ms ")
    app.apply_view_settings()
    assert app.v["tick_ms"].get() == "4 ms" and app.pitch_canvas.frame_dt == 0.004
    app.v["tick_ms"].set("abc")
    assert app.tick_ms() == 10, "非法刷新间隔应回落到 10ms"
    app.v["tick_ms"].set("0")
    assert app.tick_ms() == CFG.TICK_MIN, "过小的刷新间隔应被夹紧"
    app.v["tick_ms"].set("10")
    app.apply_view_settings()
    print(f"[6f] 刷新间隔支持数字与 ms，非法输入回落 10 ms，下限夹到 {CFG.TICK_MIN} ms")

    check_eq_ui(app)
    print("[6d] 均衡器预置、实时拖动、自定义保存、旁路与归零，不重开播放流或重测")
    app.stop_play()
    assert app.player.position() == c.playhead == c.reveal_t == 0.0
    c.set_track_visibility(True, True)  # check_view replaces the quick-mode data with a two-track fixture.
    try:
        check_view(c)
    finally:
        app._sync_harmony_ui()
    check_ambient(c)
    print("[6h] 细线短尾与呼吸背景；流星/气泡仅在累计播放 50–70 秒时出现，暂停不计时")

    # 顺序切换时重播同一曲目不会取消后台任务。
    app.next_track(autoplay=False)
    assert app.current_path == wav2, "下一首切换失败"
    assert app.header.lyric_lines == ("", "") and not app.header.find_withtag("header-lyrics")
    task = app.job
    app.load_track(wav2, autoplay=False)
    assert task is not None and app.job is task and not task.stopped, "重播同一曲目导致后台任务被取消"
    app.prev_track(autoplay=False)
    assert app.current_path == wav1, "上一首切换失败"
    assert pump(root, 20, until=lambda: app.job is None and bool(app._done_sig)), app.lbl_status.cget("text")
    print("[8] 上一首/下一首切换正常")

    check_transport(app)
    print("[9] 列表、播放和循环按钮有焦点时空格可暂停/继续；空格不误触循环或日志")
    check_monitor_and_lyrics(app)
    print("[歌词/移调] LRC 同名载入、播放定位、隐藏/恢复；实播移调不更换音频流、不重测")
    check_dropdown_playing(app)
    print("[下拉菜单] 曲线、画布、试听移调的列表取得焦点时，播放头与进度条继续刷新")
    check_playlist_controls(app)
    print("[10] 左侧名称升降序、单曲循环、随机不重排/不重复及历史回退正常")
    # 新底栏的进度条要从实际鼠标位置定位，音量滑杆也保持独立。
    app.stop_play()
    target = app.player.duration * .6
    x, y = app.scale_pos._point(target)
    for name in ("<ButtonPress-1>", "<ButtonRelease-1>"):
        app.scale_pos.event_generate(name, x=round(x), y=round(y))
    assert abs(app.player.position() - target) < .03 and not app.player.playing
    vx, vy = app.scale_vol._point(42)
    for name in ("<ButtonPress-1>", "<ButtonRelease-1>"):
        app.scale_vol.event_generate(name, x=round(vx), y=round(vy))
    assert abs(app.player.volume - .42) < .015 and abs(app.player.position() - target) < .03
    app.on_volume(0)

    long_wav = make_wav(os.path.join(test_dir, "selftest_long.wav"), ["A3"], dur_each=42)
    app.add_paths([long_wav], autoplay=False)
    app.load_track(long_wav, autoplay=False, prepare=False)
    assert c.times.size == 0 and app.job is None
    assert (c.x0, c.x1, c.playhead) == (0, INITIAL_VIEW_SEC, 0)
    app.seek(35)
    assert (c.x0, c.x1, c.playhead) == (12, 42, 35)
    c.init_data(4200, app.player.duration, reveal_from=app.player.position())
    assert (c.x0, c.x1) == (12, 42), "首个测音块到达不应重置视野"
    app.pitch_canvas_reset()
    assert (c.x0, c.x1) == (0, 42)
    print("[11] 42 秒 WAV 刚载入即显示 0–30 秒；未测音可定位，首块保留视野，全曲可回看")

    assert not any("回调错误" in row for row in app._log_buf), app._log_buf
    app.on_close()
    print("SELFTEST OK")


if __name__ == "__main__":
    os.environ.setdefault("PLAYER_SMOKE", "1")
    parent = Path(os.environ.get("PLAYER_TEST_TMP", os.path.join(BASE, "output")))
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="player-selftest-", dir=parent) as directory:
        main(directory)
