# -*- coding: utf-8 -*-
"""PCH migration, real playback and manual refresh; no GPU or user media needed."""
from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import shutil
import tempfile
import tkinter as tk
from unittest.mock import patch

import numpy as np
import soundfile as sf

import audio_decode
import config as cfg
import f0_engine
import file_identity
from pitch_file import FRAME_SEC, PitchRecord, matching_audio, read_pitch, write_pitch
from pitch_player import App
import pitch_analysis
from pitch_store import PitchStore
import playlist_io
from selftest import pump
import stem_cache


def tone(path, freq):
    sr = 22050
    t = np.arange(sr * 3) / sr
    sf.write(path, (.18 * np.sin(2 * np.pi * freq * t)).astype('float32'), sr)


def invalid(fn, error=(OSError, ValueError)):
    try:
        fn()
    except error:
        return
    raise AssertionError('invalid file or collision was accepted')


def check_stem_workspace(tmp):
    workspace = stem_cache.StemWorkspace()
    with workspace.use():
        base = workspace.directory(create=True)
        stems = {role: base / f'{role}.wav' for role in ('instrumental', 'vocals')}
        for i, p in enumerate(stems.values()):
            tone(p, 440 + i*50)
        folder = tmp / '分轨保存冲突'
        folder.mkdir()
        existing = folder / '同名_instrument.wav'
        tone(existing, 330)
        previous = existing.read_bytes()
        saved = stem_cache.export_stems(stems, folder, '同名.wav')
        assert {p.name for p in saved} == {'同名_2_instrument.wav', '同名_2_main.wav'}
        assert previous == existing.read_bytes() and saved == stem_cache.export_stems(stems, folder, '同名.wav')
        workspace.close()
        assert base.is_dir()
        invalid(workspace.acquire)
    assert not base.exists() and all(p.is_file() for p in saved)


def run(tmp):
    cfg.SETTINGS_FILE = tmp / 'settings.json'
    pitch_analysis.PITCH_OUT = tmp / 'pitch'
    file_identity.INDEX_PATH = tmp / 'index.sqlite3'
    playlist_io.LAST_PLAYLIST = tmp / 'playlist.m3u8'
    stem_cache.STEMS_OUT = tmp / 'old-stems'
    audio_decode.DECODE_DIR = str(tmp / 'decoded')
    check_stem_workspace(tmp)
    song, other = tmp / '夏夜 一句.wav', tmp / '另一首.wav'
    tone(song, 440)
    tone(other, 310)
    original = song.read_bytes()
    song.with_suffix('.lrc').write_text('[00:00]第一句\n[00:01]下一句\n', encoding='utf-8')
    sidecar = song.with_suffix('.pch')
    digest = file_identity.file_id(song)

    root = tk.Tk()
    root.attributes('-alpha', 0.)
    errors = []
    root.report_callback_exception = lambda t, v, tb: errors.append(str(v))
    app = App(root)
    try:
        app.on_volume(0)
        app.v['auto'].set(False)
        app.v['method'].set('pyin')
        app.v['chunk'].set('1')
        app.add_paths([song, other], autoplay=False)
        assert app.current_path == str(song) and app.btn_export_pitch.instate(['disabled'])
        job = app._new_job()
        directory = Path(pitch_analysis.PITCH_OUT) / 'by-content' / digest / job.curve_sig
        directory.mkdir(parents=True)
        old = np.linspace(60.1, 62.87, 300)
        old[135:143] = np.nan
        for i, midi in enumerate(np.split(old, 3)):
            np.savez_compressed(directory / f'{i:04d}.npz', midi=midi, start_frame=i*100, total_frames=300)
        before = {p.name: p.read_bytes() for p in directory.iterdir()}
        with patch.object(f0_engine, 'analyze', side_effect=AssertionError('legacy cache triggered inference')) as infer:
            app.start_analysis()
            assert pump(root, 9, lambda: app.job is None and app._pitch_record is not None), app._log_buf
            infer.assert_not_called()
        assert set(p.name for p in directory.iterdir()) == set(before)
        assert all((directory / name).read_bytes() == val for name, val in before.items())
        store = PitchStore(pitch_analysis.PITCH_OUT)
        saved = store.directory / sidecar.name
        assert store.index.read_text(encoding='utf-8') == f'{song.name}\t3000\t{digest}\n'
        assert not sidecar.exists()
        np.testing.assert_array_equal(read_pitch(saved).lead, old)
        duplicate = tmp / '只改了文件名.wav'
        shutil.copyfile(song, duplicate)
        with patch('pitch_store.file_id', side_effect=AssertionError('duration miss read SHA-256')) as unexpected:
            assert store.find(song, 3.001) is None
            unexpected.assert_not_called()
        assert store.find(duplicate, 3.)[0] == saved
        assert store.find(other, 3.) is None  # equal decoded length, but different content
        stamp = duplicate.stat()
        duplicate.write_bytes(other.read_bytes())  # same path, length, size, inode and mtime
        os.utime(duplicate, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        assert file_identity.file_id(duplicate) == digest  # the metadata shortcut is deliberately stale
        assert store.find(duplicate, 3.) is None  # lookup actually checks original bytes
        collision = tmp / '另一目录' / song.name
        collision.parent.mkdir()
        tone(collision, 370)
        different = file_identity.file_id(collision)
        saved_same, _ = store.save(replace(read_pitch(saved), sha256=different, lead=old - 1.0))
        assert saved_same == store.directory / 'by-sha256' / different / saved.name
        assert store.find(song, 3.)[0] == saved and store.find(collision, 3.)[0] == saved_same
        assert set(store.rows()) == {(song.name, 3000, digest), (song.name, 3000, different)}
        corrupt = saved_same.read_bytes()
        saved_same.write_bytes(corrupt[:-4])
        assert store.find(collision, 3.) is None  # a list entry alone cannot stand in for the curve
        saved_same.write_bytes(corrupt)
        print('[音高库] 毫秒预筛、完整 SHA-256、三列索引、同名异曲和损坏 PCH 均验证')
        with patch('pitch_player.filedialog.asksaveasfilename', return_value=str(sidecar)) as picker:
            app.btn_export_pitch.invoke()
            assert picker.call_args.kwargs['initialfile'] == sidecar.stem + '_导出.pch'
        assert sidecar.stat().st_size < len(original)
        assert read_pitch(sidecar).sha256 == digest
        assert matching_audio(sidecar, read_pitch(sidecar)) == song
        initial = sidecar.read_bytes()

        with patch.object(app, '_new_job', side_effect=AssertionError('valid PCH triggered a job')) as no_jobs:
            app.load_track(other, autoplay=False, prepare=False)
            app.v['auto'].set(True)
            # Loading the source (like LRC) even with mismatched preferred analysis settings.
            app.load_track(song, autoplay=False)
            app.v['pitch_mode'].set('precise')
            app.start_analysis()
            app.toggle_play()
            assert pump(root, 2, lambda: app.player.position() > 0.18)
            assert app.player.ok and app._pitch_record.mode == 'quick' and app._auto_timer is None
            app.stop_play()
            np.testing.assert_array_equal(app.pitch_canvas.midi, old)
            assert app.header.lyric_lines[0] == '第一句'
            app.v['pitch_mode'].set('quick')
            app.open_inputs([sidecar], autoplay=False)
            assert app.player.ok and app.current_path == str(song)
            no_jobs.assert_not_called()
        print('[PCH] 旧分块无损合并；双击/打开原曲共享时间轴，播放、歌词和 PCH 就绪时不启动测音')

        with patch.object(f0_engine, 'analyze', side_effect=ValueError('测试：算法失败')):
            app.btn_remeasure.invoke()
            assert pump(root, 10, lambda: app.job is None and '已保留原 PCH' in app.lbl_status.cget('text'))
        assert sidecar.read_bytes() == initial and song.read_bytes() == original
        np.testing.assert_array_equal(read_pitch(saved).lead, old)
        np.testing.assert_array_equal(app.pitch_canvas.midi, old)
        app.btn_remeasure.invoke()
        assert pump(root, 75, lambda: app.job is None and '已更新音高文件' in app.lbl_status.cget('text')), app._log_buf
        now = read_pitch(sidecar)
        assert abs(float(np.nanmedian(now.lead)) - 69) < .3 and now.sha256 == digest
        assert sidecar.read_bytes() != initial and song.read_bytes() == original
        np.testing.assert_array_equal(now.lead, app.pitch_canvas.midi)
        np.testing.assert_array_equal(now.lead, read_pitch(saved).lead)
        print('[PCH] 使用真实 pYIN 手动更新；失败路径保留原曲线和文件')

        lonely_dir = tmp / '无原音频'
        lonely_dir.mkdir()
        lonely = lonely_dir / '独立曲线.PCH'
        dual = PitchRecord(song.name, digest, 3., 'precise', old, old - 7,
                           (np.full_like(old, -10.), np.full_like(old, -21.)))
        write_pitch(lonely, dual, expected=None)
        assert read_pitch(lonely).frames == 300
        np.testing.assert_array_equal(dual.harmony, read_pitch(lonely).harmony)
        np.testing.assert_array_equal(dual.levels, read_pitch(lonely).levels)
        with patch.object(app, '_new_job', side_effect=AssertionError('standalone triggered a job')):
            app.open_inputs([lonely], autoplay=True)
            assert not app.current_path and not app.player.ok and not app.player.playing
            assert app.pitch_canvas.duration == 3.
            assert app.check_lead.winfo_manager() and app.check_harmony.winfo_manager()
            assert app.pitch_canvas.times[100] == 100 * FRAME_SEC
            app.seek(1.2)
            assert app.lbl_time.cget('text') == '0:01.2' and app.lbl_duration.cget('text') == '0:03.0'
            assert '无匹配原音频' in app.lbl_status.cget('text')
        wrong = other.with_suffix('.pch')
        shutil.copyfile(sidecar, wrong)
        app.v['auto'].set(False)
        app.load_track(other, autoplay=False)
        assert app.player.ok and app._pitch_record is None and '不匹配' in app.lbl_status.cget('text')

        damaged = tmp / '损坏.pch'
        damaged.write_bytes(initial[:-4])
        invalid(lambda: read_pitch(damaged))
        invalid(lambda: write_pitch(lonely, replace(dual, audio_name='../wrong.wav')))
        invalid(lambda: write_pitch(lonely, dual, expected=None))
        stamp = file_identity.file_stamp(lonely)
        data = lonely.read_bytes()
        lonely.write_bytes(data + b'x')
        invalid(lambda: write_pitch(lonely, dual, expected=stamp))
        assert lonely.read_bytes() == data + b'x'
        assert not list(tmp.rglob('.pitch-*.tmp')) and not errors, errors
        print('[PCH] 双轨原值、独立预览、错配/损坏拒收、不覆盖外部改动；分轨保留/清理与重名保护通过')
    finally:
        app.on_close()


if __name__ == '__main__':
    os.environ['PLAYER_SMOKE'] = '1'
    parent = Path(os.environ.get('PLAYER_TEST_TMP', cfg.DATA_ROOT / 'output'))
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='player-pch-', dir=parent) as td:
        run(Path(td))
    print('PCH SELFTEST OK')
