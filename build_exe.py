# -*- coding: utf-8 -*-
"""Build a compact Windows EXE and an allowlisted GitHub source archive (no private data)."""
from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess as sp
import sys
import tempfile
import zipfile

BASE = Path(__file__).resolve().parent
LIMIT = 100_000_000  # stricter than GitHub's 100 MiB per git file
# Only the ordinary PortAudio DLL is used by the player; do not ship the ASIO SDK build.
ASIO = 'Lib/site-packages/_sounddevice_data/portaudio-binaries/libportaudio64bit-asio.dll'
APP = (
    'audio_decode.py', 'audio_eq.py', 'audio_player.py', 'config.py', 'f0_engine.py', 'file_identity.py', 'grade_batch.py', 'grade_store.py', 'harmony_gate.py', 'harmony_suspect.py',
    'lyrics_lrc.py', 'pitch_analysis.py', 'pitch_canvas.py', 'pitch_display.py', 'pitch_distribution.py', 'pitch_edit.py', 'pitch_file.py', 'pitch_store.py',
    'pitch_player.py', 'pitch_player.pyw', 'pitch_player.ico',
    'pitch_scenery.py', 'pitch_separation.py', 'pitch_shift.py', 'pitch_theme.py', 'player_environment.py', 'player_options.py',
    'player_ui.py', 'playlist_io.py', 'rmvpe_model.py', 'runtime_assets.py', 'runtime_env.py', 'runtime_paths.py', 'song_overview.py', 'stem_cache.py',
    'requirements-core.txt', 'requirements-pyin.txt', '发布说明.md', 'docs/第三方声明.md', 'docs/运行时来源.md',
)
SOURCE = APP + ('build_exe.py', 'exe_launcher.py', 'selftest.py', 'selftest_modes.py', 'selftest_pch.py', 'selftest_overview.py', 'selftest_harmony.py', 'selftest_edit.py',
               'README.md', 'CHANGELOG.md', 'requirements-build.txt', 'requirements.txt', 'requirements-separation.txt',
               '.gitignore', 'tools/rubberband/README.md', 'docs/进阶说明.md', 'docs/歌曲难度说明.md',
               'docs/pitch-edit-v1.1.png', 'docs/pitch-player.png', 'docs/pitch-settings.png',
               'docs/pitch-harmony.png', 'docs/pitch-runtime.png')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def archive(path, records, compression=zipfile.ZIP_DEFLATED):
    with zipfile.ZipFile(path, 'w', compression=compression, compresslevel=6) as z:
        for src, name in records:
            item = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            item.compress_type = compression
            with z.open(item,'w') as out, src.open('rb') as f:
                shutil.copyfileobj(f,out,256*1024)


def ignored(_directory, names):
    return {n for n in names if n in ('__pycache__', 'test', 'tests', 'site-packages') or n.endswith(('.pdb', '.pyc', '.chm'))}


def core_records(path):
    for p in sorted(path.rglob('*')):
        rel = p.relative_to(path)
        if p.is_file() and rel.as_posix() != ASIO and not any(i in ('tests','__pycache__') for i in rel.parts) and not (
            rel.parts[:2] == ('Lib', 'site-packages') and p.suffix in ('.whl', '.pyc', '.pdb')
        ):
            yield p, rel.as_posix()


def reuse_core_archive(source, dest):
    with zipfile.ZipFile(source) as existing:
        if ASIO not in existing.namelist():
            shutil.copy2(source, dest)
            return
        with zipfile.ZipFile(dest, 'w') as out:
            for member in existing.infolist():
                if member.filename == ASIO:
                    continue
                with existing.open(member) as inp, out.open(member, 'w') as target:
                    shutil.copyfileobj(inp, target, 256*1024)

def compatible_core(original, clean):
    """An opt-in preview may reuse installed add-ons from the same core sans ASIO."""
    with zipfile.ZipFile(original) as old, zipfile.ZipFile(clean) as new:
        old_names, new_names = set(old.namelist()), set(new.namelist())
        if old_names - {ASIO} != new_names or ASIO in new_names:
            raise ValueError('旧基础运行时与新包不兼容。')
        for name in new_names:
            with old.open(name) as a, new.open(name) as b:
                if hashlib.file_digest(a, 'sha256').digest() != hashlib.file_digest(b, 'sha256').digest():
                    raise ValueError(f'旧基础运行时包含不同版本的文件：{name}')
    return digest(original)


def canonical(name):
    return re.sub(r'[-_.]+','-',name.lower())


def core_requirements():
    return dict(tuple(x.split('==', 1)) for x in (BASE/'requirements-core.txt').read_text().splitlines() if '==' in x and not x.startswith('#'))


def reuse(site, paths):
    locations = [paths/'Lib'/'site-packages', paths.parent/'vendor']
    wheels = {canonical(x.metadata['Name']):x for x in metadata.distributions(path=list(map(str,locations)))}
    for name, v in core_requirements().items():
        d = wheels.get(canonical(name))
        if d is None or d.version != v or not d.files:
            raise RuntimeError(f'现有环境缺少精确版本 {name}=={v}；请让构建器从 PyPI 安装。')
        for file in d.files:
            parts = PurePosixPath(str(file)).parts
            if '..' in parts or '/' in parts or '__pycache__' in parts or str(file).endswith('.pyc'):
                continue
            source = Path(d.locate_file(file))
            if source.is_file():
                dest = site.joinpath(*parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, dest)


def prepare_runtime(source, dest, cached_env):
    dest.mkdir()
    for n in ('DLLs','Lib','tcl'):
        shutil.copytree(source/n, dest/n, ignore=ignored)
    for f in source.iterdir():
        if f.is_file() and (f.suffix.lower() in ('.exe','.dll') or f.name in ('LICENSE.txt','BUILD')):
            shutil.copy2(f, dest/f.name)
    site = dest/'Lib'/'site-packages'
    site.mkdir()
    py = dest/'python.exe'
    if cached_env:
        reuse(site, cached_env)
    else:
        uv = shutil.which('uv')
        if not uv:
            raise RuntimeError('安装 uv 或传入已验证且版本一致的 --reuse-core-env。')
        sp.run([uv,'--no-config','pip','install','--index-url','https://pypi.org/simple','--only-binary',':all:',
                '--python',str(py),'--target',str(site),'-r',str(BASE/'requirements-core.txt')], check=True)
    out = sp.check_output([str(py),'-I','-B','-X','utf8','-c',
                           'import sys,platform;import numpy,scipy.signal,sounddevice,soundfile,PIL,tkinter,tkinterdnd2,pip;'
                           'assert sys.version_info[:2] == (3,12) and platform.machine().lower() == "amd64";'
                           't=tkinter.Tcl();print(sys.version.split()[0], numpy.__version__, soundfile.__libsndfile_version__, t.eval("info patchlevel"))'],
                          cwd=dest, text=True, encoding='utf-8')
    print('独立基础运行时：',out.strip(),flush=True)


def build(a):
    if os.name != 'nt':
        raise RuntimeError('请在 Windows x64 上构建。')
    out, scratch = a.output.resolve(), a.work_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    names = ('PitchPlayer.exe','PitchPlayer-source.zip','SHA256SUMS.txt')
    if any((out/n).exists() for n in names):
        raise FileExistsError('目标目录已有交付文件，请指定一个新目录。')
    with tempfile.TemporaryDirectory(prefix='pitch-build-',dir=scratch) as td:
        stage = Path(td)
        # Stage only the explicitly listed code and runtime. Never scan models or output/.
        archive(stage/'PitchPlayer-source.zip', [(BASE/n, 'PitchPlayer/'+n) for n in SOURCE])
        archive(stage/'app.zip', [(BASE/n,n) for n in APP])
        core = stage/'core.zip'
        if a.core_zip and a.core_zip.is_file():
            reuse_core_archive(a.core_zip, core)
        else:
            path = stage/'python'
            prepare_runtime(a.python_dir.resolve(), path, a.reuse_core_env.resolve() if a.reuse_core_env else None)
            archive(core, core_records(path), zipfile.ZIP_LZMA)
            if a.core_zip:
                a.core_zip.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(core,a.core_zip)
        print(f'压缩基础运行时：{core.stat().st_size:,} bytes',flush=True)
        sums = {k:digest(stage/(k+'.zip')) for k in ('app','core')}
        if a.compatible_installed_core:
            sums['compatible_installed_core'] = compatible_core(a.compatible_installed_core, core)
        (stage/'payload.json').write_text(json.dumps(sums),encoding='utf-8')
        params = [sys.executable,'-X','utf8','-B','-m','PyInstaller','--noconfirm','--clean','--noupx',
                  '--onefile','--windowed','--name','PitchPlayer','--icon',str(BASE/'pitch_player.ico'),
                  '--distpath',str(stage/'dist'), '--workpath',str(stage/'work'),
                  '--specpath',str(stage),'--paths',str(BASE), *(x for k in ('app.zip','core.zip','payload.json') for x in ('--add-data',str(stage/k)+':.')),
                  str(BASE/'exe_launcher.py')]
        sp.run(params, check=True, cwd=stage)
        products = (stage/'dist'/'PitchPlayer.exe',stage/'PitchPlayer-source.zip')
        for p in products:
            if p.stat().st_size >= LIMIT:
                raise RuntimeError(f'{p.name} 超过 100,000,000 字节：{p.stat().st_size:,}')
        with products[0].open('rb') as f:
            assert f.read(2) == b'MZ', 'not a Windows executable'
        text = ''.join(f'{digest(p)}  {p.name}\n' for p in products)
        for p in products:
            shutil.copy2(p,out/p.name)
            print(f'{(out/p.name).as_posix()} · {p.stat().st_size:,} bytes',flush=True)
        (out/'SHA256SUMS.txt').write_text(text,encoding='ascii')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--python-dir', type=Path, required=True, help='clean Windows amd64 CPython 3.12 base (uv Python install)')
    p.add_argument('--reuse-core-env', type=Path, help='copy only pinned wheels from an existing verified environment (optional)')
    p.add_argument('--core-zip', type=Path, help='reuse a previously built trusted core ZIP (optional)')
    p.add_argument('--compatible-installed-core', type=Path, help='private preview: verified equivalent old core whose installed add-ons can be reused')
    p.add_argument('--output', type=Path, default=BASE/'release'/'github-candidate')
    p.add_argument('--work-dir', type=Path, default=Path(tempfile.gettempdir()))
    build(p.parse_args())
