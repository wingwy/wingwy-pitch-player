# -*- coding: utf-8 -*-
"""Native EXE entry: extract the verified core and run Pitch Player in private Python."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from runtime_paths import (BASE_ENV, EXE_ENV, HOME_ENV, TransientDirectoryError, active_python, child_env,
                           require_portable_home, write_json)

NO_CONSOLE = 0x08000000


def unpack(source, parent, digest, entry):
    target = parent/digest[:20]
    if (target/entry).is_file() and (target/'ready.sha256').is_file() and (target/'ready.sha256').read_text().strip() == digest:
        return target
    if target.exists():
        raise RuntimeError(f'本地程序目录不完整：{target}\n请先备份或重命名该目录，再运行 EXE。')
    with source.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
            raise ValueError('EXE 内部文件校验失败，请重新下载。')
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent, prefix='.install-') as temp:
        draft = Path(temp)/'files'
        draft.mkdir()
        with ZipFile(source) as z:
            for name in z.namelist():
                parts = PurePosixPath(name).parts
                if not parts or any(p in ('..','/') or '\\' in p or ':' in p for p in parts):
                    raise ValueError('安装包包含非法路径。')
                path = draft.joinpath(*parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, path.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
        if not (draft/entry).is_file():
            raise RuntimeError(f'安装包缺少 {entry}。')
        (draft/'ready.sha256').write_text(digest+'\n', encoding='ascii')
        try:
            draft.rename(target)
        except FileExistsError:
            if not (target/entry).is_file() or not (target/'ready.sha256').is_file() or (target/'ready.sha256').read_text().strip() != digest:
                raise
    return target


def installed_compatible_core(home, digest):
    # Trusted build-time compatibility ID, optional in private previews. Never
    # unpack the old archive or substitute a different installation on disk.
    if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
        return None
    folder = home/'runtime'/digest[:20]
    base = folder/'python.exe'
    try:
        if base.is_file() and (folder/'ready.sha256').read_text(encoding='ascii').strip() == digest:
            if active_python(home, base) != base:
                return base
    except (OSError, ValueError):
        pass
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, help='override the writable directory next to the EXE (testing)')
    use = parser.add_mutually_exclusive_group()
    use.add_argument('--doctor', action='store_true', help='write environment-check.json into the data directory')
    use.add_argument('--smoke', action='store_true', help='run a short launch check without displaying a window')
    use.add_argument('--install', choices=('playback','quick','mdx','cuda','all'), help='run the same installer without opening the GUI')
    parser.add_argument('files', nargs='*', help='local audio or Pitch Player .pch files to open')
    args = parser.parse_args()
    launcher = Path(sys.executable).resolve()
    try:
        home = require_portable_home(args.data_dir or launcher.parent)
    except TransientDirectoryError as exc:
        if not (args.doctor or args.smoke or args.install):
            raise  # Normal desktop launch shows the move/save instruction.
        if sys.stderr is not None:
            print(str(exc), file=sys.stderr)
        return 2
    try:
        home.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix='.pitch-write-', dir=home):
            pass
    except OSError as exc:
        raise OSError(f'无法写入播放器目录：\n{home}\n请将 PitchPlayer.exe 移到可写目录后重试。') from exc
    bundle = Path(getattr(sys, '_MEIPASS', Path(__file__).parent))
    manifest = json.loads((bundle/'payload.json').read_text(encoding='utf-8'))
    base = installed_compatible_core(home, manifest.get('compatible_installed_core'))
    if base is None:
        base = unpack(bundle/'core.zip', home/'runtime', manifest['core'], 'python.exe')/'python.exe'
    app = unpack(bundle/'app.zip', home/'app', manifest['app'], 'pitch_player.pyw')
    py = active_python(home, base)
    env = child_env(py, home)
    env.update({BASE_ENV:base.relative_to(home).as_posix(), HOME_ENV:str(home), EXE_ENV:str(launcher), 'TQDM_DISABLE':'1'})
    env.pop('PLAYER_SMOKE', None)
    env.pop('PLAYER_SMOKE_MS', None)
    # PyInstaller changes the Win32 DLL search directory for its own bootloader.
    # Do not let that temporary directory affect the private Python subprocess.
    ctypes.windll.kernel32.SetDllDirectoryW(None)
    common = ['-I', '-B', '-X', 'utf8']
    if args.doctor or args.install:
        action = ['install', args.install] if args.install else ['probe']
        with (home/('install.log' if args.install else 'doctor.log')).open('wb') as log:
            p = subprocess.run([str(py), *common, '-u', str(app/'runtime_env.py'), *action],
                               cwd=home, env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=NO_CONSOLE)
        filename = 'install.log' if args.install else 'doctor.log'
        if p.returncode:
            return p.returncode
        lines = (home/filename).read_text(encoding='utf-8', errors='replace').splitlines()
        data = next(s[11:] for s in reversed(lines) if s.startswith('PP_ENV_JSON'))
        write_json(home/'environment-check.json', json.loads(data))
        return 0
    command = [str(py.with_name('pythonw.exe')), *common, str(app/'pitch_player.pyw'),
               *(str(Path(name).absolute()) for name in args.files)]
    if args.smoke:
        env.update(PLAYER_SMOKE='1', PLAYER_SMOKE_MS='1650')
        p = subprocess.run(command, cwd=home, env=env, timeout=45, creationflags=NO_CONSOLE)
        write_json(home/'launcher-smoke.json', {'exit':p.returncode, 'python':str(py), 'app':str(app)})
        return p.returncode
    subprocess.Popen(command, cwd=home, env=env, creationflags=NO_CONSOLE)
    return 0


if __name__ == '__main__':
    try:
        result = main()
    except Exception as exc:
        ctypes.windll.user32.MessageBoxW(None, str(exc), '音高播放器 · 启动失败', 16)
        result = 1
    raise SystemExit(result)
