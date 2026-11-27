# -*- coding: utf-8 -*-
"""Paths shared by the native exe launcher and the private Python runtime."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
from uuid import uuid4

BASE_ENV = 'PITCHPLAYER_BASE_PYTHON'
HOME_ENV = 'PITCHPLAYER_HOME'
EXE_ENV = 'PITCHPLAYER_LAUNCHER'
PORTABLE_LAYOUT = 'portable-python-v1'


class TransientDirectoryError(RuntimeError):
    pass


def require_portable_home(home):
    """Don't unpack or install into disposable Windows/download-preview caches."""
    home = Path(home).resolve()
    transient = [Path(value) for key in ('TEMP', 'TMP', 'TMPDIR') if (value := os.environ.get(key))]
    if local := os.environ.get('LOCALAPPDATA'):
        transient.extend((Path(local)/'Temp', Path(local)/'Hermes'/'cache'))
    if windows := os.environ.get('SystemRoot'):
        transient.append(Path(windows)/'Temp')
    for root in transient:
        if root.is_absolute() and home.is_relative_to(root.resolve()):
            raise TransientDirectoryError(f'当前位置是临时目录或下载预览缓存：\n{home}\n\n'
                                          '请把 PitchPlayer.exe 保存到要使用的文件夹，再从那里启动。'
                                          '工具、权重和下载文件都保存在该文件夹内。')
    return home


def console_python(exe=None):
    path = Path(sys.executable if exe is None else exe)
    return path.with_name('python.exe') if path.name.casefold() == 'pythonw.exe' else path


def private_base(home):
    path = os.environ.get(BASE_ENV)
    if path:
        p = (home / path).resolve()
        if p.is_file() and p.name == 'python.exe' and p.parent.parent == home/'runtime' and re.fullmatch(r'[0-9a-f]{20}', p.parent.name):
            return p
    return None


def addons(home, base):
    return home/'python-addons'/base.parent.name


def active_python(home, base):
    directory = addons(home, base)
    try:
        marker = json.loads((directory/'active.json').read_text(encoding='utf-8'))
        name = marker['name']
        if isinstance(name, str) and re.fullmatch(r'env-[0-9a-f]{32}', name):
            path = directory/name/'python.exe'
            proof = json.loads((path.parent/'verified.json').read_text(encoding='utf-8'))
            if (isinstance(proof, dict) and proof.get('layout') == PORTABLE_LAYOUT and path.is_file()
                    and path.with_name('pythonw.exe').is_file() and not (path.parent/'pyvenv.cfg').exists()):
                return path
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return base


def write_json(path, data):
    tmp = path.with_name(f'.{path.name}-{uuid4().hex}.tmp')
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def child_env(base, home=None):
    # Never consult a user/system pip config or load Tcl/Python from another install.
    ignored = ('PIP_', 'PYTHON')
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith(ignored)
           and k.upper() not in ('TCL_LIBRARY', 'TK_LIBRARY', 'PATH', 'SD_ENABLE_ASIO')}
    win = Path(env.get('SystemRoot', 'C:/Windows'))
    env['PATH'] = os.pathsep.join(map(str, (base.parent, win/'System32', win)))
    env['PIP_CONFIG_FILE'] = os.devnull
    if home is not None:
        scratch = home/'runtime'/'tmp'
        scratch.mkdir(parents=True, exist_ok=True)
        caches = home/'output'/'.runtime-cache'
        # Python, pip and optional numerical libraries must not fall back to the user profile.
        extra = dict.fromkeys(('TEMP', 'TMP', 'TMPDIR'), scratch)
        extra.update(XDG_CACHE_HOME=caches, NUMBA_CACHE_DIR=caches/'numba', TORCH_HOME=caches/'torch',
                     CUDA_CACHE_PATH=caches/'cuda', HF_HOME=caches/'huggingface', MPLCONFIGDIR=caches/'matplotlib',
                     LIBROSA_DATA_DIR=caches/'librosa', JOBLIB_TEMP_FOLDER=scratch,
                     PIP_CACHE_DIR=home/'downloads'/'pip')
        env = {k:v for k,v in env.items() if k.upper() not in extra}
        env.update({k:str(v) for k,v in extra.items()})
    return env
