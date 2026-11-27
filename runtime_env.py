# -*- coding: utf-8 -*-
"""Probe, download and install a verified private Windows runtime, off the Tk thread."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes as ct
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import platform
from queue import Empty, Queue
import shutil
import subprocess
import sys
import threading
import time
from uuid import uuid4

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))      # also works under -I
from config import DATA_ROOT, MODEL_DIR, TOOL_DIR, DEFAULTS, load_settings, model_path
from runtime_assets import Fetcher, MDX, NO_CONSOLE, RMVPE, ROFORMER, WINDOWS, sha256
from runtime_paths import (PORTABLE_LAYOUT, active_python, addons, child_env, console_python, private_base,
                           require_portable_home, write_json)

PROFILES = {
    'playback': ('播放组件 · 解码与移调', '安装 FFmpeg 解码和 Rubber Band 实时移调。'),
    'quick': ('CPU 快速测音（粗测）', '安装播放组件与 pYIN。直接测原曲，伴奏和叠唱容易干扰结果；没有可用 CUDA、只想粗看旋律时使用。'),
    'mdx': ('CPU 去背景测音', '用 MDX-Net 去掉伴奏后再测全部人声。含 CPU 推理组件、分离模型和测音权重。'),
    'cuda': ('NVIDIA 精细测音（推荐）', '安装 CUDA 12.8 推理环境、两阶段分离模型及 RMVPE、CREPE 等测音权重。下载数 GB；两阶段分离用 CPU 会很慢，本档需要兼容的 NVIDIA 显卡与 CUDA 驱动。'),
}
INSTALL_CHOICES = (*PROFILES, 'all')
MIN_CUDA_DRIVER = 12080
ALL_MODULES = ('合并安装播放、快速粗测、去背景和精细测音的组件；共用依赖只装一份。'
               '有兼容的 NVIDIA CUDA 时装 CUDA 版，否则安装可用的 CPU 模块并跳过精细测音。')
CPU_ONLY = '无兼容 CUDA，已跳过精细测音。'
_PYTHON_ROWS = {
    'playback': (),
    'quick': ('pyin',),
    'mdx': ('pyin', 'torch', 'separator', 'crepe', 'fcpe'),
    'cuda': ('pyin', 'torch', 'separator', 'crepe', 'fcpe', 'cuda'),
}
# Weight files inside the official pinned wheels, not a second download.
_WHEEL_WEIGHTS = {
    'crepe': ('torchcrepe', 'torchcrepe/assets/full.pth', '133225604dedd2e4005f8bbd1bd0a2ec073ba8b7a6cd31ff6d5edbbfa3539986'),
    'fcpe': ('torchfcpe', 'torchfcpe/assets/fcpe_c_v001.pt', 'b9aeaeb673436eeda50ceafd632aa681aa63417e52eae4207503d180c9b10015'),
}
NVIDIA_URL = 'https://www.nvidia.com/Download/index.aspx'
PYPI = 'https://pypi.org/simple'


def gpu_driver():
    """Read the NVIDIA driver API without installing a toolkit or importing Torch."""
    try:
        nv = ct.WinDLL(str(WINDOWS/'nvcuda.dll'), winmode=0x00000800)
        ver, count = ct.c_int(), ct.c_int()
        if nv.cuInit(0) or nv.cuDriverGetVersion(ct.byref(ver)) or nv.cuDeviceGetCount(ct.byref(count)) or count.value < 1:
            return 0, 'NVIDIA 驱动未识别到可用设备'
        names = []
        for i in range(min(count.value, 8)):
            device, name = ct.c_int(), ct.create_string_buffer(160)
            if not nv.cuDeviceGet(ct.byref(device), i) and not nv.cuDeviceGetName(name, len(name), device):
                names.append(name.value.decode('utf-8', 'replace'))
        vers = f'{ver.value//1000}.{ver.value%1000//10}'
        return ver.value, f'{", ".join(names) or "NVIDIA GPU"} · 驱动支持 CUDA {vers}'
    except (AttributeError, OSError):
        return 0, '未发现可用的 NVIDIA CUDA 驱动；CPU 测音不需要它'


def brief(exc):
    return ' '.join(str(exc).split())[:280] or type(exc).__name__


def inspect(*, test_pyin=False, test_f0=False):
    cfg = {**DEFAULTS, **load_settings()}
    rows = {}

    def setrow(key, ok, detail):
        rows[key] = {'ok': bool(ok), 'detail': str(detail)}

    setrow('python', sys.version_info[:2] == (3, 12) and platform.machine().lower() in ('amd64', 'x86_64'),
           f'CPython {platform.python_version()} · {platform.machine()}')
    setrow('managed', private_base(DATA_ROOT) is not None,
           '仅安装到播放器的便携目录' if private_base(DATA_ROOT) else '工程/系统 Python：只检测，不自动改装')
    try:
        packages = [('numpy', 'numpy'), ('scipy', 'scipy.signal'), ('Pillow', 'PIL.ImageTk'),
                    ('soundfile', 'soundfile'), ('sounddevice', 'sounddevice')]
        for _, module in packages:
            import_module(module)
        import_module('tkinter')
        setrow('core', True, ' · '.join(f'{name} {metadata.version(name)}' for name, _ in packages))
    except Exception as exc:
        setrow('core', False, brief(exc))
    ff = TOOL_DIR/'ffmpeg.exe'
    if ff.is_file():
        try:
            v = subprocess.check_output([str(ff), '-version'], stderr=subprocess.STDOUT, timeout=12,
                                        encoding='utf-8', errors='replace', creationflags=NO_CONSOLE)
            setrow('ffmpeg', True, v.splitlines()[0].split(' Copyright', 1)[0])
        except (OSError, subprocess.SubprocessError) as exc:
            setrow('ffmpeg', False, brief(exc))
    else:
        setrow('ffmpeg', False, '未安装；WAV / FLAC 等仍可播放')
    try:
        from pitch_shift import load_library
        load_library()
        setrow('transpose', True, 'Rubber Band 实时移调')
    except (OSError, AttributeError) as exc:
        setrow('transpose', False, '缺少移调 DLL' if not (TOOL_DIR/'rubberband'/'librubberband-3.dll').exists() else brief(exc))
    try:
        import librosa
        import_module('numba')
        import_module('resampy')
        fn = librosa.pyin   # resolve lazy imports, including scikit-learn and scipy
        if test_pyin:
            import numpy as np
            rate = 16000
            x = (.18*np.sin(2*np.pi*440*np.arange(rate)/rate)).astype(np.float32)
            f, _, _ = fn(x, sr=rate, frame_length=2048, hop_length=160, fmin=65., fmax=900.)
            if np.isfinite(f).sum() < 80 or abs(float(np.nanmedian(f))-440.) > 5:
                raise RuntimeError('pYIN 正弦音自检未通过')
        setrow('pyin', True, f'librosa {metadata.version("librosa")} · numba {metadata.version("numba")}')
    except Exception as exc:
        setrow('pyin', False, brief(exc))
    version, driver = gpu_driver()
    setrow('driver', version >= MIN_CUDA_DRIVER,
           driver + ('（精细测音需要 12.8 或更新）' if 0 < version < MIN_CUDA_DRIVER else ''))
    torch = None
    try:
        import torch
        import torchaudio
        setrow('torch', True, f'PyTorch {torch.__version__} · torchaudio {torchaudio.__version__}')
    except Exception as exc:
        setrow('torch', False, brief(exc))
    try:
        usable = torch is not None and torch.cuda.is_available()
        if usable:
            # Actual CUDA kernel, rather than the mere presence of a CUDA DLL.
            assert (torch.ones(2, device='cuda')*3).sum().item() == 6
            setrow('cuda', True, f'CUDA {torch.version.cuda} · {torch.cuda.get_device_name()}')
        else:
            setrow('cuda', False, '未安装 CUDA 版 PyTorch，或 CUDA 设备不可用')
    except Exception as exc:
        setrow('cuda', False, brief(exc))
    try:
        from audio_separator.separator import Separator
        import onnxruntime as ort
        setrow('separator', True, f'audio-separator {metadata.version("audio-separator")} · ONNX Runtime {ort.__version__}')
    except (Exception, SystemExit) as exc:
        setrow('separator', False, brief(exc))
    def check_weight(path, digest):
        if not path.is_file():
            raise FileNotFoundError(f'缺少权重 {path.name}')
        if sha256(path) != digest:
            raise ValueError(f'{path.name} 的 SHA-256 校验未通过')

    try:
        check_weight(MODEL_DIR/RMVPE.name, RMVPE.digest)
        setrow('rmvpe', True, f'{RMVPE.name} · SHA-256 已校验')
    except (OSError, ValueError) as exc:
        setrow('rmvpe', False, brief(exc))
    for key, (package, filename, digest) in _WHEEL_WEIGHTS.items():
        try:
            dist = metadata.distribution(package)
            check_weight(Path(dist.locate_file(filename)), digest)
            import_module(package)
            setrow(key, True, f'{package} {dist.version} · 权重已校验')
        except metadata.PackageNotFoundError:
            setrow(key, False, f'未安装 {package} 与配套权重')
        except Exception as exc:
            setrow(key, False, brief(exc))
    if test_f0 and rows['torch']['ok']:
        import numpy as np
        from f0_engine import _infer_chunk
        rate = 16000
        t = np.arange(rate * 2) / rate
        audio = ((.23*np.sin(2*np.pi*440*t) + .10*np.sin(2*np.pi*880*t)) * (t < 1.25)).astype(np.float32)
        torch.set_num_threads(4)
        for key in ('rmvpe', 'crepe', 'fcpe'):
            if rows[key]['ok']:
                try:
                    f = _infer_chunk(audio, rate, key, 65., 950., preserve_unvoiced=True)
                    voiced = f[25:100]
                    voiced = voiced[np.isfinite(voiced) & (voiced > 0)]
                    tail = f[150:]
                    if f.size != 200 or voiced.size < 62 or abs(float(np.median(voiced))-440.) > 12 or np.any(tail > 0):
                        raise RuntimeError('440 Hz 音高自检未通过')
                    setrow(key, True, rows[key]['detail']+' · 推理通过')
                except Exception as exc:
                    setrow(key, False, brief(exc))
    from pitch_separation import config_for
    for key, fields in (('mdx_models', ('mdx_model',)), ('roformer', ('vocal_model', 'harmony_model'))):
        missing = []
        paths = []
        for field in fields:
            p = model_path(cfg[field])
            paths.append(p)
            for required in (p, config_for(p)):
                if not required.is_file() or required.stat().st_size == 0:
                    missing.append(required.name)
        if not missing and len(set(paths)) < len(paths):
            missing.append('两个阶段要用不同权重')
        setrow(key, not missing, '缺少：'+'、'.join(missing) if missing else '权重与配套配置齐全')
    return {'rows': rows, 'exe': str(console_python()), 'home': str(DATA_ROOT), 'driver': version}


def probe(python=None, *, test_pyin=False, test_f0=False, timeout=100, stopping=None):
    py = console_python(python)
    args = [str(py), '-I', '-B', '-X', 'utf8', str(HERE/'runtime_env.py'), 'probe']
    if test_pyin:
        args.append('--test-pyin')
    if test_f0:
        args.append('--test-f0')
    if stopping is not None and stopping.is_set():
        raise InterruptedError('环境检测已取消。')
    with subprocess.Popen(args, cwd=DATA_ROOT, env=child_env(py, DATA_ROOT if private_base(DATA_ROOT) else None),
                          text=True, encoding='utf-8', errors='replace', stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, creationflags=NO_CONSOLE) as child:
        deadline = time.monotonic() + timeout
        try:
            while True:
                if stopping is not None and stopping.is_set():
                    raise InterruptedError('环境检测已取消。')
                left = deadline - time.monotonic()
                if left <= 0:
                    raise subprocess.TimeoutExpired(args, timeout)
                try:
                    output, errors = child.communicate(timeout=left if stopping is None else min(left, .2))
                    break
                except subprocess.TimeoutExpired:
                    if stopping is None:
                        raise
        finally:
            if child.poll() is None:
                child.kill()
                child.communicate()
    line = next((s[11:] for s in reversed(output.splitlines()) if s.startswith('PP_ENV_JSON')), '')
    if child.returncode or not line:
        raise RuntimeError('环境检测进程未结束或未返回结果：'+(errors.strip() or output.strip())[-720:])
    return json.loads(line)


@contextmanager
def installation_lock(home):
    import msvcrt
    with (home/'.runtime.lock').open('a+b') as f:
        if f.tell() == 0:
            f.write(b'0')
            f.flush()
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError('另一个播放器实例正在安装。') from exc
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def command(args, *, cwd, env, tell, stopping):
    if stopping.is_set():
        raise InterruptedError('安装已取消。')
    lines = Queue()
    with subprocess.Popen(list(map(str,args)), cwd=cwd, env=env, text=True, encoding='utf-8', errors='replace',
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          creationflags=NO_CONSOLE, bufsize=1) as proc:
        def read():
            try:
                for line in proc.stdout:
                    lines.put(line.rstrip())
            finally:
                lines.put(None)
        threading.Thread(target=read, daemon=True).start()
        recent = []
        while True:
            if stopping.is_set():
                proc.terminate()
                raise InterruptedError('安装已取消，原运行环境未替换。')
            try:
                line = lines.get(timeout=.15)
            except Empty:
                continue
            if line is None:
                break
            if line:
                recent = (recent + [line])[-8:]
                tell(line)
        if proc.wait():
            raise RuntimeError('组件安装命令失败：\n'+'\n'.join(recent))


def _make_environment(home, base, profile, tell, stopping, *, keep_cuda=False):
    folder = addons(home, base)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder/f'env-{uuid4().hex}'
    py = dest/'python.exe'
    env = child_env(py, home)
    env['PIP_PROGRESS_BAR'] = 'off'
    env['PYTHONIOENCODING'] = 'utf-8'
    wheelhouse = home/'downloads'/'wheelhouse'
    local = ['--find-links', wheelhouse] if wheelhouse.is_dir() else []
    def call(args):
        command(args, cwd=home, env=env, tell=tell, stopping=stopping)

    def pip(*args):
        command_line = [py, '-I', '-B', '-X', 'utf8', '-m', 'pip', '--no-input', '--disable-pip-version-check', '--no-color',
                        '--cache-dir', home/'downloads'/'pip', 'install', '--timeout', '45', '--retries', '4',
                        '--progress-bar', 'off', '--index-url', PYPI,
                        '-c', HERE/'requirements-core.txt', *local, *args]
        if local:
            try:
                call([*command_line, '--no-index'])
                return
            except RuntimeError:
                tell('本地官方轮子未能满足要求，继续从官方索引下载缺项。')
        call(command_line)
    try:
        # Windows venv redirectors / pyvenv.cfg pin an absolute base path. A staged copy
        # of this standalone interpreter discovers its own Lib after a directory move.
        tell('创建可随播放器目录移动的 Python 环境。')
        shutil.copytree(base.parent, dest, ignore=shutil.ignore_patterns('ready.sha256', '__pycache__', '*.pyc'))
        (dest/'Lib'/'EXTERNALLY-MANAGED').unlink(missing_ok=True)  # only the newly created private copy
        call([py, '-I', '-B', '-c', 'import sys,sysconfig;from pathlib import Path;'
              'p=Path(sys.argv[1]).resolve();assert Path(sys.prefix).resolve()==p;'
              'assert Path(sysconfig.get_path("purelib")).resolve().is_relative_to(p)', dest])
        pip('--only-binary=:all:', '-r', HERE/'requirements-pyin.txt')
        if profile in ('mdx', 'cuda'):
            backend = 'cu128' if profile == 'cuda' or keep_cuda else 'cpu'
            tell(f'安装 PyTorch（{backend}）；这一步的下载文件较大。')
            pip('--only-binary=:all:', '--extra-index-url', f'https://download.pytorch.org/whl/{backend}',
                f'torch==2.11.0+{backend}', f'torchaudio==2.11.0+{backend}', f'torchvision==0.26.0+{backend}')
            ort = 'onnxruntime-gpu' if backend == 'cu128' else 'onnxruntime'
            pip('--only-binary=:all:', 'julius==0.2.8', 'audio-separator==0.47.1', 'onnx-weekly==1.24.0.dev20261123',
                f'{ort}==1.22.0', 'torchfcpe==0.0.4', 'torchcrepe==0.0.24')
        call([py, '-I', '-B', '-X', 'utf8', '-m', 'pip', '--disable-pip-version-check', 'check'])
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    return py


def install(profile, tell=print, stopping=None):
    if profile not in INSTALL_CHOICES:
        raise ValueError('未知的安装选项。')
    home = require_portable_home(DATA_ROOT)
    base = private_base(home)
    if base is None:
        raise RuntimeError('工程版只检测，不会修改当前 Python。请从 PitchPlayer.exe 启动后安装。')
    tell(f'安装目录：{home}')
    requested = profile
    have_cuda_driver = gpu_driver()[0] >= MIN_CUDA_DRIVER if requested in ('cuda', 'all') else False
    skipped = requested == 'all' and not have_cuda_driver
    if requested == 'all':
        profile = 'cuda' if have_cuda_driver else 'mdx'
        tell('合并安装全部模块；共用组件只安装一次。')
        if skipped:
            tell('当前没有兼容的 NVIDIA CUDA 驱动；本次安装全部 CPU 模块。')
    if requested == 'cuda' and not have_cuda_driver:
        raise RuntimeError('当前驱动未达到 CUDA 12.8；更新 NVIDIA 驱动或选择 CPU。')
    min_bytes = {'playback': 300_000_000, 'quick': 800_000_000, 'mdx': 3_000_000_000, 'cuda': 11_000_000_000}[profile]
    if shutil.disk_usage(home).free < min_bytes:
        raise RuntimeError(f'应用目录所在磁盘可用空间不足，请预留至少 {min_bytes/1e9:g} GB。')
    stopping = threading.Event() if stopping is None else stopping
    with installation_lock(home):
        fetcher = Fetcher(home, tell, stopping)
        fetcher.playback()
        using = active_python(home, base)
        required = _PYTHON_ROWS[profile]
        advanced = profile in ('mdx', 'cuda')
        if advanced:
            cfg = {**DEFAULTS, **load_settings()}
            assets = [RMVPE]
            selections = [('mdx_model', MDX)]
            if profile == 'cuda':
                selections.extend((('vocal_model', ROFORMER[:2]), ('harmony_model', ROFORMER[2:])))
            for key, pair in selections:
                custom = cfg[key] != DEFAULTS[key]
                if custom:
                    tell(f'保留自选模型：{model_path(cfg[key]).name}')
                if not custom or requested == 'all':
                    assets.extend(pair)
            for asset in assets:
                fetcher.place(asset, MODEL_DIR)
        fetcher.check()
        draft = None
        try:
            if required:
                state = probe(using, stopping=stopping)
                if not all(state['rows'][k]['ok'] for k in required):
                    draft = _make_environment(home, base, profile, tell, stopping, keep_cuda=state['rows']['cuda']['ok'])
                    using = draft
            tell('验证已安装的组件与测音。')
            result = probe(using, test_pyin=bool(required), test_f0=advanced, timeout=230, stopping=stopping)
            final = ('core', 'ffmpeg', 'transpose', *required)
            if advanced:
                final += ('rmvpe', 'mdx_models')
            if profile == 'cuda':
                final += ('roformer',)
            failed = [f'{k}：{result["rows"][k]["detail"]}' for k in final if not result['rows'][k]['ok']]
            if failed:
                raise RuntimeError('有组件未通过检查；原环境未替换：'+'；'.join(failed))
            fetcher.check()
            if draft is not None:
                write_json(draft.parent/'verified.json', {'layout': PORTABLE_LAYOUT, 'profile': profile, 'rows': result['rows']})
                fetcher.check()
                write_json(draft.parent.parent/'active.json', {'name': draft.parent.name})
                draft = None  # this installation is now the active environment
        finally:
            if draft is not None:
                shutil.rmtree(draft.parent, ignore_errors=True)
    result['installed_profile'] = profile
    result['install_note'] = CPU_ONLY if skipped else ''
    tell('安装完成，已安装的模块通过检测。' + result['install_note'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation', required=True)
    p = sub.add_parser('probe')
    p.add_argument('--test-pyin', action='store_true')
    p.add_argument('--test-f0', action='store_true')
    i = sub.add_parser('install')
    i.add_argument('profile', choices=INSTALL_CHOICES)
    a = parser.parse_args()
    if a.operation == 'probe':
        result = inspect(test_pyin=a.test_pyin, test_f0=a.test_f0)
    else:
        result = install(a.profile, lambda text: print(text, flush=True))
    print('PP_ENV_JSON'+json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
