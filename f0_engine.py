# -*- coding: utf-8 -*-
"""独立 F0 引擎：FCPE / RMVPE / CREPE / PYIN，支持按时间块渐进推理。

不依赖 Applio 目录；RMVPE 权重在 models/rmvpe.pt。
统一输出 100fps（10ms/帧）的 MIDI 曲线，无声帧为 NaN。
"""
from __future__ import annotations

import os
import threading

import numpy as np
from config import MODEL_DIR

RMVPE_WEIGHT = os.fspath(MODEL_DIR / "rmvpe.pt")
FRAME_SEC = 0.01          # 100 fps
_models = {}
_lock = threading.Lock()


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def warmup(method: str):
    """预热模型，避免选歌后才等加载。"""
    try:
        if method == "rmvpe":
            _get_rmvpe()
        elif method == "fcpe":
            _get_fcpe()
        elif method == "crepe":
            import torchcrepe  # noqa: F401
    except Exception:
        pass


def _get_rmvpe():
    with _lock:
        if "rmvpe" not in _models:
            if not os.path.isfile(RMVPE_WEIGHT):
                raise RuntimeError("缺少 RMVPE 权重 rmvpe.pt，请在「设置 → 运行环境」安装测音模块。")
            from rmvpe_model import RMVPE0Predictor
            _models["rmvpe"] = RMVPE0Predictor(RMVPE_WEIGHT, device=_device())
        return _models["rmvpe"]


def _get_fcpe():
    with _lock:
        if "fcpe" not in _models:
            import torchfcpe
            _models["fcpe"] = torchfcpe.spawn_bundled_infer_model(device=_device())
        return _models["fcpe"]


def hz_to_midi(f):
    f = np.asarray(f, dtype=float)
    out = np.full(f.shape, np.nan, dtype=float)
    ok = np.isfinite(f) & (f > 0)
    out[ok] = 69.0 + 12.0 * np.log2(f[ok] / 440.0)
    return out


def _align_frames(values, target, preserve_unvoiced=False):
    """模型已按 10ms 输出。分离模式只截齐/补尾，快速模式保持原有插值行为。"""
    v = np.asarray(values, dtype=float)
    if v.size == target:
        return v
    out = np.full(target, np.nan, dtype=float)
    if preserve_unvoiced:
        n = min(v.size, target)
        out[:n] = v[:n]
        return out
    idx = np.where(np.isfinite(v) & (v > 0))[0]
    if idx.size == 0:
        return out
    pos = np.arange(target)
    out[:] = np.interp(pos, idx, v[idx], left=np.nan, right=np.nan)
    return out


def smooth_midi(midi, window=5):
    if window <= 1:
        return midi
    out = midi.copy()
    idx = np.where(~np.isnan(midi))[0]
    half = max(1, window // 2)
    for k, i in enumerate(idx):
        lo, hi = max(0, k - half), min(idx.size, k + half + 1)
        out[i] = np.median(midi[idx[lo:hi]])
    return out


def fix_octave(midi, window=21):
    out = midi.copy()
    idx = np.where(~np.isnan(midi))[0]
    if idx.size < 8:
        return out
    vals = midi[idx].astype(float)
    half = max(2, window // 2)
    for k in range(vals.size):
        lo, hi = max(0, k - half), min(vals.size, k + half + 1)
        med = np.median(vals[lo:hi])
        d = vals[k] - med
        while d > 7.5:
            vals[k] -= 12.0
            d -= 12.0
        while d < -7.5:
            vals[k] += 12.0
            d += 12.0
    out[idx] = vals
    return out


def _infer_chunk(audio, sr, method, fmin, fmax, preserve_unvoiced=False):
    """对一段（含重叠上下文的）单声道音频返回 F0 Hz，帧数约等于 duration/0.01。"""
    target = max(1, int(round(len(audio) / float(sr) / FRAME_SEC)))
    if method == "pyin":
        try:
            import librosa
        except ImportError as exc:
            raise RuntimeError("尚未安装测音组件；请在 设置 → 运行环境 安装。") from exc
        hop = max(64, int(round(sr * FRAME_SEC)))
        f0, _voiced, _ = librosa.pyin(np.asarray(audio, dtype=np.float32), sr=sr,
                                      fmin=fmin, fmax=fmax, frame_length=2048,
                                      hop_length=hop, fill_na=np.nan)
        return _align_frames(f0, target, preserve_unvoiced)
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise RuntimeError("PyTorch 不可用；请在 设置 → 运行环境 安装，或改用 pYIN。") from exc
    device = _device()

    if method == "fcpe":
        model = _get_fcpe()
        x = torch.from_numpy(np.asarray(audio, dtype=np.float32)).float().unsqueeze(0).unsqueeze(-1).to(device)
        with torch.inference_mode():
            f0 = model.infer(x, sr=sr, decoder_mode="local_argmax", threshold=0.006,
                             f0_min=fmin, f0_max=fmax, interp_uv=False,
                             output_interp_target_length=target)
        return _align_frames(f0.detach().cpu().numpy().reshape(-1), target, preserve_unvoiced)

    if method == "rmvpe":
        import resampy
        model = _get_rmvpe()
        a16 = resampy.resample(np.asarray(audio, dtype=np.float32), sr, 16000)
        f0 = model.infer_from_audio(a16, thred=0.03)
        return _align_frames(f0, target, preserve_unvoiced)

    if method == "crepe":
        import resampy
        from librosa.feature import rms
        try:
            import torchcrepe
        except (ImportError, OSError) as exc:
            raise RuntimeError("CREPE 或其权重未就绪，请在「设置 → 运行环境」安装测音模块。") from exc
        a16 = resampy.resample(np.asarray(audio, dtype=np.float32), sr, 16000)
        x = torch.FloatTensor(a16).unsqueeze(0).to(device)
        try:
            f0, periodicity = torchcrepe.predict(x, sample_rate=16000, hop_length=160, model="full",
                                                batch_size=512, fmin=fmin, fmax=fmax, device=device,
                                                return_periodicity=True)
        except FileNotFoundError as exc:
            raise RuntimeError("缺少 CREPE Full 权重，请在「设置 → 运行环境」重新安装测音模块。") from exc
        f0 = torchcrepe.threshold.At(.21)(f0, periodicity)
        hz = f0[0].detach().cpu().numpy()
        # CREPE normalizes each window and may report a pitch even in silence.
        # RMS is relative to full scale, so clean single notes aren't penalized for narrow spectra.
        levels = rms(y=a16, frame_length=torchcrepe.WINDOW_SIZE, hop_length=160)[0]
        hz[levels < 0.0003] = np.nan
        return _align_frames(hz, target, preserve_unvoiced=True)

    raise ValueError(f"未知算法：{method}")


def infer_midi(audio, sr, method, fmin, fmax, smooth, octave, preserve_unvoiced=False):
    if preserve_unvoiced:
        n = max(1, int(round(len(audio) / float(sr) / FRAME_SEC)))
        if np.max(np.abs(audio), initial=0) <= 1e-8:
            return np.full(n, np.nan, dtype=float)
        min_samples = sr // 4
        if len(audio) < min_samples:
            audio = np.pad(audio, (0, min_samples - len(audio)))
        hz = _infer_chunk(audio, sr, method, fmin, fmax, preserve_unvoiced=True)[:n]
    else:
        hz = _infer_chunk(audio, sr, method, fmin, fmax)
    midi = smooth_midi(hz_to_midi(hz), smooth)
    return fix_octave(midi) if octave else midi


def analyze(audio, sr, method="rmvpe", fmin=65.4, fmax=2093.0,
            smooth=5, octave=True, chunk_sec=20.0, overlap_sec=1.5,
            on_chunk=None, stop_check=None, start_block=0):
    """分块反演。on_chunk(index, start_frame, midi_chunk, total_frames, last)。

    audio: 单声道 float32 全曲；按 chunk_sec 切块，每块带 overlap_sec 上下文，
    取中间部分拼接，避免双向模型在块边界断上下文。
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    sr = int(sr)
    total_frames = max(1, int(round(len(audio) / float(sr) / FRAME_SEC)))
    out = np.full(total_frames, np.nan, dtype=float)
    step = max(1, int(chunk_sec * sr))
    overlap = int(overlap_sec * sr)
    index = int(start_block)
    pos = index * step
    while pos < len(audio):
        if stop_check and stop_check():
            break
        end = min(len(audio), pos + step)
        ctx_l = max(0, pos - overlap)
        ctx_r = min(len(audio), end + overlap)
        midi_ctx = infer_midi(audio[ctx_l:ctx_r], sr, method, fmin, fmax, smooth, octave)

        left_frames = min(midi_ctx.size, int(round((pos - ctx_l) / float(sr) / FRAME_SEC)))
        need = min(total_frames, int(round((end - pos) / float(sr) / FRAME_SEC)))
        chunk = midi_ctx[left_frames:left_frames + need]
        start_frame = min(total_frames, int(round(pos / float(sr) / FRAME_SEC)))
        n = min(chunk.size, total_frames - start_frame)
        out[start_frame:start_frame + n] = chunk[:n]
        last = end >= len(audio)
        if on_chunk:
            on_chunk(index, start_frame, out[start_frame:start_frame + n].copy(),
                     total_frames, last)
        pos = end
        index += 1
    return out
