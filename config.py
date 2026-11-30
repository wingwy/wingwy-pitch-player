# -*- coding: utf-8 -*-
"""路径、默认参数、音符换算与高 DPI 缩放。"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path

BASE = os.path.dirname(os.path.abspath(__file__))
PACKAGED = bool(os.environ.get("PITCHPLAYER_BASE_PYTHON"))
DATA_ROOT = Path(os.environ.get("PITCHPLAYER_HOME", BASE)).resolve()
PITCH_OUT = os.path.join(DATA_ROOT, "output", "pitch")
MODEL_DIR = DATA_ROOT / "models"
TOOL_DIR = DATA_ROOT / "tools"
SETTINGS_FILE = DATA_ROOT / "settings.json"
APP_NAME = "音高播放器"
APP_ENGLISH = "Pitch Player"
APP_VERSION = "1.1"
APP_AUTHOR = "wingwy"
APP_ICON = Path(BASE) / "pitch_player.ico"

PITCH_MODES = {"quick": "快速测音", "mdx": "去背景测音", "precise": "精细测音"}
F0_METHODS = ("rmvpe", "fcpe", "pyin", "crepe")
PRECISE_METHODS = ("rmvpe", "crepe")
LOOP_MODES = ("不循环", "列表循环", "单曲循环")
DEFAULT_NOTE_MS = 100
NOTE_LENGTHS = {"不按时长过滤": 0, **{f"{n} ms": n for n in (60, 80, 100, 120, 150, 200, 250)}}
MODEL_FIELDS = {
    "mdx_model": ("MDX-Net 人声模型", ".onnx"),
    "vocal_model": ("一阶段 · 人声 / 伴奏", ".ckpt"),
    "harmony_model": ("二阶段 · 主唱 / 和声", ".ckpt"),
}
MODE_MODELS = {"quick": (), "mdx": ("mdx_model",), "precise": ("vocal_model", "harmony_model")}

AUDIO_EXT = (".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac",
             ".mp4", ".wma", ".aiff", ".alac", ".webm", ".ac3")
OPEN_FILETYPES = [
    ("音频、MP4 和音高文件", "*.wav *.mp3 *.flac *.m4a *.aac *.ogg *.opus *.wma *.mp4 *.webm *.aiff *.alac *.ac3 *.pch"),
    ("音高文件", "*.pch"),
    ("所有文件", "*.*"),
]

DEFAULTS = {
    "pitch_mode": "quick",
    "mdx_model": "models/UVR-MDX-NET-Voc_FT.onnx",
    "vocal_model": "models/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "harmony_model": "models/bs_roformer_karaoke_frazer_becruily.ckpt",
    "harmony_gate": "-18 dB",
    "hide_suspect_harmony": False,
    "note_length": f"{DEFAULT_NOTE_MS} ms",
    "show_lead": True,
    "show_harmony": True,
    "curve_style": "趋势",
    "plot_theme": "星空",
    "loop_mode": "列表循环",
    "shuffle": False,
    "show_log": True,
    "show_lyrics": True,
    "save_stems": False,
    "runtime_intro_seen": False,
    "runtime_check_state": "unchecked",
    "method": "rmvpe",
    "low": "C2",
    "high": "C6",
    "start": 0.0,
    "end": 0.0,
    "smooth": 5,
    "chunk": "20",
    "octave": True,
    "auto": True,
    "reveal": True,
    "preview_ahead": True,
    "follow": True,
    "follow_mode": "翻页",
    "tick_ms": "10 ms",
    "volume": 80,
    "eq_enabled": False,
    "eq_preset": "原声",
}

# 跟随模式：翻页=竖线撞到右边界整页跳回左侧（省资源，默认）；实时=竖线固定在视野中部连续滚动
FOLLOW_MODES = ["翻页", "实时"]
TICK_CHOICES = [f"{n} ms" for n in (1, 5, 10, 16, 20, 33, 50)]
TICK_MIN, TICK_MAX = 1, 200
SAVED_KEYS = ("pitch_mode", "standard_method", "precise_method", *MODEL_FIELDS, "tick_ms", "harmony_gate", "note_length",
              "show_lead", "show_harmony", "hide_suspect_harmony", "curve_style", "show_log",
              "show_lyrics", "reveal", "preview_ahead", "plot_theme", "loop_mode", "shuffle", "eq_enabled", "eq_preset", "eq_gains",
              "runtime_intro_seen", "runtime_check_state", "save_stems")

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_to_midi(name: str) -> int:
    import re
    m = re.match(r"^([A-G])(#?)(-?\d+)$", (name or "").strip())
    if not m:
        return 36
    return NOTE_NAMES.index(m.group(1) + m.group(2)) + (int(m.group(3)) + 1) * 12


def note_to_hz(name: str) -> float:
    return 440.0 * (2.0 ** ((note_to_midi(name) - 69) / 12.0))


def midi_to_name(m) -> str:
    m = int(round(float(m)))
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def hz_to_midi(f):
    import numpy as np
    return 69.0 + 12.0 * np.log2(np.asarray(f, dtype=float) / 440.0)


def note_options(low=1, high=8):
    return [f"{NOTE_NAMES[m % 12]}{m // 12 - 1}" for m in range(low * 12 + 12, high * 12 + 13)]


def fmt_num(value) -> str:
    try:
        return f"{float(value):g}"
    except (TypeError, ValueError):
        return str(value)


def signature(params: dict) -> str:
    """参数指纹：决定分析结果能否复用缓存。"""
    raw = json.dumps(params, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.md5(raw).hexdigest()[:12]


def model_path(value: str) -> Path:
    return Path(os.path.abspath(DATA_ROOT / Path(value).expanduser()))


def model_setting(path: str) -> str:
    """项目内路径写成相对路径，换目录后仍能复用。"""
    p = model_path(path)
    return p.relative_to(DATA_ROOT).as_posix() if p.is_relative_to(DATA_ROOT) else str(p)


def load_settings() -> dict:
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    result = {k: data[k] for k in SAVED_KEYS if isinstance(data.get(k), str) and data[k].strip()}
    if result.get("pitch_mode") not in PITCH_MODES:
        result.pop("pitch_mode", None)
    for key, allowed in (("standard_method", F0_METHODS), ("precise_method", PRECISE_METHODS)):
        if result.get(key) not in allowed:
            result.pop(key, None)
    from harmony_gate import LEVEL_CHOICES
    from pitch_display import STYLES
    from pitch_theme import PALETTES
    if result.get("harmony_gate") not in LEVEL_CHOICES:
        result.pop("harmony_gate", None)
    if result.get("note_length") not in NOTE_LENGTHS:
        result.pop("note_length", None)
    if result.get("curve_style") not in STYLES:
        result.pop("curve_style", None)
    if result.get("plot_theme") == "深蓝":
        result["plot_theme"] = "深海"
    if result.get("plot_theme") not in PALETTES:
        result.pop("plot_theme", None)
    if result.get("loop_mode") not in LOOP_MODES:
        result.pop("loop_mode", None)
    if result.get("runtime_check_state") not in ("unchecked", "missing", "ready"):
        result.pop("runtime_check_state", None)
    for k in ("show_log", "show_lyrics", "show_lead", "show_harmony", "hide_suspect_harmony", "reveal", "preview_ahead", "shuffle",
              "eq_enabled", "runtime_intro_seen", "save_stems"):
        if isinstance(data.get(k), bool):
            result[k] = data[k]
        else:
            result.pop(k, None)
    from audio_eq import CUSTOM, PRESETS, clean_gains
    name = result.get("eq_preset", data.get("fx"))
    if isinstance(name, str) and name in PRESETS:
        result["eq_preset"], result["eq_gains"] = name, PRESETS[name]
        if "eq_preset" not in data and name != "原声":  # 兼容早期单一音效名称
            result.setdefault("eq_enabled", True)
    elif name == CUSTOM:
        try:
            result["eq_gains"] = clean_gains(data.get("eq_gains", ()))
        except (TypeError, ValueError, OverflowError):
            result.pop("eq_preset", None)
    else:
        result.pop("eq_preset", None)
    return result


def save_settings(values: dict):
    data = {k: values[k] for k in SAVED_KEYS}
    tmp = SETTINGS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(SETTINGS_FILE)


def enable_dpi_awareness() -> float:
    global SCALE
    scale = 1.0
    if os.name == "nt":
        try:
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                ctypes.windll.user32.SetProcessDpiAware()
            dpi = 0
            try:
                dpi = int(ctypes.windll.user32.GetDpiForSystem())
            except Exception:
                hdc = ctypes.windll.user32.GetDC(0)
                dpi = int(ctypes.windll.gdi32.GetDeviceCaps(hdc, 88))
                ctypes.windll.user32.ReleaseDC(0, hdc)
            scale = max(1.0, dpi / 96.0) if dpi > 0 else 1.0
        except Exception:
            scale = 1.0
    SCALE = scale
    return scale


SCALE = 1.0


def px(value: float) -> int:
    return max(1, int(round(float(value) * SCALE)))


def clamp_tick(value) -> int:
    """刷新间隔（毫秒）：允许自定义输入，越界自动夹紧。"""
    text = str(value).strip().lower().removesuffix("ms").strip()
    try:
        ms = int(round(float(text)))
    except (ValueError, OverflowError):
        ms = 10
    return max(TICK_MIN, min(TICK_MAX, ms))


def begin_timer_precision(ms: int = 1) -> bool:
    """Windows 默认定时器精度约 15.6ms，不提高的话 after(1) 实际也只跑 ~15ms。

    提高精度后才能真的做到 1~10ms 级刷新；进程退出时系统自动回收。
    """
    if os.name != "nt":
        return False
    try:
        ctypes.windll.winmm.timeBeginPeriod(int(ms))
        return True
    except Exception:
        return False

