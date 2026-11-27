# -*- coding: utf-8 -*-
"""本地 MDX-Net / BS-RoFormer 模型适配。模型只读，分析不下载或上传音频。"""
from __future__ import annotations

import hashlib
import json
import logging
from math import gcd
from pathlib import Path

import numpy as np

from config import MODEL_DIR, MODEL_FIELDS, MODE_MODELS, model_path

SEP_SR = 44100
CONTEXT_SEC = 3.0           # 每块在分离前保留左右上下文，避免从切点硬切
CROSSFADE_SEC = 0.30        # 相邻块在音频域交叉淡化，不混合两次估计的音高
MDX_METADATA = MODEL_DIR / "mdx_model_data.json"
_VOCALS = {"vocals", "vocal", "all vocals", "voice", "singing"}
_LEAD = _VOCALS | {"lead", "lead vocal", "lead vocals", "main", "main vocals"}
_HARMONY = {"instrumental", "inst", "other", "karaoke", "harmony", "harmonies",
            "backing", "backing vocal", "backing vocals", "background vocals", "no vocals"}


def config_for(weight: Path) -> Path:
    if weight.suffix.lower() == ".onnx":
        sidecar = weight.with_suffix(".json")
        return sidecar if sidecar.is_file() else MDX_METADATA
    choices = [weight.with_name(f"{prefix}{weight.stem}{ext}")
               for ext in (".yaml", ".yml") for prefix in ("config_", "")]
    return next((p for p in choices if p.is_file()), choices[0])


def resample_audio(audio, source_sr, target_sr):
    """保持帧在首轴、保留声道，按最近的目标样点截齐。"""
    if source_sr == target_sr:
        return audio
    from scipy.signal import resample_poly
    factor = gcd(source_sr, target_sr)
    n = max(1, round(len(audio) * target_sr / source_sr))
    return resample_poly(audio, target_sr // factor, source_sr // factor, axis=0)[:n]


def _read_mdx_config(weight: Path, info: Path):
    data = json.loads(info.read_text(encoding="utf-8"))
    if info == MDX_METADATA:
        # UVR 以文件末尾 10,240,000 字节的 MD5 匹配 FFT / 频带 / stem 参数。
        with weight.open("rb") as stream:
            stream.seek(max(0, weight.stat().st_size - 10000 * 1024))
            key = hashlib.md5(stream.read()).hexdigest()
        if key not in data:
            raise ValueError(f"UVR 列表没有该模型的参数，请提供同名 JSON：{weight.stem}.json")
        data = data[key]
    fields = {"compensate", "mdx_dim_f_set", "mdx_dim_t_set", "mdx_n_fft_scale_set", "primary_stem"}
    if not isinstance(data, dict) or not fields.issubset(data):
        raise ValueError(f"MDX-Net 参数不完整：{info.name}")
    return data


class StemSeparator:
    """一个任务只加载一次模型；返回与原曲对齐的立体声分轨。"""

    def __init__(self, settings, directory, log=None, stop_check=lambda: False):
        self.mode = settings["pitch_mode"]
        self.log = log or (lambda _s: None)
        self.stop_check = stop_check
        self.stages = []
        self.directory = Path(directory)
        weights = [model_path(settings[key]) for key in MODE_MODELS[self.mode]]
        for key, path in zip(MODE_MODELS[self.mode], weights):
            if path.suffix.lower() != MODEL_FIELDS[key][1] or not path.is_file() or not path.stat().st_size:
                raise ValueError(f"找不到可用的{MODEL_FIELDS[key][0]}：{path.name}。请在设置中选择模型。")
            config = config_for(path)
            if not config.is_file():
                raise ValueError(f"模型 {path.name} 缺少配套配置：{config.name}")
        if len(weights) == 2 and weights[0].resolve() == weights[1].resolve():
            raise ValueError("精细测音的两阶段不能使用同一个模型；第二个应选 Karaoke 模型。")
        try:
            import torch
            from audio_separator.separator import Separator
        except (ImportError, OSError) as exc:
            raise RuntimeError("分离组件不可用，请用启动播放器的 Python 安装 requirements-separation.txt。") from exc
        if self.mode == "precise" and not torch.cuda.is_available():
            raise RuntimeError("两阶段分离在 CPU 上耗时很长，精细测音需可用的 NVIDIA CUDA。无 CUDA 时可用去背景测音或快速粗测。")
        self.torch = torch
        for index, path in enumerate(weights):
            if self.stop_check():
                return
            second = index == 1
            self.log(f"[分离] 加载{'二阶段' if second else '人声'}模型：{path.name}")
            try:
                self.stages.append(self._load(Separator, path, second))
            except (Exception, SystemExit) as exc:
                raise RuntimeError(f"无法加载模型 {path.name}：{exc}") from exc

    def _load(self, base, path, second):
        info = config_for(path)
        is_mdx = path.suffix.lower() == ".onnx"
        if is_mdx:
            data = _read_mdx_config(path, info)
            sr = SEP_SR
        else:
            import yaml
            from audio_separator.separator.roformer.configuration_normalizer import ConfigurationNormalizer
            with info.open(encoding="utf-8-sig") as stream:
                data = yaml.load(stream, Loader=yaml.FullLoader)  # 旧配置使用 !!python/tuple
            if ConfigurationNormalizer().detect_model_type(data) != "bs_roformer":
                raise ValueError("精细测音需要与权重匹配的 BS-RoFormer YAML。")
            sr = int(data["audio"]["sample_rate"])

        class LocalSeparator(base):
            def download_model_files(self, _filename):
                # 公共分离 API 默认只识别在线清单中的模型，替换发现步骤即可接受本地路径。
                return path.name, "MDX" if is_mdx else "MDXC", path.stem, str(path), None if is_mdx else str(info)

            def load_model_data_using_hash(self, _path):
                return data

            def load_model_data_from_yaml(self, _filename):
                return {**data, "is_roformer": True}

            def check_ffmpeg_installed(self):
                # 分离中只读写 WAV；m4a 等已由播放器自己的无窗口 FFmpeg 解码。
                pass

        sep = LocalSeparator(
            log_level=logging.ERROR, output_dir=str(self.directory), output_format="WAV",
            model_file_dir=str(path.parent), use_soundfile=True, sample_rate=sr,
            normalization_threshold=1.0, amplification_threshold=0.0, use_autocast=not is_mdx,
            mdx_params={"hop_length": 1024, "segment_size": 2 ** int(data["mdx_dim_t_set"]) if is_mdx else 256,
                        "overlap": 0.25, "batch_size": 1, "enable_denoise": False},
            mdxc_params={"segment_size": int(data["inference"]["dim_t"]) if not is_mdx else 256,
                         "override_model_segment_size": False, "overlap": None, "batch_size": 1},
        )
        sep.load_model(path.name)
        model = sep.model_instance
        stems = (model.primary_stem_name, model.secondary_stem_name)
        role = lambda name: str(name).strip().lower().replace("_", " ")
        vocal = next((n for n in stems if role(n) in (_LEAD if second else _VOCALS)), None)
        if vocal is None:
            raise ValueError("模型没有可识别的人声输出。")
        names = {vocal: "lead"}
        if second:
            backing = next((n for n in stems if n != vocal and role(n) in _HARMONY), None)
            if backing is None:
                raise ValueError("第二阶段需要能输出主唱和和声的 Karaoke 模型。")
            names[backing] = "harmony"
        else:
            model.output_single_stem = vocal
        return sep, sr, is_mdx, names

    def _run_stage(self, stage, audio, input_name):
        import soundfile as sf

        sep, sr, is_mdx, names = stage
        wave = resample_audio(audio, SEP_SR, sr)
        min_samples = int(sr * 0.25)
        if len(wave) < min_samples:
            wave = np.pad(wave, ((0, min_samples - len(wave)), (0, 0)))
        gain = float(np.max(np.abs(wave))) if is_mdx else 1.0
        if gain <= 1e-8:
            return tuple(np.zeros_like(audio) for _ in names)
        source = self.directory / input_name
        sf.write(source, wave / gain, sr, subtype="FLOAT")
        written = {Path(p).name.casefold() for p in sep.separate(str(source), custom_output_names=names)}
        stems = []
        for label in names.values():
            filename = f"{label}.wav"
            if filename not in written:
                raise RuntimeError(f"分离模型没有返回 {label} 音轨。")
            output = self.directory / filename
            stem, rate = sf.read(output, dtype="float32", always_2d=True)
            if rate != sr or stem.shape != wave.shape:
                raise RuntimeError(f"{label} 音轨的采样率、长度或声道没有与原曲对齐。")
            stem = resample_audio(stem, sr, SEP_SR)[:len(audio)]
            if len(stem) < len(audio):  # 不同采样率往返取整至多相差一个样点
                stem = np.pad(stem, ((0, len(audio) - len(stem)), (0, 0)))
            stems.append(stem * gain)
            output.unlink()
        return tuple(stems)

    def run(self, audio):
        if self.stop_check():
            return None
        if np.max(np.abs(audio)) <= 1e-8:
            vocals = np.zeros_like(audio)
        else:
            (vocals,) = self._run_stage(self.stages[0], audio, "mix.wav")
        if self.stop_check():
            return None
        stems = {"vocals": vocals, "instrumental": audio - vocals}
        if self.mode == "precise":
            if np.max(np.abs(vocals)) <= 1e-8:
                stems.update(lead=vocals, harmony=np.zeros_like(vocals))
            else:
                # 第二阶段只接收第一阶段的临时人声 WAV，不把伴奏/原混音送回去。
                lead, harmony = self._run_stage(self.stages[1], vocals, "stage1_vocals.wav")
                stems.update(lead=lead, harmony=harmony)
        return stems

    def close(self):
        self.stages.clear()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
