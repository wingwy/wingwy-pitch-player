# -*- coding: utf-8 -*-
"""Pinned, optional third-party files. They are downloaded to user data, never in the exe."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import re
import urllib.parse
import urllib.request
import zipfile


@dataclass(frozen=True)
class Asset:
    name: str
    url: str
    digest: str
    ceiling: int


UVR = 'https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/'
MODELS = 'https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/'
MSYS = 'https://mirror.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-'
FFMPEG = Asset('imageio_ffmpeg-0.6.0-win_amd64.whl',
               'https://files.pythonhosted.org/packages/2c/c6/fa760e12a2483469e2bf5058c5faff664acf66cadb4df2ad6205b016a73d/imageio_ffmpeg-0.6.0-py3-none-win_amd64.whl',
               '02fa47c83703c37df6bfe4896aab339013f62bf02c5ebf2dce6da56af04ffc0a', 32_000_000)
RMVPE = Asset('rmvpe.pt', 'https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/e6d0c1a17da07c33557852f9dfa2bd44cc75737d/rmvpe.pt',
              '6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193', 181_184_272)
MDX = (
    Asset('UVR-MDX-NET-Voc_FT.onnx', UVR+'UVR-MDX-NET-Voc_FT.onnx', '534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111', 66_762_490),
    Asset('mdx_model_data.json', 'https://raw.githubusercontent.com/TRvlvr/application_data/4621ca87e42bba17738b6ca0d0b5348763eb68ad/mdx_model_data/model_data_new.json',
          '1aca8f9bcc57233bc714029663a9ec2345d9c7721f91e5e08f46392a879c6a9a', 15_358),
)
ROFORMER = (
    Asset('model_bs_roformer_ep_317_sdr_12.9755.ckpt', UVR+'model_bs_roformer_ep_317_sdr_12.9755.ckpt',
          '5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa', 639_331_213),
    Asset('config_model_bs_roformer_ep_317_sdr_12.9755.yaml', MODELS+'model_bs_roformer_ep_317_sdr_12.9755.yaml',
          '2bfdd16c656bd9519aba757cc4f8834b7ede675eb1e00ec4772d74ae1c41af7f', 2_273),
    Asset('bs_roformer_karaoke_frazer_becruily.ckpt', MODELS+'bs_roformer_karaoke_frazer_becruily.ckpt',
          'eb90ee24c1154d83fbcfd27e96182f19e061557cc6e4746953125e08c29389f9', 204_436_907),
    Asset('config_bs_roformer_karaoke_frazer_becruily.yaml', MODELS+'config_bs_roformer_karaoke_frazer_becruily.yaml',
          '1d3b58b473025183d0d3c91e7a444cb5f1418d9f34e8f46b8d2fb10d2cc8ab34', 1_903),
)

# Download the original MSYS2 archives and extract only the named DLLs/notices.
RUBBERBAND = {
    'librubberband-3.dll': ('rubberband-4.0.0-1-any', '80048ed28f1ee343dae736f463995044cfbbc9a47e11f110d7fbaf3f9d1c1bf8', ('rubberband/COPYING',)),
    'libfftw3-3.dll': ('fftw-3.3.11-2-any', '8bcffc286600ae011726e9356f19ea8afba0a622427c77e89b5a09ecce252d95', ()),
    'libsamplerate-0.dll': ('libsamplerate-0.2.2-1-any', '05a678fb77cc8787e4073907b36357dd985fe06788adc8cc3216a851ee243bf8', ('libsamplerate/COPYING',)),
    'libgcc_s_seh-1.dll': ('libgcc-16.2.0-7-any', 'bc0ae31c582e0847964b4c8c4b55bb2404a9b7ddce7ebf0b176b6693b76e0c62', ('libgcc/COPYING3', 'libgcc/COPYING.RUNTIME')),
    'libstdc++-6.dll': ('libstdc++-16.2.0-7-any', '4dd4b216b0e92ffa160127dd50620372609e98cb219ff1c5dcb9b3fbfe153253', ('libstdc++/COPYING3', 'libstdc++/COPYING.RUNTIME')),
    'libwinpthread-1.dll': ('libwinpthread-14.0.0.r598.ge3d18511f-1-any', 'c35d6be83d141c8cfbb61f1637dd4b53aac8f5562d766aa26d0741c40bad4e4d', ('libwinpthread/COPYING',)),
}
WINDOWS = Path(os.environ.get('SystemRoot', 'C:/Windows')) / 'System32'
NO_CONSOLE = 0x08000000 if os.name == 'nt' else 0


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Fetcher:
    def __init__(self, home, tell, stopping):
        self.home, self.tell, self.stopping = home, tell, stopping
        self.cache = home/'downloads'/'files'
        self.cache.mkdir(parents=True, exist_ok=True)

    def check(self):
        if self.stopping.is_set():
            raise InterruptedError('安装已取消；已验证的文件保留供下次复用。')

    def fetch(self, asset):
        self.check()
        dest = self.cache/f'{asset.digest[:12]}-{asset.name}'
        if dest.is_file() and dest.stat().st_size <= asset.ceiling and sha256(dest) == asset.digest:
            return dest
        temp = dest.with_suffix(dest.suffix+'.part')
        error = None
        for attempt in range(3):
            self.check()
            try:
                self.tell(f'下载 {asset.name}' + (f'（重试 {attempt}）' if attempt else ''))
                size = temp.stat().st_size if temp.is_file() else 0
                if size >= asset.ceiling:
                    if size == asset.ceiling and sha256(temp) == asset.digest:
                        temp.replace(dest)
                        return dest
                    temp.unlink(missing_ok=True)
                    size = 0
                headers = {'User-Agent':'Pitch Player Windows', 'Accept-Encoding':'identity'}
                if size:
                    headers['Range'] = f'bytes={size}-'
                req = urllib.request.Request(asset.url, headers=headers)
                with urllib.request.urlopen(req, timeout=30) as stream:
                    if not stream.geturl().startswith('https://'):
                        raise ValueError('拒绝非 HTTPS 下载地址。')
                    if size and stream.status == 206:
                        part = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', stream.headers.get('Content-Range',''))
                        if not part or int(part[1]) != size:
                            temp.unlink(missing_ok=True)
                            raise ValueError('服务器返回不正确的续传位置。')
                        total = int(part[3])
                    else:
                        size = 0
                        total = int(stream.headers.get('Content-Length') or 0)
                    if total > asset.ceiling:
                        temp.unlink(missing_ok=True)
                        raise ValueError('下载大小超出固定版本的限制。')
                    shown = size
                    with temp.open('ab' if size else 'wb') as output:
                        while data := stream.read(256*1024):
                            self.check()
                            size += len(data)
                            if size > asset.ceiling:
                                raise ValueError('下载大小超出限制。')
                            output.write(data)
                            if size-shown >= 4*1024*1024:
                                shown = size
                                self.tell(f'{asset.name}：已收 {size/1e6:.0f} MB' + (f' / {total/1e6:.0f} MB' if total else ''))
                if total and size != total:
                    raise OSError('连接提前结束；将尝试续传。')
                if sha256(temp) != asset.digest:
                    temp.unlink(missing_ok=True)
                    raise ValueError('SHA-256 不匹配，未安装此文件。')
                temp.replace(dest)
                return dest
            except InterruptedError:
                raise
            except (OSError, ValueError) as exc:
                error = exc
                if getattr(exc, 'code', None) == 416:
                    temp.unlink(missing_ok=True)
                if attempt < 2:
                    self.stopping.wait(1+attempt)
        raise RuntimeError(f'{asset.name} 下载失败：{error}') from error

    def place(self, asset, folder):
        dest = folder/asset.name
        if dest.is_file() and dest.stat().st_size and sha256(dest) == asset.digest:
            return
        if dest.exists():
            raise RuntimeError(f'已存在不同版本的 {dest.name}，没有覆盖。请先在本地备份或改名。')
        source = self.fetch(asset)
        self.check()
        folder.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix+'.new')
        try:
            shutil.copyfile(source, tmp)
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)

    def playback(self):
        tools = self.home/'tools'
        tools.mkdir(parents=True, exist_ok=True)
        exe = tools/'ffmpeg.exe'
        if not exe.is_file():
            wheel = self.fetch(FFMPEG)
            with tempfile.TemporaryDirectory(prefix='ffmpeg-', dir=tools) as d, zipfile.ZipFile(wheel) as z:
                names = [n for n in z.namelist() if n.startswith('imageio_ffmpeg/binaries/ffmpeg-') and n.endswith('.exe')]
                if len(names) != 1:
                    raise ValueError('FFmpeg 安装包的结构已改变。')
                p = Path(d)/'ffmpeg.exe'
                with z.open(names[0]) as src, p.open('wb') as out:
                    shutil.copyfileobj(src, out)
                subprocess.run([str(p), '-version'], check=True, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE, timeout=20, creationflags=NO_CONSOLE)
                p.replace(exe)
                for n in z.namelist():
                    if n.endswith(('/LICENSE', '/LICENSE.txt', '/LICENSE.md')):
                        (tools/'FFmpeg-wheel-LICENSE.txt').write_bytes(z.read(n))
            self.tell('FFmpeg 已安装。')
        dsp = tools/'rubberband'
        if not all((dsp/dll).is_file() for dll in RUBBERBAND):
            tar = WINDOWS/'tar.exe'
            if not tar.is_file():
                raise RuntimeError('Windows tar.exe 不可用，无法解包移调组件。')
            with tempfile.TemporaryDirectory(prefix='rubberband-', dir=tools) as d:
                draft = Path(d)
                for dll, (package, digest, licenses) in RUBBERBAND.items():
                    stem = package+'.pkg.tar.zst'
                    asset = Asset(stem, MSYS+urllib.parse.quote(stem, safe='-._'), digest, 40_000_000)
                    archive = self.fetch(asset)
                    for member, target in [(f'ucrt64/bin/{dll}', draft/dll), *[(f'ucrt64/share/licenses/{n}', draft/'licenses'/n) for n in licenses]]:
                        self.check()
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with target.open('wb') as out:
                            subprocess.run([str(tar), '-xOf', str(archive), member], stdout=out,
                                           stderr=subprocess.PIPE, check=True, timeout=25, creationflags=NO_CONSOLE)
                dsp.mkdir(exist_ok=True)
                for path in sorted(draft.rglob('*')):
                    if path.is_file():
                        target = dsp/path.relative_to(draft)
                        if not target.exists():
                            target.parent.mkdir(parents=True, exist_ok=True)
                            path.replace(target)
            self.tell('实时移调组件已安装。')
