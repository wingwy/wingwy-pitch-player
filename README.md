# 音高播放器 · Pitch Player

**版本 1.0** · 作者 **wingwy** · Windows 10/11 x64

> 把歌拖进去，边听边看谁在唱什么音。主唱、和声分开看，找不准的那一句可以单独听。

**[下载 PitchPlayer.exe](https://github.com/wingwy/wingwy-pitch-player/releases/download/v1.0/PitchPlayer.exe)** · [全部发布文件与校验值](https://github.com/wingwy/wingwy-pitch-player/releases/tag/v1.0) · [第一次使用](#第一次使用)

音高播放器是一款处理**本地歌曲**的便携播放器。测音在本机运行；首次下载组件和模型时需要联网，不需要把歌曲上传。主程序不要求预装 Python。

![《爱错》精细测音实拍：蓝色主旋律、红色和声、音域与男女演唱难度](docs/pitch-player.png)

## 核心功能

| 想做什么 | 音高播放器怎么做 |
| --- | --- |
| **看清主唱和和声** | 精细模式先去伴奏，再分主唱与和声，各测一条音高曲线。两轨可独立显隐、试听，也可导出主唱、和声与伴奏 WAV。 |
| **选适合原调唱的歌** | 看整曲音域、音符时长占比，再参考男女两套 D–S 等级。歌单前男后女，可按男声或女声各自的分数排序。 |
| **批量整理歌单，不反复测音** | 一次更新整张歌单。已测的曲目校验后复用 `.pch`，没测过的才精细测音。音高文件可独立预览。 |
| **跟唱与练耳** | 实时升降调 ±12 个半音、不变速；同步本地 LRC、10 段均衡器。缩放、拖动画布或查看全曲，反复找同一段。 |
| **一键安装，整目录带走** | 从「运行环境」按需安装，也可一键「安装所有模块」。检测兼容的 NVIDIA CUDA，自动选择适用的组件；下载、工具、模型、设置与缓存都在 EXE 所在目录。 |

### 示例：《爱错》

上图是《爱错》精细测音的实际界面。整曲主旋律音域为 **C♯3–E5**，默认设置下参考难度 **男 8.8（A）／女 6.5（C）**，所以歌单显示 `AC`。蓝、红两条线对在同一时间轴上，能看出同一句里两个声部在哪些音上分开。

点占比图右上角的「和声」可查红色分布，再点「主旋律」切回。悬停在音符上看它占**所选声部**有效有声时长的比例；切换不改变评级或播放。

![《爱错》的红色和声音符时长分布与悬停百分比](docs/pitch-harmony.png)

*《爱错》仅用于界面演示；发布包不含歌曲、歌词或其音高文件。*

## 第一次使用

1. **启动。** 把 [PitchPlayer.exe](https://github.com/wingwy/wingwy-pitch-player/releases/download/v1.0/PitchPlayer.exe) 保存到一个可写文件夹（如 `D:\PitchPlayer`），再从该处双击。WAV、FLAC 等可以直接听。
2. **安装组件。** 第一次启动会自动打开「运行环境」。下拉选好一档后点「安装模块」，或点旁边的「安装所有模块」。确认后开始；出现「重启启用」时点它。
3. **拖进一首歌。** 双击列表里的歌曲或按空格播放/暂停。查看主唱与和声时，推荐在「设置 → 测音」选 **精细测音 + RMVPE**（需要 CUDA）；也可点「立即测音」手动开始。

| 想做什么 | 运行环境里选哪档 |
| --- | --- |
| 解码 MP3/M4A，或实时升降调 | **播放组件 · 解码与移调** |
| 没有可用 CUDA，只想看旋律大概怎么走 | **CPU 快速测音（粗测）**，使用 pYIN；伴奏或叠唱容易造成错音 |
| 伴奏太响，想去掉伴奏再看人声 | **CPU 去背景测音**，在 CPU 上也可运行 |
| 想把主唱和和声分别画出来、分别听 | **NVIDIA 精细测音（推荐）**，需要兼容 NVIDIA 显卡及支持 CUDA 12.8 或更新的驱动，下载数 GB |

![运行环境：先检测，确认后按档安装或一键安装全部模块](docs/pitch-runtime.png)

「安装所有模块」只装一份共用依赖；有兼容 NVIDIA CUDA 时安装 CUDA 版，否则安装可用的 CPU 模块并跳过精细测音。精细档安装请在该盘预留 **11 GB** 可用空间。安装可取消，不改系统 Python 或显卡驱动。退出后可以移动整个播放器文件夹；外挂歌曲和放在目录外的自选模型须另外移动。

## 三种测音模式：给哪条音轨测？

| 模式 | 怎么做 | 适合什么时候用 |
| --- | --- | --- |
| **快速测音** | 直接测原曲，不先分离；分离模型栏为灰色 | 没有 CUDA 时粗看旋律。伴奏或叠唱会导致错音、八度偏差或漏音，不宜据此判断音准 |
| **去背景测音** | 用 MDX-Net 去掉伴奏，再对全部人声测音 | 想少受乐器干扰；主唱与和声仍混在一起 |
| **精细测音（推荐）** | 先拆人声与伴奏，再把人声拆成主唱与和声，分别测音 | 看蓝色主唱线和红色和声线，也可分开试听或导出。两阶段分离用 CPU 会很慢，本档需 NVIDIA CUDA |

快速测音不会自动分轨。如果主动点「伴奏」「人声」或「导出 WAV…」，会按需分轨，沿用「去背景测音」中保存的 MDX 模型，**不改变快速测音的曲线**。

## 四种音高算法：怎么测？

「测音模式」决定使用原曲、人声还是拆开的声部；「音高算法」决定如何从那段声音估计基频。精细档默认 **RMVPE**，也可切换 **CREPE Full**；快速和去背景档保留四种算法。此设置不自动覆盖已有 `.pch`。

| 算法 | 用途和依赖 |
| --- | --- |
| **pYIN** (`pyin`) | 通过声音周期做概率估计。使用 `librosa` 在 CPU 运行，适合较干净的单声部；直接测原曲只供粗看。 |
| **RMVPE** (`rmvpe`) | 面向歌声，分轨仍有串音时优先选。安装时下载并校验 `models/rmvpe.pt`。 |
| **FCPE** (`fcpe`) | 轻量神经网络测音，需要 PyTorch 和 `torchfcpe`。 |
| **CREPE** (`crepe`) | 适用于较干净的单声部，便于与 RMVPE 对照；Full 权重随 `torchcrepe` 一起安装。 |

不确定参数怎么改？把鼠标停在**参数旁的感叹号**上。三种模式、模型行、音高算法、音域、分块、平滑、画面开关和均衡器频段都有各自的说明。

![测音设置：精细模式默认 RMVPE，参数旁可查看算法区别](docs/pitch-settings.png)

## 听歌时可以做什么

- **看歌词：** 同目录的 `曲名.mp3` 和 `曲名.lrc` 自动配对，其他音频格式同理。歌词随播放和定位更新；顶部可关闭。播放器不会联网搜词。
- **看旋律：** 默认「星空」画布和「趋势」曲线。精细曲线右上有「主旋律」「和声」两个独立开关。「原始」不做显示平滑，「平滑」减少抖动。滚轮缩放、拖动查看、点「全曲视图」回看整首；用空格播放/暂停。
- **看整曲音域与难度：** 精细测音完成或读入精细 `.pch` 后，画布显示音域和男女原调参考难度。点右下时长占比图里的「主旋律」或「和声」可切换统计声部（蓝／红），不影响主画布开关或评分。「设置 → 显示与播放」的最短音符时长默认 100 ms；低于门限的趋势音符不画、不计分。
- **找合适的调：** 「试听移调」在「画布」左边，从 `-12key` 到 `+12key`，`0key` 回原调；`+1key` 表示升一个半音。只改试听、不变速，不改变歌词时间轴或音高结果。
- **调音色：** 底栏「均衡器」有 10 个频段、音色预置和自定义；可以旁路对比或归零。它和试听移调都不改原文件或导出的 WAV。
- **拆开听：** 画布下选原曲、伴奏或人声，精细模式还可单听主唱和和声。勾选「总是保存分离音轨」，分离完成就写到原曲旁；不勾选只临时供本曲试听，也可以随时点「导出 WAV…」选目录。
- **管理歌单：** 左侧工具栏的文件加号、文件夹、软盘、叉号和垃圾桶分别用于添加、打开列表、保存列表、移除所选和清空列表。交叉箭头切换随机播放，不重排可见列表。最右圆形箭头更新当前列表：匹配已有曲线，未测曲目后台精测，再点可停止。等级列两位字母依次为男生、女生，例如 `SC`；「按等级」按发光的 ♂ 或 ♀ 排序，未评分排在最后。

## 演唱难度评级

评分针对**录音中原调、原八度的主旋律**。男声和女声用各自的参考音区评估同一条旋律：既看哪些高低音需要够到，也看连续停留多久、反复出现时的累计时长，以及占有效演唱时长的多少。短暂碰到边缘音与整段停留在吃力音区的权重不同。和声、试听移调和画布显示开关不参与评分。

| 等级 | D 普通 | C 较难 | B 困难 | A 极难 | S 挑战 |
| --- | --- | --- | --- | --- | --- |
| 显示分数 | 5.0–5.9 | 6.0–6.9 | 7.0–7.9 | 8.0–8.9 | 9.0–10.0 |

男女都按显示的一位小数直接分档；**9.0 即为 S，不另设时长门槛**。这是用于选曲的**音高负担参考**，不代表专业考试标准，不评价气息、节奏、咬字、换声技术或个人的可唱音域。若换调、换八度或使用不同唱法，实际难度会变。[界面与缓存说明](docs/歌曲难度说明.md)。

**方法参考**

- Schloneger、Hunter 与 Maxfield（2024），[*Quantifying Vocal Repertoire Tessituras Through Real-Time Measures*](https://doi.org/10.1016/j.jvoice.2021.06.019)：以音高分布和发声剂量描述演唱的常用音区（tessitura），并与个人音域曲线对照。
- Pizzorni 等（2019），[*The Vocal Score Profile in Verdi's Characters*](https://doi.org/10.1016/j.jvoice.2018.03.013)：通过音域、各音区频率和发声时长描述声乐曲目的音高要求。
- Mauch 与 Dixon（2014），[*pYIN: A Fundamental Frequency Estimator Using Probabilistic Threshold Distributions*](https://doi.org/10.1109/ICASSP.2014.6853678)；Bittner 等（2022），[*A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and Multipitch Estimation*](https://arxiv.org/abs/2203.09893)。[pYIN 插件](https://github.com/c4dm/pyin/blob/master/PYinVamp.cpp#L219)和 [Basic Pitch 实现](https://github.com/spotify/basic-pitch/blob/main/basic_pitch/inference.py#L187)的最短音符设置是过滤短片段的工程参考，而不是判定错音的标准。

这些研究为测量与解释提供依据；D–S 分级及参考音区由本播放器定义，并非论文给出的通用换算。

## 常见问题

**声音正常，但没有曲线？** 先看「运行环境」的测音组件是否就绪。装了 CPU 快速档就选 `pyin`，再点「立即测音」。后台还在处理时，下方日志能看到进度或错误。

**为什么没有红色和声线？** 只有「精细测音」会画它。有些段落本来没和声，弱和声也可能被默认门限隐藏；可试 `-24 dB` 或「不过滤」。红线是和声轨上的主导音高，不是完整的多声部乐谱。

**换歌名或测音设置后要重新测吗？** 不用。成功测完会自动在 `output/pitch/` 保存 `歌名.pch`。播放器按实际音频时长（毫秒）和原文件 SHA-256 复用曲线，改名不影响匹配。想用新算法或模式更新，点「重新测音」。

**如何把曲线和歌一起分享？** 点「导出音高文件…」，可以另选目录。把 `歌名.pch` 和 `歌名.mp3`（或其他原音频）放在一起：本地音高库没有这首歌时，播放器会读取匹配的同名 `.pch`，不需要再测。也可直接拖入 `.pch`，或用 Windows「打开方式」选 `PitchPlayer.exe`。单独拿到 `.pch` 也可看曲线，但没有声音。

**设置和缓存在哪里？** 都在 `PitchPlayer.exe` 旁：`downloads/` 是下载缓存，`runtime/`、`app/`、`python-addons/`、`tools/`、`models/` 是运行组件，`output/pitch/` 保留曲线和三列 `pitch_store.list`，同目录的 `store.db` 保存已算好的等级、分数。`settings.json` 和自动保存的 `playlist.m3u8` 也在 EXE 旁。歌曲和自选模型在播放器目录外时，搬动播放器不会把那些文件一起带走；导出保存到你选的目录。

## 开发与发布

- [进阶说明](docs/进阶说明.md)：模型放置、测音与画面参数、缓存、调试和复现构建。
- [发布说明](发布说明.md)：GitHub 源码白名单、EXE 校验、第三方来源及许可注意事项。
- [更新记录](CHANGELOG.md) · 程序内的版本与作者见「设置 → 关于音高播放器」。

## 第三方致谢与许可

- **歌声音高：** [RMVPE 论文](https://arxiv.org/abs/2306.15412)；[RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) 提供所用的 [RMVPE 权重](https://huggingface.co/lj1995/VoiceConversionWebUI/blob/e6d0c1a17da07c33557852f9dfa2bd44cc75737d/rmvpe.pt)，推理实现源于 [Applio](https://github.com/IAHispano/Applio/tree/3.7.0)。另感谢 [CREPE](https://arxiv.org/abs/1802.06182) / [torchcrepe](https://github.com/maxrmorrison/torchcrepe)、[FCPE](https://github.com/CNChTu/FCPE)、[librosa](https://github.com/librosa/librosa) / [pYIN](https://github.com/c4dm/pyin)。
- **人声分离：** [Audio Separator](https://github.com/nomadkaraoke/python-audio-separator)、[Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui) 和 [MDX-Net](https://arxiv.org/abs/2111.12203)，以及 [BS-RoFormer](https://arxiv.org/abs/2309.02612) 与默认权重的贡献者 ViperX、Frazer、Becruily。
- **推理与播放：** [PyTorch](https://pytorch.org/)、[ONNX Runtime](https://onnxruntime.ai/)、[FFmpeg](https://ffmpeg.org/)、[Rubber Band](https://breakfastquay.com/rubberband/)、[PortAudio](https://www.portaudio.com/) 和 [libsndfile](https://libsndfile.github.io/libsndfile/)。随附版权声明见[第三方声明](docs/第三方声明.md)。
- **相关项目：** [wingwy 一键翻唱工作台](https://github.com/wingwy/wingwy-One-click-AI-Cover-Studio)。播放器从工作台的音高曲线模块发展而来，并沿用其两阶段人声分离方案。

项目自有代码随版本公开供查阅，尚未另行声明通用再分发许可。第三方组件按照各自许可提供，见[第三方声明](docs/第三方声明.md)。
