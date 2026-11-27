# Native audio monitor / Rubber Band 4

This folder contains only the native Win64 UCRT DLLs required for realtime key changes. No tool is invoked and nothing is downloaded during playback. The loader uses this directory and the default safe Windows search paths. Version 4 provides the `rubberband_live_*` API used by `pitch_shift.py`.

| DLL | MSYS2 UCRT64 package (verified archive) | Upstream source for the corresponding version |
| --- | --- | --- |
| `librubberband-3.dll` | [rubberband 4.0.0-1](https://packages.msys2.org/packages/mingw-w64-ucrt-x86_64-rubberband) · `80048ed28f1ee343dae736f463995044cfbbc9a47e11f110d7fbaf3f9d1c1bf8` | [Rubber Band v4.0.0](https://github.com/breakfastquay/rubberband/tree/v4.0.0), GPL-2.0-or-later |
| `libfftw3-3.dll` | [fftw 3.3.11-2](https://packages.msys2.org/packages/mingw-w64-ucrt-x86_64-fftw) · `8bcffc286600ae011726e9356f19ea8afba0a622427c77e89b5a09ecce252d95` | [FFTW 3.3.11](https://www.fftw.org/fftw-3.3.11.tar.gz), GPL-2.0-or-later |
| `libsamplerate-0.dll` | [libsamplerate 0.2.2-1](https://packages.msys2.org/packages/mingw-w64-ucrt-x86_64-libsamplerate) · `05a678fb77cc8787e4073907b36357dd985fe06788adc8cc3216a851ee243bf8` | [libsamplerate 0.2.2](https://github.com/libsndfile/libsamplerate/tree/0.2.2), BSD-2-Clause |
| `libgcc_s_seh-1.dll` | [libgcc 16.2.0-7](https://packages.msys2.org/packages/mingw-w64-ucrt-x86_64-libgcc) · `bc0ae31c582e0847964b4c8c4b55bb2404a9b7ddce7ebf0b176b6693b76e0c62` | [GCC 16.2.0](https://gcc.gnu.org/releases.html), GPL with GCC Runtime Library Exception; see package license |
| `libstdc++-6.dll` | [libstdc++ 16.2.0-7](https://packages.msys2.org/packages/mingw-w64-ucrt-x86_64-libstdc++) · `4dd4b216b0e92ffa160127dd50620372609e98cb219ff1c5dcb9b3fbfe153253` | [GCC 16.2.0](https://gcc.gnu.org/releases.html), GPL with GCC Runtime Library Exception; see package license |
| `libwinpthread-1.dll` | [libwinpthread 14.0.0.r598.ge3d18511f-1](https://packages.msys2.org/packages/mingw-w64-ucrt-x86_64-libwinpthread) · `c35d6be83d141c8cfbb61f1637dd4b53aac8f5562d766aa26d0741c40bad4e4d` | [MinGW-w64](https://www.mingw-w64.org/), MIT and BSD-3-Clause |

The package pages link to the MSYS2 package recipes; the upstream source plus the applicable MSYS2 patches/build recipe are needed for a corresponding-source distribution. License notices are under `licenses/`. Check the combined-work and source-distribution requirements before any public release; this is an internal debugging runtime, not a redistribution clearance.
