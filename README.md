# ASharp — VapourSynth adaptive sharpening filter

A port of the legacy VapourSynth v3 `ASharp` plugin (originally based on Marc Fauconneau's AviSynth `ASharp` 0.95) to **VapourSynth API v4**, with multi-platform runtime-dispatched SIMD optimizations and a project layout modeled after `Tweak_VS`.

- Runtime: VapourSynth API R4 (`com.nodame.asharp`, namespace `asharp`, entry point `VapourSynthPluginInit2`)
- Build: Meson + C++17; MSVC, MinGW/GCC, or Clang; no link dependency on `libvapoursynth`
- Bundled API v4 headers in `vapoursynth/` for reproducible builds
- Only the luma plane (plane 0) is processed; chroma planes are shared zero-copy from the source frame

## Parameters

```python
clip = core.asharp.ASharp(clip, t=2.0, d=4.0, b=-1.0, hqbf=False)
```

| Parameter | Type  | Default | Description |
|-----------|-------|---------|-------------|
| `clip`    | vnode | —       | Constant-format clip, 8–16bit integer (YUV or Gray; RGB and float are rejected) |
| `t`       | float | `2.0`   | Unsharp masking threshold (`0` does nothing, `1` enhances contrast 1x; clamped internally to `[-1, 32]`) |
| `d`       | float | `4.0`   | Adaptive sharpening strength to avoid sharpening noise (`0` disables; clamped to `[0, 16]`) |
| `b`       | float | `-1.0`  | Block-adaptive sharpening strength for DCT block edges (negative disables; `b, b2` clamped to `[0, 256]`) |
| `hqbf`    | int   | `False` | High-quality block filtering (avoids computing max neighbor deviation across 8×8 DCT block boundaries) |

## Build

Requires [Meson](https://mesonbuild.com), Ninja, and a C++17 compiler:

```shell
meson setup build
meson compile -C build
meson test -C build
python test/test_asharp.py        # optional end-to-end check against installed VapourSynth
```

- Windows: `build\asharp.dll` (MSVC with static runtime: `meson setup build --vsenv -Db_vscrt=mt`)
- Linux / macOS: `build/libasharp.so` / `build/libasharp.dylib`
- Python wheel: `pip wheel .` (`-Dpython_package=true`, installs into `site-packages/vapoursynth/plugins`)

## SIMD

| Platform | Levels             | Selection |
|----------|--------------------|-----------|
| x86 / x86-64 | C scalar, SSE2, AVX2 | Runtime CPU detection (`__builtin_cpu_supports` / `__cpuid`) |
| AArch64  | NEON               | Always enabled (baseline on AArch64) |
| Other    | C scalar           | Fallback |

Each SIMD level is built as its own static library with isolated instruction-set flags (`-msse2`, `-mavx2`, `/arch:AVX2`, …) so wider instructions never leak into baseline code.

To stay **100% bit-exact** with the original integer algorithm across all platforms and bit depths (8–16 bit):

- Exact unsigned integer division by 9 uses `mulhi_epu16(sum, 7282)` (8-bit) and `(sum * 0x38E38E39ULL) >> 33` (16-bit).
- Row-aligned `xStart = 8` keeps `x % 8` block-boundary masks and precomputed `D2[8]` weights constant per row.
- `(dev << 7) * D2 >> (16 + bits - 8)` simplifies identically to `(dev * D2) >> (bits + 1)` and `((diff * 128) * T2) >> 16` simplifies identically to `(diff * T2) >> 9`; both fit in signed 32-bit lanes without overflow for all 8–16 bit inputs and clamped parameters.

## File Description

| File | Description |
|------|-------------|
| `src/asharp_vs.cpp` | VapourSynth API v4 frontend (`VapourSynthPluginInit2`, `ASharp` filter, RAII helpers) |
| `src/asharp_simd.h` / `src/asharp_simd.cpp` | Kernel interface, CPU detection (`DetectX86Level`), scalar reference kernels |
| `src/asharp_x86_sse2.cpp` | x86 / x86-64 SSE2 kernels (8-bit & 16-bit) |
| `src/asharp_x86_avx2.cpp` | x86 / x86-64 AVX2 kernels (8-bit & 16-bit) |
| `src/asharp_neon.cpp` | AArch64 NEON kernels (8-bit & 16-bit) |
| `meson.build`, `meson_options.txt`, `pyproject.toml` | Build and Python wheel configuration |
| `.github/workflows/build.yml` | CI: multi-platform build, test, and package workflow |
| `test/test_kernels.cpp` | Host-independent bit-exactness check vs scalar reference |
| `test/test_asharp.py` | End-to-end VapourSynth test script |
| `vapoursynth/` | Bundled VapourSynth API 4 headers (`VapourSynth4.h`, `VSHelper4.h`) |
| `asharp.cpp`, `readme.rst` | Original v3 source & readme kept for reference (not part of the build) |

## License

GPLv2 (matching the original `vapoursynth-asharp` project).
