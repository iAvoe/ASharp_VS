"""End-to-end test for the asharp plugin against the installed VapourSynth.

Usage: python test/test_asharp.py [path/to/libasharp.so]

Builds deterministic YUV/Gray clips in memory (8-bit, 10-bit, 16-bit), runs
core.asharp.ASharp with default, adaptive, block-adaptive and hqbf options,
and compares every pixel against an independent Python reference matching the
original Marc Fauconneau / VapourSynth v3 ASharp algorithm bit for bit.
"""

import ctypes
import os
import sys

import numpy as np
import vapoursynth as vs

core = vs.core

PLUGIN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build",
    "asharp.dll" if os.name == "nt" else "libasharp.so")

failures = 0


def check(name, ok, detail=""):
    global failures
    status = "PASS" if ok else "FAIL"
    print(f"{status}: {name} {detail}")
    if not ok:
        failures += 1


def read_plane(frame, plane, dtype, w, h):
    stride = frame.get_stride(plane)
    ptr = frame.get_read_ptr(plane)
    addr = ptr.value if hasattr(ptr, "value") else int(ptr)
    buf = np.ctypeslib.as_array((ctypes.c_uint8 * (stride * h)).from_address(addr))
    rows = buf.reshape(h, stride)[:, : w * np.dtype(dtype).itemsize]
    return np.array(rows).view(dtype)


def write_plane(frame, plane, arr):
    stride = frame.get_stride(plane)
    ptr = frame.get_write_ptr(plane)
    addr = ptr.value if hasattr(ptr, "value") else int(ptr)
    h = arr.shape[0]
    row_bytes = arr.shape[1] * arr.dtype.itemsize
    raw = arr.tobytes()
    buf = (ctypes.c_uint8 * (stride * h)).from_address(addr)
    for y in range(h):
        ctypes.memmove(addr + y * stride, raw[y * row_bytes:(y + 1) * row_bytes], row_bytes)


def make_clip(fmt, w=64, h=48, seed=42):
    rng = np.random.default_rng(seed)
    clip = core.std.BlankClip(width=w, height=h, format=fmt, length=1)
    vi_fmt = clip.format
    dtype = np.uint8 if vi_fmt.bytes_per_sample == 1 else np.uint16
    max_val = (1 << vi_fmt.bits_per_sample) - 1
    planes = []
    for p in range(vi_fmt.num_planes):
        pw = w >> (vi_fmt.subsampling_w if p > 0 else 0)
        ph = h >> (vi_fmt.subsampling_h if p > 0 else 0)
        planes.append(rng.integers(0, max_val + 1, size=(ph, pw), dtype=dtype))

    def fill(n, f):
        out = f.copy()
        for p, arr in enumerate(planes):
            write_plane(out, p, arr)
        return out

    return core.std.ModifyFrame(clip, clip, fill), planes


def asharp_ref(src, bits, t=2.0, dd=4.0, b=-1.0, hqbf=False):
    h, w = src.shape
    out = src.copy()
    if w < 3 or h < 3:
        return out

    T = max(-(4 << 7), min(int(t * (4 << 7)), 32 * (4 << 7)))
    D = max(0, min(int(dd * (4 << 7)), 16 * (4 << 7)))
    B = max(0, min(int(256 - b * 64), 256))
    B2 = max(0, min(int(256 - b * 48), 256))
    Da = -32 + (D >> 7)
    pixel_max = (1 << bits) - 1

    for y in range(1, h - 1):
        for x in range(1, w - 1):
            c = int(src[y, x])
            s = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    s += int(src[y + dy, x + dx])
            avg = s // 9

            dev = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    if hqbf:
                        if dy == -1 and y % 8 == 0:
                            continue
                        if dy == 1 and y % 8 == 7:
                            continue
                        if dx == -1 and x % 8 == 0:
                            continue
                        if dx == 1 and x % 8 == 7:
                            continue
                    d_abs = abs(int(src[y + dy, x + dx]) - c)
                    if d_abs > dev:
                        dev = d_abs

            T2 = T
            diff = c - avg
            D2 = D
            if B2 != 256 and B != 256:
                if x % 8 == 6:
                    D2 = (D2 * B2) >> 8
                if x % 8 == 7:
                    D2 = (D2 * B) >> 8
                if x % 8 == 0:
                    D2 = (D2 * B) >> 8
                if x % 8 == 1:
                    D2 = (D2 * B2) >> 8
                if y % 8 == 6:
                    D2 = (D2 * B2) >> 8
                if y % 8 == 7:
                    D2 = (D2 * B) >> 8
                if y % 8 == 0:
                    D2 = (D2 * B) >> 8
                if y % 8 == 1:
                    D2 = (D2 * B2) >> 8

            if D > 0:
                T2 = ((((dev << 7) * D2) >> (16 + (bits - 8))) + Da) * 16
            if T2 > T:
                T2 = T
            if T2 < -32:
                T2 = -32

            tmp = (((diff * 128) * T2) >> 16) + c
            out[y, x] = max(0, min(pixel_max, tmp))
    return out


def main():
    if not hasattr(core, "asharp"):
        core.std.LoadPlugin(PLUGIN)
    plugin = core.asharp
    check("plugin loads", hasattr(plugin, "ASharp"))

    configs = [
        ("default", dict()),
        ("hqbf", dict(t=3.0, d=6.0, hqbf=True)),
        ("block", dict(t=4.0, d=8.0, b=2.0, hqbf=False)),
        ("block+hqbf", dict(t=4.0, d=8.0, b=2.5, hqbf=True)),
        ("zero_d", dict(t=2.5, d=0.0, b=-1.0, hqbf=False)),
    ]

    for fmt, bits, dtype, name in [
        (vs.YUV420P8, 8, np.uint8, "YUV420P8"),
        (vs.YUV420P10, 10, np.uint16, "YUV420P10"),
        (vs.YUV420P16, 16, np.uint16, "YUV420P16"),
        (vs.GRAY8, 8, np.uint8, "GRAY8"),
    ]:
        # std.BlankClip rejects odd dimensions for chroma-subsampled formats
        # on recent VapourSynth; odd sizes stay covered by the GRAY8 case.
        w, h = (53, 35) if name.startswith("GRAY") else (54, 36)
        clip, planes = make_clip(fmt, w=w, h=h, seed=100 + bits)
        for cname, kwargs in configs:
            out = plugin.ASharp(clip, **kwargs)
            f = out.get_frame(0)
            got_y = read_plane(f, 0, dtype, clip.width, clip.height)
            ref_y = asharp_ref(
                planes[0],
                bits,
                t=kwargs.get("t", 2.0),
                dd=kwargs.get("d", 4.0),
                b=kwargs.get("b", -1.0),
                hqbf=kwargs.get("hqbf", False),
            )
            ok = np.array_equal(got_y, ref_y)
            check(f"{name} {cname} luma", ok)
            for p in range(1, clip.format.num_planes):
                pw = clip.width >> clip.format.subsampling_w
                ph = clip.height >> clip.format.subsampling_h
                got_c = read_plane(f, p, dtype, pw, ph)
                check(f"{name} {cname} plane {p} untouched",
                      np.array_equal(got_c, planes[p]))

    print("FAILURES:", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
