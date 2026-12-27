// ASharp - host-independent check: every SIMD kernel available on this CPU
// against the scalar reference loops, bit for bit (including tail widths,
// block boundaries, hqbf on/off, all integer bitdepths 8..16, and edge params).

#include "asharp_simd.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int gFailures = 0;

struct Params {
    int T;
    int D;
    int B;
    int B2;
    int bf;
};

void fail(const char *what, int width, int y8, int bits, const Params &p) {
    std::printf(
        "FAIL: %s (width=%d, y8=%d, bits=%d, T=%d, D=%d, B=%d, B2=%d, bf=%d)\n",
        what, width, y8, bits, p.T, p.D, p.B, p.B2, p.bf);
    ++gFailures;
}

void run8(const char *label, ASharpRow8Fn fn, int width, int y8,
          const Params &p) {
    const int height = 3;
    const int stride = width + 7; // intentionally misaligned stride
    std::mt19937 rng(1234u + width * 19 + y8 * 37 + p.bf * 7 + p.T);
    std::vector<uint8_t> src(static_cast<size_t>(stride) * height, 0);
    std::vector<uint8_t> ref(static_cast<size_t>(stride) * height, 0);
    std::vector<uint8_t> got(static_cast<size_t>(stride) * height, 0);
    for (auto &v : src) v = static_cast<uint8_t>(rng() & 0xFF);

    const uint8_t *srow = src.data() + stride;
    uint8_t *rrow = ref.data() + stride;
    uint8_t *grow = got.data() + stride;

    const int xEnd = width - 1;
    const int xSimdStart = (xEnd > 8) ? 8 : xEnd;

    ASharpRow8Scalar(srow, rrow, stride, 1, xEnd, y8, p.T, p.D, p.B, p.B2, p.bf,
                     8);
    if (xSimdStart > 1) {
        ASharpRow8Scalar(srow, grow, stride, 1, xSimdStart, y8, p.T, p.D, p.B,
                         p.B2, p.bf, 8);
    }
    int done = xSimdStart;
    if (fn && xSimdStart < xEnd) {
        done = fn(srow, grow, stride, xSimdStart, xEnd, y8, p.T, p.D, p.B, p.B2,
                  p.bf, 8);
    }
    if (done < xSimdStart || done > xEnd) {
        fail(label, width, y8, 8, p);
        return;
    }
    if (done < xEnd) {
        ASharpRow8Scalar(srow, grow, stride, done, xEnd, y8, p.T, p.D, p.B,
                         p.B2, p.bf, 8);
    }
    if (std::memcmp(rrow + 1, grow + 1, static_cast<size_t>(xEnd - 1)) != 0) {
        fail(label, width, y8, 8, p);
    }
}

void run16(const char *label, ASharpRow16Fn fn, int width, int y8, int bits,
           const Params &p) {
    const int height = 3;
    const int stride = width + 5;
    const uint16_t maxVal = static_cast<uint16_t>((1 << bits) - 1);
    std::mt19937 rng(5678u + width * 23 + y8 * 41 + bits * 11 + p.bf * 5 + p.D);
    std::vector<uint16_t> src(static_cast<size_t>(stride) * height, 0);
    std::vector<uint16_t> ref(static_cast<size_t>(stride) * height, 0);
    std::vector<uint16_t> got(static_cast<size_t>(stride) * height, 0);
    for (auto &v : src) v = static_cast<uint16_t>(rng() & maxVal);

    const uint16_t *srow = src.data() + stride;
    uint16_t *rrow = ref.data() + stride;
    uint16_t *grow = got.data() + stride;

    const int xEnd = width - 1;
    const int xSimdStart = (xEnd > 8) ? 8 : xEnd;

    ASharpRow16Scalar(srow, rrow, stride, 1, xEnd, y8, p.T, p.D, p.B, p.B2,
                      p.bf, bits);
    if (xSimdStart > 1) {
        ASharpRow16Scalar(srow, grow, stride, 1, xSimdStart, y8, p.T, p.D, p.B,
                          p.B2, p.bf, bits);
    }
    int done = xSimdStart;
    if (fn && xSimdStart < xEnd) {
        done = fn(srow, grow, stride, xSimdStart, xEnd, y8, p.T, p.D, p.B, p.B2,
                  p.bf, bits);
    }
    if (done < xSimdStart || done > xEnd) {
        fail(label, width, y8, bits, p);
        return;
    }
    if (done < xEnd) {
        ASharpRow16Scalar(srow, grow, stride, done, xEnd, y8, p.T, p.D, p.B,
                          p.B2, p.bf, bits);
    }
    if (std::memcmp(rrow + 1, grow + 1,
                    static_cast<size_t>(xEnd - 1) * sizeof(uint16_t)) != 0) {
        fail(label, width, y8, bits, p);
    }
}

void testSuite(const char *label, ASharpRow8Fn fn8, ASharpRow16Fn fn16) {
    const std::vector<Params> paramsList = {
        {2 * 512, 4 * 512, 256, 256, 0},     // defaults
        {2 * 512, 4 * 512, 256, 256, 1},     // hqbf=True
        {4 * 512, 8 * 512, 128, 160, 0},     // block adaptive
        {4 * 512, 8 * 512, 128, 160, 1},     // block adaptive + hqbf
        {32 * 512, 16 * 512, 0, 64, 1},      // max params
        {0, 0, 256, 256, 0},                 // zero t, zero d
        {-512, 0, 256, 256, 0},              // negative t, zero d
        {512, 0, 192, 208, 0},               // positive t, zero d
    };

    const std::vector<int> widths = {
        3, 4, 8, 9, 10, 15, 16, 17, 23, 24, 25, 31, 32, 33, 63, 64, 65, 127,
        128, 129, 255, 256, 1920};

    for (const auto &p : paramsList) {
        for (int y8 = 0; y8 < 8; ++y8) {
            for (int w : widths) {
                run8(label, fn8, w, y8, p);
            }
            for (int bits : {9, 10, 12, 14, 16}) {
                for (int w : {3, 8, 9, 16, 17, 25, 64, 65, 129}) {
                    run16(label, fn16, w, y8, bits, p);
                }
            }
        }
    }

    // Verify exact div9 magic across the full 16-bit 3x3 sum range [0, 589815].
    for (uint32_t s = 0; s <= 9u * 65535u; ++s) {
        const uint32_t got =
            static_cast<uint32_t>((static_cast<uint64_t>(s) * 0x38E38E39ULL) >> 33);
        if (got != s / 9u) {
            std::printf("FAIL: div9_u32 magic mismatch at s=%u\n", s);
            ++gFailures;
            break;
        }
    }
    // Verify exact div9 magic across the full 8-bit 3x3 sum range [0, 2295].
    for (uint32_t s = 0; s <= 9u * 255u; ++s) {
        const uint32_t got = (s * 7282u) >> 16;
        if (got != s / 9u) {
            std::printf("FAIL: div9_u16 magic mismatch at s=%u\n", s);
            ++gFailures;
            break;
        }
    }
}

} // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const ASharpKernels *selected = ASharpSelectKernels();
    std::printf("selected kernels: %s\n", selected->name);

    testSuite(selected->name, selected->row8, selected->row16);

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    // Explicitly test SSE2 even when AVX2 is selected on this CPU.
    if (selected->row8 != ASharpRow8Sse2) {
        std::printf("testing fallback: SSE2\n");
        testSuite("SSE2", ASharpRow8Sse2, ASharpRow16Sse2);
    }
#endif

    if (gFailures == 0) std::printf("All kernel checks passed.\n");
    return gFailures == 0 ? 0 : 1;
}
