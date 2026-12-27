// ASharp - scalar reference kernels, CPU detection and kernel selection
// (see asharp_simd.h).

#include "asharp_simd.h"

#include <cstdlib>

namespace {

template <typename PixelType>
inline void asharpRowScalarImpl(const PixelType *src, PixelType *dst,
                                ptrdiff_t stride, int xStart, int xEnd, int y8,
                                int T, int D, int B, int B2, int bf, int bits) {
    const int pixelMax = (1 << bits) - 1;
    const bool useBlock = (B2 != 256 && B != 256);
    const int Da = -32 + (D >> 7);

    for (int x = xStart; x < xEnd; ++x) {
        const PixelType *rowTop = src - stride;
        const PixelType *rowBot = src + stride;

        int avg = 0;
        avg += rowTop[x - 1];
        avg += rowTop[x];
        avg += rowTop[x + 1];
        avg += src[x - 1];
        avg += src[x];
        avg += src[x + 1];
        avg += rowBot[x - 1];
        avg += rowBot[x];
        avg += rowBot[x + 1];
        avg /= 9;

        const int center = src[x];
        int dev = 0;

#define ASHARP_CHECK(VAL)                \
    do {                                 \
        const int diffAbs = std::abs((VAL) - center); \
        if (diffAbs > dev) dev = diffAbs; \
    } while (0)

        if (bf) {
            const int x8 = x & 7;
            if (y8 > 0) {
                if (x8 > 0) ASHARP_CHECK(rowTop[x - 1]);
                ASHARP_CHECK(rowTop[x]);
                if (x8 < 7) ASHARP_CHECK(rowTop[x + 1]);
            }
            if (x8 > 0) ASHARP_CHECK(src[x - 1]);
            if (x8 < 7) ASHARP_CHECK(src[x + 1]);
            if (y8 < 7) {
                if (x8 > 0) ASHARP_CHECK(rowBot[x - 1]);
                ASHARP_CHECK(rowBot[x]);
                if (x8 < 7) ASHARP_CHECK(rowBot[x + 1]);
            }
        } else {
            ASHARP_CHECK(rowTop[x - 1]);
            ASHARP_CHECK(rowTop[x]);
            ASHARP_CHECK(rowTop[x + 1]);
            ASHARP_CHECK(src[x - 1]);
            ASHARP_CHECK(src[x + 1]);
            ASHARP_CHECK(rowBot[x - 1]);
            ASHARP_CHECK(rowBot[x]);
            ASHARP_CHECK(rowBot[x + 1]);
        }
#undef ASHARP_CHECK

        int T2 = T;
        const int64_t diff = static_cast<int64_t>(center) - avg;
        int64_t D2 = D;

        if (useBlock) {
            const int x8 = x & 7;
            if (x8 == 6) D2 = (D2 * B2) >> 8;
            if (x8 == 7) D2 = (D2 * B) >> 8;
            if (x8 == 0) D2 = (D2 * B) >> 8;
            if (x8 == 1) D2 = (D2 * B2) >> 8;

            if (y8 == 6) D2 = (D2 * B2) >> 8;
            if (y8 == 7) D2 = (D2 * B) >> 8;
            if (y8 == 0) D2 = (D2 * B) >> 8;
            if (y8 == 1) D2 = (D2 * B2) >> 8;
        }

        if (D > 0) {
            T2 = static_cast<int>(
                ((((static_cast<int64_t>(dev) << 7) * D2) >> (16 + (bits - 8))) +
                 Da) *
                16);
        }

        if (T2 > T) T2 = T;
        if (T2 < -32) T2 = -32;

        int tmp = static_cast<int>((((diff * 128) * T2) >> 16) + center);
        if (tmp < 0) tmp = 0;
        if (tmp > pixelMax) tmp = pixelMax;

        dst[x] = static_cast<PixelType>(tmp);
    }
}

} // namespace

void ASharpRow8Scalar(const uint8_t *src, uint8_t *dst, ptrdiff_t stride,
                      int xStart, int xEnd, int y8, int T, int D, int B, int B2,
                      int bf, int bits) {
    asharpRowScalarImpl<uint8_t>(src, dst, stride, xStart, xEnd, y8, T, D, B,
                                 B2, bf, bits);
}

void ASharpRow16Scalar(const uint16_t *src, uint16_t *dst, ptrdiff_t stride,
                       int xStart, int xEnd, int y8, int T, int D, int B,
                       int B2, int bf, int bits) {
    asharpRowScalarImpl<uint16_t>(src, dst, stride, xStart, xEnd, y8, T, D, B,
                                  B2, bf, bits);
}

// ---------------------------------------------------------------------------
// Runtime CPU dispatch
// ---------------------------------------------------------------------------

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)

#if defined(_MSC_VER) && !defined(__clang__)
#include <immintrin.h>
#include <intrin.h>

// Level the CPU and the operating system support: 0 = none, 1 = SSE2, 2 = AVX2.
static int DetectX86Level() {
    int info[4];
    __cpuid(info, 0);
    const int maxLeaf = info[0];
    if (maxLeaf < 1) return 0;
    __cpuid(info, 1);
    const bool sse2 = (info[3] & (1 << 26)) != 0;
    if (!sse2) return 0;
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx = (info[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return 1;
    if ((_xgetbv(0) & 0x6) != 0x6) return 1; // XMM and YMM state enabled
    if (maxLeaf < 7) return 1;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) ? 2 : 1;
}
#else
static int DetectX86Level() {
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) return 2;
    if (__builtin_cpu_supports("sse2")) return 1;
    return 0;
}
#endif

static const ASharpKernels kScalar = {"C", nullptr, nullptr};
static const ASharpKernels kSse2 = {"SSE2", ASharpRow8Sse2, ASharpRow16Sse2};
static const ASharpKernels kAvx2 = {"AVX2", ASharpRow8Avx2, ASharpRow16Avx2};

const ASharpKernels *ASharpSelectKernels() {
    static const int level = DetectX86Level();
    return level == 2 ? &kAvx2 : (level == 1 ? &kSse2 : &kScalar);
}

#elif defined(__aarch64__) || defined(_M_ARM64)

static const ASharpKernels kNeon = {"NEON", ASharpRow8Neon, ASharpRow16Neon};

const ASharpKernels *ASharpSelectKernels() { return &kNeon; }

#else

static const ASharpKernels kScalar = {"C", nullptr, nullptr};

const ASharpKernels *ASharpSelectKernels() { return &kScalar; }

#endif
