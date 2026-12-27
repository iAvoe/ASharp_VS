// ASharp - AVX2 row kernels (compiled with -mavx2 or /arch:AVX2)

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)

#include "asharp_simd.h"

#include <immintrin.h>

namespace {

inline __m256i absdiff_epu16_avx2(__m256i a, __m256i b) {
    return _mm256_or_si256(_mm256_subs_epu16(a, b), _mm256_subs_epu16(b, a));
}

// Unsigned division by 9 for 8x uint32 values in [0, 589815]:
// floor(sum / 9) == (sum * 0x38E38E39ULL) >> 33.
inline __m256i div9_epu32_avx2(__m256i sum) {
    const __m256i magic = _mm256_set1_epi32(0x38E38E39);
    const __m256i even = _mm256_srli_epi64(_mm256_mul_epu32(sum, magic), 33);
    const __m256i odd = _mm256_slli_epi64(
        _mm256_srli_epi64(
            _mm256_mul_epu32(_mm256_srli_epi64(sum, 32), magic), 33),
        32);
    return _mm256_blend_epi32(even, odd, 0xAA);
}

inline void buildD2Lut(int32_t d2Lut[8], int y8, int D, int B, int B2) {
    const bool useBlock = (B2 != 256 && B != 256);
    for (int m = 0; m < 8; ++m) {
        int64_t v = D;
        if (useBlock) {
            if (m == 6 || m == 1) v = (v * B2) >> 8;
            if (m == 7 || m == 0) v = (v * B) >> 8;
            if (y8 == 6 || y8 == 1) v = (v * B2) >> 8;
            if (y8 == 7 || y8 == 0) v = (v * B) >> 8;
        }
        d2Lut[m] = static_cast<int32_t>(v);
    }
}

inline __m256i computeT2_8_avx2(__m256i dev, __m256i d2, __m256i vT, __m256i vDa,
                                __m256i vNeg32, __m128i vShift, int D) {
    if (D <= 0) {
        return _mm256_max_epi32(vNeg32, vT);
    }
    const __m256i prod = _mm256_mullo_epi32(dev, d2);
    __m256i t2 =
        _mm256_slli_epi32(_mm256_add_epi32(_mm256_srl_epi32(prod, vShift), vDa), 4);
    t2 = _mm256_min_epi32(t2, vT);
    return _mm256_max_epi32(t2, vNeg32);
}

inline __m256i sharpen8_avx2(__m256i center, __m256i avg, __m256i t2,
                             __m256i vZero, __m256i vMax) {
    const __m256i diff = _mm256_sub_epi32(center, avg);
    __m256i tmp = _mm256_add_epi32(
        _mm256_srai_epi32(_mm256_mullo_epi32(diff, t2), 9), center);
    return _mm256_max_epi32(vZero, _mm256_min_epi32(vMax, tmp));
}

inline __m256i load16u_as_u16_avx2(const uint8_t *p) {
    return _mm256_cvtepu8_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(p)));
}

} // namespace

int ASharpRow8Avx2(const uint8_t *src, uint8_t *dst, ptrdiff_t stride,
                   int xStart, int xEnd, int y8, int T, int D, int B, int B2,
                   int bf, int bits) {
    const uint8_t *rowTop = src - stride;
    const uint8_t *rowBot = src + stride;

    int32_t d2Lut[8];
    buildD2Lut(d2Lut, y8, D, B, B2);
    const __m256i vD2 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d2Lut));

    const __m256i vT = _mm256_set1_epi32(T);
    const __m256i vDa = _mm256_set1_epi32(-32 + (D >> 7));
    const __m256i vNeg32 = _mm256_set1_epi32(-32);
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vMax = _mm256_set1_epi32((1 << bits) - 1);
    const __m128i vShift = _mm_cvtsi32_si128(bits + 1);
    const __m256i vDiv9Magic = _mm256_set1_epi16(7282);

    // Block-boundary masks for two consecutive 8-pixel groups: x % 8 = 0..7, 0..7.
    const __m256i maskLeft = _mm256_set_epi16(
        -1, -1, -1, -1, -1, -1, -1, 0,
        -1, -1, -1, -1, -1, -1, -1, 0);
    const __m256i maskRight = _mm256_set_epi16(
        0, -1, -1, -1, -1, -1, -1, -1,
        0, -1, -1, -1, -1, -1, -1, -1);

    int x = xStart;
    for (; x + 16 <= xEnd; x += 16) {
        const __m256i p00 = load16u_as_u16_avx2(rowTop + x - 1);
        const __m256i p01 = load16u_as_u16_avx2(rowTop + x);
        const __m256i p02 = load16u_as_u16_avx2(rowTop + x + 1);
        const __m256i p10 = load16u_as_u16_avx2(src + x - 1);
        const __m256i p11 = load16u_as_u16_avx2(src + x);
        const __m256i p12 = load16u_as_u16_avx2(src + x + 1);
        const __m256i p20 = load16u_as_u16_avx2(rowBot + x - 1);
        const __m256i p21 = load16u_as_u16_avx2(rowBot + x);
        const __m256i p22 = load16u_as_u16_avx2(rowBot + x + 1);

        __m256i sum = _mm256_add_epi16(_mm256_add_epi16(p00, p01), p02);
        sum = _mm256_add_epi16(sum, _mm256_add_epi16(_mm256_add_epi16(p10, p11), p12));
        sum = _mm256_add_epi16(sum, _mm256_add_epi16(_mm256_add_epi16(p20, p21), p22));
        const __m256i avg = _mm256_mulhi_epu16(sum, vDiv9Magic);

        __m256i dev = _mm256_setzero_si256();
        if (bf) {
            if (y8 > 0) {
                dev = _mm256_max_epu16(dev, _mm256_and_si256(maskLeft, absdiff_epu16_avx2(p00, p11)));
                dev = _mm256_max_epu16(dev, absdiff_epu16_avx2(p01, p11));
                dev = _mm256_max_epu16(dev, _mm256_and_si256(maskRight, absdiff_epu16_avx2(p02, p11)));
            }
            dev = _mm256_max_epu16(dev, _mm256_and_si256(maskLeft, absdiff_epu16_avx2(p10, p11)));
            dev = _mm256_max_epu16(dev, _mm256_and_si256(maskRight, absdiff_epu16_avx2(p12, p11)));
            if (y8 < 7) {
                dev = _mm256_max_epu16(dev, _mm256_and_si256(maskLeft, absdiff_epu16_avx2(p20, p11)));
                dev = _mm256_max_epu16(dev, absdiff_epu16_avx2(p21, p11));
                dev = _mm256_max_epu16(dev, _mm256_and_si256(maskRight, absdiff_epu16_avx2(p22, p11)));
            }
        } else {
            dev = _mm256_max_epu16(dev, absdiff_epu16_avx2(p00, p11));
            dev = _mm256_max_epu16(dev, absdiff_epu16_avx2(p01, p11));
            dev = _mm256_max_epu16(dev, absdiff_epu16_avx2(p02, p11));
            dev = _mm256_max_epu16(dev, absdiff_epu16_avx2(p10, p11));
            dev = _mm256_max_epu16(dev, absdiff_epu16_avx2(p12, p11));
            dev = _mm256_max_epu16(dev, absdiff_epu16_avx2(p20, p11));
            dev = _mm256_max_epu16(dev, absdiff_epu16_avx2(p21, p11));
            dev = _mm256_max_epu16(dev, absdiff_epu16_avx2(p22, p11));
        }

        const __m256i devLo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(dev));
        const __m256i devHi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(dev, 1));
        const __m256i avgLo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(avg));
        const __m256i avgHi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(avg, 1));
        const __m256i cenLo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(p11));
        const __m256i cenHi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(p11, 1));

        const __m256i t2Lo = computeT2_8_avx2(devLo, vD2, vT, vDa, vNeg32, vShift, D);
        const __m256i t2Hi = computeT2_8_avx2(devHi, vD2, vT, vDa, vNeg32, vShift, D);

        const __m256i outLo = sharpen8_avx2(cenLo, avgLo, t2Lo, vZero, vMax);
        const __m256i outHi = sharpen8_avx2(cenHi, avgHi, t2Hi, vZero, vMax);

        // Pack 16x uint32 (already clamped to [0, 255]) in order to 16x uint8.
        const __m256i out16 =
            _mm256_permute4x64_epi64(_mm256_packus_epi32(outLo, outHi), _MM_SHUFFLE(3, 1, 2, 0));
        const __m256i out8 =
            _mm256_permute4x64_epi64(_mm256_packus_epi16(out16, out16), _MM_SHUFFLE(3, 1, 2, 0));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + x),
                         _mm256_castsi256_si128(out8));
    }
    return x;
}

int ASharpRow16Avx2(const uint16_t *src, uint16_t *dst, ptrdiff_t stride,
                    int xStart, int xEnd, int y8, int T, int D, int B, int B2,
                    int bf, int bits) {
    const uint16_t *rowTop = src - stride;
    const uint16_t *rowBot = src + stride;

    int32_t d2Lut[8];
    buildD2Lut(d2Lut, y8, D, B, B2);
    const __m256i vD2 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d2Lut));

    const __m256i vT = _mm256_set1_epi32(T);
    const __m256i vDa = _mm256_set1_epi32(-32 + (D >> 7));
    const __m256i vNeg32 = _mm256_set1_epi32(-32);
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vMax = _mm256_set1_epi32((1 << bits) - 1);
    const __m128i vShift = _mm_cvtsi32_si128(bits + 1);

    // Block-boundary masks for x % 8 = {0, 1, 2, 3, 4, 5, 6, 7}.
    const __m256i maskLeft =
        _mm256_set_epi32(-1, -1, -1, -1, -1, -1, -1, 0);
    const __m256i maskRight =
        _mm256_set_epi32(0, -1, -1, -1, -1, -1, -1, -1);

    int x = xStart;
    for (; x + 8 <= xEnd; x += 8) {
        const __m256i p00 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(rowTop + x - 1)));
        const __m256i p01 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(rowTop + x)));
        const __m256i p02 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(rowTop + x + 1)));
        const __m256i p10 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src + x - 1)));
        const __m256i p11 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src + x)));
        const __m256i p12 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src + x + 1)));
        const __m256i p20 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(rowBot + x - 1)));
        const __m256i p21 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(rowBot + x)));
        const __m256i p22 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(rowBot + x + 1)));

        __m256i sum = _mm256_add_epi32(_mm256_add_epi32(p00, p01), p02);
        sum = _mm256_add_epi32(sum, _mm256_add_epi32(_mm256_add_epi32(p10, p11), p12));
        sum = _mm256_add_epi32(sum, _mm256_add_epi32(_mm256_add_epi32(p20, p21), p22));
        const __m256i avg = div9_epu32_avx2(sum);

        __m256i dev = _mm256_setzero_si256();
        if (bf) {
            if (y8 > 0) {
                dev = _mm256_max_epi32(dev, _mm256_and_si256(maskLeft, _mm256_abs_epi32(_mm256_sub_epi32(p00, p11))));
                dev = _mm256_max_epi32(dev, _mm256_abs_epi32(_mm256_sub_epi32(p01, p11)));
                dev = _mm256_max_epi32(dev, _mm256_and_si256(maskRight, _mm256_abs_epi32(_mm256_sub_epi32(p02, p11))));
            }
            dev = _mm256_max_epi32(dev, _mm256_and_si256(maskLeft, _mm256_abs_epi32(_mm256_sub_epi32(p10, p11))));
            dev = _mm256_max_epi32(dev, _mm256_and_si256(maskRight, _mm256_abs_epi32(_mm256_sub_epi32(p12, p11))));
            if (y8 < 7) {
                dev = _mm256_max_epi32(dev, _mm256_and_si256(maskLeft, _mm256_abs_epi32(_mm256_sub_epi32(p20, p11))));
                dev = _mm256_max_epi32(dev, _mm256_abs_epi32(_mm256_sub_epi32(p21, p11)));
                dev = _mm256_max_epi32(dev, _mm256_and_si256(maskRight, _mm256_abs_epi32(_mm256_sub_epi32(p22, p11))));
            }
        } else {
            dev = _mm256_max_epi32(dev, _mm256_abs_epi32(_mm256_sub_epi32(p00, p11)));
            dev = _mm256_max_epi32(dev, _mm256_abs_epi32(_mm256_sub_epi32(p01, p11)));
            dev = _mm256_max_epi32(dev, _mm256_abs_epi32(_mm256_sub_epi32(p02, p11)));
            dev = _mm256_max_epi32(dev, _mm256_abs_epi32(_mm256_sub_epi32(p10, p11)));
            dev = _mm256_max_epi32(dev, _mm256_abs_epi32(_mm256_sub_epi32(p12, p11)));
            dev = _mm256_max_epi32(dev, _mm256_abs_epi32(_mm256_sub_epi32(p20, p11)));
            dev = _mm256_max_epi32(dev, _mm256_abs_epi32(_mm256_sub_epi32(p21, p11)));
            dev = _mm256_max_epi32(dev, _mm256_abs_epi32(_mm256_sub_epi32(p22, p11)));
        }

        const __m256i t2 = computeT2_8_avx2(dev, vD2, vT, vDa, vNeg32, vShift, D);
        const __m256i out = sharpen8_avx2(p11, avg, t2, vZero, vMax);
        const __m128i packed = _mm_packus_epi32(_mm256_castsi256_si128(out),
                                                _mm256_extracti128_si256(out, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + x), packed);
    }
    return x;
}

#endif
