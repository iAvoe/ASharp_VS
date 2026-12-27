// ASharp - SSE2 row kernels (compiled with -msse2 or baseline x86-64/x86)

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)

#include "asharp_simd.h"

#include <emmintrin.h>

namespace {

// Exact signed 32-bit low multiply using only SSE2 (_mm_mul_epu32).
inline __m128i mullo_epi32_sse2(__m128i a, __m128i b) {
    const __m128i tmp1 = _mm_mul_epu32(a, b);
    const __m128i tmp2 =
        _mm_mul_epu32(_mm_srli_si128(a, 4), _mm_srli_si128(b, 4));
    return _mm_unpacklo_epi32(
        _mm_shuffle_epi32(tmp1, _MM_SHUFFLE(0, 0, 2, 0)),
        _mm_shuffle_epi32(tmp2, _MM_SHUFFLE(0, 0, 2, 0)));
}

inline __m128i min_epi32_sse2(__m128i a, __m128i b) {
    const __m128i mask = _mm_cmplt_epi32(a, b);
    return _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b));
}

inline __m128i max_epi32_sse2(__m128i a, __m128i b) {
    const __m128i mask = _mm_cmpgt_epi32(a, b);
    return _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b));
}

inline __m128i absdiff_epu16_sse2(__m128i a, __m128i b) {
    return _mm_or_si128(_mm_subs_epu16(a, b), _mm_subs_epu16(b, a));
}

// Unsigned division by 9 for 4x uint32 values in [0, 589815]:
// floor(sum / 9) == (sum * 0x38E38E39ULL) >> 33.
inline __m128i div9_epu32_sse2(__m128i sum) {
    const __m128i magic = _mm_set1_epi32(0x38E38E39);
    const __m128i even = _mm_srli_epi64(_mm_mul_epu32(sum, magic), 33);
    const __m128i odd = _mm_slli_epi64(
        _mm_srli_epi64(_mm_mul_epu32(_mm_srli_epi64(sum, 32), magic), 33), 32);
    const __m128i evenMask = _mm_set_epi32(0, -1, 0, -1);
    return _mm_or_si128(_mm_and_si128(evenMask, even),
                        _mm_andnot_si128(evenMask, odd));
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

inline __m128i computeT2_4_sse2(__m128i dev, __m128i d2, __m128i vT, __m128i vDa,
                                __m128i vNeg32, __m128i vShift, int D) {
    if (D <= 0) {
        return max_epi32_sse2(vNeg32, vT);
    }
    __m128i prod = mullo_epi32_sse2(dev, d2);
    __m128i t2 = _mm_slli_epi32(_mm_add_epi32(_mm_srl_epi32(prod, vShift), vDa), 4);
    t2 = min_epi32_sse2(t2, vT);
    return max_epi32_sse2(t2, vNeg32);
}

inline __m128i sharpen4_sse2(__m128i center, __m128i avg, __m128i t2,
                             __m128i vZero, __m128i vMax) {
    __m128i diff = _mm_sub_epi32(center, avg);
    __m128i tmp = _mm_add_epi32(_mm_srai_epi32(mullo_epi32_sse2(diff, t2), 9),
                                center);
    tmp = max_epi32_sse2(vZero, min_epi32_sse2(vMax, tmp));
    return tmp;
}

inline __m128i load8u_as_u16_sse2(const uint8_t *p) {
    return _mm_unpacklo_epi8(
        _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)),
        _mm_setzero_si128());
}

} // namespace

int ASharpRow8Sse2(const uint8_t *src, uint8_t *dst, ptrdiff_t stride,
                   int xStart, int xEnd, int y8, int T, int D, int B, int B2,
                   int bf, int bits) {
    const uint8_t *rowTop = src - stride;
    const uint8_t *rowBot = src + stride;

    int32_t d2Lut[8];
    buildD2Lut(d2Lut, y8, D, B, B2);
    const __m128i vD2Lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(d2Lut));
    const __m128i vD2Hi =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(d2Lut + 4));

    const __m128i vT = _mm_set1_epi32(T);
    const __m128i vDa = _mm_set1_epi32(-32 + (D >> 7));
    const __m128i vNeg32 = _mm_set1_epi32(-32);
    const __m128i vZero = _mm_setzero_si128();
    const __m128i vMax = _mm_set1_epi32((1 << bits) - 1);
    const __m128i vShift = _mm_cvtsi32_si128(bits + 1);
    const __m128i vDiv9Magic = _mm_set1_epi16(7282);

    // Block-boundary masks for x % 8 = {0, 1, 2, 3, 4, 5, 6, 7}.
    const __m128i maskLeft =
        _mm_set_epi16(-1, -1, -1, -1, -1, -1, -1, 0);
    const __m128i maskRight =
        _mm_set_epi16(0, -1, -1, -1, -1, -1, -1, -1);

    int x = xStart;
    for (; x + 8 <= xEnd; x += 8) {
        const __m128i p00 = load8u_as_u16_sse2(rowTop + x - 1);
        const __m128i p01 = load8u_as_u16_sse2(rowTop + x);
        const __m128i p02 = load8u_as_u16_sse2(rowTop + x + 1);
        const __m128i p10 = load8u_as_u16_sse2(src + x - 1);
        const __m128i p11 = load8u_as_u16_sse2(src + x);
        const __m128i p12 = load8u_as_u16_sse2(src + x + 1);
        const __m128i p20 = load8u_as_u16_sse2(rowBot + x - 1);
        const __m128i p21 = load8u_as_u16_sse2(rowBot + x);
        const __m128i p22 = load8u_as_u16_sse2(rowBot + x + 1);

        __m128i sum = _mm_add_epi16(_mm_add_epi16(p00, p01), p02);
        sum = _mm_add_epi16(sum, _mm_add_epi16(_mm_add_epi16(p10, p11), p12));
        sum = _mm_add_epi16(sum, _mm_add_epi16(_mm_add_epi16(p20, p21), p22));
        const __m128i avg = _mm_mulhi_epu16(sum, vDiv9Magic);

        __m128i dev = _mm_setzero_si128();
        if (bf) {
            if (y8 > 0) {
                dev = _mm_max_epi16(dev, _mm_and_si128(maskLeft, absdiff_epu16_sse2(p00, p11)));
                dev = _mm_max_epi16(dev, absdiff_epu16_sse2(p01, p11));
                dev = _mm_max_epi16(dev, _mm_and_si128(maskRight, absdiff_epu16_sse2(p02, p11)));
            }
            dev = _mm_max_epi16(dev, _mm_and_si128(maskLeft, absdiff_epu16_sse2(p10, p11)));
            dev = _mm_max_epi16(dev, _mm_and_si128(maskRight, absdiff_epu16_sse2(p12, p11)));
            if (y8 < 7) {
                dev = _mm_max_epi16(dev, _mm_and_si128(maskLeft, absdiff_epu16_sse2(p20, p11)));
                dev = _mm_max_epi16(dev, absdiff_epu16_sse2(p21, p11));
                dev = _mm_max_epi16(dev, _mm_and_si128(maskRight, absdiff_epu16_sse2(p22, p11)));
            }
        } else {
            dev = _mm_max_epi16(dev, absdiff_epu16_sse2(p00, p11));
            dev = _mm_max_epi16(dev, absdiff_epu16_sse2(p01, p11));
            dev = _mm_max_epi16(dev, absdiff_epu16_sse2(p02, p11));
            dev = _mm_max_epi16(dev, absdiff_epu16_sse2(p10, p11));
            dev = _mm_max_epi16(dev, absdiff_epu16_sse2(p12, p11));
            dev = _mm_max_epi16(dev, absdiff_epu16_sse2(p20, p11));
            dev = _mm_max_epi16(dev, absdiff_epu16_sse2(p21, p11));
            dev = _mm_max_epi16(dev, absdiff_epu16_sse2(p22, p11));
        }

        const __m128i devLo = _mm_unpacklo_epi16(dev, vZero);
        const __m128i devHi = _mm_unpackhi_epi16(dev, vZero);
        const __m128i avgLo = _mm_unpacklo_epi16(avg, vZero);
        const __m128i avgHi = _mm_unpackhi_epi16(avg, vZero);
        const __m128i cenLo = _mm_unpacklo_epi16(p11, vZero);
        const __m128i cenHi = _mm_unpackhi_epi16(p11, vZero);

        const __m128i t2Lo = computeT2_4_sse2(devLo, vD2Lo, vT, vDa, vNeg32, vShift, D);
        const __m128i t2Hi = computeT2_4_sse2(devHi, vD2Hi, vT, vDa, vNeg32, vShift, D);

        const __m128i outLo = sharpen4_sse2(cenLo, avgLo, t2Lo, vZero, vMax);
        const __m128i outHi = sharpen4_sse2(cenHi, avgHi, t2Hi, vZero, vMax);

        const __m128i out16 = _mm_packs_epi32(outLo, outHi);
        const __m128i out8 = _mm_packus_epi16(out16, out16);
        _mm_storel_epi64(reinterpret_cast<__m128i *>(dst + x), out8);
    }
    return x;
}

int ASharpRow16Sse2(const uint16_t *src, uint16_t *dst, ptrdiff_t stride,
                    int xStart, int xEnd, int y8, int T, int D, int B, int B2,
                    int bf, int bits) {
    const uint16_t *rowTop = src - stride;
    const uint16_t *rowBot = src + stride;

    int32_t d2Lut[8];
    buildD2Lut(d2Lut, y8, D, B, B2);
    const __m128i vD2Lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(d2Lut));
    const __m128i vD2Hi =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(d2Lut + 4));

    const __m128i vT = _mm_set1_epi32(T);
    const __m128i vDa = _mm_set1_epi32(-32 + (D >> 7));
    const __m128i vNeg32 = _mm_set1_epi32(-32);
    const __m128i vZero = _mm_setzero_si128();
    const __m128i vMax = _mm_set1_epi32((1 << bits) - 1);
    const __m128i vShift = _mm_cvtsi32_si128(bits + 1);

    // Block-boundary masks for x % 8 = {0, 1, 2, 3, 4, 5, 6, 7}.
    const __m128i maskLeft =
        _mm_set_epi16(-1, -1, -1, -1, -1, -1, -1, 0);
    const __m128i maskRight =
        _mm_set_epi16(0, -1, -1, -1, -1, -1, -1, -1);

    int x = xStart;
    for (; x + 8 <= xEnd; x += 8) {
        const __m128i p00 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rowTop + x - 1));
        const __m128i p01 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rowTop + x));
        const __m128i p02 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rowTop + x + 1));
        const __m128i p10 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + x - 1));
        const __m128i p11 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + x));
        const __m128i p12 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + x + 1));
        const __m128i p20 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rowBot + x - 1));
        const __m128i p21 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rowBot + x));
        const __m128i p22 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rowBot + x + 1));

        // 3x3 sum in 32-bit lanes
        __m128i sumLo = _mm_add_epi32(_mm_unpacklo_epi16(p00, vZero), _mm_unpacklo_epi16(p01, vZero));
        sumLo = _mm_add_epi32(sumLo, _mm_unpacklo_epi16(p02, vZero));
        sumLo = _mm_add_epi32(sumLo, _mm_unpacklo_epi16(p10, vZero));
        sumLo = _mm_add_epi32(sumLo, _mm_unpacklo_epi16(p11, vZero));
        sumLo = _mm_add_epi32(sumLo, _mm_unpacklo_epi16(p12, vZero));
        sumLo = _mm_add_epi32(sumLo, _mm_unpacklo_epi16(p20, vZero));
        sumLo = _mm_add_epi32(sumLo, _mm_unpacklo_epi16(p21, vZero));
        sumLo = _mm_add_epi32(sumLo, _mm_unpacklo_epi16(p22, vZero));

        __m128i sumHi = _mm_add_epi32(_mm_unpackhi_epi16(p00, vZero), _mm_unpackhi_epi16(p01, vZero));
        sumHi = _mm_add_epi32(sumHi, _mm_unpackhi_epi16(p02, vZero));
        sumHi = _mm_add_epi32(sumHi, _mm_unpackhi_epi16(p10, vZero));
        sumHi = _mm_add_epi32(sumHi, _mm_unpackhi_epi16(p11, vZero));
        sumHi = _mm_add_epi32(sumHi, _mm_unpackhi_epi16(p12, vZero));
        sumHi = _mm_add_epi32(sumHi, _mm_unpackhi_epi16(p20, vZero));
        sumHi = _mm_add_epi32(sumHi, _mm_unpackhi_epi16(p21, vZero));
        sumHi = _mm_add_epi32(sumHi, _mm_unpackhi_epi16(p22, vZero));

        const __m128i avgLo = div9_epu32_sse2(sumLo);
        const __m128i avgHi = div9_epu32_sse2(sumHi);

        // Max abs diff in unsigned 16-bit via saturating sub (SSE2-safe).
        __m128i dev = _mm_setzero_si128();
        // Unsigned max(a, b) == b + subs_epu16(a, b)
        auto umax16 = [](__m128i a, __m128i b) {
            return _mm_add_epi16(b, _mm_subs_epu16(a, b));
        };

        if (bf) {
            if (y8 > 0) {
                dev = umax16(dev, _mm_and_si128(maskLeft, absdiff_epu16_sse2(p00, p11)));
                dev = umax16(dev, absdiff_epu16_sse2(p01, p11));
                dev = umax16(dev, _mm_and_si128(maskRight, absdiff_epu16_sse2(p02, p11)));
            }
            dev = umax16(dev, _mm_and_si128(maskLeft, absdiff_epu16_sse2(p10, p11)));
            dev = umax16(dev, _mm_and_si128(maskRight, absdiff_epu16_sse2(p12, p11)));
            if (y8 < 7) {
                dev = umax16(dev, _mm_and_si128(maskLeft, absdiff_epu16_sse2(p20, p11)));
                dev = umax16(dev, absdiff_epu16_sse2(p21, p11));
                dev = umax16(dev, _mm_and_si128(maskRight, absdiff_epu16_sse2(p22, p11)));
            }
        } else {
            dev = umax16(dev, absdiff_epu16_sse2(p00, p11));
            dev = umax16(dev, absdiff_epu16_sse2(p01, p11));
            dev = umax16(dev, absdiff_epu16_sse2(p02, p11));
            dev = umax16(dev, absdiff_epu16_sse2(p10, p11));
            dev = umax16(dev, absdiff_epu16_sse2(p12, p11));
            dev = umax16(dev, absdiff_epu16_sse2(p20, p11));
            dev = umax16(dev, absdiff_epu16_sse2(p21, p11));
            dev = umax16(dev, absdiff_epu16_sse2(p22, p11));
        }

        const __m128i devLo = _mm_unpacklo_epi16(dev, vZero);
        const __m128i devHi = _mm_unpackhi_epi16(dev, vZero);
        const __m128i cenLo = _mm_unpacklo_epi16(p11, vZero);
        const __m128i cenHi = _mm_unpackhi_epi16(p11, vZero);

        const __m128i t2Lo = computeT2_4_sse2(devLo, vD2Lo, vT, vDa, vNeg32, vShift, D);
        const __m128i t2Hi = computeT2_4_sse2(devHi, vD2Hi, vT, vDa, vNeg32, vShift, D);

        const __m128i outLo = sharpen4_sse2(cenLo, avgLo, t2Lo, vZero, vMax);
        const __m128i outHi = sharpen4_sse2(cenHi, avgHi, t2Hi, vZero, vMax);

        // Pack unsigned 32-bit values in [0, 65535] into uint16_t (SSE2 has no
        // _mm_packus_epi32, so shift sign bit before _mm_packs_epi32 then restore).
        const __m128i bias32 = _mm_set1_epi32(0x8000);
        const __m128i bias16 = _mm_set1_epi16(static_cast<short>(0x8000));
        const __m128i packed = _mm_xor_si128(
            _mm_packs_epi32(_mm_sub_epi32(outLo, bias32),
                            _mm_sub_epi32(outHi, bias32)),
            bias16);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + x), packed);
    }
    return x;
}

#endif
