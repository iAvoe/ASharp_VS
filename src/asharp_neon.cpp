// ASharp - NEON row kernels (AArch64; NEON is baseline, no extra flags needed)

#if defined(__aarch64__) || defined(_M_ARM64)

#include "asharp_simd.h"

#include <arm_neon.h>

namespace {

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

// Unsigned division by 9 for 4x uint32 values in [0, 589815]:
// floor(sum / 9) == (sum * 0x38E38E39ULL) >> 33.
// vshrn only accepts a shift immediate in [1, 32], so split >> 33 into
// vshrn(..., 32) (high 32 bits of the 64-bit product) followed by >> 1.
inline uint32x4_t div9_u32_neon(uint32x4_t sum) {
    const uint32x2_t magic = vdup_n_u32(0x38E38E39u);
    const uint32x2_t lo =
        vshr_n_u32(vshrn_n_u64(vmull_u32(vget_low_u32(sum), magic), 32), 1);
    const uint32x2_t hi =
        vshr_n_u32(vshrn_n_u64(vmull_u32(vget_high_u32(sum), magic), 32), 1);
    return vcombine_u32(lo, hi);
}

inline int32x4_t computeT2_4_neon(uint32x4_t dev, int32x4_t d2, int32x4_t vT,
                                  int32x4_t vDa, int32x4_t vNeg32,
                                  int32x4_t vNegShift, int D) {
    if (D <= 0) {
        return vmaxq_s32(vNeg32, vT);
    }
    const int32x4_t prod = vmulq_s32(vreinterpretq_s32_u32(dev), d2);
    // Negative shift count performs logical right shift on unsigned values.
    const uint32x4_t shifted =
        vshlq_u32(vreinterpretq_u32_s32(prod), vNegShift);
    int32x4_t t2 =
        vshlq_n_s32(vaddq_s32(vreinterpretq_s32_u32(shifted), vDa), 4);
    t2 = vminq_s32(t2, vT);
    return vmaxq_s32(t2, vNeg32);
}

inline uint32x4_t sharpen4_neon(int32x4_t center, int32x4_t avg, int32x4_t t2,
                                int32x4_t vZero, int32x4_t vMax) {
    const int32x4_t diff = vsubq_s32(center, avg);
    const int32x4_t tmp =
        vaddq_s32(vshrq_n_s32(vmulq_s32(diff, t2), 9), center);
    return vreinterpretq_u32_s32(vmaxq_s32(vZero, vminq_s32(vMax, tmp)));
}

inline uint16x8_t load8u_as_u16_neon(const uint8_t *p) {
    return vmovl_u8(vld1_u8(p));
}

} // namespace

int ASharpRow8Neon(const uint8_t *src, uint8_t *dst, ptrdiff_t stride,
                   int xStart, int xEnd, int y8, int T, int D, int B, int B2,
                   int bf, int bits) {
    const uint8_t *rowTop = src - stride;
    const uint8_t *rowBot = src + stride;

    int32_t d2Lut[8];
    buildD2Lut(d2Lut, y8, D, B, B2);
    const int32x4_t vD2Lo = vld1q_s32(d2Lut);
    const int32x4_t vD2Hi = vld1q_s32(d2Lut + 4);

    const int32x4_t vT = vdupq_n_s32(T);
    const int32x4_t vDa = vdupq_n_s32(-32 + (D >> 7));
    const int32x4_t vNeg32 = vdupq_n_s32(-32);
    const int32x4_t vZero = vdupq_n_s32(0);
    const int32x4_t vMax = vdupq_n_s32((1 << bits) - 1);
    const int32x4_t vNegShift = vdupq_n_s32(-(bits + 1));

    const uint16_t kMaskLeft[8] = {0, 0xFFFF, 0xFFFF, 0xFFFF,
                                   0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF};
    const uint16_t kMaskRight[8] = {0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF,
                                    0xFFFF, 0xFFFF, 0xFFFF, 0};
    const uint16x8_t maskLeft = vld1q_u16(kMaskLeft);
    const uint16x8_t maskRight = vld1q_u16(kMaskRight);

    int x = xStart;
    for (; x + 8 <= xEnd; x += 8) {
        const uint16x8_t p00 = load8u_as_u16_neon(rowTop + x - 1);
        const uint16x8_t p01 = load8u_as_u16_neon(rowTop + x);
        const uint16x8_t p02 = load8u_as_u16_neon(rowTop + x + 1);
        const uint16x8_t p10 = load8u_as_u16_neon(src + x - 1);
        const uint16x8_t p11 = load8u_as_u16_neon(src + x);
        const uint16x8_t p12 = load8u_as_u16_neon(src + x + 1);
        const uint16x8_t p20 = load8u_as_u16_neon(rowBot + x - 1);
        const uint16x8_t p21 = load8u_as_u16_neon(rowBot + x);
        const uint16x8_t p22 = load8u_as_u16_neon(rowBot + x + 1);

        uint16x8_t sum = vaddq_u16(vaddq_u16(p00, p01), p02);
        sum = vaddq_u16(sum, vaddq_u16(vaddq_u16(p10, p11), p12));
        sum = vaddq_u16(sum, vaddq_u16(vaddq_u16(p20, p21), p22));

        const uint32x4_t avgLo = div9_u32_neon(vmovl_u16(vget_low_u16(sum)));
        const uint32x4_t avgHi = div9_u32_neon(vmovl_u16(vget_high_u16(sum)));

        uint16x8_t dev = vdupq_n_u16(0);
        if (bf) {
            if (y8 > 0) {
                dev = vmaxq_u16(dev, vandq_u16(maskLeft, vabdq_u16(p00, p11)));
                dev = vmaxq_u16(dev, vabdq_u16(p01, p11));
                dev = vmaxq_u16(dev, vandq_u16(maskRight, vabdq_u16(p02, p11)));
            }
            dev = vmaxq_u16(dev, vandq_u16(maskLeft, vabdq_u16(p10, p11)));
            dev = vmaxq_u16(dev, vandq_u16(maskRight, vabdq_u16(p12, p11)));
            if (y8 < 7) {
                dev = vmaxq_u16(dev, vandq_u16(maskLeft, vabdq_u16(p20, p11)));
                dev = vmaxq_u16(dev, vabdq_u16(p21, p11));
                dev = vmaxq_u16(dev, vandq_u16(maskRight, vabdq_u16(p22, p11)));
            }
        } else {
            dev = vmaxq_u16(dev, vabdq_u16(p00, p11));
            dev = vmaxq_u16(dev, vabdq_u16(p01, p11));
            dev = vmaxq_u16(dev, vabdq_u16(p02, p11));
            dev = vmaxq_u16(dev, vabdq_u16(p10, p11));
            dev = vmaxq_u16(dev, vabdq_u16(p12, p11));
            dev = vmaxq_u16(dev, vabdq_u16(p20, p11));
            dev = vmaxq_u16(dev, vabdq_u16(p21, p11));
            dev = vmaxq_u16(dev, vabdq_u16(p22, p11));
        }

        const uint32x4_t devLo = vmovl_u16(vget_low_u16(dev));
        const uint32x4_t devHi = vmovl_u16(vget_high_u16(dev));
        const int32x4_t cenLo =
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(p11)));
        const int32x4_t cenHi =
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(p11)));

        const int32x4_t t2Lo =
            computeT2_4_neon(devLo, vD2Lo, vT, vDa, vNeg32, vNegShift, D);
        const int32x4_t t2Hi =
            computeT2_4_neon(devHi, vD2Hi, vT, vDa, vNeg32, vNegShift, D);

        const uint32x4_t outLo =
            sharpen4_neon(cenLo, vreinterpretq_s32_u32(avgLo), t2Lo, vZero, vMax);
        const uint32x4_t outHi =
            sharpen4_neon(cenHi, vreinterpretq_s32_u32(avgHi), t2Hi, vZero, vMax);

        const uint16x8_t out16 = vcombine_u16(vqmovn_u32(outLo), vqmovn_u32(outHi));
        vst1_u8(dst + x, vqmovn_u16(out16));
    }
    return x;
}

int ASharpRow16Neon(const uint16_t *src, uint16_t *dst, ptrdiff_t stride,
                    int xStart, int xEnd, int y8, int T, int D, int B, int B2,
                    int bf, int bits) {
    const uint16_t *rowTop = src - stride;
    const uint16_t *rowBot = src + stride;

    int32_t d2Lut[8];
    buildD2Lut(d2Lut, y8, D, B, B2);
    const int32x4_t vD2Lo = vld1q_s32(d2Lut);
    const int32x4_t vD2Hi = vld1q_s32(d2Lut + 4);

    const int32x4_t vT = vdupq_n_s32(T);
    const int32x4_t vDa = vdupq_n_s32(-32 + (D >> 7));
    const int32x4_t vNeg32 = vdupq_n_s32(-32);
    const int32x4_t vZero = vdupq_n_s32(0);
    const int32x4_t vMax = vdupq_n_s32((1 << bits) - 1);
    const int32x4_t vNegShift = vdupq_n_s32(-(bits + 1));

    const uint16_t kMaskLeft[8] = {0, 0xFFFF, 0xFFFF, 0xFFFF,
                                   0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF};
    const uint16_t kMaskRight[8] = {0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF,
                                    0xFFFF, 0xFFFF, 0xFFFF, 0};
    const uint16x8_t maskLeft = vld1q_u16(kMaskLeft);
    const uint16x8_t maskRight = vld1q_u16(kMaskRight);

    int x = xStart;
    for (; x + 8 <= xEnd; x += 8) {
        const uint16x8_t p00 = vld1q_u16(rowTop + x - 1);
        const uint16x8_t p01 = vld1q_u16(rowTop + x);
        const uint16x8_t p02 = vld1q_u16(rowTop + x + 1);
        const uint16x8_t p10 = vld1q_u16(src + x - 1);
        const uint16x8_t p11 = vld1q_u16(src + x);
        const uint16x8_t p12 = vld1q_u16(src + x + 1);
        const uint16x8_t p20 = vld1q_u16(rowBot + x - 1);
        const uint16x8_t p21 = vld1q_u16(rowBot + x);
        const uint16x8_t p22 = vld1q_u16(rowBot + x + 1);

        uint32x4_t sumLo = vaddl_u16(vget_low_u16(p00), vget_low_u16(p01));
        sumLo = vaddw_u16(sumLo, vget_low_u16(p02));
        sumLo = vaddw_u16(sumLo, vget_low_u16(p10));
        sumLo = vaddw_u16(sumLo, vget_low_u16(p11));
        sumLo = vaddw_u16(sumLo, vget_low_u16(p12));
        sumLo = vaddw_u16(sumLo, vget_low_u16(p20));
        sumLo = vaddw_u16(sumLo, vget_low_u16(p21));
        sumLo = vaddw_u16(sumLo, vget_low_u16(p22));

        uint32x4_t sumHi = vaddl_u16(vget_high_u16(p00), vget_high_u16(p01));
        sumHi = vaddw_u16(sumHi, vget_high_u16(p02));
        sumHi = vaddw_u16(sumHi, vget_high_u16(p10));
        sumHi = vaddw_u16(sumHi, vget_high_u16(p11));
        sumHi = vaddw_u16(sumHi, vget_high_u16(p12));
        sumHi = vaddw_u16(sumHi, vget_high_u16(p20));
        sumHi = vaddw_u16(sumHi, vget_high_u16(p21));
        sumHi = vaddw_u16(sumHi, vget_high_u16(p22));

        const uint32x4_t avgLo = div9_u32_neon(sumLo);
        const uint32x4_t avgHi = div9_u32_neon(sumHi);

        uint16x8_t dev = vdupq_n_u16(0);
        if (bf) {
            if (y8 > 0) {
                dev = vmaxq_u16(dev, vandq_u16(maskLeft, vabdq_u16(p00, p11)));
                dev = vmaxq_u16(dev, vabdq_u16(p01, p11));
                dev = vmaxq_u16(dev, vandq_u16(maskRight, vabdq_u16(p02, p11)));
            }
            dev = vmaxq_u16(dev, vandq_u16(maskLeft, vabdq_u16(p10, p11)));
            dev = vmaxq_u16(dev, vandq_u16(maskRight, vabdq_u16(p12, p11)));
            if (y8 < 7) {
                dev = vmaxq_u16(dev, vandq_u16(maskLeft, vabdq_u16(p20, p11)));
                dev = vmaxq_u16(dev, vabdq_u16(p21, p11));
                dev = vmaxq_u16(dev, vandq_u16(maskRight, vabdq_u16(p22, p11)));
            }
        } else {
            dev = vmaxq_u16(dev, vabdq_u16(p00, p11));
            dev = vmaxq_u16(dev, vabdq_u16(p01, p11));
            dev = vmaxq_u16(dev, vabdq_u16(p02, p11));
            dev = vmaxq_u16(dev, vabdq_u16(p10, p11));
            dev = vmaxq_u16(dev, vabdq_u16(p12, p11));
            dev = vmaxq_u16(dev, vabdq_u16(p20, p11));
            dev = vmaxq_u16(dev, vabdq_u16(p21, p11));
            dev = vmaxq_u16(dev, vabdq_u16(p22, p11));
        }

        const uint32x4_t devLo = vmovl_u16(vget_low_u16(dev));
        const uint32x4_t devHi = vmovl_u16(vget_high_u16(dev));
        const int32x4_t cenLo =
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(p11)));
        const int32x4_t cenHi =
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(p11)));

        const int32x4_t t2Lo =
            computeT2_4_neon(devLo, vD2Lo, vT, vDa, vNeg32, vNegShift, D);
        const int32x4_t t2Hi =
            computeT2_4_neon(devHi, vD2Hi, vT, vDa, vNeg32, vNegShift, D);

        const uint32x4_t outLo =
            sharpen4_neon(cenLo, vreinterpretq_s32_u32(avgLo), t2Lo, vZero, vMax);
        const uint32x4_t outHi =
            sharpen4_neon(cenHi, vreinterpretq_s32_u32(avgHi), t2Hi, vZero, vMax);

        vst1q_u16(dst + x, vcombine_u16(vqmovn_u32(outLo), vqmovn_u32(outHi)));
    }
    return x;
}

#endif
