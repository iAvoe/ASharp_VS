// ASharp - SIMD row kernels (x86-64/x86: AVX2, SSE2; AArch64: NEON)
//
// Each kernel reproduces the scalar reference loops bit for bit using exact
// integer arithmetic, so the scalar fallback and every SIMD level produce
// identical output. A kernel processes whole 8-pixel-aligned groups inside
// [xStart, xEnd) and returns the next x coordinate to process; the caller
// finishes the leading [1, xStart) and trailing [done, xEnd) pixels with the
// scalar reference (a null pointer means "scalar only").
//
// This header is included by translation units compiled with a fixed ISA
// (-mavx2, -msse2, /arch:AVX2, ...). It must stay free of inline functions and
// C++ library headers: the linker would otherwise be free to keep the
// wide-encoded copy of such a function for the whole binary.

#ifndef ASHARP_SIMD_H
#define ASHARP_SIMD_H

#include <stddef.h>
#include <stdint.h>

// Row kernels: src and dst point to the start of the current row (y in
// [1, height - 2]), stride is in samples (bytes for 8-bit, uint16_t elements
// for 16-bit). The caller guarantees xStart >= 8, (xStart % 8) == 0, and
// xEnd <= width - 1. Returns the next x coordinate (xStart <= ret <= xEnd).
typedef int (*ASharpRow8Fn)(const uint8_t *src, uint8_t *dst,
                            ptrdiff_t stride, int xStart, int xEnd, int y8,
                            int T, int D, int B, int B2, int bf, int bits);
typedef int (*ASharpRow16Fn)(const uint16_t *src, uint16_t *dst,
                             ptrdiff_t stride, int xStart, int xEnd, int y8,
                             int T, int D, int B, int B2, int bf, int bits);

// Scalar reference implementations, used directly on CPUs without SIMD and
// for the leading/trailing pixels of every SIMD row.
void ASharpRow8Scalar(const uint8_t *src, uint8_t *dst, ptrdiff_t stride,
                      int xStart, int xEnd, int y8, int T, int D, int B, int B2,
                      int bf, int bits);
void ASharpRow16Scalar(const uint16_t *src, uint16_t *dst, ptrdiff_t stride,
                       int xStart, int xEnd, int y8, int T, int D, int B,
                       int B2, int bf, int bits);

struct ASharpKernels {
    const char *name;
    ASharpRow8Fn row8;   // may be null: scalar only
    ASharpRow16Fn row16; // may be null: scalar only
};

// Kernels for the best level the CPU supports.
const ASharpKernels *ASharpSelectKernels();

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
int ASharpRow8Sse2(const uint8_t *src, uint8_t *dst, ptrdiff_t stride,
                   int xStart, int xEnd, int y8, int T, int D, int B, int B2,
                   int bf, int bits);
int ASharpRow16Sse2(const uint16_t *src, uint16_t *dst, ptrdiff_t stride,
                    int xStart, int xEnd, int y8, int T, int D, int B, int B2,
                    int bf, int bits);

int ASharpRow8Avx2(const uint8_t *src, uint8_t *dst, ptrdiff_t stride,
                   int xStart, int xEnd, int y8, int T, int D, int B, int B2,
                   int bf, int bits);
int ASharpRow16Avx2(const uint16_t *src, uint16_t *dst, ptrdiff_t stride,
                    int xStart, int xEnd, int y8, int T, int D, int B, int B2,
                    int bf, int bits);
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
int ASharpRow8Neon(const uint8_t *src, uint8_t *dst, ptrdiff_t stride,
                   int xStart, int xEnd, int y8, int T, int D, int B, int B2,
                   int bf, int bits);
int ASharpRow16Neon(const uint16_t *src, uint16_t *dst, ptrdiff_t stride,
                    int xStart, int xEnd, int y8, int T, int D, int B, int B2,
                    int bf, int bits);
#endif

#endif // ASHARP_SIMD_H
