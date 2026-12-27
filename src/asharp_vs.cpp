// ASharp - VapourSynth API 4 front end (VapourSynthPluginInit2).
//
// Adaptive sharpening filter ported from Marc Fauconneau's AviSynth ASharp 0.95
// and the legacy VapourSynth v3 plugin to VapourSynth API 4: map* property
// access, createVideoFilter with explicit dependencies, VSVideoFormat by value.
// Only the luma plane (plane 0) is processed; chroma planes are shared from the
// source frame. Row work is dispatched through the SIMD kernels selected at
// runtime (see asharp_simd.h); every level is bit-for-bit identical to the
// scalar reference.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>

#include <VSHelper4.h>
#include <VapourSynth4.h>

#include "asharp_simd.h"

namespace {

template <typename PixelType>
inline void processPlane(const uint8_t *srcBytes, ptrdiff_t srcStrideBytes,
                         uint8_t *dstBytes, ptrdiff_t dstStrideBytes,
                         int width, int height, int T, int D, int B, int B2,
                         int bf, int bits, const ASharpKernels &k) noexcept {
    if (width < 3 || height < 3) {
        vsh::bitblt(dstBytes, dstStrideBytes, srcBytes, srcStrideBytes,
                    static_cast<size_t>(width) * sizeof(PixelType), height);
        return;
    }

    const ptrdiff_t srcStride =
        srcStrideBytes / static_cast<ptrdiff_t>(sizeof(PixelType));
    const ptrdiff_t dstStride =
        dstStrideBytes / static_cast<ptrdiff_t>(sizeof(PixelType));

    const auto *src = reinterpret_cast<const PixelType *>(srcBytes);
    auto *dst = reinterpret_cast<PixelType *>(dstBytes);

    // Top border row
    std::memcpy(dst, src, static_cast<size_t>(width) * sizeof(PixelType));
    src += srcStride;
    dst += dstStride;

    const int xEnd = width - 1;
    // Align SIMD start to a multiple of 8 so x % 8 masks are constant per row.
    const int xSimdStart = (xEnd > 8) ? 8 : xEnd;

    for (int y = 1; y < height - 1; ++y) {
        const int y8 = y & 7;
        dst[0] = src[0];

        if constexpr (sizeof(PixelType) == 1) {
            if (xSimdStart > 1) {
                ASharpRow8Scalar(src, dst, srcStride, 1, xSimdStart, y8, T, D,
                                 B, B2, bf, bits);
            }
            int done = xSimdStart;
            if (k.row8 && xSimdStart < xEnd) {
                done = k.row8(src, dst, srcStride, xSimdStart, xEnd, y8, T, D,
                              B, B2, bf, bits);
            }
            if (done < xEnd) {
                ASharpRow8Scalar(src, dst, srcStride, done, xEnd, y8, T, D, B,
                                 B2, bf, bits);
            }
        } else {
            if (xSimdStart > 1) {
                ASharpRow16Scalar(src, dst, srcStride, 1, xSimdStart, y8, T, D,
                                  B, B2, bf, bits);
            }
            int done = xSimdStart;
            if (k.row16 && xSimdStart < xEnd) {
                done = k.row16(src, dst, srcStride, xSimdStart, xEnd, y8, T, D,
                               B, B2, bf, bits);
            }
            if (done < xEnd) {
                ASharpRow16Scalar(src, dst, srcStride, done, xEnd, y8, T, D, B,
                                  B2, bf, bits);
            }
        }

        dst[width - 1] = src[width - 1];
        src += srcStride;
        dst += dstStride;
    }

    // Bottom border row
    std::memcpy(dst, src, static_cast<size_t>(width) * sizeof(PixelType));
}

// ---------------------------------------------------------------------------
// RAII helper for VSNode
// ---------------------------------------------------------------------------

struct VSNodeDeleter {
    const VSAPI *vsapi;
    void operator()(VSNode *n) const noexcept {
        if (n && vsapi) vsapi->freeNode(n);
    }
};
using VSNodePtr = std::unique_ptr<VSNode, VSNodeDeleter>;

// ---------------------------------------------------------------------------
// ASharp filter
// ---------------------------------------------------------------------------

struct ASharpData {
    VSNode *clip = nullptr;
    const VSVideoInfo *vi = nullptr; // borrowed; owned by clip
    const VSAPI *vsapi = nullptr;
    const ASharpKernels *k = nullptr;

    int t = 0;
    int d = 0;
    int b = 0;
    int b2 = 0;
    int bf = 0;

    ~ASharpData() {
        if (clip && vsapi) vsapi->freeNode(clip);
    }
};

const VSFrame *VS_CC asharpGetFrame(int n, int activationReason,
                                    void *instanceData, void **,
                                    VSFrameContext *frameCtx, VSCore *core,
                                    const VSAPI *vsapi) {
    const auto *d = static_cast<const ASharpData *>(instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->clip, frameCtx);
        return nullptr;
    }
    if (activationReason != arAllFramesReady) return nullptr;

    const VSFrame *src = vsapi->getFrameFilter(n, d->clip, frameCtx);
    if (!src) return nullptr;

    const VSVideoFormat *format = vsapi->getVideoFrameFormat(src);
    const int width = vsapi->getFrameWidth(src, 0);
    const int height = vsapi->getFrameHeight(src, 0);

    VSFrame *dst = nullptr;
    if (format->numPlanes == 1) {
        dst = vsapi->newVideoFrame(format, width, height, src, core);
    } else {
        const VSFrame *planeSrc[3] = {nullptr, src, src};
        const int planes[3] = {0, 1, 2};
        dst = vsapi->newVideoFrame2(format, width, height, planeSrc, planes,
                                    src, core);
    }

    const uint8_t *srcp = vsapi->getReadPtr(src, 0);
    uint8_t *dstp = vsapi->getWritePtr(dst, 0);
    const ptrdiff_t srcStride = vsapi->getStride(src, 0);
    const ptrdiff_t dstStride = vsapi->getStride(dst, 0);

    if (format->bytesPerSample == 1) {
        processPlane<uint8_t>(srcp, srcStride, dstp, dstStride, width, height,
                              d->t, d->d, d->b, d->b2, d->bf,
                              format->bitsPerSample, *d->k);
    } else {
        processPlane<uint16_t>(srcp, srcStride, dstp, dstStride, width, height,
                               d->t, d->d, d->b, d->b2, d->bf,
                               format->bitsPerSample, *d->k);
    }

    vsapi->freeFrame(src);
    return dst;
}

void VS_CC asharpFree(void *instanceData, VSCore *, const VSAPI *) {
    delete static_cast<ASharpData *>(instanceData);
}

void VS_CC asharpCreate(const VSMap *in, VSMap *out, void *, VSCore *core,
                        const VSAPI *vsapi) {
    int err = 0;

    double t = vsapi->mapGetFloat(in, "t", 0, &err);
    if (err) t = 2.0;

    double dd = vsapi->mapGetFloat(in, "d", 0, &err);
    if (err) dd = 4.0;

    double b = vsapi->mapGetFloat(in, "b", 0, &err);
    if (err) b = -1.0;

    const int64_t hqbf = vsapi->mapGetInt(in, "hqbf", 0, &err);
    const int bf = err ? 0 : (hqbf != 0 ? 1 : 0);

    VSNodePtr clip(vsapi->mapGetNode(in, "clip", 0, &err), {vsapi});
    if (err || !clip) {
        vsapi->mapSetError(out, "ASharp: clip is required.");
        return;
    }

    const VSVideoInfo *vi = vsapi->getVideoInfo(clip.get());
    if (!vsh::isConstantVideoFormat(vi)) {
        vsapi->mapSetError(
            out, "ASharp: clips with variable format are not supported.");
        return;
    }

    const VSVideoFormat *fi = &vi->format;
    if (fi->colorFamily == cfRGB) {
        vsapi->mapSetError(out, "ASharp: RGB clips are not supported.");
        return;
    }

    if (fi->sampleType != stInteger || fi->bitsPerSample < 8 ||
        fi->bitsPerSample > 16 ||
        (fi->bytesPerSample != 1 && fi->bytesPerSample != 2)) {
        vsapi->mapSetError(
            out, "ASharp: only 8..16 bit integer formats are supported.");
        return;
    }

    auto data = std::make_unique<ASharpData>();
    data->vi = vi;
    data->vsapi = vsapi;
    data->k = ASharpSelectKernels();
    data->bf = bf;

    data->t = static_cast<int>(t * (4 << 7));
    data->d = static_cast<int>(dd * (4 << 7));
    data->b = static_cast<int>(256 - b * 64);
    data->b2 = static_cast<int>(256 - b * 48);

    data->t = std::max(-(4 << 7), std::min(data->t, 32 * (4 << 7)));
    data->d = std::max(0, std::min(data->d, 16 * (4 << 7)));
    data->b = std::max(0, std::min(data->b, 256));
    data->b2 = std::max(0, std::min(data->b2, 256));

    data->clip = clip.release();
    ASharpData *raw = data.release();
    VSFilterDependency deps[] = {{raw->clip, rpStrictSpatial}};
    vsapi->createVideoFilter(out, "ASharp", raw->vi, asharpGetFrame, asharpFree,
                             fmParallel, deps, 1, raw, core);
}

} // namespace

// ---------------------------------------------------------------------------
// Plugin entry point (API 4)
// ---------------------------------------------------------------------------

VS_EXTERNAL_API(void)
VapourSynthPluginInit2(VSPlugin *plugin, const VSPLUGINAPI *vspapi) {
    vspapi->configPlugin("com.nodame.asharp", "asharp",
                         "Adaptive sharpening filter", VS_MAKE_VERSION(2, 1),
                         VAPOURSYNTH_API_VERSION, 0, plugin);
    vspapi->registerFunction(
        "ASharp",
        "clip:vnode;t:float:opt;d:float:opt;b:float:opt;hqbf:int:opt;",
        "clip:vnode;", asharpCreate, nullptr, plugin);
}
