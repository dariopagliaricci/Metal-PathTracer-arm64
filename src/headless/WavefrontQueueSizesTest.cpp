#include "renderer/WavefrontQueueSizes.h"

using namespace PathTracer;
using namespace PathTracerShaderTypes;

int main() {
    // No device or large allocations needed for the headless and window limits.
    constexpr uint64_t fixed = sizeof(QueueCounters) + 3u * sizeof(uint32_t);
    constexpr uint32_t large = 6144u * 3456u;
    constexpr auto headless = WavefrontQueueSizesFor(large, large * kWavefrontShadowCapacityMultiplier, false, false);
    static_assert(headless.totalBytes() == 29'217'521'664ull + fixed);
    static_assert(!headless.fits(0));

    constexpr uint32_t pixels = 4096u * 4096u;
    constexpr auto window = WavefrontQueueSizesFor(pixels, pixels * kWavefrontShadowCapacityMultiplier, false, false);
    static_assert(window.totalBytes() == 23'085'449'216ull + fixed);
    constexpr uint64_t remaining = kRenderMemoryCapBytes - window.totalBytes();
    static_assert(window.fits(remaining));
    static_assert(!window.fits(remaining + 1u));
    static_assert(!window.fits(UINT64_MAX));

    // Extra exact-NEE lights, indirect shade and cache training across a group boundary.
    constexpr auto extra = WavefrontQueueSizesFor(9, 9 * 7, true, true);
    static_assert(extra.totalBytes() == fixed + 9u * (1376u + 3u * (sizeof(ShadowRay) + sizeof(uint32_t)) +
                  sizeof(WavefrontResolvedSurface) + sizeof(RadianceCacheWorkItem)) +
                  2u * kRadianceCacheTrainRecordCount * sizeof(RadianceCacheTrainRecord));
    constexpr auto manyLights = WavefrontQueueSizesFor(921600, 921600 * (4 + kMaxRectangles), false, false);
    static_assert(manyLights.fits(0));
    static_assert(!manyLights.fits(4'000'000'000ull));
}
