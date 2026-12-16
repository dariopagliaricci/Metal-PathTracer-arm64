#pragma once

#include "MetalShaderTypes.h"

#include <cstdint>

namespace PathTracer {

// Decimal by design. Leave 1.77 GB below the guards' 24 GiB for later allocations.
inline constexpr uint64_t kRenderMemoryCapBytes = 24'000'000'000ull;

// Both capacities have passed the 32-bit queue index checks. Use 64-bit byte counts
// throughout, including for the two ray buffers and partial cache training groups.
struct WavefrontQueueSizes {
    uint64_t activeBytes;
    uint64_t hitBytes;
    uint64_t shadowBytes;
    uint64_t shadowIndexBytes;
    uint64_t pathStateBytes;
    uint64_t resolvedSurfaceBytes;
    uint64_t cacheWorkBytes;
    uint64_t cacheTrainRecordBytes;
    uint64_t counterBytes = sizeof(PathTracerShaderTypes::QueueCounters);
    uint64_t indirectDispatchArgsBytes = 3u * sizeof(uint32_t);

    constexpr uint64_t totalBytes() const {
        return 2u * activeBytes + hitBytes + shadowBytes + shadowIndexBytes + pathStateBytes +
               resolvedSurfaceBytes + cacheWorkBytes + cacheTrainRecordBytes + counterBytes +
               indirectDispatchArgsBytes;
    }

    constexpr bool fits(uint64_t inUseBytes) const {
        return inUseBytes <= kRenderMemoryCapBytes && totalBytes() <= kRenderMemoryCapBytes - inUseBytes;
    }
};

constexpr WavefrontQueueSizes WavefrontQueueSizesFor(uint32_t capacity,
                                                     uint32_t shadowCapacity,
                                                     bool cacheQueuesEnabled,
                                                     bool resolvedSurfacesEnabled) {
    using namespace PathTracerShaderTypes;
    const uint64_t paths = capacity;
    const uint64_t shadows = shadowCapacity;
    // One pixel in each group trains, including the last, possibly incomplete group.
    const uint64_t groups = (paths + kRadianceCacheTrainingPathStride - 1u) / kRadianceCacheTrainingPathStride;
    return {
        paths * sizeof(WavefrontRay),
        paths * sizeof(WavefrontHitRecord),
        shadows * sizeof(ShadowRay),
        shadows * sizeof(uint32_t),
        paths * sizeof(PathState),
        resolvedSurfacesEnabled ? paths * sizeof(WavefrontResolvedSurface) : 0u,
        cacheQueuesEnabled ? paths * sizeof(RadianceCacheWorkItem) : 0u,
        cacheQueuesEnabled ? groups * kRadianceCacheTrainRecordCount * sizeof(RadianceCacheTrainRecord) : 0u,
    };
}

}  // namespace PathTracer
