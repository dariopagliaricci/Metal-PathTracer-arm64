#import "renderer/SceneAccel.h"
#include "renderer/LoadMemoryLog.h"

#import <AppKit/AppKit.h>
#import <CoreFoundation/CoreFoundation.h>
#import <Metal/Metal.h>

#import "renderer/BvhBuilder.h"
#import "renderer/LoadEventPump.h"

#define TINYBVH_IMPLEMENTATION
#include "renderer/TinyBvh.h"
#include "renderer/SoftwareBlasPacking.h"

#include <algorithm>
#include <atomic>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace PathTracer {

namespace {

std::mutex& SoftwareBvhStateMutex() {
    static std::mutex mutex;
    return mutex;
}

SoftwareBvhReport& SoftwareBvhLastReport() {
    static SoftwareBvhReport report;
    return report;
}

std::atomic<int>& SoftwareBvhValidationOverride() {
    static std::atomic<int> value{-1};  // -1: not set; then 0 or 1
    return value;
}

void StoreSoftwareBvhReport(const SoftwareBvhReport& report) {
    std::lock_guard<std::mutex> lock(SoftwareBvhStateMutex());
    SoftwareBvhLastReport() = report;
}

}  // namespace

void SetSoftwareBvhValidation(bool enabled) {
    SoftwareBvhValidationOverride().store(enabled ? 1 : 0);
}

bool SoftwareBvhValidationEnabled() {
    const int forced = SoftwareBvhValidationOverride().load();
    if (forced >= 0) {
        return forced == 1;
    }
    if (const char* env = std::getenv("PT_VALIDATE_SOFTWARE_BVH")) {
        return env[0] == '1';
    }
#ifndef NDEBUG
    return true;
#else
    return false;
#endif
}

SoftwareBvhReport LastSoftwareBvhReport() {
    std::lock_guard<std::mutex> lock(SoftwareBvhStateMutex());
    return SoftwareBvhLastReport();
}

const char* SoftwareBvhBuildQualityName(SoftwareBvhBuildQuality quality) {
    switch (quality) {
        case SoftwareBvhBuildQuality::Hq:
            return "hq";
        case SoftwareBvhBuildQuality::HqOptimized:
            return "hq_optimized";
        case SoftwareBvhBuildQuality::Standard:
        default:
            return "standard";
    }
}

bool ParseSoftwareBvhBuildQuality(const std::string& text, SoftwareBvhBuildQuality& outQuality) {
    if (text == "standard") {
        outQuality = SoftwareBvhBuildQuality::Standard;
    } else if (text == "hq") {
        outQuality = SoftwareBvhBuildQuality::Hq;
    } else if (text == "hq_optimized") {
        outQuality = SoftwareBvhBuildQuality::HqOptimized;
    } else {
        return false;
    }
    return true;
}

namespace {

std::atomic<int>& SoftwareBvhBuildQualityOverride() {
    static std::atomic<int> value{-1};  // -1: not set; then a SoftwareBvhBuildQuality
    return value;
}

// hq_optimized since Dario chose it for after the v4.2.0 release. #209 measured it at 0.934-0.994 of standard's SWRT
// time per sample (5 scenes, both executors), with frame means 1.000000 and no leaf-depth fallback; its BLAS builds
// take 2.3-3.2x as long as standard's.
constexpr SoftwareBvhBuildQuality kDefaultSoftwareBvhBuildQuality = SoftwareBvhBuildQuality::HqOptimized;

bool EnvSoftwareBvhBuildQuality(SoftwareBvhBuildQuality& outQuality) {
    const char* env = std::getenv("PT_SOFTWARE_BVH_QUALITY");
    if (!env) {
        return false;
    }
    if (ParseSoftwareBvhBuildQuality(env, outQuality)) {
        return true;
    }
    static std::once_flag warned;
    std::call_once(warned, [env]() {
        NSLog(@"[SoftwareBVH] warning: PT_SOFTWARE_BVH_QUALITY=%s is not standard, hq or hq_optimized; using the "
              @"default (%s)",
              env, SoftwareBvhBuildQualityName(kDefaultSoftwareBvhBuildQuality));
    });
    return false;
}

}  // namespace

void SetSoftwareBvhBuildQuality(SoftwareBvhBuildQuality quality) {
    SoftwareBvhBuildQualityOverride().store(static_cast<int>(quality));
}

SoftwareBvhBuildQuality SoftwareBvhBuildQualitySetting() {
    const int forced = SoftwareBvhBuildQualityOverride().load();
    if (forced >= 0) {
        return static_cast<SoftwareBvhBuildQuality>(forced);
    }
    SoftwareBvhBuildQuality quality = kDefaultSoftwareBvhBuildQuality;
    if (EnvSoftwareBvhBuildQuality(quality)) {
        return quality;
    }
    return kDefaultSoftwareBvhBuildQuality;
}

bool SoftwareBvhBuildQualityRequested() {
    SoftwareBvhBuildQuality quality = kDefaultSoftwareBvhBuildQuality;
    return SoftwareBvhBuildQualityOverride().load() >= 0 || EnvSoftwareBvhBuildQuality(quality);
}

namespace {

constexpr NSUInteger kIncrementalBlasBatchSize = 1u;

// Software BLAS builds run in parallel in chunks of at most this many BLAS and this many triangles, or one larger mesh
// alone, which bounds the trees held at once (rebuild() and estimateBuildStats()).
constexpr size_t kParallelBlasBuilds = 8u;
constexpr uint64_t kParallelBlasChunkTriangles = 3u * 1024u * 1024u;

// Builds one software BLAS at the given build quality. Both build sites (rebuild and estimateBuildStats) call this
// through BuildSoftwareBlasForMesh, so the estimate counts the tree that is built.
// - standard: TinyBVH 1.9.2's Build() runs the Bonsai builder on Apple Silicon, which gives other trees than 1.6.7.
//   With useSIMDifavailable off it runs the scalar reference binned SAH builder, the algorithm of 1.6.7's Build(), so
//   the trees keep 1.6.7's splits. One difference remains: 1.9.2 does not split a node whose bounds have zero surface
//   area (only degenerate triangles, which no ray hits), so such leaves can be larger.
// - hq: BuildHQ(), which on Apple Silicon is the Bonsai builder with spatial splits (not the binned SBVH). One
//   triangle can then sit in several leaves, so idxCount can exceed the triangle count.
// - hq_optimized: hq followed by Optimize() (settings.postOptimize), which reinserts subtrees to lower the SAH cost.
// hq and hq_optimized trees always get the leaf-depth check against the traversal stack, also in Release with
// validation off; a BLAS whose hq tree is too deep is rebuilt at standard (BuildSoftwareBlasTree), and rebuild()
// logs it by mesh and reports it in the software_bvh metadata.
const char* SoftwareBlasBuilderName(SoftwareBvhBuildQuality quality) {
    switch (quality) {
        case SoftwareBvhBuildQuality::Hq:
            return "bonsai_hq";
        case SoftwareBvhBuildQuality::HqOptimized:
            return "bonsai_hq+optimize";
        case SoftwareBvhBuildQuality::Standard:
        default:
            return "reference";
    }
}

SoftwareBlasBuild buildSoftwareBlas(tinybvh::BVH& blas, const tinybvh::bvhvec4* vertices, uint32_t triangleCount,
                                    SoftwareBvhBuildQuality quality) {
    const bool hq = quality == SoftwareBvhBuildQuality::Hq || quality == SoftwareBvhBuildQuality::HqOptimized;
    const bool optimize = quality == SoftwareBvhBuildQuality::HqOptimized;
    return BuildSoftwareBlasTree(blas, vertices, triangleCount, hq, optimize, kSoftwareBvhTraversalStackSize);
}

// Shared signal struct captured by GPU completion handlers.
// Using shared_ptr ensures the struct stays alive even if MetalRtAccel is
// destroyed while a BLAS/TLAS command buffer is still in-flight on the GPU.
struct PendingBuildSignals {
    std::atomic<bool> batchFinished{false};
    std::atomic<bool> batchSucceeded{false};
    std::atomic<bool> tlasFinished{false};
    std::atomic<bool> tlasSucceeded{false};
};

struct MeshGeometryKey {
    const void* vertexBuffer = nullptr;
    const void* indexBuffer = nullptr;
    uint32_t vertexStride = 0u;
    uint32_t vertexCount = 0u;
    uint32_t indexCount = 0u;

    bool operator==(const MeshGeometryKey& other) const noexcept {
        return vertexBuffer == other.vertexBuffer &&
               indexBuffer == other.indexBuffer &&
               vertexStride == other.vertexStride &&
               vertexCount == other.vertexCount &&
               indexCount == other.indexCount;
    }
};

struct MeshGeometryKeyHasher {
    size_t operator()(const MeshGeometryKey& key) const noexcept {
        const size_t h0 = std::hash<const void*>{}(key.vertexBuffer);
        const size_t h1 = std::hash<const void*>{}(key.indexBuffer);
        const size_t h2 = std::hash<uint32_t>{}(key.vertexStride);
        const size_t h3 = std::hash<uint32_t>{}(key.vertexCount);
        const size_t h4 = std::hash<uint32_t>{}(key.indexCount);
        return h0 ^ (h1 << 1u) ^ (h2 << 2u) ^ (h3 << 3u) ^ (h4 << 4u);
    }
};

MeshGeometryKey GeometryKeyOf(const SceneAccelMeshInput& mesh) {
    return MeshGeometryKey{
        .vertexBuffer = (__bridge const void*)mesh.vertexBuffer,
        .indexBuffer = (__bridge const void*)mesh.indexBuffer,
        .vertexStride = mesh.vertexStride,
        .vertexCount = mesh.vertexCount,
        .indexCount = mesh.indexCount,
    };
}

// One software BLAS: copies of TinyBVH's nodes and primitive order (or only their counts), and the mesh's
// object-space bounds. SoftwareBvhAccel::rebuild() packs it; estimateBuildStats() counts it and can keep it for the
// rebuild() that follows. The copies are mapped whatever their size, so each one leaves the footprint when the build
// has packed it. From malloc, the kept trees of a scene with many small meshes stayed in the footprint after the
// build freed them (Emerald: 0.31 GiB more than building them again).
struct BuiltSoftwareBlas {
    MappedBlockVector<tinybvh::BVH::BVHNode> nodes;
    MappedBlockVector<uint32_t> primIdx;
    uint32_t usedNodeCount = 0u;
    uint32_t primIndexCount = 0u;  // TinyBVH's idxCount; spatial splits make it larger than the triangle count
    simd::float3 localMin{};
    simd::float3 localMax{};
    SoftwareBlasBuild build;  // hq requests: measured leaf depth, and whether it fell back to standard
};

// Builds the BLAS of one mesh from its object-space vertices. rebuild() and estimateBuildStats() both call this, so
// the estimate counts, and can keep, the tree the build packs. With copyTree false only the counts and bounds are kept.
void BuildSoftwareBlasForMesh(const SceneAccelMeshInput& mesh, SoftwareBvhBuildQuality quality, bool copyTree,
                              BuiltSoftwareBlas& out) {
    // The stack settings of TinyBVH's build pool (external/tinybvh/PATCHES.md, patch 1), said once per process.
    static std::once_flag poolLogged;
    std::call_once(poolLogged, []() {
        uint32_t workers = 0;
        size_t workerStack = 0, reserve = 0;
        uint64_t waitsWithoutHelp = 0;
        tinybvh::tinybvh_builtin_pool_info(workers, workerStack, reserve, waitsWithoutHelp);
        NSLog(@"[SoftwareBVH] TinyBVH build pool: %u workers, worker stack %zu KB%s; a waiting thread runs other "
              @"build jobs only with %zu KB of stack left",
              workers, workerStack >> 10, workerStack ? "" : " (system default)", reserve >> 10);
    });
    const uint32_t triCount = mesh.indexCount / 3u;
    const uint8_t* vbase = reinterpret_cast<const uint8_t*>([mesh.vertexBuffer contents]);
    const uint32_t* indices = reinterpret_cast<const uint32_t*>([mesh.indexBuffer contents]);
    // tinyBVH expects bvhvec4 format: 3 vertices per triangle, each as (x,y,z,w)
    LargeBlockVector<tinybvh::bvhvec4> blasVerts;
    blasVerts.reserve(triCount * 3u);
    simd::float3 localMin{std::numeric_limits<float>::max(),
                          std::numeric_limits<float>::max(),
                          std::numeric_limits<float>::max()};
    simd::float3 localMax{-std::numeric_limits<float>::max(),
                          -std::numeric_limits<float>::max(),
                          -std::numeric_limits<float>::max()};

    for (uint32_t t = 0; t < triCount; ++t) {
        const uint32_t i0 = indices[t * 3u + 0u];
        const uint32_t i1 = indices[t * 3u + 1u];
        const uint32_t i2 = indices[t * 3u + 2u];
        if (i0 >= mesh.vertexCount || i1 >= mesh.vertexCount || i2 >= mesh.vertexCount) {
            // Invalid triangle - add degenerate
            blasVerts.push_back(tinybvh::bvhvec4(0, 0, 0, 0));
            blasVerts.push_back(tinybvh::bvhvec4(0, 0, 0, 0));
            blasVerts.push_back(tinybvh::bvhvec4(0, 0, 0, 0));
            continue;
        }
        const float* p0 = reinterpret_cast<const float*>(vbase + static_cast<size_t>(i0) * mesh.vertexStride);
        const float* p1 = reinterpret_cast<const float*>(vbase + static_cast<size_t>(i1) * mesh.vertexStride);
        const float* p2 = reinterpret_cast<const float*>(vbase + static_cast<size_t>(i2) * mesh.vertexStride);

        // Keep in local/object space
        simd::float3 v0{p0[0], p0[1], p0[2]};
        simd::float3 v1{p1[0], p1[1], p1[2]};
        simd::float3 v2{p2[0], p2[1], p2[2]};

        blasVerts.push_back(tinybvh::bvhvec4(v0.x, v0.y, v0.z, 0.0f));
        blasVerts.push_back(tinybvh::bvhvec4(v1.x, v1.y, v1.z, 0.0f));
        blasVerts.push_back(tinybvh::bvhvec4(v2.x, v2.y, v2.z, 0.0f));

        // Track local-space AABB
        localMin = simd::min(localMin, simd::min(v0, simd::min(v1, v2)));
        localMax = simd::max(localMax, simd::max(v0, simd::max(v1, v2)));
    }

    tinybvh::BVH blas;
    out.build = buildSoftwareBlas(blas, blasVerts.data(), triCount, quality);
    out.usedNodeCount = blas.usedNodes;
    out.primIndexCount = blas.idxCount;
    if (copyTree) {
        out.nodes.assign(blas.bvhNode, blas.bvhNode + blas.usedNodes);
        out.primIdx.assign(blas.primIdx, blas.primIdx + blas.idxCount);
    }
    out.localMin = localMin;
    out.localMax = localMax;
}

// The trees one estimateBuildStats() built, kept for the next rebuild() of the same SoftwareBvhAccel
// (setKeepEstimateTrees). That rebuild() takes them: it packs them if the build quality and the geometry are the same,
// or drops them and builds again. So they never outlive the build that follows the estimate.
struct EstimateSoftwareBlasTrees {
    SoftwareBvhBuildQuality quality = SoftwareBvhBuildQuality::Standard;
    std::vector<MeshGeometryKey> geometry;  // each tree's geometry, in build order (first instance of each geometry)
    // The trees' vertex and index buffers, held so that no other buffer can take their addresses (the key) before
    // the build.
    std::vector<id<MTLBuffer>> buffers;
    std::vector<BuiltSoftwareBlas> trees;
};

struct HardwareBuildPlan {
    std::vector<uint32_t> uniqueMeshIndices;
    std::vector<uint32_t> instanceToBlasIndex;
    uint32_t instancePrimitiveCount = 0u;
    uint64_t uniqueGeometryBytes = 0u;
};

HardwareBuildPlan BuildHardwareBuildPlan(const SceneAccelBuildInput& input) {
    HardwareBuildPlan plan{};
    if (!input.meshes || input.meshCount == 0u) {
        return plan;
    }

    plan.instanceToBlasIndex.resize(input.meshCount, 0u);
    plan.uniqueMeshIndices.reserve(input.meshCount);
    std::unordered_map<MeshGeometryKey, uint32_t, MeshGeometryKeyHasher> uniqueGeometryToBlasIndex;
    uniqueGeometryToBlasIndex.reserve(input.meshCount);

    for (uint32_t instanceIndex = 0; instanceIndex < input.meshCount; ++instanceIndex) {
        const SceneAccelMeshInput& mesh = input.meshes[instanceIndex];
        const uint32_t triangleCount = mesh.indexCount / 3u;
        plan.instancePrimitiveCount += triangleCount;

        const MeshGeometryKey key{
            .vertexBuffer = (__bridge const void*)mesh.vertexBuffer,
            .indexBuffer = (__bridge const void*)mesh.indexBuffer,
            .vertexStride = mesh.vertexStride,
            .vertexCount = mesh.vertexCount,
            .indexCount = mesh.indexCount,
        };

        auto it = uniqueGeometryToBlasIndex.find(key);
        if (it != uniqueGeometryToBlasIndex.end()) {
            plan.instanceToBlasIndex[instanceIndex] = it->second;
            continue;
        }

        const uint32_t blasIndex = static_cast<uint32_t>(plan.uniqueMeshIndices.size());
        uniqueGeometryToBlasIndex.emplace(key, blasIndex);
        plan.uniqueMeshIndices.push_back(instanceIndex);
        plan.instanceToBlasIndex[instanceIndex] = blasIndex;
        plan.uniqueGeometryBytes +=
            static_cast<uint64_t>(mesh.vertexStride) * static_cast<uint64_t>(mesh.vertexCount) +
            static_cast<uint64_t>(sizeof(uint32_t)) * static_cast<uint64_t>(mesh.indexCount);
    }

    return plan;
}

const char* BuildPolicyLabel(SceneAccelBuildPolicy policy) {
    switch (policy) {
        case SceneAccelBuildPolicy::SoftwareReference:
            return "software_reference";
        case SceneAccelBuildPolicy::HardwareFastBuild:
            return "hardware_fast_build";
        case SceneAccelBuildPolicy::HardwareFastTrace:
            return "hardware_fast_trace";
        case SceneAccelBuildPolicy::HardwareCompactMemory:
            return "hardware_compact_memory";
        case SceneAccelBuildPolicy::HardwareDynamicUpdate:
            return "hardware_dynamic_update";
    }
    return "unknown";
}

bool EnvStringEquals(const char* name, const char* expected) {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, expected) == 0;
}

SceneAccelBuildPolicy SelectHardwareBuildPolicy(const SceneAccelBuildInput& input,
                                                const HardwareBuildPlan& plan) {
    constexpr uint32_t kLargeStaticPrimitiveThreshold = 1u << 20u;
    constexpr uint32_t kManyInstanceThreshold = 2048u;
    constexpr uint64_t kCompactGeometryByteThreshold = 512ull * 1024ull * 1024ull;
    if (EnvStringEquals("PT_HWRT_BUILD_POLICY", "fast_build")) {
        return SceneAccelBuildPolicy::HardwareFastBuild;
    }
    if (EnvStringEquals("PT_HWRT_BUILD_POLICY", "fast_trace")) {
        return SceneAccelBuildPolicy::HardwareFastTrace;
    }
    if (EnvStringEquals("PT_HWRT_BUILD_POLICY", "compact_memory")) {
        return SceneAccelBuildPolicy::HardwareCompactMemory;
    }
    if (EnvStringEquals("PT_HWRT_BUILD_POLICY", "dynamic_update")) {
        return SceneAccelBuildPolicy::HardwareDynamicUpdate;
    }
    if (input.meshCount >= kManyInstanceThreshold) {
        return SceneAccelBuildPolicy::HardwareFastBuild;
    }
    if (plan.uniqueGeometryBytes >= kCompactGeometryByteThreshold) {
        return SceneAccelBuildPolicy::HardwareCompactMemory;
    }
    if (plan.instancePrimitiveCount >= kLargeStaticPrimitiveThreshold) {
        return SceneAccelBuildPolicy::HardwareFastTrace;
    }
    return SceneAccelBuildPolicy::HardwareFastTrace;
}

MTLAccelerationStructureUsage MetalUsageForBuildPolicy(SceneAccelBuildPolicy policy) {
    MTLAccelerationStructureUsage usage = MTLAccelerationStructureUsageNone;
    switch (policy) {
        case SceneAccelBuildPolicy::HardwareFastBuild:
            usage |= MTLAccelerationStructureUsagePreferFastBuild;
            break;
        case SceneAccelBuildPolicy::HardwareFastTrace:
            if (@available(macOS 26.0, *)) {
                usage |= MTLAccelerationStructureUsagePreferFastIntersection;
            }
            break;
        case SceneAccelBuildPolicy::HardwareCompactMemory:
            if (@available(macOS 26.0, *)) {
                usage |= MTLAccelerationStructureUsageMinimizeMemory;
            }
            break;
        case SceneAccelBuildPolicy::HardwareDynamicUpdate:
            usage |= MTLAccelerationStructureUsageRefit | MTLAccelerationStructureUsagePreferFastBuild;
            break;
        case SceneAccelBuildPolicy::SoftwareReference:
            break;
    }
    return usage;
}

bool ShouldCompactBuildPolicy(SceneAccelBuildPolicy policy) {
    return policy == SceneAccelBuildPolicy::HardwareCompactMemory;
}

std::string MetalUsageFlagsLabel(MTLAccelerationStructureUsage usage) {
    if (usage == MTLAccelerationStructureUsageNone) {
        return "none";
    }
    std::string label;
    auto append = [&](const char* value) {
        if (!label.empty()) {
            label += "|";
        }
        label += value;
    };
    if ((usage & MTLAccelerationStructureUsageRefit) != 0) {
        append("refit");
    }
    if ((usage & MTLAccelerationStructureUsagePreferFastBuild) != 0) {
        append("prefer_fast_build");
    }
    if ((usage & MTLAccelerationStructureUsageExtendedLimits) != 0) {
        append("extended_limits");
    }
    if (@available(macOS 26.0, *)) {
        if ((usage & MTLAccelerationStructureUsagePreferFastIntersection) != 0) {
            append("prefer_fast_intersection");
        }
        if ((usage & MTLAccelerationStructureUsageMinimizeMemory) != 0) {
            append("minimize_memory");
        }
    }
    return label;
}

const char* BuildPolicyReason(SceneAccelBuildPolicy policy,
                              const SceneAccelBuildInput& input,
                              const HardwareBuildPlan& plan) {
    if (std::getenv("PT_HWRT_BUILD_POLICY")) {
        return "explicit PT_HWRT_BUILD_POLICY override";
    }
    switch (policy) {
        case SceneAccelBuildPolicy::HardwareFastBuild:
            return "many mesh instances favor faster rebuilds";
        case SceneAccelBuildPolicy::HardwareCompactMemory:
            return "large unique geometry footprint favors compact AS memory";
        case SceneAccelBuildPolicy::HardwareDynamicUpdate:
            return "dynamic update policy selected for refittable AS builds";
        case SceneAccelBuildPolicy::HardwareFastTrace:
            return plan.instancePrimitiveCount >= (1u << 20u)
                       ? "large static scene favors ray traversal speed"
                       : "default production HWRT policy favors ray traversal speed";
        case SceneAccelBuildPolicy::SoftwareReference:
            break;
    }
    (void)input;
    return "software reference fallback";
}

void PopulateSoftwarePolicyStats(SceneAccelBuildStats& stats) {
    stats.usedHardwareRaytracing = false;
    stats.buildPolicy = SceneAccelBuildPolicy::SoftwareReference;
    stats.buildPolicyLabel = BuildPolicyLabel(stats.buildPolicy);
    stats.deviceSupportsHardwareRaytracing = false;
    stats.identityStable = true;
    stats.identityStrategy =
        "software BVH primitive identity is derived from packed scene triangle and sphere indices";
    stats.intersectionFunctionStrategy =
        "software analytic triangle/sphere/rectangle intersection";
    stats.compactionSupported = false;
    stats.compactionPolicy = "software_bvh_not_compacted";
}

void PopulateHardwarePolicyStats(SceneAccelBuildStats& stats,
                                 SceneAccelBuildPolicy policy,
                                 const HardwareBuildPlan& plan,
                                 const SceneAccelBuildInput& input = SceneAccelBuildInput{}) {
    stats.usedHardwareRaytracing = true;
    stats.buildPolicy = policy;
    stats.buildPolicyLabel = BuildPolicyLabel(policy);
    stats.buildPolicyReason = BuildPolicyReason(policy, input, plan);
    stats.metalUsageFlags = MetalUsageFlagsLabel(MetalUsageForBuildPolicy(policy));
    stats.deviceSupportsHardwareRaytracing = true;
    stats.estimatedUniqueGeometryBytes = plan.uniqueGeometryBytes;
    stats.compactionSupported = ShouldCompactBuildPolicy(policy);
    stats.compactionPolicy = ShouldCompactBuildPolicy(policy)
        ? "compact_memory_policy_queries_compacted_size_and_copy_compacts_blas_tlas"
        : "not_requested_for_selected_policy";
    stats.identityStable = plan.instanceToBlasIndex.size() > 0u ||
                           plan.instancePrimitiveCount == 0u;
    stats.identityStrategy =
        "TLAS userID is the scene mesh instance index; primitiveID is the BLAS local triangle index; material identity is resolved through MeshInfo";
    stats.customIntersectionFunctionsSupported = false;
    stats.customIntersectionFunctionsEnabled = false;
    stats.intersectionFunctionStrategy =
        "native Metal triangle acceleration for mesh BLAS; spheres/rectangles use shader-side analytic fallback; custom intersection functions are disabled";
}

using LoadEventPump::WaitForCommandBufferResponsive;

bool CompactAccelerationStructureIfBeneficial(id<MTLDevice> device,
                                              id<MTLCommandQueue> queue,
                                              id<MTLAccelerationStructure> source,
                                              NSUInteger originalSize,
                                              id<MTLAccelerationStructure>* outAccelerationStructure,
                                              uint64_t* outSizeBytes) {
    if (outAccelerationStructure) {
        *outAccelerationStructure = source;
    }
    if (outSizeBytes) {
        *outSizeBytes = static_cast<uint64_t>(originalSize);
    }
    if (!device || !queue || !source || originalSize == 0u) {
        return false;
    }

    id<MTLBuffer> sizeBuffer =
        [device newBufferWithLength:sizeof(uint64_t) options:MTLResourceStorageModeShared];
    if (!sizeBuffer) {
        return false;
    }
    std::memset([sizeBuffer contents], 0, sizeof(uint64_t));

    id<MTLCommandBuffer> sizeCommandBuffer = [queue commandBuffer];
    if (!sizeCommandBuffer) {
        return false;
    }
    sizeCommandBuffer.label = @"AS Compacted Size Query";
    id<MTLAccelerationStructureCommandEncoder> sizeEncoder =
        [sizeCommandBuffer accelerationStructureCommandEncoder];
    if (!sizeEncoder) {
        [sizeCommandBuffer commit];
        WaitForCommandBufferResponsive(sizeCommandBuffer);
        return false;
    }
    if (@available(macOS 12.0, *)) {
        [sizeEncoder writeCompactedAccelerationStructureSize:source
                                                    toBuffer:sizeBuffer
                                                      offset:0
                                                sizeDataType:MTLDataTypeULong];
    } else {
        [sizeEncoder writeCompactedAccelerationStructureSize:source
                                                    toBuffer:sizeBuffer
                                                      offset:0];
    }
    [sizeEncoder endEncoding];
    [sizeCommandBuffer commit];
    WaitForCommandBufferResponsive(sizeCommandBuffer);
    if (sizeCommandBuffer.status != MTLCommandBufferStatusCompleted || sizeCommandBuffer.error) {
        return false;
    }

    uint64_t compactedSize = 0u;
    std::memcpy(&compactedSize, [sizeBuffer contents], sizeof(uint64_t));
    if (compactedSize == 0u || compactedSize >= static_cast<uint64_t>(originalSize)) {
        if (outSizeBytes) {
            *outSizeBytes = static_cast<uint64_t>(originalSize);
        }
        return true;
    }

    id<MTLAccelerationStructure> compacted =
        [device newAccelerationStructureWithSize:static_cast<NSUInteger>(compactedSize)];
    if (!compacted) {
        return false;
    }

    id<MTLCommandBuffer> compactCommandBuffer = [queue commandBuffer];
    if (!compactCommandBuffer) {
        return false;
    }
    compactCommandBuffer.label = @"AS Copy And Compact";
    id<MTLAccelerationStructureCommandEncoder> compactEncoder =
        [compactCommandBuffer accelerationStructureCommandEncoder];
    if (!compactEncoder) {
        [compactCommandBuffer commit];
        WaitForCommandBufferResponsive(compactCommandBuffer);
        return false;
    }
    [compactEncoder copyAndCompactAccelerationStructure:source
                               toAccelerationStructure:compacted];
    [compactEncoder endEncoding];
    [compactCommandBuffer commit];
    WaitForCommandBufferResponsive(compactCommandBuffer);
    if (compactCommandBuffer.status != MTLCommandBufferStatusCompleted ||
        compactCommandBuffer.error) {
        return false;
    }

    if (outAccelerationStructure) {
        *outAccelerationStructure = compacted;
    }
    if (outSizeBytes) {
        *outSizeBytes = compactedSize;
    }
    return true;
}

}  // namespace

class SoftwareBvhAccel final : public SceneAccel {
public:
    SoftwareBvhAccel()
        : m_bvhBuilder(std::make_unique<BvhBuilder>(4)) {
    }

    // True while this BVH is the debug companion that MetalRtAccel builds next to the hardware structures: it is
    // always built at standard quality, so the build quality setting never slows or changes hardware loads.
    void setHardwareCompanion(bool companion) { m_hardwareCompanion = companion; }

    // On for the scene's own software BVH (CreateSceneAccel): estimateBuildStats() keeps the trees it builds, and the
    // rebuild() that follows packs them instead of building them again. Off (the default) for MetalRtAccel's software
    // fallback, which may be built much later or never (#195), so its estimate holds no trees.
    void setKeepEstimateTrees(bool keep) {
        m_keepEstimateTrees = keep;
        if (!keep) {
            m_estimateTrees.reset();
        }
    }

    SoftwareBvhBuildQuality effectiveBuildQuality() const {
        return m_hardwareCompanion ? SoftwareBvhBuildQuality::Standard : SoftwareBvhBuildQualitySetting();
    }

    void rebuild(const SceneAccelBuildInput& input,
                 IntersectionProvider& outProvider) override {
        m_primitiveCount = 0;
        m_buildStats = SceneAccelBuildStats{};
        outProvider.hardware = HardwareRtResources{};
        PopulateSoftwarePolicyStats(m_buildStats);
        // This build takes the trees of the size estimate before it, if any: it packs them or drops them.
        std::unique_ptr<EstimateSoftwareBlasTrees> estimateTrees = std::move(m_estimateTrees);

        if (!input.device) {
            outProvider.mode = PathTracerShaderTypes::IntersectionMode::SoftwareBVH;
            outProvider.software = SoftwareBvhResources{};
            m_buildStats.fallbackReason = "Metal device unavailable for acceleration structure build";
            return;
        }

        // If we have meshes, build per-mesh BLAS and a TLAS over instance AABBs
        if (input.meshes && input.meshCount > 0) {
            struct Aabb { simd::float3 min; simd::float3 max; };
            const CFAbsoluteTime blasStart = CFAbsoluteTimeGetCurrent();

            LargeBlockVector<PathTracerShaderTypes::BvhNode> packedBlasNodes;
            LargeBlockVector<uint32_t> packedBlasPrimIndices;
            std::vector<PathTracerShaderTypes::SoftwareInstanceInfo> instanceInfos;
            std::vector<Aabb> instanceAabbs;
            instanceInfos.reserve(input.meshCount);
            instanceAabbs.reserve(input.meshCount);

            // Instances of one mesh (the same vertex and index buffers, the key the hardware path shares its BLAS by) share
            // one software BLAS. The BLAS is built in object space from those buffers alone; traversal moves the ray into
            // the instance's space and adds the instance's own triangleBaseOffset to the BLAS's local primitive indices
            // (visibility.metal), so a shared BLAS traverses exactly like a copy built for each instance.
            struct SharedBlas {
                uint32_t nodeBase;
                uint32_t primBase;
                uint32_t primIndexCount;  // TinyBVH's idxCount; spatial splits make it larger than the triangle count
                uint32_t usedNodeCount;
                simd::float3 localMin;
                simd::float3 localMax;
            };
            std::unordered_map<MeshGeometryKey, SharedBlas, MeshGeometryKeyHasher> sharedBlasByGeometry;
            uint32_t sharedBlasInstanceCount = 0u;
            uint32_t instancePrimitiveCount = 0u;  // triangles over all instances, as reported before the sharing
            // Tree validation (SoftwareBvhValidationEnabled): each packed BLAS is checked once, after it is packed.
            const bool validateTrees = SoftwareBvhValidationEnabled();
            const SoftwareBvhBuildQuality buildQuality = effectiveBuildQuality();
            uint32_t uniqueBlasPacked = 0u;
            uint64_t uniqueBlasTriangles = 0u;
            uint32_t maxLeafDepth = 0u;
            double validationMs = 0.0;
            std::vector<std::string> validationFailures;
            // With validation on, each kept tree the build packs is compared with a new build of its mesh.
            uint32_t reuseChecked = 0u;
            uint32_t reuseSameBytes = 0u;
            uint32_t reuseSameTree = 0u;  // the same tree in another node order (TinyBVH's threaded build)
            // hq and hq_optimized: the build always measures each tree's leaf depth (BuildSoftwareBlasTree).
            const bool hqBuild = buildQuality != SoftwareBvhBuildQuality::Standard;
            uint32_t hqMaxLeafDepth = 0u;  // deepest leaf over the kept trees
            std::vector<std::string> depthFallbacks;  // BLAS rebuilt at standard because the hq tree was too deep
            std::vector<std::string> depthFailures;   // BLAS whose standard rebuild is still too deep
            // One BLAS, built from the mesh's object-space vertices exactly as the serial loop below used to build it,
            // returned as copies of tinybvh's nodes and primitive order so the loop can pack it in its original place.
            auto buildBlas = [buildQuality](const SceneAccelMeshInput& mesh, BuiltSoftwareBlas& out) {
                BuildSoftwareBlasForMesh(mesh, buildQuality, true, out);
            };
            // The BLAS of different geometries are built in parallel, in chunks of at most kParallelBlasBuilds BLAS and
            // kParallelBlasChunkTriangles triangles, or one larger mesh alone (which bounds the copies held before packing), in the order their first
            // instance appears; the loop below then packs each one where the serial build put it, so the packed arrays
            // are byte-for-byte the serial ones.
            std::vector<uint32_t> blasJobs;  // first instance of each geometry, in instance order
            {
                std::unordered_map<MeshGeometryKey, uint32_t, MeshGeometryKeyHasher> seen;
                for (uint32_t i = 0; i < input.meshCount; ++i) {
                    const SceneAccelMeshInput& mesh = input.meshes[i];
                    if (!mesh.vertexBuffer || !mesh.indexBuffer || mesh.indexCount / 3u == 0u ||
                        ![mesh.vertexBuffer contents] || ![mesh.indexBuffer contents]) {
                        continue;
                    }
                    if (seen.emplace(GeometryKeyOf(mesh), i).second) {
                        blasJobs.push_back(i);
                    }
                }
            }
            // The size estimate just before this build built the same trees: the same builder at the same quality, one
            // per geometry, in this order. If the quality and the geometry are still the same, pack those trees instead
            // of building them again; otherwise drop them and build, and say why.
            bool reuseEstimateTrees = false;
            if (estimateTrees) {
                const char* notReused = nullptr;
                if (estimateTrees->quality != buildQuality) {
                    notReused = "the build quality changed";
                } else if (estimateTrees->geometry.size() != blasJobs.size()) {
                    notReused = "the meshes changed";
                } else {
                    for (size_t j = 0; j < blasJobs.size(); ++j) {
                        if (!(estimateTrees->geometry[j] == GeometryKeyOf(input.meshes[blasJobs[j]]))) {
                            notReused = "the meshes changed";
                            break;
                        }
                    }
                }
                if (notReused) {
                    NSLog(@"[SoftwareBVH] the size estimate's %zu BLAS (build quality %s) are not reused: %s; "
                          @"building them again",
                          estimateTrees->trees.size(), SoftwareBvhBuildQualityName(estimateTrees->quality), notReused);
                    estimateTrees.reset();
                } else {
                    reuseEstimateTrees = true;
                    // The packed sizes are known, so the packed arrays are allocated once.
                    uint64_t nodeTotal = 0u;
                    uint64_t primIndexTotal = 0u;
                    for (const BuiltSoftwareBlas& tree : estimateTrees->trees) {
                        nodeTotal += tree.usedNodeCount;
                        primIndexTotal += tree.primIndexCount;
                    }
                    packedBlasNodes.reserve(nodeTotal);
                    packedBlasPrimIndices.reserve(primIndexTotal);
                }
            }
            std::vector<BuiltSoftwareBlas> chunkBlas;
            size_t chunkBegin = 0u;
            size_t chunkEnd = 0u;
            size_t nextBlasJob = 0u;
            auto buildChunkFrom = [&](size_t first) {
                chunkBegin = first;
                chunkEnd = first;
                uint64_t triangles = 0u;
                while (chunkEnd < blasJobs.size() && chunkEnd - chunkBegin < kParallelBlasBuilds) {
                    const uint64_t next = input.meshes[blasJobs[chunkEnd]].indexCount / 3u;
                    if (chunkEnd > chunkBegin && triangles + next > kParallelBlasChunkTriangles) {
                        break;  // a chunk holds at most this many triangles, or one mesh of any size
                    }
                    triangles += next;
                    ++chunkEnd;
                }
                chunkBlas.clear();
                chunkBlas.resize(chunkEnd - chunkBegin);
                BuiltSoftwareBlas* results = chunkBlas.data();
                const uint32_t* jobs = blasJobs.data() + chunkBegin;
                const SceneAccelMeshInput* meshes = input.meshes;
                const auto* build = &buildBlas;
                dispatch_apply(chunkEnd - chunkBegin, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t k) {
                    @autoreleasepool {
                        (*build)(meshes[jobs[k]], results[k]);
                    }
                });
            };
            uint32_t triangleBaseOffset = 0;
            for (uint32_t i = 0; i < input.meshCount; ++i) {
                const SceneAccelMeshInput& mesh = input.meshes[i];
                const uint32_t triCount = mesh.indexCount / 3u;
                if (!mesh.vertexBuffer || !mesh.indexBuffer || triCount == 0) {
                    instanceInfos.push_back({});
                    instanceAabbs.push_back({{0,0,0}, {0,0,0}});
                    continue;
                }

                const uint8_t* vbase = reinterpret_cast<const uint8_t*>([mesh.vertexBuffer contents]);
                const uint32_t* indices = reinterpret_cast<const uint32_t*>([mesh.indexBuffer contents]);
                if (!vbase || !indices) {
                    instanceInfos.push_back({});
                    instanceAabbs.push_back({{0,0,0}, {0,0,0}});
                    triangleBaseOffset += triCount;
                    continue;
                }

                const MeshGeometryKey geometryKey = GeometryKeyOf(mesh);
                uint32_t nodeBase = 0u;
                uint32_t primBase = 0u;
                uint32_t primIndexCount = 0u;
                uint32_t usedNodeCount = 0u;
                simd::float3 localMin{};
                simd::float3 localMax{};
                auto shared = sharedBlasByGeometry.find(geometryKey);
                if (shared != sharedBlasByGeometry.end()) {
                    nodeBase = shared->second.nodeBase;
                    primBase = shared->second.primBase;
                    primIndexCount = shared->second.primIndexCount;
                    usedNodeCount = shared->second.usedNodeCount;
                    localMin = shared->second.localMin;
                    localMax = shared->second.localMax;
                    ++sharedBlasInstanceCount;
                } else {
                    BuiltSoftwareBlas built;
                    if (reuseEstimateTrees) {
                        built = std::move(estimateTrees->trees[nextBlasJob]);  // freed once packed
                    } else {
                        if (nextBlasJob >= chunkEnd) {
                            buildChunkFrom(nextBlasJob);
                        }
                        built = std::move(chunkBlas[nextBlasJob - chunkBegin]);
                    }
                    ++nextBlasJob;
                    localMin = built.localMin;
                    localMax = built.localMax;
                    nodeBase = static_cast<uint32_t>(packedBlasNodes.size());
                    primBase = static_cast<uint32_t>(packedBlasPrimIndices.size());

                    // TinyBVH leaves node 1 unused; it is copied but no child points to it.
                    usedNodeCount = built.usedNodeCount;
                    for (uint32_t n = 0; n < usedNodeCount; ++n) {
                        packedBlasNodes.push_back(PackSoftwareBlasNode(built.nodes[n], nodeBase, usedNodeCount));
                    }

                    // Pack all idxCount primitive indices from tinyBVH: leaf ranges index into them, and with spatial
                    // splits one triangle appears in several leaves, so there can be more indices than triangles.
                    primIndexCount = static_cast<uint32_t>(built.primIdx.size());
                    packedBlasPrimIndices.insert(packedBlasPrimIndices.end(), built.primIdx.begin(), built.primIdx.end());
                    ++uniqueBlasPacked;
                    uniqueBlasTriangles += triCount;
                    if (hqBuild) {
                        const SoftwareBlasBuild& b = built.build;
                        if (b.depthFallback) {
                            NSLog(@"[SoftwareBVH] warning: mesh %u (material %u, %u triangles): the %s tree's leaf depth "
                                  @"%u does not fit the %u-entry traversal stack; this BLAS is built at standard "
                                  @"(leaf depth %u)",
                                  i, mesh.materialIndex, triCount, SoftwareBvhBuildQualityName(buildQuality),
                                  b.hqMaxLeafDepth, kSoftwareBvhTraversalStackSize, b.maxLeafDepth);
                            depthFallbacks.push_back("mesh " + std::to_string(i) + " (material " +
                                                     std::to_string(mesh.materialIndex) + ", " +
                                                     std::to_string(triCount) + " triangles, hq leaf depth " +
                                                     std::to_string(b.hqMaxLeafDepth) + ")");
                        }
                        if (b.maxLeafDepth >= kSoftwareBvhTraversalStackSize) {
                            depthFailures.push_back("mesh " + std::to_string(i) + " standard leaf depth " +
                                                    std::to_string(b.maxLeafDepth));
                        } else {
                            hqMaxLeafDepth = std::max(hqMaxLeafDepth, b.maxLeafDepth);
                        }
                    }
                    if (validateTrees) {
                        const CFAbsoluteTime validationStart = CFAbsoluteTimeGetCurrent();
                        const SoftwareBlasCheck check = ValidateSoftwareBlas(
                            packedBlasNodes.data(), packedBlasNodes.size(), nodeBase, usedNodeCount,
                            packedBlasPrimIndices.data(), packedBlasPrimIndices.size(), primBase, primIndexCount, triCount,
                            kSoftwareBvhTraversalStackSize);
                        maxLeafDepth = std::max(maxLeafDepth, check.maxLeafDepth);
                        if (!check.ok) {
                            NSLog(@"[SoftwareBVH] ERROR: tree validation failed for mesh %u (%u triangles, %u primitive "
                                  @"indices, %u nodes): %s",
                                  i, triCount, primIndexCount, usedNodeCount, check.error.c_str());
                            validationFailures.push_back("mesh " + std::to_string(i) + " " + check.error);
                        }
                        if (reuseEstimateTrees) {
                            // The kept tree must be the tree a new build of this mesh gives. Node 1 is unused and
                            // not compared. Above TinyBVH's threaded-build threshold, standard and hq builds can
                            // store the same tree in another node order, so a byte difference is checked again
                            // as a tree (SameSoftwareBlasShape).
                            BuiltSoftwareBlas fresh;
                            buildBlas(mesh, fresh);
                            ++reuseChecked;
                            const bool sameBounds = simd::all(fresh.localMin == built.localMin) &&
                                                    simd::all(fresh.localMax == built.localMax);
                            const size_t nodeBytes = sizeof(tinybvh::BVH::BVHNode);
                            const bool sameBytes =
                                sameBounds && fresh.nodes.size() == built.nodes.size() &&
                                fresh.primIdx.size() == built.primIdx.size() && !built.nodes.empty() &&
                                std::memcmp(fresh.nodes.data(), built.nodes.data(), nodeBytes) == 0 &&
                                (built.nodes.size() <= 2u ||
                                 std::memcmp(fresh.nodes.data() + 2, built.nodes.data() + 2,
                                             nodeBytes * (built.nodes.size() - 2u)) == 0) &&
                                std::memcmp(fresh.primIdx.data(), built.primIdx.data(),
                                            sizeof(uint32_t) * built.primIdx.size()) == 0;
                            const bool sameTree =
                                sameBytes ||
                                (sameBounds && fresh.build.depthFallback == built.build.depthFallback &&
                                 SameSoftwareBlasShape(
                                     built.nodes.data(), static_cast<uint32_t>(built.nodes.size()),
                                     built.primIdx.data(), static_cast<uint32_t>(built.primIdx.size()),
                                     fresh.nodes.data(), static_cast<uint32_t>(fresh.nodes.size()),
                                     fresh.primIdx.data(), static_cast<uint32_t>(fresh.primIdx.size())));
                            if (sameBytes) {
                                ++reuseSameBytes;
                            } else if (sameTree) {
                                ++reuseSameTree;
                            } else {
                                NSLog(@"[SoftwareBVH] ERROR: mesh %u (%u triangles): the size estimate's kept tree "
                                      @"is not the tree a new build gives (nodes %zu vs %zu, primitive indices %zu "
                                      @"vs %zu)",
                                      i, triCount, built.nodes.size(), fresh.nodes.size(), built.primIdx.size(),
                                      fresh.primIdx.size());
                                validationFailures.push_back("mesh " + std::to_string(i) +
                                                             " kept tree differs from a new build");
                            }
                        }
                        validationMs += (CFAbsoluteTimeGetCurrent() - validationStart) * 1000.0;
                    }
                    sharedBlasByGeometry.emplace(geometryKey,
                                                 SharedBlas{nodeBase, primBase, primIndexCount, usedNodeCount, localMin,
                                                            localMax});
                }
                instancePrimitiveCount += triCount;

                // Transform local AABB to world space for TLAS
                simd::float4 corners[8] = {
                    simd_make_float4(localMin.x, localMin.y, localMin.z, 1.0f),
                    simd_make_float4(localMax.x, localMin.y, localMin.z, 1.0f),
                    simd_make_float4(localMin.x, localMax.y, localMin.z, 1.0f),
                    simd_make_float4(localMax.x, localMax.y, localMin.z, 1.0f),
                    simd_make_float4(localMin.x, localMin.y, localMax.z, 1.0f),
                    simd_make_float4(localMax.x, localMin.y, localMax.z, 1.0f),
                    simd_make_float4(localMin.x, localMax.y, localMax.z, 1.0f),
                    simd_make_float4(localMax.x, localMax.y, localMax.z, 1.0f)
                };
                simd::float3 worldMin{std::numeric_limits<float>::max(),
                                      std::numeric_limits<float>::max(),
                                      std::numeric_limits<float>::max()};
                simd::float3 worldMax{-std::numeric_limits<float>::max(),
                                      -std::numeric_limits<float>::max(),
                                      -std::numeric_limits<float>::max()};
                for (int c = 0; c < 8; ++c) {
                    simd::float4 worldCorner = mesh.localToWorldTransform * corners[c];
                    simd::float3 wc = simd_make_float3(worldCorner);
                    worldMin = simd::min(worldMin, wc);
                    worldMax = simd::max(worldMax, wc);
                }

                PathTracerShaderTypes::SoftwareInstanceInfo info{};
                info.blasRootNodeOffset = nodeBase;
                info.blasNodeCount = usedNodeCount;
                info.blasPrimIndexOffset = primBase;
                info.blasPrimIndexCount = primIndexCount;
                info.triangleBaseOffset = triangleBaseOffset;
                info.triangleCount = triCount;
                info.localToWorld = mesh.localToWorldTransform;
                info.worldToLocal = simd_inverse(mesh.localToWorldTransform);
                instanceInfos.push_back(info);
                instanceAabbs.push_back({worldMin, worldMax});

                triangleBaseOffset += triCount;
            }
            m_buildStats.blasBuildMs = (CFAbsoluteTimeGetCurrent() - blasStart) * 1000.0 - validationMs;
            const SoftwareBvhBuildQuality requestedQuality = SoftwareBvhBuildQualitySetting();
            NSLog(@"[SoftwareBVH] TinyBVH %d.%d.%d, %s builder, build quality %s%s", TINY_BVH_VERSION_MAJOR,
                  TINY_BVH_VERSION_MINOR, TINY_BVH_VERSION_SUB, SoftwareBlasBuilderName(buildQuality),
                  SoftwareBvhBuildQualityName(buildQuality),
                  (m_hardwareCompanion && requestedQuality != buildQuality && SoftwareBvhBuildQualityRequested())
                      ? " (debug BVH next to hardware tracing: the requested quality applies to software tracing only)"
                      : "");
            {
                SoftwareBvhReport report;
                report.builder = SoftwareBlasBuilderName(buildQuality);
                report.buildQuality = SoftwareBvhBuildQualityName(buildQuality);
                report.requestedBuildQuality = SoftwareBvhBuildQualityName(requestedQuality);
                report.hardwareCompanion = m_hardwareCompanion;
                report.blasCount = uniqueBlasPacked;
                report.nodeCount = packedBlasNodes.size();
                report.triangleCount = uniqueBlasTriangles;
                report.primIndexCount = packedBlasPrimIndices.size();
                report.validation = !validateTrees ? "off" : (validationFailures.empty() ? "passed" : "failed");
                report.maxLeafDepth = std::max(maxLeafDepth, hqMaxLeafDepth);
                report.depthChecked = validateTrees || hqBuild;
                report.depthFallbacks = depthFallbacks;
                if (hqBuild) {
                    NSLog(@"[SoftwareBVH] depth check (build quality %s, always on): maxLeafDepth=%u (stack %u), "
                          @"%zu BLAS built at standard because the %s tree was too deep",
                          SoftwareBvhBuildQualityName(buildQuality), hqMaxLeafDepth, kSoftwareBvhTraversalStackSize,
                          depthFallbacks.size(), SoftwareBvhBuildQualityName(buildQuality));
                }
                if (validateTrees) {
                    NSLog(@"[SoftwareBVH] packed %u BLAS: nodes=%llu primitiveIndices=%llu triangles=%llu "
                          @"validation=%s maxLeafDepth=%u (stack %u) validationMs=%.1f",
                          report.blasCount, static_cast<unsigned long long>(report.nodeCount),
                          static_cast<unsigned long long>(report.primIndexCount),
                          static_cast<unsigned long long>(report.triangleCount), report.validation.c_str(),
                          report.maxLeafDepth, kSoftwareBvhTraversalStackSize, validationMs);
                    if (reuseEstimateTrees) {
                        NSLog(@"[SoftwareBVH] validation: %u kept BLAS from the size estimate against a new build: "
                              @"%u the same bytes, %u the same tree in another node order (TinyBVH's threaded build), "
                              @"%u different",
                              reuseChecked, reuseSameBytes, reuseSameTree,
                              reuseChecked - reuseSameBytes - reuseSameTree);
                    }
                } else {
                    NSLog(@"[SoftwareBVH] packed %u BLAS: nodes=%llu primitiveIndices=%llu triangles=%llu "
                          @"validation=off",
                          report.blasCount, static_cast<unsigned long long>(report.nodeCount),
                          static_cast<unsigned long long>(report.primIndexCount),
                          static_cast<unsigned long long>(report.triangleCount));
                }
                StoreSoftwareBvhReport(report);
            }
            if (!validationFailures.empty()) {
                // A tree the traversal kernels would read past, or that drops geometry: stop instead of rendering it.
                NSLog(@"[SoftwareBVH] ERROR: %zu BLAS failed tree validation (first: %s); stopping",
                      validationFailures.size(), validationFailures.front().c_str());
                std::abort();
            }
            if (!depthFailures.empty()) {
                // Even the standard rebuild does not fit the traversal stack: the shader would drop nodes silently.
                NSLog(@"[SoftwareBVH] ERROR: %zu BLAS do not fit the %u-entry traversal stack even at standard "
                      @"(first: %s); stopping",
                      depthFailures.size(), kSoftwareBvhTraversalStackSize, depthFailures.front().c_str());
                std::abort();
            }
            NSLog(@"[SoftwareBVH] %zu BLAS built for %u mesh instances; %u instances share the BLAS of an earlier "
                  @"instance with the same vertex and index buffers (%.1f ms%s)",
                  sharedBlasByGeometry.size(), input.meshCount, sharedBlasInstanceCount, m_buildStats.blasBuildMs,
                  reuseEstimateTrees ? "; the trees are the size estimate's, packed without building them again" : "");

            // Build TLAS over instance AABBs
            const CFAbsoluteTime tlasStart = CFAbsoluteTimeGetCurrent();
            auto buildTLAS = [&](const std::vector<Aabb>& aabbs,
                                 std::vector<PathTracerShaderTypes::BvhNode>& outNodes,
                                 std::vector<uint32_t>& outPrimIdx) {
                struct Prim { simd::float3 bmin, bmax, centroid; uint32_t idx; };
                std::vector<Prim> prims;
                prims.reserve(aabbs.size());
                for (uint32_t i = 0; i < aabbs.size(); ++i) {
                    const auto& b = aabbs[i];
                    Prim p{b.min, b.max, (b.min + b.max) * 0.5f, i};
                    prims.push_back(p);
                }
                outNodes.clear(); outPrimIdx.resize(prims.size());

                std::function<uint32_t(uint32_t,uint32_t)> buildRec = [&](uint32_t start, uint32_t end) -> uint32_t {
                    PathTracerShaderTypes::BvhNode node{};
                    simd::float3 bmin{ std::numeric_limits<float>::max() };
                    simd::float3 bmax{ -std::numeric_limits<float>::max() };
                    simd::float3 cmin = bmin, cmax = -bmax;
                    for (uint32_t i = start; i < end; ++i) {
                        const Prim& pr = prims[i];
                        bmin = simd::min(bmin, pr.bmin);
                        bmax = simd::max(bmax, pr.bmax);
                        cmin = simd::min(cmin, pr.centroid);
                        cmax = simd::max(cmax, pr.centroid);
                    }
                    node.boundsMin = simd_make_float4(bmin, 0.0f);
                    node.boundsMax = simd_make_float4(bmax, 0.0f);
                    const uint32_t nodeIdx = static_cast<uint32_t>(outNodes.size());
                    outNodes.emplace_back(); // placeholder

                    const uint32_t count = end - start;
                    if (count <= 4) {
                        node.leftChild = std::numeric_limits<uint32_t>::max();
                        node.rightChild = std::numeric_limits<uint32_t>::max();
                        node.primitiveOffset = start;
                        node.primitiveCount = count;
                        for (uint32_t i = 0; i < count; ++i) {
                            outPrimIdx[start + i] = prims[start + i].idx;
                        }
                        outNodes[nodeIdx] = node;
                        return nodeIdx;
                    }

                    simd::float3 ext = cmax - cmin;
                    uint32_t axis = 0;
                    if (ext.y > ext.x && ext.y > ext.z) axis = 1; else if (ext.z > ext.x) axis = 2;
                    uint32_t mid = (start + end) / 2;
                    std::nth_element(prims.begin() + start, prims.begin() + mid, prims.begin() + end,
                                     [&](const Prim& a, const Prim& b){ return a.centroid[axis] < b.centroid[axis]; });
                    uint32_t L = buildRec(start, mid);
                    uint32_t R = buildRec(mid, end);
                    node.leftChild = L; node.rightChild = R;
                    node.primitiveOffset = 0; node.primitiveCount = 0;
                    outNodes[nodeIdx] = node;
                    return nodeIdx;
                };

                if (!prims.empty()) buildRec(0u, static_cast<uint32_t>(prims.size()));
            };

            std::vector<PathTracerShaderTypes::BvhNode> tlasNodes;
            std::vector<uint32_t> tlasPrimIdx;
            buildTLAS(instanceAabbs, tlasNodes, tlasPrimIdx);
            m_buildStats.tlasBuildMs = (CFAbsoluteTimeGetCurrent() - tlasStart) * 1000.0;

            PathTracerLoadMemory::Log("software BVH: BLAS+TLAS built, before upload", static_cast<uint64_t>(input.device.currentAllocatedSize));
            // Upload buffers
            MTLBufferHandle tlasNodeBuf = nil, tlasPrimBuf = nil;
            MTLBufferHandle blasNodeBuf = nil, blasPrimBuf = nil;
            MTLBufferHandle instInfoBuf = nil;

            auto createShared = [&](const void* data, NSUInteger bytes) -> id<MTLBuffer> {
                if (bytes == 0) return nil;
                id<MTLBuffer> b = [input.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                if (b && data) { memcpy([b contents], data, bytes); }
                return b;
            };

            tlasNodeBuf = createShared(tlasNodes.data(), tlasNodes.size() * sizeof(PathTracerShaderTypes::BvhNode));
            tlasPrimBuf = createShared(tlasPrimIdx.data(), tlasPrimIdx.size() * sizeof(uint32_t));
            blasNodeBuf = createShared(packedBlasNodes.data(), packedBlasNodes.size() * sizeof(PathTracerShaderTypes::BvhNode));
            blasPrimBuf = createShared(packedBlasPrimIndices.data(), packedBlasPrimIndices.size() * sizeof(uint32_t));
            instInfoBuf = createShared(instanceInfos.data(), instanceInfos.size() * sizeof(PathTracerShaderTypes::SoftwareInstanceInfo));
            PathTracerLoadMemory::Log("software BVH: uploaded", static_cast<uint64_t>(input.device.currentAllocatedSize));

            outProvider.mode = PathTracerShaderTypes::IntersectionMode::SoftwareBVH;
            outProvider.software.tlasNodes = tlasNodeBuf;
            outProvider.software.tlasPrimitiveIndices = tlasPrimBuf;
            outProvider.software.tlasNodeCount = static_cast<uint32_t>(tlasNodes.size());
            outProvider.software.tlasPrimitiveCount = static_cast<uint32_t>(tlasPrimIdx.size());
            outProvider.software.blasNodes = blasNodeBuf;
            outProvider.software.blasPrimitiveIndices = blasPrimBuf;
            outProvider.software.blasNodeCount = static_cast<uint32_t>(packedBlasNodes.size());
            outProvider.software.blasPrimitiveCount = static_cast<uint32_t>(packedBlasPrimIndices.size());
            outProvider.software.instanceInfoBuffer = instInfoBuf;
            outProvider.software.instanceCount = static_cast<uint32_t>(instanceInfos.size());

            // Also clear the legacy sphere BVH fields for triangle-only scenes
            outProvider.software.nodes = nil;
            outProvider.software.primitiveIndices = nil;
            outProvider.software.nodeCount = 0;
            outProvider.software.primitiveCount = 0;

            m_primitiveCount = instancePrimitiveCount;
            m_buildStats.primitiveCount = m_primitiveCount;
            m_buildStats.instanceCount = static_cast<uint32_t>(instanceInfos.size());
            // Unique BLAS, as the hardware build counts them (instances that share geometry share one BLAS).
            m_buildStats.blasCount = uniqueBlasPacked;
            m_buildStats.blasMemoryBytes =
                static_cast<uint64_t>(packedBlasNodes.size()) * sizeof(PathTracerShaderTypes::BvhNode) +
                static_cast<uint64_t>(packedBlasPrimIndices.size()) * sizeof(uint32_t);
            m_buildStats.tlasMemoryBytes =
                static_cast<uint64_t>(tlasNodes.size()) * sizeof(PathTracerShaderTypes::BvhNode) +
                static_cast<uint64_t>(tlasPrimIdx.size()) * sizeof(uint32_t) +
                static_cast<uint64_t>(instanceInfos.size()) * sizeof(PathTracerShaderTypes::SoftwareInstanceInfo);
            PopulateSoftwarePolicyStats(m_buildStats);
            return;
        }

        // Fallback to sphere BVH when no meshes are present
        if (!input.spheres || input.sphereCount == 0) {
            outProvider.mode = PathTracerShaderTypes::IntersectionMode::SoftwareBVH;
            outProvider.software = SoftwareBvhResources{};
            return;
        }

        BvhBuildInput builderInput{};
        builderInput.spheres = input.spheres;
        builderInput.sphereCount = input.sphereCount;
        const CFAbsoluteTime blasStart = CFAbsoluteTimeGetCurrent();
        BvhBuildOutput builderOutput = m_bvhBuilder->build(builderInput);
        m_buildStats.blasBuildMs = (CFAbsoluteTimeGetCurrent() - blasStart) * 1000.0;

        MTLBufferHandle nodeBuffer = nil;
        MTLBufferHandle indexBuffer = nil;
        if (!BvhBuilder::createBuffers(input.device,
                                       input.commandQueue,
                                       builderOutput,
                                       &nodeBuffer,
                                       &indexBuffer)) {
            NSLog(@"Failed to create BVH buffers");
            outProvider.mode = PathTracerShaderTypes::IntersectionMode::SoftwareBVH;
            outProvider.software = SoftwareBvhResources{};
            return;
        }

        outProvider.mode = PathTracerShaderTypes::IntersectionMode::SoftwareBVH;
        outProvider.software.nodes = nodeBuffer;
        outProvider.software.primitiveIndices = indexBuffer;
        outProvider.software.nodeCount = builderOutput.nodeCount;
        outProvider.software.primitiveCount = builderOutput.primitiveCount;

        m_primitiveCount = builderOutput.primitiveCount;
        m_buildStats.primitiveCount = builderOutput.primitiveCount;
        m_buildStats.instanceCount = input.sphereCount;
        m_buildStats.blasCount = input.sphereCount > 0 ? 1u : 0u;
        m_buildStats.blasMemoryBytes =
            static_cast<uint64_t>(builderOutput.nodeCount) * sizeof(PathTracerShaderTypes::BvhNode) +
            static_cast<uint64_t>(builderOutput.primitiveCount) * sizeof(uint32_t);
        PopulateSoftwarePolicyStats(m_buildStats);
        m_buildStats.fallbackReason = "Software BVH path active";
    }

    SceneAccelBuildStats estimateBuildStats(const SceneAccelBuildInput& input) override {
        SceneAccelBuildStats stats{};
        PopulateSoftwarePolicyStats(stats);
        m_estimateTrees.reset();  // an earlier estimate's trees go before this one builds its own

        if (input.meshes && input.meshCount > 0) {
            struct Aabb { simd::float3 min; simd::float3 max; };

            std::vector<PathTracerShaderTypes::SoftwareInstanceInfo> instanceInfos;
            std::vector<Aabb> instanceAabbs;
            instanceInfos.reserve(input.meshCount);
            instanceAabbs.reserve(input.meshCount);

            uint32_t triangleBaseOffset = 0;
            uint64_t estimatedInstanceTriangles = 0u;
            const SoftwareBvhBuildQuality estimateQuality = effectiveBuildQuality();  // the tree rebuild() will build
            // The estimate builds the trees before rebuild() runs; rebuild()'s "BLAS built" time does not include
            // that, so it is logged here. As in rebuild(), instances of one geometry share one tree, and different
            // geometries build in parallel, with the same builder and depth fallback (BuildSoftwareBlasForMesh). So
            // the estimate counts the nodes and primitive indices rebuild() packs. With setKeepEstimateTrees, the
            // trees are kept and the next rebuild() packs them instead of building them again; otherwise only each
            // tree's sizes and local bounds are kept.
            const bool keepTrees = m_keepEstimateTrees;
            const CFAbsoluteTime estimateStart = CFAbsoluteTimeGetCurrent();
            auto estimateBlas = [estimateQuality, keepTrees](const SceneAccelMeshInput& mesh, BuiltSoftwareBlas& out) {
                BuildSoftwareBlasForMesh(mesh, estimateQuality, keepTrees, out);
            };
            // First instance of each geometry, in instance order (rebuild()'s blasJobs), and each geometry's tree.
            std::vector<uint32_t> blasJobs;
            std::unordered_map<MeshGeometryKey, size_t, MeshGeometryKeyHasher> treeByGeometry;
            for (uint32_t i = 0; i < input.meshCount; ++i) {
                const SceneAccelMeshInput& mesh = input.meshes[i];
                if (!mesh.vertexBuffer || !mesh.indexBuffer || mesh.indexCount / 3u == 0u ||
                    ![mesh.vertexBuffer contents] || ![mesh.indexBuffer contents]) {
                    continue;
                }
                if (treeByGeometry.emplace(GeometryKeyOf(mesh), blasJobs.size()).second) {
                    blasJobs.push_back(i);
                }
            }
            std::vector<BuiltSoftwareBlas> estimatedTrees(blasJobs.size());
            for (size_t chunkBegin = 0u; chunkBegin < blasJobs.size();) {
                size_t chunkEnd = chunkBegin;
                uint64_t triangles = 0u;
                while (chunkEnd < blasJobs.size() && chunkEnd - chunkBegin < kParallelBlasBuilds) {
                    const uint64_t next = input.meshes[blasJobs[chunkEnd]].indexCount / 3u;
                    if (chunkEnd > chunkBegin && triangles + next > kParallelBlasChunkTriangles) {
                        break;
                    }
                    triangles += next;
                    ++chunkEnd;
                }
                BuiltSoftwareBlas* results = estimatedTrees.data() + chunkBegin;
                const uint32_t* jobs = blasJobs.data() + chunkBegin;
                const SceneAccelMeshInput* meshes = input.meshes;
                const auto* build = &estimateBlas;
                dispatch_apply(chunkEnd - chunkBegin, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t k) {
                    @autoreleasepool {
                        (*build)(meshes[jobs[k]], results[k]);
                    }
                });
                chunkBegin = chunkEnd;
            }
            const uint32_t estimateTreeCount = static_cast<uint32_t>(estimatedTrees.size());
            uint64_t packedBlasNodeCount = 0u;
            uint64_t packedBlasPrimIndexCount = 0u;
            for (const BuiltSoftwareBlas& tree : estimatedTrees) {
                packedBlasNodeCount += tree.usedNodeCount;
                packedBlasPrimIndexCount += tree.primIndexCount;
            }
            for (uint32_t i = 0; i < input.meshCount; ++i) {
                const SceneAccelMeshInput& mesh = input.meshes[i];
                const uint32_t triCount = mesh.indexCount / 3u;
                if (!mesh.vertexBuffer || !mesh.indexBuffer || triCount == 0) {
                    instanceInfos.push_back({});
                    instanceAabbs.push_back({{0, 0, 0}, {0, 0, 0}});
                    continue;
                }
                if (![mesh.vertexBuffer contents] || ![mesh.indexBuffer contents]) {
                    instanceInfos.push_back({});
                    instanceAabbs.push_back({{0, 0, 0}, {0, 0, 0}});
                    triangleBaseOffset += triCount;
                    continue;
                }
                const BuiltSoftwareBlas& tree = estimatedTrees[treeByGeometry.at(GeometryKeyOf(mesh))];
                const simd::float3 localMin = tree.localMin;
                const simd::float3 localMax = tree.localMax;
                estimatedInstanceTriangles += triCount;
                simd::float4 corners[8] = {
                    simd_make_float4(localMin.x, localMin.y, localMin.z, 1.0f),
                    simd_make_float4(localMax.x, localMin.y, localMin.z, 1.0f),
                    simd_make_float4(localMin.x, localMax.y, localMin.z, 1.0f),
                    simd_make_float4(localMax.x, localMax.y, localMin.z, 1.0f),
                    simd_make_float4(localMin.x, localMin.y, localMax.z, 1.0f),
                    simd_make_float4(localMax.x, localMin.y, localMax.z, 1.0f),
                    simd_make_float4(localMin.x, localMax.y, localMax.z, 1.0f),
                    simd_make_float4(localMax.x, localMax.y, localMax.z, 1.0f)
                };
                simd::float3 worldMin{std::numeric_limits<float>::max(),
                                      std::numeric_limits<float>::max(),
                                      std::numeric_limits<float>::max()};
                simd::float3 worldMax{-std::numeric_limits<float>::max(),
                                      -std::numeric_limits<float>::max(),
                                      -std::numeric_limits<float>::max()};
                for (int c = 0; c < 8; ++c) {
                    simd::float4 worldCorner = mesh.localToWorldTransform * corners[c];
                    simd::float3 wc = simd_make_float3(worldCorner);
                    worldMin = simd::min(worldMin, wc);
                    worldMax = simd::max(worldMax, wc);
                }

                PathTracerShaderTypes::SoftwareInstanceInfo info{};
                info.triangleBaseOffset = triangleBaseOffset;
                info.triangleCount = triCount;
                info.localToWorld = mesh.localToWorldTransform;
                info.worldToLocal = simd_inverse(mesh.localToWorldTransform);
                instanceInfos.push_back(info);
                instanceAabbs.push_back({worldMin, worldMax});
                triangleBaseOffset += triCount;
            }

            auto buildTLAS = [&](const std::vector<Aabb>& aabbs,
                                 std::vector<PathTracerShaderTypes::BvhNode>& outNodes,
                                 std::vector<uint32_t>& outPrimIdx) {
                struct Prim {
                    simd::float3 bmin;
                    simd::float3 bmax;
                    simd::float3 centroid;
                    uint32_t idx;
                };
                std::vector<Prim> prims;
                prims.reserve(aabbs.size());
                for (uint32_t i = 0; i < aabbs.size(); ++i) {
                    const auto& b = aabbs[i];
                    prims.push_back(Prim{b.min, b.max, (b.min + b.max) * 0.5f, i});
                }
                outNodes.clear();
                outPrimIdx.resize(prims.size());

                std::function<uint32_t(uint32_t, uint32_t)> buildRec =
                    [&](uint32_t start, uint32_t end) -> uint32_t {
                        PathTracerShaderTypes::BvhNode node{};
                        simd::float3 bmin{std::numeric_limits<float>::max()};
                        simd::float3 bmax{-std::numeric_limits<float>::max()};
                        simd::float3 cmin = bmin;
                        simd::float3 cmax = -bmax;
                        for (uint32_t i = start; i < end; ++i) {
                            const Prim& pr = prims[i];
                            bmin = simd::min(bmin, pr.bmin);
                            bmax = simd::max(bmax, pr.bmax);
                            cmin = simd::min(cmin, pr.centroid);
                            cmax = simd::max(cmax, pr.centroid);
                        }
                        const uint32_t nodeIdx = static_cast<uint32_t>(outNodes.size());
                        outNodes.emplace_back(node);
                        const uint32_t count = end - start;
                        if (count <= 4u) {
                            for (uint32_t i = 0; i < count; ++i) {
                                outPrimIdx[start + i] = prims[start + i].idx;
                            }
                            return nodeIdx;
                        }
                        simd::float3 ext = cmax - cmin;
                        uint32_t axis = 0;
                        if (ext.y > ext.x && ext.y > ext.z) {
                            axis = 1;
                        } else if (ext.z > ext.x) {
                            axis = 2;
                        }
                        const uint32_t mid = (start + end) / 2u;
                        std::nth_element(prims.begin() + start,
                                         prims.begin() + mid,
                                         prims.begin() + end,
                                         [&](const Prim& a, const Prim& b) {
                                             return a.centroid[axis] < b.centroid[axis];
                                         });
                        buildRec(start, mid);
                        buildRec(mid, end);
                        return nodeIdx;
                    };

                if (!prims.empty()) {
                    buildRec(0u, static_cast<uint32_t>(prims.size()));
                }
            };

            std::vector<PathTracerShaderTypes::BvhNode> tlasNodes;
            std::vector<uint32_t> tlasPrimIdx;
            buildTLAS(instanceAabbs, tlasNodes, tlasPrimIdx);

            // Triangles over all instances, as the real build reports; the packed index count is in blasMemoryBytes.
            stats.primitiveCount = static_cast<uint32_t>(estimatedInstanceTriangles);
            stats.instanceCount = static_cast<uint32_t>(instanceInfos.size());
            stats.blasCount = estimateTreeCount;  // unique BLAS, as rebuild() and the hardware estimate count them
            stats.blasMemoryBytes = packedBlasNodeCount * sizeof(PathTracerShaderTypes::BvhNode) +
                                    packedBlasPrimIndexCount * sizeof(uint32_t);
            stats.tlasMemoryBytes =
                static_cast<uint64_t>(tlasNodes.size()) * sizeof(PathTracerShaderTypes::BvhNode) +
                static_cast<uint64_t>(tlasPrimIdx.size()) * sizeof(uint32_t) +
                static_cast<uint64_t>(instanceInfos.size()) * sizeof(PathTracerShaderTypes::SoftwareInstanceInfo);
            stats.fallbackReason = "Software BVH path active";
            if (keepTrees) {
                auto kept = std::make_unique<EstimateSoftwareBlasTrees>();
                kept->quality = estimateQuality;
                kept->geometry.reserve(blasJobs.size());
                kept->buffers.reserve(blasJobs.size() * 2u);
                for (const uint32_t job : blasJobs) {
                    const SceneAccelMeshInput& mesh = input.meshes[job];
                    kept->geometry.push_back(GeometryKeyOf(mesh));
                    kept->buffers.push_back(mesh.vertexBuffer);
                    kept->buffers.push_back(mesh.indexBuffer);
                }
                kept->trees = std::move(estimatedTrees);
                m_estimateTrees = std::move(kept);
            }
            // The kept trees stay in the footprint until the build packs them. Each node and primitive index copy is
            // a mapping of its own (MappedBlockAlloc), at least one page, so many small meshes cost more than their
            // tree data.
            NSString* keptNote = @"";
            if (keepTrees) {
                uint64_t keptDataBytes = 0u;
                uint64_t keptMappedBytes = 0u;
                size_t keptBlocks = 0u;
                for (const BuiltSoftwareBlas& tree : m_estimateTrees->trees) {
                    keptDataBytes += tree.nodes.size() * sizeof(tinybvh::BVH::BVHNode) +
                                     tree.primIdx.size() * sizeof(uint32_t);
                    keptMappedBytes += MappedBlockVectorBytes(tree.nodes) + MappedBlockVectorBytes(tree.primIdx);
                    keptBlocks += (tree.nodes.capacity() > 0u ? 1u : 0u) + (tree.primIdx.capacity() > 0u ? 1u : 0u);
                }
                keptNote = [NSString stringWithFormat:@"; the BLAS are kept for the build, which packs them without "
                                                      @"building them again: %.1f MiB of tree data in %zu mapped "
                                                      @"blocks of %.1f MiB (whole pages)",
                                                      static_cast<double>(keptDataBytes) / 1048576.0, keptBlocks,
                                                      static_cast<double>(keptMappedBytes) / 1048576.0];
            }
            NSLog(@"[SoftwareBVH] size estimate before the build: built %u BLAS (one per geometry, build quality %s) "
                  @"and the TLAS in %.1f ms, not counted in the build's BLAS time%@",
                  estimateTreeCount, SoftwareBvhBuildQualityName(estimateQuality),
                  (CFAbsoluteTimeGetCurrent() - estimateStart) * 1000.0, keptNote);
            return stats;
        }

        if (input.spheres && input.sphereCount > 0) {
            BvhBuilder builder(4);
            BvhBuildInput builderInput{};
            builderInput.spheres = input.spheres;
            builderInput.sphereCount = input.sphereCount;
            BvhBuildOutput builderOutput = builder.build(builderInput);
            stats.primitiveCount = builderOutput.primitiveCount;
            stats.instanceCount = input.sphereCount;
            stats.blasCount = input.sphereCount > 0 ? 1u : 0u;
            stats.blasMemoryBytes =
                static_cast<uint64_t>(builderOutput.nodeCount) * sizeof(PathTracerShaderTypes::BvhNode) +
                static_cast<uint64_t>(builderOutput.primitiveCount) * sizeof(uint32_t);
            stats.fallbackReason = "Software BVH path active";
        }

        return stats;
    }

    bool beginIncrementalRebuild(const SceneAccelBuildInput& input) override {
        m_incrementalInput = input;
        m_incrementalActive = true;
        return true;
    }

    bool stepIncrementalRebuild(IntersectionProvider& outProvider,
                                SceneAccelBuildProgress& outProgress) override {
        if (!m_incrementalActive) {
            outProgress.complete = true;
            return true;
        }
        rebuild(m_incrementalInput, outProvider);
        m_incrementalActive = false;
        outProgress.blasBatchesDone = 0;
        outProgress.blasBatchesTotal = 0;
        outProgress.complete = true;
        return true;
    }

    bool incrementalRebuildActive() const override {
        return m_incrementalActive;
    }

    void clear() override {
        m_primitiveCount = 0;
        m_buildStats = SceneAccelBuildStats{};
        m_incrementalInput = SceneAccelBuildInput{};
        m_incrementalActive = false;
        m_estimateTrees.reset();
    }

    PathTracerShaderTypes::IntersectionMode mode() const override {
        return PathTracerShaderTypes::IntersectionMode::SoftwareBVH;
    }

    uint32_t primitiveCount() const override {
        return m_primitiveCount;
    }

    const SceneAccelBuildStats& buildStats() const override {
        return m_buildStats;
    }

private:
    std::unique_ptr<BvhBuilder> m_bvhBuilder;
    bool m_hardwareCompanion = false;
    bool m_keepEstimateTrees = false;
    std::unique_ptr<EstimateSoftwareBlasTrees> m_estimateTrees;  // the last estimate's trees, until the next rebuild()
    uint32_t m_primitiveCount = 0;
    SceneAccelBuildStats m_buildStats{};
    SceneAccelBuildInput m_incrementalInput{};
    bool m_incrementalActive = false;
};

namespace {

static MTLPackedFloat4x3 ToPackedTransform(const simd::float4x4& matrix) {
    MTLPackedFloat4x3 packed{};
    for (int column = 0; column < 4; ++column) {
        const simd::float4 col = matrix.columns[column];
        packed.columns[column] = MTLPackedFloat3Make(col.x, col.y, col.z);
    }
    return packed;
}

}  // namespace

class MetalRtAccel final : public SceneAccel {
public:
    explicit MetalRtAccel(const SceneAccelConfig& config)
        : m_commandQueue(config.commandQueue),
          m_canUseHardware(config.hardwareRaytracingSupported && config.commandQueue),
          m_softwareFallback(std::make_unique<SoftwareBvhAccel>()) {
    }

    void rebuild(const SceneAccelBuildInput& input,
                 IntersectionProvider& outProvider) override {
        SceneAccelBuildProgress progress{};
        if (!beginIncrementalRebuild(input)) {
            fallbackToSoftware(input, outProvider);
            return;
        }
        while (incrementalRebuildActive()) {
            if (!stepIncrementalRebuild(outProvider, progress)) {
                fallbackToSoftware(input, outProvider);
                return;
            }
        }
    }

    SceneAccelBuildStats estimateBuildStats(const SceneAccelBuildInput& input) override {
        auto estimateSoftware = [&](const char* reason) -> SceneAccelBuildStats {
            if (!m_softwareFallback) {
                m_softwareFallback = std::make_unique<SoftwareBvhAccel>();
            }
            // This estimate is for software tracing (fallbackToSoftware builds at the requested quality). Clear the
            // flag an earlier hardware load may have left set, so the estimate counts the same tree as the build.
            m_softwareFallback->setHardwareCompanion(false);
            SceneAccelBuildStats stats = m_softwareFallback->estimateBuildStats(input);
            stats.deviceSupportsHardwareRaytracing = m_canUseHardware;
            if (reason && *reason) {
                stats.fallbackReason = reason;
            }
            return stats;
        };

        if (!m_canUseHardware) {
            return estimateSoftware("Hardware ray tracing unsupported or disabled");
        }
        if (!input.device) {
            return estimateSoftware("Metal device unavailable");
        }
        if (!input.meshes || input.meshCount == 0) {
            return estimateSoftware("Scene has no mesh instances for hardware ray tracing");
        }
        if (!input.commandQueue && !m_commandQueue) {
            return estimateSoftware("Metal command queue unavailable for hardware ray tracing");
        }

        SceneAccelBuildStats stats{};
        stats.usedHardwareRaytracing = true;

        const uint32_t meshCount = input.meshCount;
        const HardwareBuildPlan plan = BuildHardwareBuildPlan(input);
        const SceneAccelBuildPolicy buildPolicy = SelectHardwareBuildPolicy(input, plan);
        const MTLAccelerationStructureUsage accelerationUsage =
            MetalUsageForBuildPolicy(buildPolicy);
        const uint32_t uniqueMeshCount = static_cast<uint32_t>(plan.uniqueMeshIndices.size());
        std::vector<MTLPrimitiveAccelerationStructureDescriptor*> primitiveDescs;
        primitiveDescs.reserve(uniqueMeshCount);
        NSMutableArray<id<MTLAccelerationStructure>>* blasHandles =
            [NSMutableArray arrayWithCapacity:uniqueMeshCount];

        uint64_t totalBlasBytes = 0;
        NSUInteger maxScratch = 0;
        NSUInteger maxBlasScratch = 0;
        for (uint32_t uniqueIndex = 0; uniqueIndex < uniqueMeshCount; ++uniqueIndex) {
            const uint32_t meshIndex = plan.uniqueMeshIndices[uniqueIndex];
            const SceneAccelMeshInput& mesh = input.meshes[meshIndex];
            if (!mesh.vertexBuffer || !mesh.indexBuffer || mesh.vertexCount == 0 || mesh.indexCount < 3) {
                return estimateSoftware("Invalid mesh data for hardware ray tracing");
            }
            const uint32_t triangleCount = mesh.indexCount / 3u;
            if (triangleCount == 0) {
                return estimateSoftware("Mesh contains no triangles");
            }

            auto tri = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            tri.vertexBuffer = mesh.vertexBuffer;
            tri.vertexStride = mesh.vertexStride;
            tri.vertexBufferOffset = 0;
            tri.vertexFormat = MTLAttributeFormatFloat3;
            tri.indexBuffer = mesh.indexBuffer;
            tri.indexBufferOffset = 0;
            tri.indexType = MTLIndexTypeUInt32;
            tri.triangleCount = triangleCount;
            tri.opaque = YES;

            auto primDesc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
            primDesc.geometryDescriptors = @[ tri ];
            primDesc.usage = accelerationUsage;
            primitiveDescs.push_back(primDesc);

            const MTLAccelerationStructureSizes sizes =
                [input.device accelerationStructureSizesWithDescriptor:primDesc];
            id<MTLAccelerationStructure> blas =
                [input.device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
            if (!blas) {
                return estimateSoftware("Failed to allocate temporary BLAS for size estimate");
            }
            [blasHandles addObject:blas];
            totalBlasBytes += static_cast<uint64_t>(sizes.accelerationStructureSize);
            maxBlasScratch = std::max(maxBlasScratch, sizes.buildScratchBufferSize);
            maxScratch = std::max(maxScratch, sizes.buildScratchBufferSize);
        }

        PathTracerLoadMemory::Log("accel estimate: temporary BLASes allocated", static_cast<uint64_t>(input.device.currentAllocatedSize));
        std::vector<MTLAccelerationStructureUserIDInstanceDescriptor> instanceDescriptors(meshCount);
        for (uint32_t i = 0; i < meshCount; ++i) {
            const SceneAccelMeshInput& mesh = input.meshes[i];
            MTLAccelerationStructureUserIDInstanceDescriptor descriptor{};
            descriptor.transformationMatrix = ToPackedTransform(mesh.localToWorldTransform);
            descriptor.options = MTLAccelerationStructureInstanceOptionOpaque |
                                 MTLAccelerationStructureInstanceOptionDisableTriangleCulling |
                                 MTLAccelerationStructureInstanceOptionTriangleFrontFacingWindingCounterClockwise;
            descriptor.mask = 0xFF;
            descriptor.intersectionFunctionTableOffset = 0;
            descriptor.accelerationStructureIndex = plan.instanceToBlasIndex[i];
            descriptor.userID = i;
            instanceDescriptors[i] = descriptor;
        }

        const NSUInteger instanceDataSize =
            static_cast<NSUInteger>(instanceDescriptors.size() * sizeof(MTLAccelerationStructureUserIDInstanceDescriptor));
        id<MTLBuffer> instanceBuffer =
            [input.device newBufferWithLength:instanceDataSize options:MTLResourceStorageModeShared];
        if (!instanceBuffer) {
            return estimateSoftware("Failed to allocate temporary TLAS instance buffer for size estimate");
        }
        memcpy([instanceBuffer contents], instanceDescriptors.data(), instanceDataSize);

        auto tlasDesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
        tlasDesc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
        tlasDesc.instanceDescriptorBuffer = instanceBuffer;
        tlasDesc.instanceDescriptorStride = sizeof(MTLAccelerationStructureUserIDInstanceDescriptor);
        tlasDesc.instanceCount = meshCount;
        tlasDesc.instancedAccelerationStructures = blasHandles;
        tlasDesc.usage = accelerationUsage;

        const MTLAccelerationStructureSizes tlasSizes =
            [input.device accelerationStructureSizesWithDescriptor:tlasDesc];
        const NSUInteger tlasScratch = tlasSizes.buildScratchBufferSize;
        maxScratch = std::max(maxScratch, tlasSizes.buildScratchBufferSize);

        stats.primitiveCount = plan.instancePrimitiveCount;
        stats.instanceCount = meshCount;
        stats.blasCount = uniqueMeshCount;
        stats.blasMemoryBytes = totalBlasBytes;
        stats.tlasMemoryBytes = static_cast<uint64_t>(tlasSizes.accelerationStructureSize);
        stats.scratchMemoryBytes = static_cast<uint64_t>(maxScratch);
        stats.blasScratchMemoryBytes = static_cast<uint64_t>(maxBlasScratch);
        stats.tlasScratchMemoryBytes = static_cast<uint64_t>(tlasScratch);
        PopulateHardwarePolicyStats(stats, buildPolicy, plan, input);
        return stats;
    }

    bool beginIncrementalRebuild(const SceneAccelBuildInput& input) override {
        releaseHardwareResources();
        m_incrementalInput = input;
        m_incrementalPrimitiveDescs = nil;
        m_incrementalBlasSizes.clear();
        m_incrementalTotalBlasBytes = 0u;
        m_incrementalOriginalBlasBytes = 0u;
        m_incrementalUniqueGeometryBytes = 0u;
        m_incrementalMaxScratch = 0u;
        m_incrementalMaxBlasScratch = 0u;
        m_incrementalTlasScratch = 0u;
        m_incrementalTotalPrimitiveCount = 0u;
        m_incrementalBuildPolicy = SceneAccelBuildPolicy::SoftwareReference;
        m_incrementalBlasFinalSizes.clear();
        m_incrementalCompactionWarning.clear();
        m_incrementalBlasSourceMeshIndices.clear();
        m_incrementalInstanceToBlasIndex.clear();
        m_incrementalCurrentBatch = 0u;
        m_incrementalBatchCount = 0u;
        m_incrementalStage = IncrementalStage::Idle;
        // Allocate fresh signals so any stale in-flight completion handlers from a
        // previous (possibly cancelled) build write into an orphaned struct that no
        // one reads, preventing use-after-free and stale signal races.
        m_buildSignals = std::make_shared<PendingBuildSignals>();
        m_incrementalTlasStart = 0.0;
        m_incrementalTlasSizeBytes = 0u;
        m_primitiveCount = 0;
        m_buildStats = SceneAccelBuildStats{};
        m_buildStats.usedHardwareRaytracing = m_canUseHardware;
        m_buildStats.deviceSupportsHardwareRaytracing = m_canUseHardware;

        if (!m_canUseHardware || !input.device || !input.meshes || input.meshCount == 0) {
            m_incrementalStage = IncrementalStage::SoftwareFallback;
            return true;
        }

        if (!input.commandQueue && !m_commandQueue) {
            m_buildStats.fallbackReason = "Metal command queue unavailable for hardware ray tracing";
            m_incrementalStage = IncrementalStage::SoftwareFallback;
            return true;
        }

        const HardwareBuildPlan plan = BuildHardwareBuildPlan(input);
        m_incrementalBuildPolicy = SelectHardwareBuildPolicy(input, plan);
        const MTLAccelerationStructureUsage accelerationUsage =
            MetalUsageForBuildPolicy(m_incrementalBuildPolicy);
        const uint32_t uniqueMeshCount = static_cast<uint32_t>(plan.uniqueMeshIndices.size());
        m_incrementalPrimitiveDescs = [[NSMutableArray alloc] initWithCapacity:uniqueMeshCount];
        m_incrementalBlasSizes.reserve(uniqueMeshCount);
        m_blasHandles = [[NSMutableArray alloc] initWithCapacity:uniqueMeshCount];
        m_incrementalBlasSourceMeshIndices = plan.uniqueMeshIndices;
        m_incrementalInstanceToBlasIndex = plan.instanceToBlasIndex;
        m_incrementalTotalPrimitiveCount = plan.instancePrimitiveCount;
        m_incrementalUniqueGeometryBytes = plan.uniqueGeometryBytes;

        for (uint32_t uniqueIndex = 0; uniqueIndex < uniqueMeshCount; ++uniqueIndex) {
            const uint32_t meshIndex = m_incrementalBlasSourceMeshIndices[uniqueIndex];
            const SceneAccelMeshInput& mesh = input.meshes[meshIndex];

            if (!mesh.vertexBuffer || !mesh.indexBuffer || mesh.vertexCount == 0 || mesh.indexCount < 3) {
                m_buildStats.fallbackReason = "Invalid mesh data for BLAS build";
                m_incrementalStage = IncrementalStage::SoftwareFallback;
                return true;
            }

            const uint32_t triangleCount = mesh.indexCount / 3u;
            if (triangleCount == 0) {
                m_buildStats.fallbackReason = "Mesh contains no triangles";
                m_incrementalStage = IncrementalStage::SoftwareFallback;
                return true;
            }

            auto tri = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            tri.vertexBuffer = mesh.vertexBuffer;
            tri.vertexStride = mesh.vertexStride;
            tri.vertexBufferOffset = 0;
            tri.vertexFormat = MTLAttributeFormatFloat3;
            tri.indexBuffer = mesh.indexBuffer;
            tri.indexBufferOffset = 0;
            tri.indexType = MTLIndexTypeUInt32;
            tri.triangleCount = triangleCount;
            tri.opaque = YES;

            auto primDesc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
            primDesc.geometryDescriptors = @[ tri ];
            primDesc.usage = accelerationUsage;
            [m_incrementalPrimitiveDescs addObject:primDesc];

            MTLAccelerationStructureSizes sizes =
                [input.device accelerationStructureSizesWithDescriptor:primDesc];
            m_incrementalBlasSizes.push_back(sizes);
            m_incrementalMaxBlasScratch =
                std::max(m_incrementalMaxBlasScratch, sizes.buildScratchBufferSize);
            m_incrementalMaxScratch =
                std::max(m_incrementalMaxScratch, sizes.buildScratchBufferSize);
            m_incrementalTotalBlasBytes += static_cast<uint64_t>(sizes.accelerationStructureSize);
            m_incrementalOriginalBlasBytes +=
                static_cast<uint64_t>(sizes.accelerationStructureSize);
            m_incrementalBlasFinalSizes.push_back(
                static_cast<uint64_t>(sizes.accelerationStructureSize));

            id<MTLAccelerationStructure> blas =
                [input.device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
            if (!blas) {
                m_buildStats.fallbackReason = "Failed to allocate BLAS acceleration structure";
                m_incrementalStage = IncrementalStage::SoftwareFallback;
                return true;
            }
            [m_blasHandles addObject:blas];
        }

        if (m_incrementalTotalPrimitiveCount == 0u) {
            m_buildStats.fallbackReason = "No triangles found while building BLAS";
            m_incrementalStage = IncrementalStage::SoftwareFallback;
            return true;
        }

        ensureScratchBuffer(input.device, m_incrementalMaxScratch);
        constexpr NSUInteger kBlasBatchSize = kIncrementalBlasBatchSize;
        m_incrementalBatchCount =
            (static_cast<NSUInteger>(m_incrementalPrimitiveDescs.count) + kBlasBatchSize - 1u) /
            kBlasBatchSize;
        m_incrementalBlasStart = CFAbsoluteTimeGetCurrent();
        m_incrementalStage = IncrementalStage::BuildBLASBatches;
        PathTracerLoadMemory::Log("BLAS batches start", static_cast<uint64_t>(m_incrementalInput.device.currentAllocatedSize));
        return true;
    }

    bool stepIncrementalRebuild(IntersectionProvider& outProvider,
                                SceneAccelBuildProgress& outProgress) override {
        outProgress = SceneAccelBuildProgress{};

        if (m_incrementalStage == IncrementalStage::Idle) {
            outProgress.complete = true;
            return true;
        }

        if (m_incrementalStage == IncrementalStage::SoftwareFallback) {
            fallbackToSoftware(m_incrementalInput, outProvider);
            m_incrementalStage = IncrementalStage::Idle;
            outProgress.complete = true;
            return true;
        }

        id<MTLCommandQueue> queue =
            m_incrementalInput.commandQueue ? m_incrementalInput.commandQueue : m_commandQueue;
        if (!queue) {
            fallbackToSoftware(m_incrementalInput, outProvider);
            m_incrementalStage = IncrementalStage::Idle;
            outProgress.complete = true;
            return true;
        }

        auto fallbackAndComplete = [&]() -> bool {
            // Orphan current signals so any in-flight handler writes to a dead struct.
            m_buildSignals = std::make_shared<PendingBuildSignals>();
            fallbackToSoftware(m_incrementalInput, outProvider);
            m_incrementalStage = IncrementalStage::Idle;
            outProgress.complete = true;
            return true;
        };

        if (m_incrementalStage == IncrementalStage::BuildBLASBatches) {
            constexpr NSUInteger kBlasBatchSize = kIncrementalBlasBatchSize;
            const NSUInteger batchIndex = m_incrementalCurrentBatch;
            const NSUInteger batchStart = batchIndex * kBlasBatchSize;
            const NSUInteger batchEnd =
                std::min<NSUInteger>(m_incrementalPrimitiveDescs.count, batchStart + kBlasBatchSize);

            id<MTLCommandBuffer> batchCommandBuffer = [queue commandBuffer];
            if (!batchCommandBuffer) {
                m_buildStats.fallbackReason = "Failed to allocate Metal command buffer for BLAS batch";
                return fallbackAndComplete();
            }
            batchCommandBuffer.label = [NSString stringWithFormat:@"BLAS Batch %lu/%lu",
                                        static_cast<unsigned long>(batchIndex + 1u),
                                        static_cast<unsigned long>(m_incrementalBatchCount)];
            id<MTLAccelerationStructureCommandEncoder> batchEncoder =
                [batchCommandBuffer accelerationStructureCommandEncoder];
            if (!batchEncoder) {
                m_buildStats.fallbackReason =
                    "Failed to create acceleration structure encoder for BLAS batch";
                return fallbackAndComplete();
            }

            for (NSUInteger i = batchStart; i < batchEnd; ++i) {
                const uint32_t sourceMeshIndex = m_incrementalBlasSourceMeshIndices[i];
                [batchEncoder useResource:m_incrementalInput.meshes[sourceMeshIndex].vertexBuffer
                                    usage:MTLResourceUsageRead];
                [batchEncoder useResource:m_incrementalInput.meshes[sourceMeshIndex].indexBuffer
                                    usage:MTLResourceUsageRead];
                [batchEncoder useResource:(id<MTLAccelerationStructure>)m_blasHandles[i]
                                    usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [batchEncoder buildAccelerationStructure:(id<MTLAccelerationStructure>)m_blasHandles[i]
                                              descriptor:m_incrementalPrimitiveDescs[i]
                                           scratchBuffer:m_scratchBuffer
                                     scratchBufferOffset:0];
            }

            [batchEncoder endEncoding];
            m_buildSignals->batchFinished.store(false, std::memory_order_release);
            m_buildSignals->batchSucceeded.store(false, std::memory_order_release);
            {
                // Capture the shared_ptr by value so the handler is safe even if
                // MetalRtAccel is destroyed before the command buffer completes.
                auto signals = m_buildSignals;
                [batchCommandBuffer addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                    const bool ok =
                        (cb.status == MTLCommandBufferStatusCompleted) && (cb.error == nil);
                    signals->batchSucceeded.store(ok, std::memory_order_release);
                    signals->batchFinished.store(true, std::memory_order_release);
                }];
            }
            [batchCommandBuffer commit];
            m_incrementalStage = IncrementalStage::AwaitBLASBatch;
            outProgress.blasBatchesDone = static_cast<uint32_t>(m_incrementalCurrentBatch);
            outProgress.blasBatchesTotal = static_cast<uint32_t>(m_incrementalBatchCount);
            return true;
        }

        if (m_incrementalStage == IncrementalStage::AwaitBLASBatch) {
            if (m_buildSignals->batchFinished.load(std::memory_order_acquire)) {
                if (!m_buildSignals->batchSucceeded.load(std::memory_order_acquire)) {
                    m_buildStats.fallbackReason = "Metal BLAS batch build did not complete successfully";
                    return fallbackAndComplete();
                }
                ++m_incrementalCurrentBatch;
                PathTracerLoadMemory::Log("BLAS batch built, before compaction", static_cast<uint64_t>(m_incrementalInput.device.currentAllocatedSize));
                if (ShouldCompactBuildPolicy(m_incrementalBuildPolicy)) {
                    const NSUInteger completedBatch = m_incrementalCurrentBatch - 1u;
                    constexpr NSUInteger kBlasBatchSize = kIncrementalBlasBatchSize;
                    const NSUInteger batchStart = completedBatch * kBlasBatchSize;
                    const NSUInteger batchEnd =
                        std::min<NSUInteger>(m_blasHandles.count, batchStart + kBlasBatchSize);
                    for (NSUInteger i = batchStart; i < batchEnd; ++i) {
                        id<MTLAccelerationStructure> original =
                            (id<MTLAccelerationStructure>)m_blasHandles[i];
                        const uint64_t originalBytes =
                            (i < m_incrementalBlasFinalSizes.size())
                                ? m_incrementalBlasFinalSizes[i]
                                : static_cast<uint64_t>(original ? original.allocatedSize : 0u);
                        id<MTLAccelerationStructure> compacted = original;
                        uint64_t compactedBytes = originalBytes;
                        if (CompactAccelerationStructureIfBeneficial(m_incrementalInput.device,
                                                                    queue,
                                                                    original,
                                                                    static_cast<NSUInteger>(originalBytes),
                                                                    &compacted,
                                                                    &compactedBytes)) {
                            if (compacted && compacted != original) {
                                [m_blasHandles replaceObjectAtIndex:i withObject:compacted];
                            }
                            if (i < m_incrementalBlasFinalSizes.size()) {
                                m_incrementalBlasFinalSizes[i] = compactedBytes;
                            }
                        } else if (m_incrementalCompactionWarning.find("BLAS compaction unavailable") ==
                                   std::string::npos) {
                            m_incrementalCompactionWarning +=
                                "; BLAS compaction unavailable for at least one structure, using un-compacted AS";
                        }
                    }
                }
                outProgress.blasBatchesDone = static_cast<uint32_t>(m_incrementalCurrentBatch);
                outProgress.blasBatchesTotal = static_cast<uint32_t>(m_incrementalBatchCount);
                if (m_incrementalCurrentBatch >= m_incrementalBatchCount) {
                    m_buildStats.blasBuildMs =
                        (CFAbsoluteTimeGetCurrent() - m_incrementalBlasStart) * 1000.0;
                    m_incrementalStage = IncrementalStage::BuildTLAS;
                    PathTracerLoadMemory::Log("BLASes built and compacted", static_cast<uint64_t>(m_incrementalInput.device.currentAllocatedSize));
                } else {
                    m_incrementalStage = IncrementalStage::BuildBLASBatches;
                }
            }
            outProgress.blasBatchesDone = static_cast<uint32_t>(m_incrementalCurrentBatch);
            outProgress.blasBatchesTotal = static_cast<uint32_t>(m_incrementalBatchCount);
            return true;
        }

        if (m_incrementalStage == IncrementalStage::BuildTLAS) {
            const uint32_t meshCount = m_incrementalInput.meshCount;
            std::vector<MTLAccelerationStructureUserIDInstanceDescriptor> instanceDescriptors(meshCount);
            for (uint32_t i = 0; i < meshCount; ++i) {
                const SceneAccelMeshInput& mesh = m_incrementalInput.meshes[i];
                MTLAccelerationStructureUserIDInstanceDescriptor descriptor{};
                descriptor.transformationMatrix = ToPackedTransform(mesh.localToWorldTransform);
                descriptor.options = MTLAccelerationStructureInstanceOptionOpaque |
                                     MTLAccelerationStructureInstanceOptionDisableTriangleCulling |
                                     MTLAccelerationStructureInstanceOptionTriangleFrontFacingWindingCounterClockwise;
                descriptor.mask = 0xFF;
                descriptor.intersectionFunctionTableOffset = 0;
                descriptor.accelerationStructureIndex =
                    (i < m_incrementalInstanceToBlasIndex.size()) ? m_incrementalInstanceToBlasIndex[i] : i;
                descriptor.userID = i;
                instanceDescriptors[i] = descriptor;
            }

            const NSUInteger instanceDataSize = static_cast<NSUInteger>(
                instanceDescriptors.size() * sizeof(MTLAccelerationStructureUserIDInstanceDescriptor));
            m_instanceBuffer =
                [m_incrementalInput.device newBufferWithLength:instanceDataSize
                                                       options:MTLResourceStorageModeShared];
            if (!m_instanceBuffer) {
                m_buildStats.fallbackReason = "Failed to allocate TLAS instance buffer";
                return fallbackAndComplete();
            }
            memcpy([m_instanceBuffer contents], instanceDescriptors.data(), instanceDataSize);

            if (meshCount > 0) {
                const NSUInteger userIdBytes = static_cast<NSUInteger>(meshCount * sizeof(uint32_t));
                m_instanceUserIdBuffer =
                    [m_incrementalInput.device newBufferWithLength:userIdBytes
                                                           options:MTLResourceStorageModeShared];
                if (!m_instanceUserIdBuffer) {
                    m_buildStats.fallbackReason = "Failed to allocate instance user ID buffer";
                    return fallbackAndComplete();
                }
                uint32_t* ids = reinterpret_cast<uint32_t*>([m_instanceUserIdBuffer contents]);
                for (uint32_t i = 0; i < meshCount; ++i) {
                    ids[i] = i;
                }
            } else {
                m_instanceUserIdBuffer = nil;
            }

            auto tlasDesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
            tlasDesc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
            tlasDesc.instanceDescriptorBuffer = m_instanceBuffer;
            tlasDesc.instanceDescriptorStride = sizeof(MTLAccelerationStructureUserIDInstanceDescriptor);
            tlasDesc.instanceCount = meshCount;
            tlasDesc.instancedAccelerationStructures = m_blasHandles;
            tlasDesc.usage = MetalUsageForBuildPolicy(m_incrementalBuildPolicy);

            m_incrementalTlasStart = CFAbsoluteTimeGetCurrent();
            MTLAccelerationStructureSizes tlasSizes =
                [m_incrementalInput.device accelerationStructureSizesWithDescriptor:tlasDesc];
            m_incrementalTlasSizeBytes = static_cast<uint64_t>(tlasSizes.accelerationStructureSize);
            m_incrementalTlasScratch = tlasSizes.buildScratchBufferSize;
            m_incrementalMaxScratch =
                std::max(m_incrementalMaxScratch, tlasSizes.buildScratchBufferSize);
            ensureScratchBuffer(m_incrementalInput.device, m_incrementalMaxScratch);

            m_tlas =
                [m_incrementalInput.device newAccelerationStructureWithSize:tlasSizes.accelerationStructureSize];
            if (!m_tlas) {
                m_buildStats.fallbackReason = "Failed to allocate TLAS";
                return fallbackAndComplete();
            }

            id<MTLCommandBuffer> tlasCommandBuffer = [queue commandBuffer];
            if (!tlasCommandBuffer) {
                m_buildStats.fallbackReason = "Failed to allocate Metal command buffer for TLAS build";
                return fallbackAndComplete();
            }
            tlasCommandBuffer.label = @"TLAS Build";
            id<MTLAccelerationStructureCommandEncoder> tlasEncoder =
                [tlasCommandBuffer accelerationStructureCommandEncoder];
            if (!tlasEncoder) {
                m_buildStats.fallbackReason =
                    "Failed to create acceleration structure encoder for TLAS build";
                return fallbackAndComplete();
            }
            [tlasEncoder useResource:m_instanceBuffer usage:MTLResourceUsageRead];
            [tlasEncoder useResource:m_tlas usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [tlasEncoder buildAccelerationStructure:m_tlas
                                         descriptor:tlasDesc
                                      scratchBuffer:m_scratchBuffer
                                scratchBufferOffset:0];
            [tlasEncoder endEncoding];
            m_buildSignals->tlasFinished.store(false, std::memory_order_release);
            m_buildSignals->tlasSucceeded.store(false, std::memory_order_release);
            {
                // Capture the shared_ptr by value for the same use-after-free safety.
                auto signals = m_buildSignals;
                [tlasCommandBuffer addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                    const bool ok =
                        (cb.status == MTLCommandBufferStatusCompleted) && (cb.error == nil);
                    signals->tlasSucceeded.store(ok, std::memory_order_release);
                    signals->tlasFinished.store(true, std::memory_order_release);
                }];
            }
            [tlasCommandBuffer commit];
            m_incrementalStage = IncrementalStage::AwaitTLAS;
            PathTracerLoadMemory::Log("TLAS encoded", static_cast<uint64_t>(m_incrementalInput.device.currentAllocatedSize));
            outProgress.blasBatchesDone = static_cast<uint32_t>(m_incrementalBatchCount);
            outProgress.blasBatchesTotal = static_cast<uint32_t>(m_incrementalBatchCount);
            return true;
        }

        if (m_incrementalStage == IncrementalStage::AwaitTLAS) {
            const uint32_t meshCount = m_incrementalInput.meshCount;
            if (!m_buildSignals->tlasFinished.load(std::memory_order_acquire)) {
                outProgress.blasBatchesDone = static_cast<uint32_t>(m_incrementalBatchCount);
                outProgress.blasBatchesTotal = static_cast<uint32_t>(m_incrementalBatchCount);
                return true;
            }

            m_buildStats.tlasBuildMs = (CFAbsoluteTimeGetCurrent() - m_incrementalTlasStart) * 1000.0;
            if (!m_buildSignals->tlasSucceeded.load(std::memory_order_acquire)) {
                m_buildStats.fallbackReason = "Metal TLAS build did not complete successfully";
                return fallbackAndComplete();
            }

            m_instanceCount = meshCount;
            m_primitiveCount = m_incrementalTotalPrimitiveCount;
            m_buildStats.usedHardwareRaytracing = true;
            m_buildStats.primitiveCount = m_incrementalTotalPrimitiveCount;
            m_buildStats.instanceCount = meshCount;
            m_buildStats.blasCount = static_cast<uint32_t>(m_blasHandles.count);
            m_buildStats.blasMemoryBytes = m_incrementalTotalBlasBytes;
            m_buildStats.tlasMemoryBytes = m_incrementalTlasSizeBytes;
            m_buildStats.scratchMemoryBytes = static_cast<uint64_t>(m_incrementalMaxScratch);
            m_buildStats.blasScratchMemoryBytes = static_cast<uint64_t>(m_incrementalMaxBlasScratch);
            m_buildStats.tlasScratchMemoryBytes = static_cast<uint64_t>(m_incrementalTlasScratch);
            m_buildStats.retainedScratchMemoryBytes = 0u;
            if (ShouldCompactBuildPolicy(m_incrementalBuildPolicy)) {
                uint64_t compactedBlasBytes = 0u;
                for (uint64_t bytes : m_incrementalBlasFinalSizes) {
                    compactedBlasBytes += bytes;
                }
                if (compactedBlasBytes > 0u) {
                    m_buildStats.blasMemoryBytes = compactedBlasBytes;
                    m_incrementalTotalBlasBytes = compactedBlasBytes;
                }
            }
            HardwareBuildPlan completedPlan{};
            completedPlan.instanceToBlasIndex = m_incrementalInstanceToBlasIndex;
            completedPlan.instancePrimitiveCount = m_incrementalTotalPrimitiveCount;
            completedPlan.uniqueGeometryBytes = m_incrementalUniqueGeometryBytes;
            PopulateHardwarePolicyStats(m_buildStats,
                                        m_incrementalBuildPolicy,
                                        completedPlan,
                                        m_incrementalInput);
            if (!m_incrementalCompactionWarning.empty()) {
                m_buildStats.buildPolicyReason += m_incrementalCompactionWarning;
            }
            if (ShouldCompactBuildPolicy(m_incrementalBuildPolicy) &&
                m_incrementalOriginalBlasBytes > 0u &&
                m_buildStats.blasMemoryBytes > 0u) {
                m_buildStats.blasCompactionRatio =
                    static_cast<double>(m_buildStats.blasMemoryBytes) /
                    static_cast<double>(m_incrementalOriginalBlasBytes);
            } else {
                m_buildStats.blasCompactionRatio = 1.0;
            }

            if (ShouldCompactBuildPolicy(m_incrementalBuildPolicy) && m_tlas) {
                id<MTLAccelerationStructure> compactedTlas = m_tlas;
                uint64_t compactedTlasBytes = m_incrementalTlasSizeBytes;
                if (CompactAccelerationStructureIfBeneficial(m_incrementalInput.device,
                                                            queue,
                                                            m_tlas,
                                                            static_cast<NSUInteger>(m_incrementalTlasSizeBytes),
                                                            &compactedTlas,
                                                            &compactedTlasBytes)) {
                    if (compactedTlas) {
                        m_tlas = compactedTlas;
                    }
                    if (m_incrementalTlasSizeBytes > 0u && compactedTlasBytes > 0u) {
                        m_buildStats.tlasCompactionRatio =
                            static_cast<double>(compactedTlasBytes) /
                            static_cast<double>(m_incrementalTlasSizeBytes);
                    } else {
                        m_buildStats.tlasCompactionRatio = 1.0;
                    }
                    m_incrementalTlasSizeBytes = compactedTlasBytes;
                    m_buildStats.tlasMemoryBytes = compactedTlasBytes;
                } else {
                    m_buildStats.tlasCompactionRatio = 1.0;
                    if (m_buildStats.buildPolicyReason.find("TLAS compaction unavailable") ==
                        std::string::npos) {
                        m_buildStats.buildPolicyReason +=
                            "; TLAS compaction unavailable, using un-compacted AS";
                    }
                }
            } else {
                m_buildStats.tlasCompactionRatio = 1.0;
            }

            uint64_t totalBlasAllocatedBytes = 0u;
            for (id<MTLAccelerationStructure> blasHandle in m_blasHandles) {
                if (blasHandle && [blasHandle respondsToSelector:@selector(allocatedSize)]) {
                    totalBlasAllocatedBytes += static_cast<uint64_t>(blasHandle.allocatedSize);
                }
            }
            uint64_t tlasAllocatedBytes = 0u;
            if (m_tlas && [m_tlas respondsToSelector:@selector(allocatedSize)]) {
                tlasAllocatedBytes = static_cast<uint64_t>(m_tlas.allocatedSize);
            }
            m_buildStats.blasAllocatedMemoryBytes = totalBlasAllocatedBytes;
            m_buildStats.tlasAllocatedMemoryBytes = tlasAllocatedBytes;

            outProvider.mode = PathTracerShaderTypes::IntersectionMode::HardwareRayTracing;
            outProvider.software = SoftwareBvhResources{};
            outProvider.hardware = HardwareRtResources{};
            outProvider.hardware.tlas = m_tlas;
            outProvider.hardware.instanceBuffer = m_instanceBuffer;
            outProvider.hardware.instanceUserIDBuffer = m_instanceUserIdBuffer;
            outProvider.hardware.scratchBuffer = nil;
            outProvider.hardware.instanceCount = m_instanceCount;
            outProvider.hardware.blasCount = static_cast<uint32_t>(m_blasHandles.count);
            outProvider.hardware.blas =
                m_blasHandles.count > 0 ? (MTLAccelerationStructureHandle)m_blasHandles[0] : nil;
            outProvider.hardware.blasHandles.clear();
            for (id<MTLAccelerationStructure> blasHandle in m_blasHandles) {
                outProvider.hardware.blasHandles.push_back((__bridge void*)blasHandle);
            }

            // The hardware debug fallbacks need the software BVH from the first frame. Other passes that trace in
            // software on a hardware run build it on first use (SceneResources::ensureSoftwareFallbackBvh).
            if (m_incrementalInput.buildSoftwareFallbackForHardwareDebug && m_softwareFallback) {
                rebuildSoftwareFallbackKeepingHardware(m_incrementalInput, outProvider);
            }

            m_mode = PathTracerShaderTypes::IntersectionMode::HardwareRayTracing;
            m_incrementalStage = IncrementalStage::Idle;
            m_scratchBuffer = nil;
            outProgress.blasBatchesDone = static_cast<uint32_t>(m_incrementalBatchCount);
            outProgress.blasBatchesTotal = static_cast<uint32_t>(m_incrementalBatchCount);
            outProgress.complete = true;
            return true;
        }

        outProgress.complete = true;
        m_incrementalStage = IncrementalStage::Idle;
        return true;
    }

    bool incrementalRebuildActive() const override {
        return m_incrementalStage != IncrementalStage::Idle;
    }

    void clear() override {
        releaseHardwareResources();
        if (m_softwareFallback) {
            m_softwareFallback->clear();
        }
        m_mode = PathTracerShaderTypes::IntersectionMode::SoftwareBVH;
        m_primitiveCount = 0;
        m_buildStats = SceneAccelBuildStats{};
        m_incrementalInput = SceneAccelBuildInput{};
        m_incrementalPrimitiveDescs = nil;
        m_incrementalBlasSizes.clear();
        m_incrementalStage = IncrementalStage::Idle;
        m_incrementalTotalBlasBytes = 0u;
        m_incrementalOriginalBlasBytes = 0u;
        m_incrementalUniqueGeometryBytes = 0u;
        m_incrementalMaxScratch = 0u;
        m_incrementalMaxBlasScratch = 0u;
        m_incrementalTlasScratch = 0u;
        m_incrementalTotalPrimitiveCount = 0u;
        m_incrementalBlasSourceMeshIndices.clear();
        m_incrementalInstanceToBlasIndex.clear();
        m_incrementalBlasFinalSizes.clear();
        m_incrementalCompactionWarning.clear();
        m_incrementalCurrentBatch = 0u;
        m_incrementalBatchCount = 0u;
        m_incrementalBlasStart = 0.0;
        m_incrementalTlasStart = 0.0;
        m_incrementalTlasSizeBytes = 0u;
        m_buildSignals = std::make_shared<PendingBuildSignals>();
    }

    PathTracerShaderTypes::IntersectionMode mode() const override {
        return m_mode;
    }

    uint32_t primitiveCount() const override {
        return m_primitiveCount;
    }

    const SceneAccelBuildStats& buildStats() const override {
        return m_buildStats;
    }

    bool buildSoftwareFallback(const SceneAccelBuildInput& input, IntersectionProvider& outProvider) override {
        if (!m_softwareFallback || m_mode != PathTracerShaderTypes::IntersectionMode::HardwareRayTracing ||
            incrementalRebuildActive() || !m_tlas) {
            return false;
        }
        rebuildSoftwareFallbackKeepingHardware(input, outProvider);
        return true;
    }

    bool softwareFallbackBuilt() const override {
        return m_softwareFallbackBuilt;
    }

private:
    enum class IncrementalStage : uint8_t {
        Idle = 0,
        SoftwareFallback,
        BuildBLASBatches,
        AwaitBLASBatch,
        BuildTLAS,
        AwaitTLAS,
    };

    bool buildHardware(const SceneAccelBuildInput& input,
                       IntersectionProvider& outProvider) {
        releaseHardwareResources();
        m_buildStats = SceneAccelBuildStats{};
        m_buildStats.usedHardwareRaytracing = true;

        id<MTLCommandQueue> queue = input.commandQueue ? input.commandQueue : m_commandQueue;
        if (!queue) {
            m_buildStats.fallbackReason = "Metal command queue unavailable for hardware ray tracing";
            return false;
        }

        const uint32_t meshCount = input.meshCount;
        if (meshCount == 0) {
            m_buildStats.fallbackReason = "No mesh instances available for hardware ray tracing";
            return false;
        }
        const HardwareBuildPlan plan = BuildHardwareBuildPlan(input);
        const SceneAccelBuildPolicy buildPolicy = SelectHardwareBuildPolicy(input, plan);
        const MTLAccelerationStructureUsage accelerationUsage =
            MetalUsageForBuildPolicy(buildPolicy);
        const uint32_t uniqueMeshCount = static_cast<uint32_t>(plan.uniqueMeshIndices.size());

        auto fail = [&](const char* message) -> bool {
            if (message) {
                NSLog(@"MetalRtAccel::buildHardware - %s", message);
                m_buildStats.fallbackReason = message;
            }
            releaseHardwareResources();
            return false;
        };

        std::vector<MTLPrimitiveAccelerationStructureDescriptor*> primitiveDescs;
        primitiveDescs.reserve(uniqueMeshCount);
        std::vector<MTLAccelerationStructureSizes> blasSizes;
        blasSizes.reserve(uniqueMeshCount);
        std::vector<uint32_t> blasSourceMeshIndices;
        blasSourceMeshIndices.reserve(uniqueMeshCount);
        uint64_t totalBlasBytes = 0;

        NSUInteger maxScratch = 0;
        NSUInteger maxBlasScratch = 0;
        for (uint32_t uniqueIndex = 0; uniqueIndex < uniqueMeshCount; ++uniqueIndex) {
            const uint32_t meshIndex = plan.uniqueMeshIndices[uniqueIndex];
            const SceneAccelMeshInput& mesh = input.meshes[meshIndex];

            if (!mesh.vertexBuffer || !mesh.indexBuffer || mesh.vertexCount == 0 || mesh.indexCount < 3) {
                return fail("Invalid mesh data for BLAS build");
            }

            const uint32_t triangleCount = mesh.indexCount / 3;
            if (triangleCount == 0) {
                return fail("Mesh contains no triangles");
            }

            auto tri = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            tri.vertexBuffer = mesh.vertexBuffer;
            tri.vertexStride = mesh.vertexStride;
            tri.vertexBufferOffset = 0;
            tri.vertexFormat = MTLAttributeFormatFloat3;
            tri.indexBuffer = mesh.indexBuffer;
            tri.indexBufferOffset = 0;
            tri.indexType = MTLIndexTypeUInt32;
            tri.triangleCount = triangleCount;
            tri.opaque = YES;

            auto primDesc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
            primDesc.geometryDescriptors = @[ tri ];
            primDesc.usage = accelerationUsage;
            primitiveDescs.push_back(primDesc);

            MTLAccelerationStructureSizes sizes = [input.device accelerationStructureSizesWithDescriptor:primDesc];
            maxBlasScratch = std::max(maxBlasScratch, sizes.buildScratchBufferSize);
            maxScratch = std::max(maxScratch, sizes.buildScratchBufferSize);
            blasSizes.push_back(sizes);
            totalBlasBytes += static_cast<uint64_t>(sizes.accelerationStructureSize);
            blasSourceMeshIndices.push_back(meshIndex);
        }

        if (plan.instancePrimitiveCount == 0) {
            return fail("No triangles found while building BLAS (totalPrimitiveCount == 0)");
        }

        NSLog(@"MetalRtAccel::buildHardware - starting BLAS build for %u triangles across %u mesh instances",
              plan.instancePrimitiveCount,
              meshCount);
        NSLog(@"MetalRtAccel::buildHardware - scratch requirements BLASmax=%.2f MiB",
              static_cast<double>(maxBlasScratch) / (1024.0 * 1024.0));

        if (primitiveDescs.empty()) {
            return fail("No primitive descriptors created");
        }

        ensureScratchBuffer(input.device, maxScratch);

        NSMutableArray<id<MTLAccelerationStructure>>* blasHandles =
            [NSMutableArray arrayWithCapacity:uniqueMeshCount];
        const CFAbsoluteTime blasStart = CFAbsoluteTimeGetCurrent();

        for (NSUInteger i = 0; i < primitiveDescs.size(); ++i) {
            MTLAccelerationStructureSizes sizes = blasSizes[i];
            id<MTLAccelerationStructure> blas =
                [input.device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
            if (!blas) {
                return fail("Failed to allocate BLAS acceleration structure");
            }
            [blasHandles addObject:blas];
        }

        constexpr NSUInteger kBlasBatchSize = 32u;
        const NSUInteger blasBatchCount =
            (static_cast<NSUInteger>(primitiveDescs.size()) + kBlasBatchSize - 1u) / kBlasBatchSize;
        for (NSUInteger batchIndex = 0; batchIndex < blasBatchCount; ++batchIndex) {
            const NSUInteger batchStart = batchIndex * kBlasBatchSize;
            const NSUInteger batchEnd = std::min<NSUInteger>(primitiveDescs.size(), batchStart + kBlasBatchSize);

            id<MTLCommandBuffer> batchCommandBuffer = [queue commandBuffer];
            if (!batchCommandBuffer) {
                return fail("Failed to allocate Metal command buffer for BLAS batch");
            }
            batchCommandBuffer.label = [NSString stringWithFormat:@"BLAS Batch %lu/%lu",
                                        static_cast<unsigned long>(batchIndex + 1u),
                                        static_cast<unsigned long>(blasBatchCount)];
            id<MTLAccelerationStructureCommandEncoder> batchEncoder =
                [batchCommandBuffer accelerationStructureCommandEncoder];
            if (!batchEncoder) {
                [batchCommandBuffer commit];
                WaitForCommandBufferResponsive(batchCommandBuffer);
                return fail("Failed to create acceleration structure encoder for BLAS batch");
            }

            for (NSUInteger i = batchStart; i < batchEnd; ++i) {
                const uint32_t sourceMeshIndex = blasSourceMeshIndices[i];
                [batchEncoder useResource:input.meshes[sourceMeshIndex].vertexBuffer usage:MTLResourceUsageRead];
                [batchEncoder useResource:input.meshes[sourceMeshIndex].indexBuffer usage:MTLResourceUsageRead];
                [batchEncoder useResource:(id<MTLAccelerationStructure>)blasHandles[i]
                                    usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [batchEncoder buildAccelerationStructure:(id<MTLAccelerationStructure>)blasHandles[i]
                                              descriptor:primitiveDescs[i]
                                           scratchBuffer:m_scratchBuffer
                                     scratchBufferOffset:0];
            }

            [batchEncoder endEncoding];
            [batchCommandBuffer commit];
            WaitForCommandBufferResponsive(batchCommandBuffer);
            if (batchCommandBuffer.status != MTLCommandBufferStatusCompleted || batchCommandBuffer.error) {
                m_buildStats.fallbackReason = "Metal BLAS batch build did not complete successfully";
                releaseHardwareResources();
                return false;
            }
            LoadEventPump::PumpIfDue();
        }
        m_buildStats.blasBuildMs = (CFAbsoluteTimeGetCurrent() - blasStart) * 1000.0;

        std::vector<MTLAccelerationStructureUserIDInstanceDescriptor> instanceDescriptors(meshCount);
        for (uint32_t i = 0; i < meshCount; ++i) {
            const SceneAccelMeshInput& mesh = input.meshes[i];
            MTLAccelerationStructureUserIDInstanceDescriptor descriptor{};
            descriptor.transformationMatrix = ToPackedTransform(mesh.localToWorldTransform);
            descriptor.options = MTLAccelerationStructureInstanceOptionOpaque |
                                  MTLAccelerationStructureInstanceOptionDisableTriangleCulling |
                                  MTLAccelerationStructureInstanceOptionTriangleFrontFacingWindingCounterClockwise;
            descriptor.mask = 0xFF;
            descriptor.intersectionFunctionTableOffset = 0;
            descriptor.accelerationStructureIndex = plan.instanceToBlasIndex[i];
            descriptor.userID = i;
            instanceDescriptors[i] = descriptor;
        }

        const NSUInteger instanceDataSize =
            static_cast<NSUInteger>(instanceDescriptors.size() * sizeof(MTLAccelerationStructureUserIDInstanceDescriptor));
        m_instanceBuffer = [input.device newBufferWithLength:instanceDataSize
                                                     options:MTLResourceStorageModeShared];
        if (!m_instanceBuffer) {
            return fail("Failed to allocate TLAS instance buffer");
        }

        memcpy([m_instanceBuffer contents], instanceDescriptors.data(), instanceDataSize);

        if (meshCount > 0) {
            const NSUInteger userIdBytes = static_cast<NSUInteger>(meshCount * sizeof(uint32_t));
            m_instanceUserIdBuffer = [input.device newBufferWithLength:userIdBytes
                                                               options:MTLResourceStorageModeShared];
            if (!m_instanceUserIdBuffer) {
                return fail("Failed to allocate instance user ID buffer");
            }
            uint32_t* ids = reinterpret_cast<uint32_t*>([m_instanceUserIdBuffer contents]);
            for (uint32_t i = 0; i < meshCount; ++i) {
                ids[i] = i;
            }
        } else {
            m_instanceUserIdBuffer = nil;
        }

        auto tlasDesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
        tlasDesc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
        tlasDesc.instanceDescriptorBuffer = m_instanceBuffer;
        tlasDesc.instanceDescriptorStride = sizeof(MTLAccelerationStructureUserIDInstanceDescriptor);
        tlasDesc.instanceCount = meshCount;
        tlasDesc.instancedAccelerationStructures = blasHandles;
        tlasDesc.usage = accelerationUsage;

        const CFAbsoluteTime tlasStart = CFAbsoluteTimeGetCurrent();
        MTLAccelerationStructureSizes tlasSizes =
            [input.device accelerationStructureSizesWithDescriptor:tlasDesc];
        const NSUInteger tlasScratch = tlasSizes.buildScratchBufferSize;
        maxScratch = std::max(maxScratch, tlasSizes.buildScratchBufferSize);
        ensureScratchBuffer(input.device, maxScratch);
        NSLog(@"MetalRtAccel::buildHardware - scratch requirements TLAS=%.2f MiB peakAllocated=%.2f MiB",
              static_cast<double>(tlasScratch) / (1024.0 * 1024.0),
              static_cast<double>(maxScratch) / (1024.0 * 1024.0));

        m_tlas = [input.device newAccelerationStructureWithSize:tlasSizes.accelerationStructureSize];
        if (!m_tlas) {
            return fail("Failed to allocate TLAS");
        }

        id<MTLCommandBuffer> tlasCommandBuffer = [queue commandBuffer];
        if (!tlasCommandBuffer) {
            return fail("Failed to allocate Metal command buffer for TLAS build");
        }
        tlasCommandBuffer.label = @"TLAS Build";
        id<MTLAccelerationStructureCommandEncoder> tlasEncoder =
            [tlasCommandBuffer accelerationStructureCommandEncoder];
        if (!tlasEncoder) {
            [tlasCommandBuffer commit];
            WaitForCommandBufferResponsive(tlasCommandBuffer);
            return fail("Failed to create acceleration structure encoder for TLAS build");
        }
        [tlasEncoder useResource:m_instanceBuffer usage:MTLResourceUsageRead];
        [tlasEncoder useResource:m_tlas usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [tlasEncoder buildAccelerationStructure:m_tlas
                                     descriptor:tlasDesc
                                  scratchBuffer:m_scratchBuffer
                            scratchBufferOffset:0];
        [tlasEncoder endEncoding];
        [tlasCommandBuffer commit];
        WaitForCommandBufferResponsive(tlasCommandBuffer);
        m_buildStats.tlasBuildMs = (CFAbsoluteTimeGetCurrent() - tlasStart) * 1000.0;

        m_instanceCount = meshCount;

        NSLog(@"MetalRtAccel::buildHardware - submitted TLAS build (%u instances, %u total primitives)",
              meshCount,
              plan.instancePrimitiveCount);

        if (tlasCommandBuffer.status != MTLCommandBufferStatusCompleted || tlasCommandBuffer.error) {
            m_buildStats.fallbackReason = "Metal TLAS build did not complete successfully";
            releaseHardwareResources();
            return false;
        }

        m_blasHandles = [blasHandles mutableCopy];
        m_primitiveCount = plan.instancePrimitiveCount;
        m_buildStats.primitiveCount = plan.instancePrimitiveCount;
        m_buildStats.instanceCount = meshCount;
        m_buildStats.blasCount = static_cast<uint32_t>(blasHandles.count);
        m_buildStats.blasMemoryBytes = totalBlasBytes;
        m_buildStats.tlasMemoryBytes = static_cast<uint64_t>(tlasSizes.accelerationStructureSize);
        m_buildStats.scratchMemoryBytes = static_cast<uint64_t>(maxScratch);
        m_buildStats.blasScratchMemoryBytes = static_cast<uint64_t>(maxBlasScratch);
        m_buildStats.tlasScratchMemoryBytes = static_cast<uint64_t>(tlasScratch);
        m_buildStats.retainedScratchMemoryBytes = 0u;
        PopulateHardwarePolicyStats(m_buildStats, buildPolicy, plan, input);

        uint64_t totalBlasAllocatedBytes = 0u;
        for (id<MTLAccelerationStructure> blasHandle in blasHandles) {
            if (blasHandle && [blasHandle respondsToSelector:@selector(allocatedSize)]) {
                totalBlasAllocatedBytes += static_cast<uint64_t>(blasHandle.allocatedSize);
            }
        }
        uint64_t tlasAllocatedBytes = 0u;
        if (m_tlas && [m_tlas respondsToSelector:@selector(allocatedSize)]) {
            tlasAllocatedBytes = static_cast<uint64_t>(m_tlas.allocatedSize);
        }
        m_buildStats.blasAllocatedMemoryBytes = totalBlasAllocatedBytes;
        m_buildStats.tlasAllocatedMemoryBytes = tlasAllocatedBytes;
        NSLog(@"[AS] total BLAS allocated: %.2f MiB across %u structures",
              static_cast<double>(totalBlasAllocatedBytes) / (1024.0 * 1024.0),
              static_cast<unsigned>(blasHandles.count));
        NSLog(@"[AS] TLAS allocated: %.2f MiB",
              static_cast<double>(tlasAllocatedBytes) / (1024.0 * 1024.0));

        outProvider.mode = PathTracerShaderTypes::IntersectionMode::HardwareRayTracing;
        outProvider.software = SoftwareBvhResources{};
        outProvider.hardware = HardwareRtResources{};
        outProvider.hardware.tlas = m_tlas;
        outProvider.hardware.instanceBuffer = m_instanceBuffer;
        outProvider.hardware.instanceUserIDBuffer = m_instanceUserIdBuffer;
        outProvider.hardware.scratchBuffer = nil;
        outProvider.hardware.instanceCount = m_instanceCount;
        outProvider.hardware.blasCount = static_cast<uint32_t>(m_blasHandles.count);
        outProvider.hardware.blas = m_blasHandles.count > 0 ? (MTLAccelerationStructureHandle)m_blasHandles[0] : nil;
        // Added: record all BLAS handles for encoder resource usage later.
        outProvider.hardware.blasHandles.clear();
        for (id<MTLAccelerationStructure> blasHandle in m_blasHandles) {
            outProvider.hardware.blasHandles.push_back((__bridge void*)blasHandle);
        }

        if (m_scratchBuffer) {
            NSLog(@"MetalRtAccel::buildHardware - releasing scratch buffer after build (%.2f MiB)",
                  static_cast<double>(m_scratchBuffer.length) / (1024.0 * 1024.0));
        }
        m_scratchBuffer = nil;

        // As in the incremental build: only the hardware debug fallbacks build the software BVH here; other passes
        // build it on first use.
        if (input.buildSoftwareFallbackForHardwareDebug && m_softwareFallback) {
            rebuildSoftwareFallbackKeepingHardware(input, outProvider);
        }

        NSLog(@"MetalRtAccel::buildHardware - TLAS ready (blasCount=%u, instanceCount=%u, primitiveCount=%u)",
              outProvider.hardware.blasCount,
              outProvider.hardware.instanceCount,
              m_primitiveCount);

        return true;
    }

    void fallbackToSoftware(const SceneAccelBuildInput& input,
                            IntersectionProvider& outProvider) {
        if (m_buildStats.fallbackReason.empty()) {
            if (!m_canUseHardware) {
                m_buildStats.fallbackReason = "Hardware ray tracing unsupported or disabled";
            } else if (!input.device) {
                m_buildStats.fallbackReason = "Metal device unavailable";
            } else if (!input.meshes || input.meshCount == 0) {
                m_buildStats.fallbackReason = "Scene has no mesh instances for hardware ray tracing";
            } else {
                m_buildStats.fallbackReason = "Hardware acceleration build failed";
            }
        }
        releaseHardwareResources();
        outProvider.hardware = HardwareRtResources{};
        if (!m_softwareFallback) {
            m_softwareFallback = std::make_unique<SoftwareBvhAccel>();
        }
        m_softwareFallback->setHardwareCompanion(false);  // the software BVH is the tracer now
        m_softwareFallback->rebuild(input, outProvider);
        m_mode = PathTracerShaderTypes::IntersectionMode::SoftwareBVH;
        m_primitiveCount = m_softwareFallback ? m_softwareFallback->primitiveCount() : 0;
        if (m_softwareFallback) {
            const std::string fallbackReason = m_buildStats.fallbackReason;
            SceneAccelBuildStats softwareStats = m_softwareFallback->buildStats();
            softwareStats.deviceSupportsHardwareRaytracing = m_canUseHardware;
            softwareStats.fallbackReason = fallbackReason;
            m_buildStats = std::move(softwareStats);
        }
    }

    void ensureScratchBuffer(MTLDeviceHandle device, NSUInteger requiredSize) {
        if (!device || requiredSize == 0) {
            return;
        }

        if (!m_scratchBuffer || m_scratchBuffer.length < requiredSize) {
            m_scratchBuffer = [device newBufferWithLength:requiredSize
                                                  options:MTLResourceStorageModePrivate];
        }
    }

    void releaseHardwareResources() {
        m_blasHandles = nil;
        m_tlas = nil;
        m_instanceBuffer = nil;
        m_instanceUserIdBuffer = nil;
        m_instanceCount = 0;
        m_scratchBuffer = nil;
        m_softwareFallbackBuilt = false;
    }

    // Builds the software BVH into outProvider.software and restores the provider's mode and hardware resources,
    // which the software build overwrites.
    void rebuildSoftwareFallbackKeepingHardware(const SceneAccelBuildInput& input,
                                                IntersectionProvider& outProvider) {
        HardwareRtResources savedHardware = outProvider.hardware;
        PathTracerShaderTypes::IntersectionMode savedMode = outProvider.mode;
        PathTracerLoadMemory::Log("software fallback BVH build start (hardware run)",
                                  static_cast<uint64_t>(input.device.currentAllocatedSize));
        m_softwareFallback->setHardwareCompanion(true);  // built next to hardware tracing: always standard
        m_softwareFallback->rebuild(input, outProvider);
        PathTracerLoadMemory::Log("software fallback BVH built (hardware run)",
                                  static_cast<uint64_t>(input.device.currentAllocatedSize));
        outProvider.hardware = savedHardware;
        outProvider.mode = savedMode;
        m_softwareFallbackBuilt = true;
    }

    MTLCommandQueueHandle m_commandQueue = nullptr;
    bool m_canUseHardware = false;
    std::unique_ptr<SoftwareBvhAccel> m_softwareFallback;
    bool m_softwareFallbackBuilt = false;
    SceneAccelBuildInput m_incrementalInput{};
    NSMutableArray<MTLPrimitiveAccelerationStructureDescriptor*>* __strong m_incrementalPrimitiveDescs = nil;
    std::vector<MTLAccelerationStructureSizes> m_incrementalBlasSizes;
    std::vector<uint32_t> m_incrementalBlasSourceMeshIndices;
    std::vector<uint32_t> m_incrementalInstanceToBlasIndex;
    IncrementalStage m_incrementalStage = IncrementalStage::Idle;
    uint64_t m_incrementalTotalBlasBytes = 0u;
    uint64_t m_incrementalOriginalBlasBytes = 0u;
    uint64_t m_incrementalUniqueGeometryBytes = 0u;
    NSUInteger m_incrementalMaxScratch = 0u;
    NSUInteger m_incrementalMaxBlasScratch = 0u;
    NSUInteger m_incrementalTlasScratch = 0u;
    uint32_t m_incrementalTotalPrimitiveCount = 0u;
    SceneAccelBuildPolicy m_incrementalBuildPolicy = SceneAccelBuildPolicy::SoftwareReference;
    std::vector<uint64_t> m_incrementalBlasFinalSizes;
    std::string m_incrementalCompactionWarning;
    NSUInteger m_incrementalCurrentBatch = 0u;
    NSUInteger m_incrementalBatchCount = 0u;
    CFAbsoluteTime m_incrementalBlasStart = 0.0;
    CFAbsoluteTime m_incrementalTlasStart = 0.0;
    uint64_t m_incrementalTlasSizeBytes = 0u;
    std::shared_ptr<PendingBuildSignals> m_buildSignals = std::make_shared<PendingBuildSignals>();

    NSMutableArray<id<MTLAccelerationStructure>>* __strong m_blasHandles = nil;
    id<MTLAccelerationStructure> __strong m_tlas = nil;
    id<MTLBuffer> __strong m_instanceBuffer = nil;
    id<MTLBuffer> __strong m_instanceUserIdBuffer = nil;
    id<MTLBuffer> __strong m_scratchBuffer = nil;

    PathTracerShaderTypes::IntersectionMode m_mode =
        PathTracerShaderTypes::IntersectionMode::SoftwareBVH;
    uint32_t m_primitiveCount = 0;
    uint32_t m_instanceCount = 0;
    SceneAccelBuildStats m_buildStats{};
};

std::unique_ptr<SceneAccel> CreateSceneAccel(const SceneAccelConfig& config) {
    if (config.hardwareRaytracingSupported && config.commandQueue) {
        return std::make_unique<MetalRtAccel>(config);
    }
    auto softwareAccel = std::make_unique<SoftwareBvhAccel>();
    softwareAccel->setKeepEstimateTrees(true);
    return softwareAccel;
}

}  // namespace PathTracer
