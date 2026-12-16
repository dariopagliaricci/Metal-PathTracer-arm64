#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <simd/simd.h>

#include "renderer/MetalHandles.h"
#include "MetalShaderTypes.h"
#include "IntersectionProvider.h"

namespace PathTracer {

struct SceneAccelMeshInput {
    MTLBufferHandle vertexBuffer = nullptr;
    MTLBufferHandle indexBuffer = nullptr;
    uint32_t vertexStride = 0;
    uint32_t vertexCount = 0;
    uint32_t indexCount = 0;
    simd::float4x4 localToWorldTransform = matrix_identity_float4x4;
    uint32_t materialIndex = 0;
};

struct SceneAccelBuildInput {
    MTLDeviceHandle device = nullptr;
    MTLCommandQueueHandle commandQueue = nullptr;
    const PathTracerShaderTypes::SphereData* spheres = nullptr;
    uint32_t sphereCount = 0;
    const SceneAccelMeshInput* meshes = nullptr;
    uint32_t meshCount = 0;
    bool buildSoftwareFallbackForHardwareDebug = false;
};

struct SceneAccelConfig {
    bool hardwareRaytracingSupported = false;
    MTLCommandQueueHandle commandQueue = nullptr;
};

enum class SceneAccelBuildPolicy : uint32_t {
    SoftwareReference = 0,
    HardwareFastBuild,
    HardwareFastTrace,
    HardwareCompactMemory,
    HardwareDynamicUpdate,
};

struct SceneAccelBuildStats {
    bool usedHardwareRaytracing = false;
    SceneAccelBuildPolicy buildPolicy = SceneAccelBuildPolicy::SoftwareReference;
    bool compactionSupported = false;
    bool deviceSupportsHardwareRaytracing = false;
    bool identityStable = false;
    bool customIntersectionFunctionsSupported = false;
    bool customIntersectionFunctionsEnabled = false;
    uint32_t primitiveCount = 0;
    uint32_t instanceCount = 0;
    uint32_t blasCount = 0;
    double blasBuildMs = 0.0;
    double tlasBuildMs = 0.0;
    double blasCompactionRatio = 0.0;
    double tlasCompactionRatio = 0.0;
    uint64_t estimatedUniqueGeometryBytes = 0;
    uint64_t blasMemoryBytes = 0;
    uint64_t tlasMemoryBytes = 0;
    uint64_t blasAllocatedMemoryBytes = 0;
    uint64_t tlasAllocatedMemoryBytes = 0;
    uint64_t scratchMemoryBytes = 0;  // Peak scratch required during AS build.
    uint64_t blasScratchMemoryBytes = 0;
    uint64_t tlasScratchMemoryBytes = 0;
    uint64_t retainedScratchMemoryBytes = 0;  // Scratch still resident after build.
    std::string buildPolicyLabel;
    std::string buildPolicyReason;
    std::string compactionPolicy;
    std::string metalUsageFlags;
    std::string identityStrategy;
    std::string intersectionFunctionStrategy;
    std::string fallbackReason;
};

struct SceneAccelBuildProgress {
    uint32_t blasBatchesDone = 0;
    uint32_t blasBatchesTotal = 0;
    bool complete = false;
};

class SceneAccel {
public:
    virtual ~SceneAccel() = default;

    virtual void rebuild(const SceneAccelBuildInput& input,
                         IntersectionProvider& outProvider) = 0;
    virtual SceneAccelBuildStats estimateBuildStats(const SceneAccelBuildInput& input) = 0;
    virtual bool beginIncrementalRebuild(const SceneAccelBuildInput& input) = 0;
    virtual bool stepIncrementalRebuild(IntersectionProvider& outProvider,
                                        SceneAccelBuildProgress& outProgress) = 0;
    virtual bool incrementalRebuildActive() const = 0;
    virtual void clear() = 0;
    virtual PathTracerShaderTypes::IntersectionMode mode() const = 0;
    virtual uint32_t primitiveCount() const = 0;
    virtual const SceneAccelBuildStats& buildStats() const = 0;

    // Hardware structures only: builds the software BVH beside them, for passes that trace in software on a
    // hardware run. It writes provider.software and keeps provider.mode and provider.hardware. Returns false when
    // this accel keeps no software fallback or holds no finished hardware build.
    virtual bool buildSoftwareFallback(const SceneAccelBuildInput& input, IntersectionProvider& outProvider) {
        (void)input;
        (void)outProvider;
        return false;
    }
    // True when the software BVH beside the current hardware build exists.
    virtual bool softwareFallbackBuilt() const { return false; }
};

std::unique_ptr<SceneAccel> CreateSceneAccel(const SceneAccelConfig& config);

// The last software BVH (TinyBVH BLAS) built in this process: the SWRT acceleration structure, or the debug BVH that
// headless HWRT runs build next to the Metal one. An empty builder means no software BVH was built.
struct SoftwareBvhReport {
    std::string builder;
    std::string buildQuality;        // standard | hq | hq_optimized (SoftwareBvhBuildQualityName)
    std::string requestedBuildQuality;  // the build quality setting when this BVH was built
    bool hardwareCompanion = false;  // built next to hardware tracing (always standard)
    uint32_t blasCount = 0;          // unique BLAS packed (instances that share geometry share one)
    uint64_t nodeCount = 0;          // packed BLAS nodes
    uint64_t triangleCount = 0;      // triangles of the unique BLAS
    uint64_t primIndexCount = 0;     // packed primitive indices: TinyBVH's idxCount, summed
    std::string validation = "off";  // off | passed | failed
    uint32_t maxLeafDepth = 0;       // deepest leaf, measured when validation runs or the build quality is hq*
    bool depthChecked = false;       // maxLeafDepth was measured (validation on, or an hq or hq_optimized build)
    std::vector<std::string> depthFallbacks;  // BLAS built at standard because the hq tree did not fit the stack
};

// Tree validation of each packed software BLAS (child indices, leaf ranges against the primitive index count,
// primitive indices against the triangle count, depth against the traversal stack). On in debug builds or with
// PT_VALIDATE_SOFTWARE_BVH=1; SetSoftwareBvhValidation (the headless flag --validateSoftwareBvh) overrides both.
// A failed check logs the mesh and node and stops the process.
void SetSoftwareBvhValidation(bool enabled);
bool SoftwareBvhValidationEnabled();
SoftwareBvhReport LastSoftwareBvhReport();

// Build quality of the software BVH used for software tracing (SWRT). The debug BVH that MetalRtAccel builds next to
// the hardware structures is always standard.
// - standard: TinyBVH's scalar reference builder (1.6.7's trees).
// - hq: BuildHQ, the Bonsai builder with spatial splits; more primitive indices than triangles.
// - hq_optimized: hq followed by TinyBVH's Optimize. Default.
// Set by PT_SOFTWARE_BVH_QUALITY or SetSoftwareBvhBuildQuality (the headless flag --softwareBvhQuality), which wins.
enum class SoftwareBvhBuildQuality : int { Standard = 0, Hq = 1, HqOptimized = 2 };
const char* SoftwareBvhBuildQualityName(SoftwareBvhBuildQuality quality);
bool ParseSoftwareBvhBuildQuality(const std::string& text, SoftwareBvhBuildQuality& outQuality);
void SetSoftwareBvhBuildQuality(SoftwareBvhBuildQuality quality);
SoftwareBvhBuildQuality SoftwareBvhBuildQualitySetting();
// Whether the build quality was set (flag or a valid PT_SOFTWARE_BVH_QUALITY), not taken from the default.
bool SoftwareBvhBuildQualityRequested();

}  // namespace PathTracer
