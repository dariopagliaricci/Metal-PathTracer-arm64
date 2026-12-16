#pragma once

// ⚠️ INTERNAL HEADER - Subject to change without notice
// This header is part of PathTracer's internal implementation.
// Use only the public API from MetalRenderer.h

#include <array>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <simd/simd.h>

#include "renderer/MetalHandles.h"
#include "MetalShaderTypes.h"
#include "IntersectionProvider.h"
#include "renderer/SceneAccel.h"

namespace PathTracer {

struct EnvGpuHandles {
    MTLTextureHandle texture = nullptr;
    MTLBufferHandle conditionalAlias = nullptr;
    MTLBufferHandle marginalAlias = nullptr;
    MTLBufferHandle pdf = nullptr;
    uint32_t aliasCount = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    double thresholdHeadSum = 0.0;
    double thresholdTotalSum = 0.0;
};

struct SceneMemoryReport {
    uint32_t triangleCount = 0;
    uint32_t instanceCount = 0;
    uint32_t meshCount = 0;
    uint32_t textureCount = 0;
    uint64_t geometryMemoryBytes = 0;
    uint64_t textureMemoryBytes = 0;
    uint64_t textureAllocatedMemoryBytes = 0;
    uint64_t blasMemoryBytes = 0;
    uint64_t tlasMemoryBytes = 0;
    uint64_t scratchMemoryBytes = 0;  // Scratch still resident after build.
    uint64_t peakScratchMemoryBytes = 0;
    uint64_t totalEstimatedMemoryBytes = 0;
    uint64_t recommendedMaxWorkingSetSizeBytes = 0;
    double budgetUsagePercent = 0.0;
};

struct MaterialTextureSamplerDesc {
    int32_t magFilter = -1;  // glTF enum (9728/9729), -1 uses default
    int32_t minFilter = -1;  // glTF enum (9728/9729/9984..9987), -1 uses default
    int32_t wrapS = 10497;   // glTF enum (33071/33648/10497)
    int32_t wrapT = 10497;   // glTF enum (33071/33648/10497)
    uint32_t maxAnisotropy = 8u;
};

enum class MaterialTextureSemantic : uint32_t {
    Generic = 0,
    BaseColor = 1,
    Orm = 2,          // glTF metallic-roughness (G=roughness, B=metallic; AO may share)
    Normal = 3,
    Occlusion = 4,
    Emissive = 5,
    Transmission = 6,
    ScalarAverage = 7, // Raw integer RGB average, native resolution, no generated mips.
    ScalarAlpha = 8,   // Raw alpha, native resolution, no generated mips.
};
// The number of MaterialTextureSemantic slots: the per-slot texture budget counts are arrays of this size. A new
// enumerator goes before this line and raises it.
inline constexpr size_t kMaterialTextureSemanticSlots = 9u;

enum class TextureBudgetPolicy : uint32_t {
    Strict = 0,
    Warn = 1,
    Ignore = 2,
};

enum class PilotMode : uint32_t {
    FullClamped = 0,
    GeoOnly = 1,
    AlbedoOnly = 2,
};

enum class TextureLoadStatus : uint32_t {
    Loaded = 0,
    SkippedByPolicy = 1,
    Failed = 2,
};

struct TextureLoadPolicy {
    TextureBudgetPolicy policy = TextureBudgetPolicy::Strict;
    PilotMode pilotMode = PilotMode::FullClamped;
    uint64_t maxTextureBytes = 0;
};

struct TextureInventoryEntry {
    std::string label;
    std::string formatLabel;
    MaterialTextureSemantic semantic = MaterialTextureSemantic::Generic;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mipCount = 0;
    uint64_t estimatedBytes = 0;
    uint64_t allocatedBytes = 0;
};

// How a CPU copy of a texture decodes its 8-bit sRGB colour texels.
enum class CpuSrgbDecode {
    Gpu,    // the values Metal's GPU returns (shared/GpuSrgb.h): the texture Metal samples. Embree reads this copy.
    Exact,  // the exact sRGB curve
};

struct MaterialTextureCpuData {
    struct MipLevel {
        uint32_t width = 0;
        uint32_t height = 0;
        std::vector<float> rgba;
        // The 8-bit texels this level was decoded from, in the same row order, on the CPU decode paths (level 0, a DDS
        // source's levels, the 8-bit levels of a size that is not a power of two); empty for a level filtered in float
        // and for a readback of a Metal-resident texture. A normal map's level 0 keeps its source alpha here, where
        // rgba holds 0. Embree keeps such a level as these bytes when they decode to exactly rgba (EP22).
        std::vector<uint8_t> rgba8;
    };

    uint32_t width = 0;
    uint32_t height = 0;
    bool srgb = false;
    std::vector<float> rgba;
    std::vector<MipLevel> mipLevels;
    MaterialTextureSamplerDesc samplerDesc{};
    bool footprintMipChain = false;  // levels from MipChain.h's footprint filter (size not a power of two)
};

struct MeshInventoryEntry {
    std::string name;
    uint32_t triangleCount = 0;
    uint64_t estimatedBytes = 0;
};

struct AssetPipelineDiagnostic {
    std::string severity;
    std::string category;
    std::string message;
    std::string assetPath;
    std::string objectType;
    std::string objectName;
    int32_t objectIndex = -1;
};

struct AssetTextureColorSpace {
    int32_t textureIndex = -1;
    int32_t imageIndex = -1;
    std::string semantic;
    std::string colorSpace;
    std::string source;
    std::string status;
};

struct AssetSupportMatrixEntry {
    std::string area;
    std::string status;
    std::string details;
};

struct AssetStableResourceId {
    std::string resourceType;
    std::string name;
    int32_t sourceIndex = -1;
    std::string stableId;
};

struct AssetTexturePolicyReport {
    std::string residencyPolicy;
    std::string mipPolicy;
    std::string compressionPolicy;
    std::string budgetPolicy;
    std::string determinismPolicy;
    uint64_t maxTextureBytes = 0;
};

struct AssetMaterialOverrideRecord {
    std::string target;
    std::string action;
    std::string reason;
};

struct AssetPipelineStats {
    uint32_t materialCount = 0;
    uint32_t meshCount = 0;
    uint32_t meshInstanceCount = 0;
    uint32_t primitiveCount = 0;
    uint64_t vertexCount = 0;
    uint64_t indexCount = 0;
    uint64_t triangleCount = 0;
    uint64_t degenerateTriangleCount = 0;
    uint32_t imageCount = 0;
    uint32_t textureCount = 0;
    uint32_t loadedTextureCount = 0;
    uint32_t missingNormalPrimitiveCount = 0;
    uint32_t missingTangentPrimitiveCount = 0;
    uint32_t unsupportedExtensionCount = 0;
    uint32_t warningCount = 0;
    uint32_t errorCount = 0;
};

struct AssetPipelineManifest {
    std::string sourcePath;
    std::string sourceFormat;
    std::string importer;
    std::string importerVersion;
    std::string generator;
    std::string unitPolicy;
    std::string maturityLabel;
    float sceneUnitMeters = 1.0f;
};

struct AssetPipelineReport {
    AssetPipelineManifest manifest;
    AssetPipelineStats stats;
    std::vector<AssetSupportMatrixEntry> supportMatrix;
    std::vector<AssetStableResourceId> stableResourceIds;
    AssetTexturePolicyReport texturePolicy;
    std::vector<AssetMaterialOverrideRecord> materialOverrides;
    std::vector<AssetTextureColorSpace> textureColorSpaces;
    std::vector<AssetPipelineDiagnostic> diagnostics;
};

class MetalContext;
struct MaterialImagePrefetch;

// A material image a loader is about to request: a file path, or encoded bytes that stay alive until
// endMaterialImagePrefetch() (a glTF buffer view).
struct MaterialImagePrefetchSource {
    std::string path;
    const uint8_t* data = nullptr;
    size_t size = 0;
    bool normalMap = false;  // requested as a normal map: a KTX2 file is then parsed even when it has a DDS source
    bool srgbColor = false;  // requested as an sRGB colour texture (base colour, emissive): its mip chain is built ahead
};

/// Manages scene geometry, materials, and acceleration structures
/// Owns spheres, materials, and their GPU buffers
/// Coordinates BVH building and hardware raytracing setup
class SceneResources {
public:
    SceneResources();
    ~SceneResources();
    
    // Non-copyable
    SceneResources(const SceneResources&) = delete;
    SceneResources& operator=(const SceneResources&) = delete;
    
    /// Initialize with Metal context
    void initialize(const MetalContext& context);
    void initialize(MTLDeviceHandle device,
                    MTLCommandQueueHandle commandQueue,
                    bool supportsRaytracing);
    
    /// Add a material to the scene
    /// @return Material index for use with addSphere
    uint32_t addMaterial(const simd::float3& albedo,
                         float fuzz,
                         PathTracerShaderTypes::MaterialType type,
                         float indexOfRefraction,
                         const simd::float3& emission = simd_make_float3(0.0f, 0.0f, 0.0f),
                         bool emissionUsesEnvironment = false,
                         std::string name = {});

    /// Add a material with full parameter control (coat, SSS, car paint, etc.)
    uint32_t addMaterial(const simd::float3& baseColor,
                         float roughness,
                         PathTracerShaderTypes::MaterialType type,
                         float indexOfRefraction,
                         const simd::float3& emission,
                         bool emissionUsesEnvironment,
                         const simd::float3& conductorEta,
                         const simd::float3& conductorK,
                         bool hasConductorParameters,
                         float coatRoughness,
                         float coatThickness,
                         const simd::float3& coatTint,
                         const simd::float3& coatAbsorption,
                         float coatIor,
                         const simd::float3& dielectricSigmaA,
                         const simd::float3& sssSigmaA,
                         const simd::float3& sssSigmaS,
                         float sssMeanFreePath,
                         float sssAnisotropy,
                         uint32_t sssMethod,
                         bool sssCoatEnabled,
                         bool sssSigmaOverride,
                         float carpaintBaseMetallic,
                         float carpaintBaseRoughness,
                         float carpaintFlakeSampleWeight,
                         float carpaintFlakeRoughness,
                         float carpaintFlakeAnisotropy,
                         float carpaintFlakeNormalStrength,
                         float carpaintFlakeScale,
                         float carpaintFlakeReflectanceScale = 1.0f,
                         simd::float3 carpaintBaseEta = simd_make_float3(0.0f, 0.0f, 0.0f),
                         simd::float3 carpaintBaseK = simd_make_float3(0.0f, 0.0f, 0.0f),
                         bool carpaintHasBaseConductor = false,
                         simd::float3 carpaintBaseTint = simd_make_float3(1.0f, 1.0f, 1.0f),
                         bool thinDielectric = false,
                         float spectralDispersionScale = 0.0f,
                         float spectralAbsorptionScale = 1.0f,
                         uint32_t spectralMaterialPolicy = 0u,
                         uint32_t spectralTexturePolicy = 0u,
                         std::string name = {});

    /// Add a fully specified material data block (used for glTF/PBR materials).
    uint32_t addMaterialData(const PathTracerShaderTypes::MaterialData& material,
                             std::string name = {});
    
    /// Add a sphere to the scene
    void addSphere(const simd::float3& center, 
                   float radius, 
                   uint32_t materialIndex);

    /// Add an axis-aligned rectangle with outward-facing normal.
    /// @param boundsMin Minimum corner of the rectangle (before thickness expansion)
    /// @param boundsMax Maximum corner of the rectangle (before thickness expansion)
    /// @param normalAxis Axis index perpendicular to the rectangle (0 = X, 1 = Y, 2 = Z)
    /// @param normalPositive True if the outward normal points in the positive axis direction
    /// @param twoSided True if both sides should be considered front faces
    /// @param materialIndex Material index previously returned by addMaterial
    void addRectangle(const simd::float3& boundsMin,
                      const simd::float3& boundsMax,
                      uint32_t normalAxis,
                      bool normalPositive,
                      bool twoSided,
                      uint32_t materialIndex);
    void addDisk(const simd::float3& center,
                 uint32_t normalAxis,
                 bool normalPositive,
                 float radius,
                 bool twoSided,
                 uint32_t materialIndex);
    void addReferencePointLight(const simd::float3& position,
                                float jitterRadius,
                                uint32_t materialIndex,
                                bool inverseSquareFalloff = false,
                                float minimumDistance = 1.0f);
    void addDirectionalLight(const simd::float3& directionToLight,
                             const simd::float3& radiance,
                             float selectionWeight = 1.0f,
                             float angularRadiusDegrees = 0.0f);
    void addBox(const simd::float3& minCorner,
                const simd::float3& maxCorner,
                uint32_t materialIndex,
                bool includeBottomFace = true,
                bool twoSided = false);
    void addBoxTransformed(const simd::float3& minCorner,
                           const simd::float3& maxCorner,
                           uint32_t materialIndex,
                           const simd::float4x4& transform,
                           bool includeBottomFace = true,
                           bool twoSided = false);

    struct MeshVertex {
        simd::float3 position{0.0f, 0.0f, 0.0f};
        simd::float3 normal{0.0f, 1.0f, 0.0f};
        simd::float2 uv{0.0f, 0.0f};   // TEXCOORD_0
        simd::float2 uv1{0.0f, 0.0f};  // TEXCOORD_1 (falls back to uv when absent)
        simd::float4 tangent{1.0f, 0.0f, 0.0f, 1.0f};
    };

    /// Add a triangle mesh to the scene
    /// @return Mesh index
    uint32_t addMesh(const MeshVertex* vertices,
                     uint32_t vertexCount,
                     const uint32_t* indices,
                     uint32_t indexCount,
                     const simd::float4x4& localToWorld,
                     const simd::float4x4& sourceLocalTransform,
                     uint32_t materialIndex,
                     std::string name = {},
                     std::string geometryCacheKey = {});
    /// Add a triangle mesh that shares its vertices and indices with other meshes (the instances of one decoded
    /// primitive): the arrays are kept, not copied, and must not change afterwards.
    /// @return Mesh index
    uint32_t addMesh(std::shared_ptr<const std::vector<MeshVertex>> vertices,
                     std::shared_ptr<const std::vector<uint32_t>> indices,
                     const simd::float4x4& localToWorld,
                     const simd::float4x4& sourceLocalTransform,
                     uint32_t materialIndex,
                     std::string name = {},
                     std::string geometryCacheKey = {});

    /// Material inspection helpers
    const std::string& materialName(uint32_t index) const;
    const PathTracerShaderTypes::MaterialData* materialsData() const { return m_materials.data(); }
    bool updateMaterial(uint32_t index, const PathTracerShaderTypes::MaterialData& material);
    bool resetMaterial(uint32_t index);

    /// Mesh transform helpers
    bool setMeshTransform(uint32_t meshIndex, const simd::float4x4& localToWorld);
    bool resetMeshTransform(uint32_t meshIndex);
    const simd::float4x4& meshTransform(uint32_t meshIndex) const;
    const std::string& meshName(uint32_t meshIndex) const;

    /// Environment map support
    bool setEnvironmentMap(const std::string& path);
    // sunClampLuminance > 0 scales texels brighter than it down to it (see RenderSettings).
    bool reloadEnvironmentIfNeeded(const std::string& path,
                                   EnvGpuHandles* outHandles = nullptr,
                                   float sunClampLuminance = 0.0f);
    void clearEnvironmentMap();
    const std::string& environmentPath() const { return m_environmentPath; }
    float environmentSunClamp() const { return m_environmentSunClamp; }
    MTLTextureHandle environmentTexture() const { return m_environmentTexture; }
    MTLBufferHandle environmentConditionalAliasBuffer() const { return m_environmentConditionalAliasBuffer; }
    MTLBufferHandle environmentMarginalAliasBuffer() const { return m_environmentMarginalAliasBuffer; }
    MTLBufferHandle environmentPdfBuffer() const { return m_environmentPdfBuffer; }
    uint32_t environmentAliasCount() const { return m_environmentAliasCount; }
    uint32_t environmentMapWidth() const { return m_environmentWidth; }
    uint32_t environmentMapHeight() const { return m_environmentHeight; }
    bool hasEnvironmentDistribution() const {
        return m_environmentAliasCount > 0 &&
               m_environmentConditionalAliasBuffer &&
               m_environmentMarginalAliasBuffer &&
               m_environmentPdfBuffer;
    }

    /// Material texture support
    uint32_t addMaterialTextureFromFile(const std::string& path,
                                        bool srgb,
                                        std::string* errorMessage = nullptr,
                                        const MaterialTextureSamplerDesc* samplerDesc = nullptr,
                                        MaterialTextureSemantic semantic = MaterialTextureSemantic::Generic,
                                        TextureLoadStatus* outStatus = nullptr);
    uint32_t addMaterialTextureFromData(const uint8_t* data,
                                        size_t size,
                                        const std::string& label,
                                        bool srgb,
                                        std::string* errorMessage = nullptr,
                                        const MaterialTextureSamplerDesc* samplerDesc = nullptr,
                                        MaterialTextureSemantic semantic = MaterialTextureSemantic::Generic,
                                        TextureLoadStatus* outStatus = nullptr);
    // Decodes these images ahead of their requests, a few at a time on worker threads, so the image decode overlaps
    // the main thread's uploads and mip chains. Textures are still created, uploaded and registered in request order;
    // a request takes the finished decode (the same decoder's output) or, for an image not listed, decodes it itself.
    // Sources in expected request order; KTX2 sources are skipped. endMaterialImagePrefetch() waits for the workers
    // and drops what was not taken.
    void beginMaterialImagePrefetch(const std::vector<MaterialImagePrefetchSource>& sources);
    void endMaterialImagePrefetch();
    // The smallest alpha (0-255) of a material texture's decoded level 0, as the renderer samples it (after the
    // black-key alpha derivations), recorded when the texture was decoded; -1 when unknown (KTX2 / DDS, or not
    // decoded here). Meant for load time: the glTF loader's foliage texture-name rule reads it instead of decoding the
    // image again. After a CPU scene is adopted, deferred keys no longer match real indices and it returns -1.
    int materialTextureMinAlpha(uint32_t index) const;
    uint32_t materialTextureCount() const {
        return static_cast<uint32_t>(m_materialTextures.size());
    }
    bool materialTextureCpuData(uint32_t index,
                                MaterialTextureCpuData& out,
                                CpuSrgbDecode srgbDecode = CpuSrgbDecode::Gpu) const;
    // True for a texture registered as deferred: its CPU copy is decoded from its file, not read back from Metal.
    bool isDeferredTextureIndex(uint32_t index) const;
    const std::vector<MTLTextureHandle>& materialTextures() const {
        return m_materialTextures;
    }
    const std::vector<MTLSamplerStateHandle>& materialSamplers() const {
        return m_materialSamplers;
    }
    const MaterialTextureSamplerDesc* materialTextureSamplerDesc(uint32_t index) const {
        return index < m_materialTextureCpuSamplers.size() ? &m_materialTextureCpuSamplers[index] : nullptr;
    }
    MTLBufferHandle materialTextureInfoBuffer() const { return m_materialTextureInfoBuffer; }
    bool canLoadMaterialTextures() const { return m_device != nullptr; }
    
    /// Clear all scene data
    void clear();
    void buildCPUPackedSceneData();
    /// What buildCPUPackedSceneData() sets besides the packed arrays (mesh infos, per-triangle data, packed vertices
    /// and indices), which only Metal uploads: the triangle count and the emissive inventory. The Embree backend reads
    /// meshes() and never the packed arrays, so its runs call this instead and do not build them.
    void buildCPUSceneCountsAndEmissiveInventory();

    /// Copy CPU-only scene content from a staging SceneResources and resolve any
    /// deferred texture requests on the current (GPU-capable) instance.
    bool adoptCPUScene(SceneResources& src, std::string* errorMessage = nullptr);
    
    /// Upload geometry to GPU buffers
    void uploadBuffers();
    bool beginIncrementalUpload();
    bool stepIncrementalUpload(bool* outComplete = nullptr);
    bool incrementalUploadActive() const { return m_incrementalUploadInProgress; }
    
    /// Rebuild acceleration structures (BVH or hardware RT)
    void rebuildAccelerationStructures();
    bool beginAccelerationStructureBuild(uint32_t* outBlasBatchesTotal = nullptr);
    bool stepAccelerationStructureBuild(uint32_t* outBlasBatchesDone = nullptr,
                                        uint32_t* outBlasBatchesTotal = nullptr,
                                        bool* outComplete = nullptr);
    bool accelerationStructureBuildInProgress() const { return m_accelBuildInProgress; }
    
    /// Check if scene needs rebuilding
    bool isDirty() const { return m_dirty; }
    
    /// Mark scene as clean (called after rebuild)
    void markClean() { m_dirty = false; }
    
    // Buffer accessors
    MTLBufferHandle sphereBuffer() const { return m_sphereBuffer; }
    MTLBufferHandle materialBuffer() const { return m_materialBuffer; }
    MTLBufferHandle rectangleBuffer() const { return m_rectangleBuffer; }
    MTLBufferHandle meshInfoBuffer() const { return m_meshInfoBuffer; }
    MTLBufferHandle meshVertexBuffer() const { return m_meshVertexBuffer; }
    MTLBufferHandle meshIndexBuffer() const { return m_meshIndexBuffer; }
    MTLBufferHandle emissivePrimitivesBuffer() const { return m_emissivePrimitivesBuffer; }
    
    // Acceleration structure accessor
    const IntersectionProvider& intersectionProvider() const {
        return m_intersectionProvider;
    }
    // A hardware run builds the software BVH beside its hardware structures only for the hardware debug fallbacks.
    // A pass that reads the software BVH on a hardware run calls this before it binds intersectionProvider().software
    // and triangleBuffer(): the first call builds it, and the provider is updated in place. A no-op in software mode.
    // tracesInSoftware: the pass traces the software BVH on this run (its software kernel runs in place of the
    // hardware one). Software traversal reads the packed triangle buffer, which a hardware run does not upload
    // (DeferTriangleBufferUpload), so such a pass gets the BVH and the triangle buffer in every build. A pass that
    // only keeps software-trace paths (the general hardware megakernel pipeline) passes false: builds whose shaders
    // read the software BVH on a hardware run only for the debug fallbacks (no PT_DEBUG_TOOLS or MNEE debug option)
    // then skip the build, and no triangle buffer is uploaded.
    void ensureSoftwareFallbackBvh(const char* reason, bool tracesInSoftware) const;
    // "built (<reason>)", "skipped (<reason>)" or "failed (<reason>)" for a hardware run; empty in software mode.
    const std::string& softwareFallbackBvhStatus() const { return m_softwareFallbackBvhStatus; }
    // True on a hardware run once the software fallback BVH is built (at load for the hardware debug fallbacks, or by
    // ensureSoftwareFallbackBvh()). UniformBuilder reads it: software traversal reads the triangle BVH only when
    // softwareBvhType is Triangles.
    bool softwareFallbackBvhBuilt() const {
        return m_sceneAccel &&
               m_intersectionProvider.mode == PathTracerShaderTypes::IntersectionMode::HardwareRayTracing &&
               m_sceneAccel->softwareFallbackBuilt();
    }
    MTLBufferHandle triangleBuffer() const { return m_triangleBuffer; }
    
    // Scene stats
    uint32_t sphereCount() const { return m_sphereCount; }
    uint32_t rectangleCount() const { return m_rectangleCount; }
    uint32_t analyticLightCount(bool excludeExactPoints = false) const {
        if (m_materialCount == 0u) return 0u;
        uint32_t count = 0u;
        for (uint32_t i = 0u; i < m_rectangleCount; ++i) {
            const auto& light = m_rectangles[i];
            const auto& material = m_materials[std::min(light.materialTwoSided.x, m_materialCount - 1u)];
            const bool emissive = static_cast<uint32_t>(material.typeEta.x) == 3u ||
                material.emission.x > 0.0f || material.emission.y > 0.0f || material.emission.z > 0.0f;
            const bool exactPoint = light.materialTwoSided.z ==
                static_cast<uint32_t>(PathTracerShaderTypes::AreaPrimitiveShape::ReferencePoint) && light.corner.w == 0.0f;
            if (emissive && (!excludeExactPoints || !exactPoint)) ++count;
        }
        return count;
    }
    uint32_t zeroRadiusReferencePointLightCount() const {
        return analyticLightCount() - analyticLightCount(true);
    }
    uint32_t materialCount() const { return m_materialCount; }
    uint32_t triangleCount() const { return m_triangleCount; }
    uint32_t primitiveCount() const { return m_primitiveCount; }
    uint32_t emissivePrimitiveCount() const { return m_emissivePrimitiveCount; }
    float totalEmittedPower() const { return m_totalEmittedPower; }
    uint32_t skippedTexturedEmissivePrimitiveCount() const { return m_skippedTexturedEmissivePrimitiveCount; }
    uint32_t skippedZeroPowerEmissivePrimitiveCount() const { return m_skippedZeroPowerEmissivePrimitiveCount; }
    /// Emitted power of the mesh emitters in the light list, per material, largest first.
    struct MaterialEmittedPower {
        uint32_t materialIndex = 0u;
        uint32_t primitiveCount = 0u;
        float power = 0.0f;
    };
    const std::vector<MaterialEmittedPower>& emittedPowerByMaterial() const { return m_emittedPowerByMaterial; }
    const std::vector<PathTracerShaderTypes::LightPrimitive>& emissivePrimitives() const { return m_emissivePrimitives; }
    const PathTracerShaderTypes::SphereData* spheresData() const { return m_spheres.data(); }
    const PathTracerShaderTypes::RectData* rectanglesData() const { return m_rectangles.data(); }

    // A mesh's vertices or indices, read-only and shared: the instances of one decoded primitive hold one copy
    // (addMesh with shared arrays). On barcelona_pavilion_day, 21,089 meshes come from 96 decodes.
    template <typename T>
    class SharedMeshArray {
    public:
        SharedMeshArray() = default;
        explicit SharedMeshArray(std::shared_ptr<const std::vector<T>> values) : m_values(std::move(values)) {}
        size_t size() const { return m_values ? m_values->size() : 0u; }
        bool empty() const { return size() == 0u; }
        const T* data() const { return m_values ? m_values->data() : nullptr; }
        const T* begin() const { return data(); }
        const T* end() const { return data() + size(); }
        const T& operator[](size_t index) const { return (*m_values)[index]; }

    private:
        std::shared_ptr<const std::vector<T>> m_values;
    };

    struct Mesh {
        SharedMeshArray<MeshVertex> vertices;
        SharedMeshArray<uint32_t> indices;
        std::string geometryCacheKey;
        simd::float4x4 localToWorld = matrix_identity_float4x4;
        simd::float4x4 defaultLocalToWorld = matrix_identity_float4x4;
        simd::float4x4 sourceLocalTransform = matrix_identity_float4x4;
        uint32_t materialIndex = 0;
        std::string name;
        MTLBufferHandle vertexBuffer = nullptr;
        MTLBufferHandle indexBuffer = nullptr;
    };

    const std::vector<Mesh>& meshes() const { return m_meshes; }
    SceneMemoryReport sceneMemoryReport() const;
    SceneAccelBuildStats estimateAccelerationStructureBuildStats();
    uint64_t estimatedGeometryMemoryBytes() const;
    uint64_t estimatedTextureMemoryBytes() const;
    uint64_t allocatedTextureMemoryBytes() const;
    uint64_t recommendedMaxWorkingSetSizeBytes() const;
    const SceneAccelBuildStats& accelerationBuildStats() const { return m_lastBuildStats; }
    void setTextureLoadPolicy(const TextureLoadPolicy& policy);
    const TextureLoadPolicy& textureLoadPolicy() const { return m_textureLoadPolicy; }
    const std::vector<TextureInventoryEntry>& textureInventory() const { return m_textureInventory; }
    std::vector<MeshInventoryEntry> meshInventory() const;
    uint64_t texturePolicySkippedCount() const { return m_texturePolicySkippedCount; }
    // Textures the byte budget (--max-texture-bytes, the window's budget) skipped, by slot
    // (MaterialTextureSemantic), and their bytes. Each skip also logs one "[TexturePolicy] budget skip" line (O87).
    uint64_t textureBudgetSkippedCount(MaterialTextureSemantic semantic) const;
    uint64_t textureBudgetSkippedBytes() const { return m_textureBudgetSkippedBytes; }
    // The bytes of the registered material textures, the count the byte budget compares with its limit (no
    // environment map, unlike estimatedTextureMemoryBytes).
    uint64_t textureBytesLoaded() const { return m_textureBytesLoaded; }
    // One line for the load summaries: "budgetSkipped=N (slot=n ...) budgetSkippedBytes=X MiB
    // skippedMapReuses=R keptPastBudget=N (slot=n ...) keptPastBudgetBytes=X MiB". budgetSkipped counts each skipped
    // map once; skippedMapReuses counts the later materials that ask for a skipped map and get none without a second
    // decode. Kept past the budget: every texture registered while the loaded bytes are over the budget, at its
    // loaded size (mip chain included), under any policy with a byte budget; under Warn these are the slots it never
    // skips (it skips only normal and occlusion maps). Each kept texture also logs one "[TexturePolicy] budget kept"
    // line.
    std::string textureBudgetSkipSummary() const;
    // Material textures whose mip levels come from MipChain.h's footprint filter (sizes not powers of two).
    uint64_t footprintMipChainCount() const { return m_footprintMipChainCount; }
    bool textureBudgetExceeded() const { return m_textureBudgetExceeded; }
    const std::string& textureBudgetMessage() const { return m_textureBudgetMessage; }
    void setAssetPipelineReport(AssetPipelineReport report);
    const AssetPipelineReport& assetPipelineReport() const { return m_assetPipelineReport; }

    void setForceSoftwareBvh(bool force);
    void setSoftwareRayTracingOverride(bool force);
    void setHardwareDebugSoftwareFallbackEnabled(bool enabled);
    bool forceSoftwareBvh() const { return m_forceSoftwareOverride; }
    bool supportsRaytracing() const { return m_supportsRaytracing; }
    bool hardwareRaytracingEnabled() const {
        return m_supportsRaytracing && !m_forceSoftwareOverride;
    }
    
private:
    MTLDeviceHandle m_device = nullptr;
    MTLCommandQueueHandle m_commandQueue = nullptr;
    bool m_supportsRaytracing = false;
    
    // Scene data
    std::array<PathTracerShaderTypes::SphereData, 
               PathTracerShaderTypes::kMaxSpheres> m_spheres{};
    std::array<PathTracerShaderTypes::MaterialData,
               PathTracerShaderTypes::kMaxMaterials> m_materials{};
    std::array<PathTracerShaderTypes::MaterialData,
               PathTracerShaderTypes::kMaxMaterials> m_materialDefaults{};
    std::array<std::string,
               PathTracerShaderTypes::kMaxMaterials> m_materialNames{};
    
    uint32_t m_sphereCount = 0;
    uint32_t m_materialCount = 0;
    uint32_t m_triangleCount = 0;
    uint32_t m_primitiveCount = 0;
    std::vector<Mesh> m_meshes;
    
    // GPU buffers
    MTLBufferHandle m_sphereBuffer = nullptr;
    MTLBufferHandle m_materialBuffer = nullptr;
    MTLBufferHandle m_rectangleBuffer = nullptr;
    MTLBufferHandle m_meshInfoBuffer = nullptr;
    // Mutable: ensureSoftwareFallbackBvh() uploads it on a hardware run for a pass that traces in software.
    mutable MTLBufferHandle m_triangleBuffer = nullptr;
    // That upload failed: it warned once and is not tried again until the scene's triangles change
    // (buildPackedSceneCpuData, clear, setForceSoftwareBvh).
    mutable bool m_softwareTriangleUploadFailed = false;
    MTLBufferHandle m_meshVertexBuffer = nullptr;
    MTLBufferHandle m_meshIndexBuffer = nullptr;
    MTLBufferHandle m_emissivePrimitivesBuffer = nullptr;
    
    // Acceleration structures. Mutable: ensureSoftwareFallbackBvh() fills provider.software on first use.
    mutable IntersectionProvider m_intersectionProvider{};
    std::unique_ptr<SceneAccel> m_sceneAccel;
    mutable std::string m_softwareFallbackBvhStatus;

    bool m_dirty = true;
    MTLTextureHandle m_environmentTexture = nullptr;
    bool m_forceSoftwareOverride = false;
    bool m_hardwareDebugSoftwareFallbackEnabled = false;
    
    // Helper methods
    void uploadMeshes();
    void uploadRectangles();
    void buildPackedSceneCpuData();
    void rebuildEmissivePrimitiveInventory();
    void uploadEmissivePrimitiveBuffer();
    void uploadPackedSceneBuffers(bool includeTriangleData = true);
    // ensureSoftwareFallbackBvh() parts: the BVH build (false and a "failed" status when it fails) and the triangle
    // buffer upload for a pass that traces in software. Both log what they did.
    bool buildSoftwareFallbackBvhNow(const char* why) const;
    void uploadTriangleBufferForSoftwareTrace(const char* why) const;
    bool replaceDeferredTexturePlaceholder(uint32_t placeholderIndex, uint32_t resolvedIndex);
    void uploadMaterialToGpu(uint32_t index);
    void storeRectangleOriented(const simd::float3& corner,
                                const simd::float3& edgeU,
                                const simd::float3& edgeV,
                                bool twoSided,
                                uint32_t materialIndex,
                                const simd::float3& desiredNormal);
    void storeDiskOriented(const simd::float3& center,
                           const simd::float3& radiusAxisU,
                           const simd::float3& radiusAxisV,
                           bool twoSided,
                           uint32_t materialIndex,
                           const simd::float3& desiredNormal);

    std::array<PathTracerShaderTypes::RectData,
               PathTracerShaderTypes::kMaxRectangles>
        m_rectangles{};
    uint32_t m_rectangleCount = 0;

    // Environment sampling data
    MTLBufferHandle m_environmentConditionalAliasBuffer = nullptr;
    MTLBufferHandle m_environmentMarginalAliasBuffer = nullptr;
    MTLBufferHandle m_environmentPdfBuffer = nullptr;
    uint32_t m_environmentAliasCount = 0;
    uint32_t m_environmentWidth = 0;
    uint32_t m_environmentHeight = 0;
    std::string m_environmentPath;
    float m_environmentSunClamp = 0.0f;

    void clearEnvironmentDistribution();
    bool buildEnvironmentDistribution(const float* rgba32,
                                      uint32_t width,
                                      uint32_t height,
                                      EnvGpuHandles& outHandles);

    uint32_t registerMaterialTexture(MTLTextureHandle texture,
                                     const std::string& key,
                                     const std::string& label,
                                     const MaterialTextureSamplerDesc* samplerDesc,
                                     MaterialTextureSemantic semantic,
                                     const TextureInventoryEntry* inventoryTemplate = nullptr);
    uint32_t materialSamplerIndexForDesc(const MaterialTextureSamplerDesc* samplerDesc);
    void rebuildMaterialTextureInfoBuffer();
    bool isTextureAllowedByPilotMode(MaterialTextureSemantic semantic, std::string& reason) const;
    uint64_t estimateRegisteredTextureBytes(MTLTextureHandle texture, MaterialTextureSemantic semantic) const;
    bool shouldSkipTextureForBudget(MaterialTextureSemantic semantic,
                                    uint64_t estimatedBytes,
                                    std::string& reason);
    // Counts and logs one texture the byte budget skipped: its name (path or label) and slot.
    void noteTextureBudgetSkip(const std::string& name, MaterialTextureSemantic semantic, uint64_t estimatedBytes);
    void resetTextureBudgetState();
    void populateSceneAccelBuildInput(SceneAccelBuildInput& buildInput,
                                      std::vector<SceneAccelMeshInput>& meshInputs) const;

    std::vector<MTLTextureHandle> m_materialTextures;
    std::vector<MTLSamplerStateHandle> m_materialSamplers;
    std::vector<uint32_t> m_materialTextureSamplerIndices;
    std::vector<MaterialTextureSamplerDesc> m_materialTextureCpuSamplers;
    MTLBufferHandle m_materialTextureInfoBuffer = nullptr;
    MTLBufferHandle m_textureUploadBuffer = nullptr;
    std::vector<std::string> m_materialTextureLabels;
    std::vector<TextureInventoryEntry> m_textureInventory;
    std::unordered_map<std::string, uint32_t> m_materialTextureIndex;
    std::shared_ptr<MaterialImagePrefetch> m_materialImagePrefetch;
    std::unordered_map<std::string, uint8_t> m_materialTextureMinAlphaByKey;
    std::unordered_map<uint64_t, uint32_t> m_materialSamplerIndices;
    TextureLoadPolicy m_textureLoadPolicy{};
    uint64_t m_textureBytesLoaded = 0;
    uint64_t m_texturePolicySkippedCount = 0;
    std::array<uint64_t, kMaterialTextureSemanticSlots> m_textureBudgetSkippedBySemantic{};
    std::array<uint64_t, kMaterialTextureSemanticSlots> m_textureBudgetKeptBySemantic{};
    uint64_t m_textureBudgetSkippedBytes = 0;
    uint64_t m_textureBudgetKeptBytes = 0;
    // Keys of the maps the byte budget skipped, so a later material that asks for the same map gets none without a
    // second decode, upload and skip line (O87).
    std::unordered_set<std::string> m_textureBudgetSkippedKeys;
    uint64_t m_textureBudgetSkippedKeyReuses = 0;
    uint64_t m_footprintMipChainCount = 0;
    bool m_textureBudgetExceeded = false;
    std::string m_textureBudgetMessage;
    SceneAccelBuildStats m_lastBuildStats{};

    struct DeferredMaterialTexture {
        uint32_t placeholderIndex = 0xFFFFFFFFu;
        bool fromFile = true;
        std::string path;
        std::vector<uint8_t> data;
        std::string label;
        bool srgb = false;
        bool hasSamplerDesc = false;
        MaterialTextureSamplerDesc samplerDesc{};
        MaterialTextureSemantic semantic = MaterialTextureSemantic::Generic;
        uint32_t decodedWidth = 0;
        uint32_t decodedHeight = 0;
        std::vector<uint8_t> decodedRgba;
    };

    static constexpr uint32_t kDeferredTextureIndexBase = 0x80000000u;

    uint32_t registerDeferredMaterialTexture(const std::string& key,
                                             const std::string& label,
                                             bool fromFile,
                                             const std::string& path,
                                             const uint8_t* data,
                                             size_t size,
                                             bool srgb,
                                             const MaterialTextureSamplerDesc* samplerDesc,
                                             MaterialTextureSemantic semantic);
    uint32_t resolveDeferredTextureIndex(const SceneResources& src,
                                         uint32_t index,
                                         std::unordered_map<uint32_t, uint32_t>& cache,
                                         std::string* errorMessage);
    std::vector<DeferredMaterialTexture> m_deferredMaterialTextures;
    std::vector<PathTracerShaderTypes::MeshInfo> m_packedMeshInfos;
    std::vector<PathTracerShaderTypes::TriangleData> m_packedTriangleData;
    std::vector<PathTracerShaderTypes::LightPrimitive> m_emissivePrimitives;
    std::vector<PathTracerShaderTypes::LightPrimitive> m_analyticLightPrimitives;
    std::vector<PathTracerShaderTypes::SceneVertex> m_packedSceneVertices;
    std::vector<simd::uint3> m_packedSceneIndices;
    uint32_t m_emissivePrimitiveCount = 0u;
    float m_totalEmittedPower = 0.0f;
    uint32_t m_skippedTexturedEmissivePrimitiveCount = 0u;
    uint32_t m_skippedZeroPowerEmissivePrimitiveCount = 0u;
    std::vector<MaterialEmittedPower> m_emittedPowerByMaterial;
    enum class UploadPhase : uint8_t {
        Idle = 0,
        ResolveTextures,
        ScalarsSpheres,
        ScalarsMaterials,
        ScalarsRectangles,
        Meshes,
        PackedMeshInfos,
        PackedTriangles,
        PackedVertices,
        PackedIndices,
        Complete,
    };
    UploadPhase m_incrementalUploadPhase = UploadPhase::Idle;
    bool m_incrementalUploadInProgress = false;
    size_t m_incrementalUploadDeferredTextureIndex = 0;
    size_t m_incrementalUploadMeshIndex = 0;
    NSUInteger m_incrementalUploadPackedOffset = 0u;
    bool m_stagedUploadMode = false;
    bool m_buffersUploadedViaStagedLoad = false;  // true after stepIncrementalUpload completes
    // True while the packed triangle buffer waits for the end of the acceleration structure build
    // (DeferTriangleBufferUpload in SceneResources.mm).
    bool m_deferTriangleBufferUpload = false;
    struct SharedMeshGpuBuffers {
        MTLBufferHandle vertexBuffer = nullptr;
        MTLBufferHandle indexBuffer = nullptr;
    };
    std::unordered_map<std::string, SharedMeshGpuBuffers> m_incrementalSharedMeshBuffers;
    std::unordered_map<uint32_t, uint32_t> m_resolvedDeferredTextureIndices;
    SceneAccelBuildInput m_stagedAccelBuildInput{};
    std::vector<SceneAccelMeshInput> m_stagedAccelMeshInputs;
    bool m_accelBuildInProgress = false;
    AssetPipelineReport m_assetPipelineReport;
};

}  // namespace PathTracer
