#pragma once

#include "renderer/MetalHandles.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace PathTracer {

// Forward declaration
class MetalContext;

/// The directory this process last read the Metal shader sources from (logged once as "[Shaders] Reading the shader
/// sources from ..."), or empty before the first shader load.
std::string ResolvedShaderDirectory();

/// Test only: the software megakernel samples per frame that PT_TEST_SWRT_SAMPLES_PER_FRAME asks for, 0 when it is
/// unset or not a number (read once). RenderLoop::encodeIntegration runs min(requested, this) software samples per
/// frame (one when 0; headless batches the same number), and the software integrate pipeline compiles its sample loop
/// only when this is above 1 (function constant 3, shaders/tracing/integrator_kernels.metal).
uint32_t TestSoftwareMegakernelSamplesPerFrame();

/// Manages all Metal pipeline states and shader compilation
/// Handles shader source loading, compilation, and pipeline state object creation
class Pipelines {
public:
    struct CompilationRecord {
        std::string key;
        std::string functionName;
        std::string stage;
        double compileMs = 0.0;
        bool success = false;
        bool rayTracingSupportFlag = false;
        std::string specialization;
    };

    struct CompilationReport {
        bool available = false;
        bool runtimeSourceCompilation = true;
        bool functionConstantsUsed = false;
        bool metalBinaryArchiveUsed = false;
        bool metalBinaryArchiveSerialized = false;
        bool harvestedCompilationReady = false;
        uint64_t shaderSourceBytes = 0;
        double libraryCompileMs = 0.0;
        uint32_t computePipelineCount = 0;
        uint32_t renderPipelineCount = 0;
        uint32_t failedPipelineCount = 0;
        std::string cacheStrategy = "runtime_source_library_no_binary_archive";
        std::string specializationStrategy =
            "separate pipeline keys for execution/backend features; function constants not yet used";
        std::string binaryArchivePath;
        std::vector<CompilationRecord> records;
    };

    Pipelines() = default;
    // Defined in Pipelines.mm: stops a background build that outlives this object (cancelBackgroundBuild).
    ~Pipelines();
    
    // Non-copyable
    Pipelines(const Pipelines&) = delete;
    Pipelines& operator=(const Pipelines&) = delete;
    
    /// Initialize pipelines with Metal context and display format
    /// @param context Metal context providing device
    /// @param displayFormat Pixel format for final display render pipeline
    /// @return true if all pipelines compiled successfully
    bool initialize(const MetalContext& context, MTLPixelFormat displayFormat);

    /// Same as initialize(context, ...): the device is all it reads from the context. The window calls this on a
    /// background thread for the source-feature pipelines.
    bool initialize(MTLDeviceHandle device, MTLPixelFormat displayFormat);

    /// Enable verbose timing logs (headless/diagnostic)
    void setVerboseTiming(bool enabled) { m_verboseTiming = enabled; }

    /// Compile the shaders with PT_SOURCE_FEATURES=1 (Tungsten-source closures, textures and transport). Call before
    /// initialize(); the default set compiles none of that code, so it is the code main compiles.
    void setSourceFeatures(bool enabled) { m_sourceFeatures = enabled; }
    
    /// Reload shaders and recompile pipelines (useful for hot-reloading)
    /// @param context Metal context
    /// @param displayFormat Display pixel format
    /// @return true if reload succeeded
    bool reload(const MetalContext& context, MTLPixelFormat displayFormat);
    
    /// Release all pipeline state objects
    void shutdown();
    
    // Pipeline state accessors
    // The megakernel integrate pipelines (software, hardware, hardware with default features) are built on first
    // use: each is a cold compile of minutes, and a run dispatches one of them, or none on the wavefront. A failed
    // build logs the pipeline error and stops the run.
    MTLComputePipelineStateHandle integrate() const;
    MTLComputePipelineStateHandle integrateHardware() const;
    MTLComputePipelineStateHandle integrateHardwareDefaultFeatures() const;
    /// Whether the integrate pipelines can be built, without building them.
    bool integrateAvailable() const { return m_library != nullptr; }
    bool integrateHardwareAvailable() const;
    /// Builds the integrate and shade pipelines not built yet on a background queue, one after another (the window
    /// calls it once a frame is on screen), so a later executor or feature switch finds them ready. Starts once; with
    /// wavefrontFirst (also on a later call), the shade pipelines come before the integrate ones still left.
    void buildIntegrateVariantsInBackground(bool wavefrontFirst = false) const;
    /// Which shade pipeline the background build takes first when it takes the shade pipelines first: the
    /// default-features direct-surface one (a direct-surface frame with every research and debug gate off needs only
    /// it), or the general ones (gates on, or the resolved surface shaded). The latest call wins, before or after the
    /// build has started.
    void preferDefaultFeaturesShade(bool preferDefault) const;
    /// Whether a megakernel integrate variant (0 software, 1 hardware, 2 hardware with default features: the numbers
    /// RenderLoop selects them by) is not built yet and can still be built, without building it: fetching it now
    /// would wait for its compile. False once it is built, when its build failed (fetching it then logs the error and
    /// stops the run, as before) or when the device cannot run it.
    bool integrateVariantPending(int variant) const;
    /// Whether any megakernel integrate variant is pending (integrateVariantPending), without choosing one. When none
    /// is, a megakernel frame has nothing to wait for, so the window skips selecting its variant, which builds the
    /// frame's uniforms once more (RenderLoop::megakernelIntegrateVariant).
    bool integrateVariantsPending() const;
    /// Whether the build of this megakernel integrate variant failed (its error is logged). A frame that fetches it
    /// logs the error again and stops the run.
    bool integrateVariantFailed(int variant) const;
    /// The background build takes this integrate variant next, after the variant compiling now, and starts if it has
    /// not. The window calls it instead of fetching a pending variant, so that its thread never waits for a compile
    /// (it shows the UI meanwhile). The latest call wins.
    void buildIntegrateVariantFirst(int variant) const;
    /// Withdraws the request of buildIntegrateVariantFirst: the background build goes on in its default order. The
    /// window calls it when a frame waits on no integrate variant (a shade wait, or a path frame), so that an
    /// earlier frame's request does not keep the loop picking that variant first.
    void clearPreferredIntegrate() const;
    /// The integrate variant's name in the pipeline logs, with its Pipelines object and library.
    std::string integrateVariantLabel(int variant) const;
    /// Pauses or resumes the background build between two variants (a variant compiling now finishes first). The
    /// window has two Pipelines objects; it pauses the one its scene does not use while the other one still has
    /// variants to build, so the two background builds do not compete for the compiler. Logged on each change.
    void setBackgroundBuildPaused(bool paused) const;
    /// True when no integrate or shade variant this device supports is left to build (each is built or failed).
    bool backgroundBuildComplete() const;
    /// True once buildIntegrateVariantsInBackground has been called. That call starts the background build, or starts
    /// none when every variant this device supports is already built. From then on the wavefront shade fetches that
    /// do not wait (wavefrontShadeDefaultFeatures, wavefrontShadeResolvedDefaultFeatures) never compile.
    bool backgroundBuildStarted() const;
    MTLComputePipelineStateHandle wavefrontReset() const { return m_wavefrontResetPipeline; }
    MTLComputePipelineStateHandle wavefrontBuildDispatchArgs() const { return m_wavefrontBuildDispatchArgsPipeline; }
    MTLComputePipelineStateHandle wavefrontCompactQueue() const { return m_wavefrontCompactQueuePipeline; }
    MTLComputePipelineStateHandle wavefrontPrepareIteration() const { return m_wavefrontPrepareIterationPipeline; }
    MTLComputePipelineStateHandle wavefrontGeneratePrimary() const { return m_wavefrontGeneratePrimaryPipeline; }
    MTLComputePipelineStateHandle wavefrontIntersect() const { return m_wavefrontIntersectPipeline; }
    MTLComputePipelineStateHandle wavefrontIntersectHardware() const { return m_wavefrontIntersectHardwarePipeline; }
    /// The general shade pipelines (direct and resolved surface) are built on first use, as the integrate pipelines
    /// are: a caller that finds one not built waits for it (logged), and a failed build stops the run, as it did at
    /// initialization.
    MTLComputePipelineStateHandle wavefrontShade() const;
    MTLComputePipelineStateHandle wavefrontShadeResolveSurface() const { return m_wavefrontShadeResolveSurfacePipeline; }
    MTLComputePipelineStateHandle wavefrontShadeResolved() const;
    /// Whether the shade pipelines can be built, without building them.
    bool wavefrontShadeAvailable() const { return m_lazyIntegrate != nullptr; }
    /// Whether the general shade pipeline is built (and the resolved-surface one, when asked), without building
    /// either. The general pipeline serves any frame: a frame with research gates on needs it, and one with them off
    /// uses the default-features variant when that is built, else this one.
    bool wavefrontShadeReady(bool resolvedSurface) const;
    /// Whether the general shade pipeline (or the resolved-surface one, when asked) failed to build: it will never be
    /// ready, and fetching it stops the run.
    bool wavefrontShadeFailed(bool resolvedSurface) const;
    /// The shade kernel's default-features specializations (function constant 2, every research and debug gate
    /// folded to 0, as the hardware megakernel's): built on first use without waiting on another build; nil when that
    /// build is busy or failed (the caller keeps the general shade pipeline).
    MTLComputePipelineStateHandle wavefrontShadeDefaultFeatures() const;
    /// Whether the default-features direct-surface shade pipeline is built, or failed to build, without building it.
    bool wavefrontShadeDefaultFeaturesReady() const;
    bool wavefrontShadeDefaultFeaturesFailed() const;
    MTLComputePipelineStateHandle wavefrontShadeResolvedDefaultFeatures() const;
    /// Whether the default-features resolved-surface shade pipeline is built, or failed to build, without building it.
    bool wavefrontShadeResolvedDefaultFeaturesReady() const;
    bool wavefrontShadeResolvedDefaultFeaturesFailed() const;
    MTLComputePipelineStateHandle wavefrontShadeIndirectProbe() const { return m_wavefrontShadeIndirectProbePipeline; }
    MTLComputePipelineStateHandle wavefrontShadeSurfaceProbe() const { return m_wavefrontShadeSurfaceProbePipeline; }
    MTLComputePipelineStateHandle wavefrontShadeMetadataProbe() const { return m_wavefrontShadeMetadataProbePipeline; }
    MTLComputePipelineStateHandle wavefrontShadeScalarProbe() const { return m_wavefrontShadeScalarProbePipeline; }
    MTLComputePipelineStateHandle wavefrontShadeClosureProbe() const { return m_wavefrontShadeClosureProbePipeline; }
    MTLComputePipelineStateHandle wavefrontShadeBsdfProbe() const { return m_wavefrontShadeBsdfProbePipeline; }
    MTLComputePipelineStateHandle wavefrontRestirDiDirectLighting() const { return m_wavefrontRestirDiDirectLightingPipeline; }
    MTLComputePipelineStateHandle wavefrontBuildShadowIndices() const { return m_wavefrontBuildShadowIndicesPipeline; }
    MTLComputePipelineStateHandle wavefrontShadow() const { return m_wavefrontShadowPipeline; }
    MTLComputePipelineStateHandle wavefrontShadowIndexed() const { return m_wavefrontShadowIndexedPipeline; }
    MTLComputePipelineStateHandle wavefrontShadowHardware() const { return m_wavefrontShadowHardwarePipeline; }
    MTLComputePipelineStateHandle wavefrontShadowIndexedHardware() const { return m_wavefrontShadowIndexedHardwarePipeline; }
    MTLComputePipelineStateHandle wavefrontSwapQueues() const { return m_wavefrontSwapQueuesPipeline; }
    MTLComputePipelineStateHandle wavefrontAccumulate() const { return m_wavefrontAccumulatePipeline; }
    MTLComputePipelineStateHandle wavefrontRadianceCacheTrain() const { return m_wavefrontRadianceCacheTrainPipeline; }
    MTLComputePipelineStateHandle present() const { return m_presentPipeline; }
    MTLComputePipelineStateHandle svgfTemporal() const { return m_svgfTemporalPipeline; }
    MTLComputePipelineStateHandle svgfAtrous() const { return m_svgfAtrousPipeline; }
    MTLComputePipelineStateHandle svgfCompositeSplit() const { return m_svgfCompositeSplitPipeline; }
    MTLComputePipelineStateHandle mlReconstructionTiny() const { return m_mlReconstructionTinyPipeline; }
    MTLComputePipelineStateHandle clear() const { return m_clearPipeline; }
    MTLRenderPipelineStateHandle display() const { return m_displayPipeline; }
    MTLLibraryHandle library() const { return m_library; }
    MTLArgumentEncoderHandle materialResourcesArgumentEncoder() const { return m_materialResourcesArgumentEncoder; }
    /// The integrate pipelines' build state, shared with a background build (Pipelines.mm).
    struct LazyIntegrateState;

    /// The compile records, with those of integrate pipelines built since initialization.
    CompilationReport compilationReport() const;
    
    /// Check if pipelines are valid and ready to use
    bool isValid() const {
        return m_presentPipeline != nullptr && 
               m_clearPipeline != nullptr && 
               m_displayPipeline != nullptr &&
               m_library != nullptr;
    }
    
private:
    /// Tells the background build loop of the current lazy state to stop and wakes it if it waits or is paused. Does
    /// nothing without a lazy state.
    void cancelBackgroundBuild();

    MTLDeviceHandle m_device = nullptr;
    MTLLibraryHandle m_library = nullptr;
    
    // Compute pipelines
    // Built on first use; shared with a background build, which may outlive a reload (Pipelines.mm).
    std::shared_ptr<LazyIntegrateState> m_lazyIntegrate;
    static MTLComputePipelineStateHandle integrateVariant(const std::shared_ptr<LazyIntegrateState>& state,
                                                          int variant,
                                                          bool foreground);
    static MTLComputePipelineStateHandle lazyVariantWithoutWaiting(const std::shared_ptr<LazyIntegrateState>& state,
                                                                   int variant);
    MTLComputePipelineStateHandle m_wavefrontResetPipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontBuildDispatchArgsPipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontCompactQueuePipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontPrepareIterationPipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontGeneratePrimaryPipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontIntersectPipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontIntersectHardwarePipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontShadeResolveSurfacePipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontShadeIndirectProbePipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontShadeSurfaceProbePipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontShadeMetadataProbePipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontShadeScalarProbePipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontShadeClosureProbePipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontShadeBsdfProbePipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontRestirDiDirectLightingPipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontBuildShadowIndicesPipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontShadowPipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontShadowIndexedPipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontShadowHardwarePipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontShadowIndexedHardwarePipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontSwapQueuesPipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontAccumulatePipeline = nullptr;
    MTLComputePipelineStateHandle m_wavefrontRadianceCacheTrainPipeline = nullptr;
    MTLComputePipelineStateHandle m_presentPipeline = nullptr;
    MTLComputePipelineStateHandle m_svgfTemporalPipeline = nullptr;
    MTLComputePipelineStateHandle m_svgfAtrousPipeline = nullptr;
    MTLComputePipelineStateHandle m_svgfCompositeSplitPipeline = nullptr;
    MTLComputePipelineStateHandle m_mlReconstructionTinyPipeline = nullptr;
    MTLComputePipelineStateHandle m_clearPipeline = nullptr;
    MTLArgumentEncoderHandle m_materialResourcesArgumentEncoder = nullptr;
    MTLBinaryArchiveHandle m_binaryArchive = nullptr;
    std::string m_binaryArchivePath;
    
    // Render pipeline
    MTLRenderPipelineStateHandle m_displayPipeline = nullptr;
    bool m_verboseTiming = false;
    bool m_sourceFeatures = false;
    CompilationReport m_compilationReport{};
    
    bool compileShaders(MTLDeviceHandle device);
    bool createComputePipelines();
    bool createDisplayPipeline(MTLPixelFormat displayFormat);
};

}  // namespace PathTracer
