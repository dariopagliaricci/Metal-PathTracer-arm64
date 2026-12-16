#pragma once

// ⚠️ INTERNAL HEADER - Subject to change without notice
// This header is part of PathTracer's internal implementation.
// Use only the public API from MetalRenderer.h

#include <CoreGraphics/CoreGraphics.h>

#include <string>

#include "MetalShaderTypes.h"
#include "RenderSettings.h"

namespace PathTracer {

// Forward declarations
class Accumulation;
class SceneResources;

/// Builds uniform buffer data for path tracing and display
/// Centralizes camera setup and uniform population
class UniformBuilder {
public:
    /// Build path tracing uniforms
    /// @param settings Render settings
    /// @param accumulation Accumulation state for frame/sample indices
    /// @param scene Scene resources for geometry counts
    /// @param renderSize Internal render resolution
    /// @return Populated PathtraceUniforms struct
    static PathTracerShaderTypes::PathtraceUniforms buildPathtraceUniforms(
        const RenderSettings& settings,
        const Accumulation& accumulation,
        const SceneResources& scene,
        CGSize renderSize);

    /// The uniforms of a wavefront frame: buildPathtraceUniforms with enableMnee at 0. Bounce MNEE runs in the
    /// megakernel's trace and on Embree only, and no wavefront value depends on the gate (see the definition), so at 0
    /// it no longer keeps the frame off the default-features shade pipeline (O89). A frame the wavefront hands to the
    /// megakernel builds its uniforms with buildPathtraceUniforms and keeps MNEE.
    static PathTracerShaderTypes::PathtraceUniforms buildWavefrontPathtraceUniforms(
        const RenderSettings& settings,
        const Accumulation& accumulation,
        const SceneResources& scene,
        CGSize renderSize);

    /// True when every research and debug gate is 0, so the default-features hardware
    /// megakernel (gates folded at compile time) renders the same features as the general one.
    /// The direct-light mode is not a gate and may have any value.
    static bool usesOnlyDefaultFeatures(const PathTracerShaderTypes::PathtraceUniforms& uniforms);

    /// The gates of usesOnlyDefaultFeatures that are on, by uniform name, comma-separated ("" when none is),
    /// so the log can say which one keeps the megakernel on its general pipeline.
    static std::string liveFeatureGates(const PathTracerShaderTypes::PathtraceUniforms& uniforms);

    /// Build display uniforms for tonemapping
    /// @param settings Render settings
    /// @return Populated DisplayUniforms struct
    static PathTracerShaderTypes::DisplayUniforms buildDisplayUniforms(
        const RenderSettings& settings);
};

}  // namespace PathTracer