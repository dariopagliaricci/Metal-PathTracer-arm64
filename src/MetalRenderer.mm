#import <AppKit/AppKit.h>
#import <dispatch/dispatch.h>
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>
#import <objc/runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <filesystem>

#include <simd/simd.h>

#include "MetalRenderer.h"
#include "MetalShaderTypes.h"
#include "IntersectionProvider.h"
#include "renderer/Accumulation.h"
#include "renderer/BvhBuilder.h"
#include "renderer/DenoiserContext.h"
#include "renderer/FrameGapEvents.h"
#include "renderer/ImageWriter.h"
#include "renderer/MetalContext.h"
#include "renderer/Pipelines.h"
#include "renderer/SceneResources.h"
#include "renderer/ScopedUserActivity.h"
#include "renderer/SceneManager.h"
#include "renderer/MetalHandles.h"
#include "renderer/PerformanceStats.h"
#include "renderer/RenderLoop.h"
#include "renderer/RenderSettings.h"
#include "renderer/SettingsUtils.h"
#include "renderer/SpectralSensor.h"
#include "renderer/TraversalService.h"
#include "renderer/UIOverlay.h"
#include "renderer/UniformBuilder.h"
#include "shared/cpp_prelude.h"      // shaders/shared, compiled as C++ (EP8)
#include "shared/source_features.h"

#ifndef PATH_TRACER_ENABLE_OIDN
#define PATH_TRACER_ENABLE_OIDN 0
#endif

#ifndef PATH_TRACER_GIT_HASH
#define PATH_TRACER_GIT_HASH "unknown"
#endif

// ImGui is only needed for windowed mode (not headless)
#if __has_include("imgui.h")
#include "imgui.h"
#include "imgui_internal.h"
#include "backends/imgui_impl_metal.h"
#include "backends/imgui_impl_osx.h"
#define HAS_IMGUI 1
#else
#define HAS_IMGUI 0
#endif

static char kPathTracerCenteredTitleLabelKey;

namespace {
constexpr float kMinRenderScale = 0.5f;
constexpr float kMaxRenderScale = 2.0f;
constexpr CGFloat kMaxRenderDimension = 8192.0;
constexpr double kMaxRenderPixels = 16.0 * 1024.0 * 1024.0;  // ~16 MP cap for windowed mode
constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;
constexpr float kCameraPitchLimitRadians = 89.9f * (kPi / 180.0f);
constexpr float kCameraSmoothingCutoffHz = 12.0f;
// The window's texture byte budget (O85, Dario 14 Dec 2026): 15 % of the device's recommended working set, at
// least 512 MiB and at most 8 GiB. The panel shows the maps it skips.
constexpr uint64_t kInteractiveTextureBudgetMinBytes = 512ull * 1024ull * 1024ull;
constexpr uint64_t kInteractiveTextureBudgetFallbackBytes = 1024ull * 1024ull * 1024ull;
constexpr uint64_t kInteractiveTextureBudgetMaxBytes = 8ull * 1024ull * 1024ull * 1024ull;
constexpr double kInteractiveTextureBudgetFraction = 0.15;
constexpr double kInteractiveSceneWorkingSetFraction = 0.80;
constexpr uint64_t kExclusiveActiveSceneBytes = 768ull * 1024ull * 1024ull;
constexpr uint64_t kExclusiveActiveGeometryBytes = 384ull * 1024ull * 1024ull;
constexpr uint64_t kExclusiveActiveTextureBytes = 384ull * 1024ull * 1024ull;
constexpr uint32_t kExclusiveActiveTriangleCount = 2'000'000u;
constexpr uint64_t kExclusiveIncomingAssetBytes = 256ull * 1024ull * 1024ull;
constexpr uint64_t kPreflightDirectorySizeCapBytes = 2ull * 1024ull * 1024ull * 1024ull;

inline uint64_t CurrentAllocatedSizeBytes(id<MTLDevice> device) {
    if (!device) {
        return 0u;
    }
    if ([device respondsToSelector:@selector(currentAllocatedSize)]) {
        return static_cast<uint64_t>(device.currentAllocatedSize);
    }
    return 0u;
}

inline double BytesToMiB(uint64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

inline std::string FormatMiB(uint64_t bytes) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2) << BytesToMiB(bytes) << " MiB";
    return out.str();
}

inline NSString* ToNSString(const std::string& value) {
    return [NSString stringWithUTF8String:value.c_str()];
}

const char* ViewportQualityPresetName(PathTracer::RenderSettings::ViewportQualityPreset preset) {
    using ViewportQualityPreset = PathTracer::RenderSettings::ViewportQualityPreset;
    switch (preset) {
        case ViewportQualityPreset::Interactive:
            return "viewport_metal_interactive";
        case ViewportQualityPreset::Balanced:
            return "viewport_metal_balanced";
        case ViewportQualityPreset::FinalPreview:
            return "viewport_metal_final_preview";
        case ViewportQualityPreset::Custom:
        default:
            return "custom";
    }
}

const char* ViewportQualityPresetMaturity(PathTracer::RenderSettings::ViewportQualityPreset preset) {
    using ViewportQualityPreset = PathTracer::RenderSettings::ViewportQualityPreset;
    switch (preset) {
        case ViewportQualityPreset::Interactive:
            return "current/foundation";
        case ViewportQualityPreset::Balanced:
            return "planned/near-term";
        case ViewportQualityPreset::FinalPreview:
            return "planned/high-quality-preview";
        case ViewportQualityPreset::Custom:
        default:
            return "custom-override";
    }
}

NSView* TitlebarContainerForWindow(NSWindow* window) {
    NSButton* closeButton = [window standardWindowButton:NSWindowCloseButton];
    if (closeButton.superview) {
        return closeButton.superview;
    }
    return window.contentView.superview;
}

NSTextField* ExistingCenteredTitleLabel(NSWindow* window) {
    id existing = objc_getAssociatedObject(window, &kPathTracerCenteredTitleLabelKey);
    if ([existing isKindOfClass:[NSTextField class]]) {
        return (NSTextField*)existing;
    }
    return nil;
}

void ConfigureCenteredWindowTitle(NSWindow* window, const std::string& title) {
    if (!window) {
        return;
    }

    NSString* nsTitle = ToNSString(title);
    [window setTitle:nsTitle];

    if ((window.styleMask & NSWindowStyleMaskTitled) == 0) {
        return;
    }

    NSView* titlebarContainer = TitlebarContainerForWindow(window);
    NSButton* closeButton = [window standardWindowButton:NSWindowCloseButton];
    if (!titlebarContainer || !closeButton) {
        return;
    }

    window.titleVisibility = NSWindowTitleHidden;

    NSTextField* label = ExistingCenteredTitleLabel(window);
    if (!label) {
        label = [NSTextField labelWithString:nsTitle];
        label.alignment = NSTextAlignmentCenter;
        label.lineBreakMode = NSLineBreakByTruncatingTail;
        label.font = [NSFont systemFontOfSize:[NSFont systemFontSize]
                                        weight:NSFontWeightSemibold];
        label.translatesAutoresizingMaskIntoConstraints = NO;
        objc_setAssociatedObject(window,
                                 &kPathTracerCenteredTitleLabelKey,
                                 label,
                                 OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    } else {
        label.stringValue = nsTitle;
    }

    if (label.superview != titlebarContainer) {
        [label removeFromSuperview];
        [titlebarContainer addSubview:label];
        [NSLayoutConstraint activateConstraints:@[
            [label.centerXAnchor constraintEqualToAnchor:titlebarContainer.centerXAnchor],
            [label.centerYAnchor constraintEqualToAnchor:closeButton.centerYAnchor],
            [label.leadingAnchor constraintGreaterThanOrEqualToAnchor:closeButton.trailingAnchor
                                                             constant:12.0],
            [label.widthAnchor constraintLessThanOrEqualToAnchor:titlebarContainer.widthAnchor
                                                        constant:-240.0]
        ]];
    }
}

void SuspendCenteredWindowTitle(NSWindow* window) {
    if (!window) {
        return;
    }
    NSTextField* label = ExistingCenteredTitleLabel(window);
    if (label) {
        [label removeFromSuperview];
        objc_setAssociatedObject(window,
                                 &kPathTracerCenteredTitleLabelKey,
                                 nil,
                                 OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
}

inline std::string TraversalCoverageEntry(const char* label,
                                          const PathTracer::TraversalServiceDecision& decision,
                                          const char* scope = nullptr) {
    std::string entry = label;
    entry += "=";
    entry += decision.usesHardware ? "hwrt" : "swrt";
    if (scope && *scope) {
        entry += "(";
        entry += scope;
        entry += ")";
    }
    if (!decision.usesHardware && !decision.fallbackReason.empty()) {
        entry += "[";
        entry += decision.fallbackReason;
        entry += "]";
    }
    return entry;
}

inline std::string JoinTraversalCoverage(std::initializer_list<std::string> entries) {
    std::string joined;
    for (const std::string& entry : entries) {
        if (!joined.empty()) {
            joined += "; ";
        }
        joined += entry;
    }
    return joined;
}

inline const char* TextureBudgetPolicyLabel(PathTracer::TextureBudgetPolicy policy) {
    switch (policy) {
        case PathTracer::TextureBudgetPolicy::Strict:
            return "strict";
        case PathTracer::TextureBudgetPolicy::Warn:
            return "warn";
        case PathTracer::TextureBudgetPolicy::Ignore:
            return "ignore";
    }
    return "unknown";
}

inline const char* PilotModeLabel(PathTracer::PilotMode mode) {
    switch (mode) {
        case PathTracer::PilotMode::FullClamped:
            return "full_clamped";
        case PathTracer::PilotMode::GeoOnly:
            return "geo_only";
        case PathTracer::PilotMode::AlbedoOnly:
            return "albedo_only";
    }
    return "unknown";
}

inline uint64_t SaturatingAdd(uint64_t a, uint64_t b) {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a + b;
}

inline uint64_t DeviceRecommendedWorkingSetBytes(id<MTLDevice> device) {
    if (device && [device respondsToSelector:@selector(recommendedMaxWorkingSetSize)]) {
        return static_cast<uint64_t>(device.recommendedMaxWorkingSetSize);
    }
    return 0u;
}

inline uint64_t InteractiveWorkingSetLimitBytes(uint64_t recommendedBytes) {
    if (recommendedBytes == 0u) {
        return 0u;
    }
    return static_cast<uint64_t>(static_cast<double>(recommendedBytes) *
                                 kInteractiveSceneWorkingSetFraction);
}

inline PathTracer::TextureLoadPolicy MakeInteractiveTextureLoadPolicy(id<MTLDevice> device) {
    PathTracer::TextureLoadPolicy policy{};
    policy.policy = PathTracer::TextureBudgetPolicy::Warn;
    policy.pilotMode = PathTracer::PilotMode::FullClamped;

    const uint64_t recommendedBytes = DeviceRecommendedWorkingSetBytes(device);
    if (recommendedBytes > 0u) {
        const uint64_t scaledBudget =
            static_cast<uint64_t>(static_cast<double>(recommendedBytes) *
                                  kInteractiveTextureBudgetFraction);
        policy.maxTextureBytes = std::clamp(scaledBudget,
                                            kInteractiveTextureBudgetMinBytes,
                                            kInteractiveTextureBudgetMaxBytes);
    } else {
        policy.maxTextureBytes = kInteractiveTextureBudgetFallbackBytes;
    }
    return policy;
}

inline bool EnvFlagEnabled(const char* name) {
    const char* value = std::getenv(name);
    if (!value || !*value) {
        return false;
    }
    return std::strcmp(value, "0") != 0 &&
           std::strcmp(value, "false") != 0 &&
           std::strcmp(value, "FALSE") != 0 &&
           std::strcmp(value, "no") != 0 &&
           std::strcmp(value, "NO") != 0;
}

inline double EnvDoubleOrDefault(const char* name, double defaultValue) {
    const char* value = std::getenv(name);
    if (!value || !*value) {
        return defaultValue;
    }
    char* end = nullptr;
    const double parsed = std::strtod(value, &end);
    if (end == value || !std::isfinite(parsed)) {
        return defaultValue;
    }
    return parsed;
}

inline bool SceneLoadDiagnosticsEnabled() {
    static const bool enabled = EnvFlagEnabled("PT_SCENE_LOAD_DIAGNOSTICS");
    return enabled;
}

inline bool InteractiveExplicitRestirDiEnabled() {
    static const bool enabled = EnvFlagEnabled("PT_ENABLE_INTERACTIVE_EXPLICIT_RESTIR_DI");
    return enabled;
}

inline bool InteractiveStatsEnabled() {
    static const bool enabled = EnvFlagEnabled("PT_INTERACTIVE_STATS");
    return enabled;
}

inline bool WavefrontShadeIndirectEnabled() {
    static const bool enabled = EnvFlagEnabled("PT_ENABLE_WAVEFRONT_SHADE_INDIRECT");
    return enabled;
}

// RenderLoop's rule for the resolved-surface shade (WavefrontResolvedShadeActive in RenderLoop.mm): the setting or
// PT_ENABLE_WAVEFRONT_SHADE_INDIRECT, with volume transport off. The window's shade wait must predict the same
// pipeline; with the setting alone, the environment flag made the first frame compile the resolved shade on the
// window's thread.
inline bool WavefrontResolvedShadeRequested(const PathTracer::RenderSettings& settings) {
    return (settings.wavefrontShadeIndirectEnabled || WavefrontShadeIndirectEnabled()) &&
           settings.volumeTransportMode == PathTracer::RenderSettings::VolumeTransportMode::Off;
}

inline bool WavefrontShadeIndirectProbeEnabled() {
    static const bool enabled = EnvFlagEnabled("PT_ENABLE_WAVEFRONT_SHADE_INDIRECT_PROBE");
    return enabled;
}

inline bool WavefrontShadeSurfaceProbeEnabled() {
    static const bool enabled = EnvFlagEnabled("PT_ENABLE_WAVEFRONT_SHADE_SURFACE_PROBE");
    return enabled;
}

inline bool WavefrontShadeMetadataProbeEnabled() {
    static const bool enabled = EnvFlagEnabled("PT_ENABLE_WAVEFRONT_SHADE_METADATA_PROBE");
    return enabled;
}

inline bool WavefrontShadeScalarProbeEnabled() {
    static const bool enabled = EnvFlagEnabled("PT_ENABLE_WAVEFRONT_SHADE_SCALAR_PROBE");
    return enabled;
}

inline bool WavefrontShadeBsdfProbeEnabled() {
    static const bool enabled = EnvFlagEnabled("PT_ENABLE_WAVEFRONT_SHADE_BSDF_PROBE");
    return enabled;
}

inline bool WavefrontShadeClosureProbeEnabled() {
    static const bool enabled = EnvFlagEnabled("PT_ENABLE_WAVEFRONT_SHADE_CLOSURE_PROBE");
    return enabled;
}

inline bool WavefrontShadowIndirectEnabled() {
    static const bool enabled = EnvFlagEnabled("PT_ENABLE_WAVEFRONT_SHADOW_INDIRECT");
    return enabled;
}

inline double InteractiveStatsIntervalSeconds() {
    static const double interval =
        std::max(0.1, EnvDoubleOrDefault("PT_INTERACTIVE_STATS_INTERVAL", 1.0));
    return interval;
}

inline double InteractiveStatsSummaryIntervalSeconds() {
    static const double interval =
        std::max(0.0, EnvDoubleOrDefault("PT_INTERACTIVE_STATS_SUMMARY_INTERVAL", 60.0));
    return interval;
}

inline std::string EnvStringOrDefault(const char* name, const std::string& defaultValue) {
    const char* value = std::getenv(name);
    if (!value || !*value) {
        return defaultValue;
    }
    return std::string(value);
}

inline std::string InteractiveStatsJsonPath() {
    static const std::string path = []() {
        const std::string explicitPath = EnvStringOrDefault("PT_INTERACTIVE_STATS_JSON", "");
        if (!explicitPath.empty()) {
            return explicitPath;
        }

        std::time_t now = std::time(nullptr);
        std::tm localTime{};
        if (localtime_r(&now, &localTime) == nullptr) {
            return std::string();
        }
        std::ostringstream out;
        out << "benchmarks/interactive_stats_session_"
            << std::put_time(&localTime, "%Y%m%d_%H%M%S")
            << ".json";
        return out.str();
    }();
    return path;
}

inline std::string CurrentLocalTimestampString() {
    std::time_t now = std::time(nullptr);
    std::tm localTime{};
    if (localtime_r(&now, &localTime) == nullptr) {
        return std::string();
    }
    std::ostringstream out;
    out << std::put_time(&localTime, "%Y-%m-%dT%H:%M:%S%z");
    return out.str();
}

inline std::string JsonEscape(const std::string& value) {
    std::ostringstream out;
    for (const char rawCh : value) {
        const unsigned char ch = static_cast<unsigned char>(rawCh);
        switch (ch) {
            case '\\':
                out << "\\\\";
                break;
            case '"':
                out << "\\\"";
                break;
            case '\b':
                out << "\\b";
                break;
            case '\f':
                out << "\\f";
                break;
            case '\n':
                out << "\\n";
                break;
            case '\r':
                out << "\\r";
                break;
            case '\t':
                out << "\\t";
                break;
            default:
                if (ch < 0x20) {
                    out << "\\u"
                        << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(ch)
                        << std::dec << std::setfill(' ');
                } else {
                    out << static_cast<char>(ch);
                }
                break;
        }
    }
    return out.str();
}

inline bool InteractiveTransportHeavySceneSwitch(const PathTracer::RenderSettings& settings) {
    const bool restirDiLighting =
        settings.directLightMode == PathTracer::RenderSettings::DirectLightMode::RestirDi ||
        settings.directLightMode == PathTracer::RenderSettings::DirectLightMode::RestirDiRegirHybrid;
    return (restirDiLighting && InteractiveExplicitRestirDiEnabled()) ||
           settings.pathGuidingMode == PathTracer::RenderSettings::PathGuidingMode::Prototype ||
           settings.radianceCacheMode == PathTracer::RenderSettings::RadianceCacheMode::Prototype ||
           settings.restirPtMode != PathTracer::RenderSettings::RestirPtMode::Off ||
           settings.restirDebugEnabled ||
           settings.svgfDenoiseEnabled;
}

// The window's [Viewport] max depth line (O86). It is printed once the scene's settings are active: at the activation
// of a staged load, after the startup scene's load, and when the procedural scene becomes active. A staged load that
// fails or is cancelled prints none (O86b).
inline void LogViewportMaxDepth(const PathTracer::RenderSettings& settings, const std::string& sceneId) {
    NSLog(@"[Viewport] max depth %u from %s (viewport depth %u, preset %s), scene '%s'",
          settings.maxDepth,
          settings.maxDepthFromScene ? "the scene's maxDepth token" : "the viewport; the scene sets no maxDepth",
          settings.viewportMaxDepth,
          ViewportQualityPresetName(settings.viewportQualityPreset),
          sceneId.c_str());
}

inline void PreserveViewportQualityAfterInteractiveSceneLoad(
    PathTracer::RenderSettings& loadedSettings,
    const PathTracer::RenderSettings& viewportSettings) {
    loadedSettings.viewportQualityPreset = viewportSettings.viewportQualityPreset;
    loadedSettings.viewportQualityPresetOverridden = viewportSettings.viewportQualityPresetOverridden;
    loadedSettings.samplesPerFrame = viewportSettings.samplesPerFrame;
    // A scene's maxDepth token wins, so the window traces the depth headless does (O86). The [Viewport] line is
    // printed where the settings become active (LogViewportMaxDepth), not here.
    PathTracer::ApplyWindowSceneLoadDepth(loadedSettings, viewportSettings);
    loadedSettings.renderScale = viewportSettings.renderScale;
    // Wavefront forced by the previous scene's source features is not the viewport's own execution mode.
    loadedSettings.executionMode = viewportSettings.sourceForcedWavefront
                                       ? PathTracer::RenderSettings::ExecutionMode::Megakernel
                                       : viewportSettings.executionMode;
    loadedSettings.sourceForcedWavefront = false;
    loadedSettings.wavefrontSchedulingPolicy = viewportSettings.wavefrontSchedulingPolicy;
    loadedSettings.wavefrontCompactionEnabled = viewportSettings.wavefrontCompactionEnabled;
    loadedSettings.denoiseEnabled = viewportSettings.denoiseEnabled;
    loadedSettings.denoiseFrequency = viewportSettings.denoiseFrequency;
    loadedSettings.denoiseFilterType = viewportSettings.denoiseFilterType;
    loadedSettings.denoiseUseAlbedo = viewportSettings.denoiseUseAlbedo;
    loadedSettings.denoiseUseNormal = viewportSettings.denoiseUseNormal;
    loadedSettings.denoiseHdr = viewportSettings.denoiseHdr;
    loadedSettings.svgfDenoiseEnabled = viewportSettings.svgfDenoiseEnabled;
    loadedSettings.svgfDenoiseDirect = viewportSettings.svgfDenoiseDirect;
    loadedSettings.svgfDenoiseIndirect = viewportSettings.svgfDenoiseIndirect;
    loadedSettings.svgfAtrousIterations = viewportSettings.svgfAtrousIterations;
    loadedSettings.svgfNormalSigma = viewportSettings.svgfNormalSigma;
    loadedSettings.svgfAlbedoSigma = viewportSettings.svgfAlbedoSigma;
    loadedSettings.svgfLuminanceSigma = viewportSettings.svgfLuminanceSigma;
}

// The render size and scale a Presentation Mode resolution lock sets. Off leaves the settings as they are.
inline void ApplyPresentationResolutionLock(PathTracer::RenderSettings& settings,
                                            PathTracer::PresentationSettings::RenderResolutionLock lockMode) {
    switch (lockMode) {
        case PathTracer::PresentationSettings::RenderResolutionLock::Lock1280x720:
            settings.renderWidth = 1280u;
            settings.renderHeight = 720u;
            settings.renderScale = 1.0f;
            break;
        case PathTracer::PresentationSettings::RenderResolutionLock::Lock1920x1080:
            settings.renderWidth = 1920u;
            settings.renderHeight = 1080u;
            settings.renderScale = 1.0f;
            break;
        case PathTracer::PresentationSettings::RenderResolutionLock::Off:
        default:
            break;
    }
}

std::string ToLowerAscii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

bool TextContainsCaseInsensitive(const std::string& text, const char* needle) {
    if (!needle || !*needle) {
        return false;
    }
    return ToLowerAscii(text).find(ToLowerAscii(needle)) != std::string::npos;
}

PathTracer::HistoryResetReason HistoryResetReasonForDirtyReason(const std::string& reason) {
    const std::string lower = ToLowerAscii(reason);
    if (lower.find("resolution") != std::string::npos ||
        lower.find("resize") != std::string::npos ||
        lower.find("render_scale") != std::string::npos ||
        lower.find("presentation") != std::string::npos) {
        return PathTracer::HistoryResetReason::ResolutionChanged;
    }
    if (lower.find("camera") != std::string::npos) {
        return PathTracer::HistoryResetReason::CameraCut;
    }
    if (lower.find("scene") != std::string::npos ||
        lower.find("object_transform") != std::string::npos ||
        lower.find("object_reset") != std::string::npos) {
        return PathTracer::HistoryResetReason::SceneReloaded;
    }
    if (lower.find("material") != std::string::npos ||
        lower.find("texture") != std::string::npos) {
        return PathTracer::HistoryResetReason::MaterialTableChanged;
    }
    if (lower.find("light") != std::string::npos ||
        lower.find("environment") != std::string::npos ||
        lower.find("emissive") != std::string::npos) {
        return PathTracer::HistoryResetReason::LightTableChanged;
    }
    if (lower.find("manual") != std::string::npos ||
        lower.find("debug") != std::string::npos) {
        return PathTracer::HistoryResetReason::ManualDebugReset;
    }
    return PathTracer::HistoryResetReason::FeatureToggleChanged;
}

std::string TrimAscii(std::string value) {
    auto isSpace = [](unsigned char c) {
        return std::isspace(c) != 0;
    };
    value.erase(value.begin(), std::find_if(value.begin(), value.end(), [&](char ch) {
        return !isSpace(static_cast<unsigned char>(ch));
    }));
    value.erase(std::find_if(value.rbegin(), value.rend(), [&](char ch) {
        return !isSpace(static_cast<unsigned char>(ch));
    }).base(), value.end());
    return value;
}

bool HasExtensionCaseInsensitive(const std::filesystem::path& path, const char* extension) {
    return TextContainsCaseInsensitive(ToLowerAscii(path.extension().string()), extension);
}

uint64_t FileSizeBytes(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || !std::filesystem::is_regular_file(path, ec)) {
        return 0u;
    }
    const uintmax_t bytes = std::filesystem::file_size(path, ec);
    if (ec) {
        return 0u;
    }
    return static_cast<uint64_t>(std::min<uintmax_t>(bytes, std::numeric_limits<uint64_t>::max()));
}

uint64_t DirectorySizeBytesCapped(const std::filesystem::path& directory, uint64_t capBytes) {
    std::error_code ec;
    if (!std::filesystem::exists(directory, ec) || !std::filesystem::is_directory(directory, ec)) {
        return 0u;
    }

    uint64_t total = 0u;
    std::filesystem::recursive_directory_iterator it(
        directory,
        std::filesystem::directory_options::skip_permission_denied,
        ec);
    std::filesystem::recursive_directory_iterator end;
    while (!ec && it != end) {
        const auto& entry = *it;
        if (entry.is_regular_file(ec)) {
            total = SaturatingAdd(total, FileSizeBytes(entry.path()));
            if (total >= capBytes) {
                return capBytes;
            }
        } else {
            ec.clear();
        }
        it.increment(ec);
    }
    return total;
}

std::string ExtractDirectiveValue(const std::string& line, const char* key) {
    const std::string keyText = key ? key : "";
    if (keyText.empty()) {
        return {};
    }
    const size_t keyPos = line.find(keyText);
    if (keyPos == std::string::npos) {
        return {};
    }
    size_t valueStart = keyPos + keyText.size();
    if (valueStart >= line.size()) {
        return {};
    }
    if (line[valueStart] == '"' || line[valueStart] == '\'') {
        const char quote = line[valueStart++];
        const size_t valueEnd = line.find(quote, valueStart);
        return line.substr(valueStart, valueEnd == std::string::npos ? std::string::npos : valueEnd - valueStart);
    }
    const size_t valueEnd = line.find_first_of(" \t\r\n", valueStart);
    return line.substr(valueStart, valueEnd == std::string::npos ? std::string::npos : valueEnd - valueStart);
}

std::filesystem::path ResolveSceneAssetPath(const std::filesystem::path& scenePath,
                                            const std::string& sceneDirectory,
                                            const std::string& assetPath) {
    namespace fs = std::filesystem;
    fs::path candidate(assetPath);
    if (candidate.is_absolute()) {
        return candidate;
    }

    std::error_code ec;
    if (!sceneDirectory.empty()) {
        fs::path fromSceneDirectory = fs::path(sceneDirectory) / candidate;
        if (fs::exists(fromSceneDirectory, ec)) {
            return fromSceneDirectory;
        }
        ec.clear();
    }

    fs::path fromSceneFile = scenePath.parent_path() / candidate;
    if (fs::exists(fromSceneFile, ec)) {
        return fromSceneFile;
    }
    return !sceneDirectory.empty() ? (fs::path(sceneDirectory) / candidate) : fromSceneFile;
}

uint64_t EstimateReferencedAssetBytes(const std::filesystem::path& assetPath) {
    const uint64_t fileBytes = FileSizeBytes(assetPath);
    if (HasExtensionCaseInsensitive(assetPath, ".gltf")) {
        return std::max(fileBytes,
                        DirectorySizeBytesCapped(assetPath.parent_path(), kPreflightDirectorySizeCapBytes));
    }
    return fileBytes;
}

struct SceneSwitchPreflight {
    uint64_t referencedAssetBytes = 0u;
    uint32_t meshReferenceCount = 0u;
    bool metadataExclusive = false;
    bool metadataLarge = false;
    bool knownLargeName = false;
};

bool SceneNameLooksLarge(const std::string& scenePath, const std::string& sceneId) {
    const std::string combined = scenePath + " " + sceneId;
    return TextContainsCaseInsensitive(combined, "bistro") ||
           TextContainsCaseInsensitive(combined, "san_miguel") ||
           TextContainsCaseInsensitive(combined, "san-miguel") ||
           TextContainsCaseInsensitive(combined, "sponza") ||
           TextContainsCaseInsensitive(combined, "hygieia") ||
           TextContainsCaseInsensitive(combined, "lucy");
}

SceneSwitchPreflight AnalyzeSceneSwitchPreflight(const std::string& scenePathString,
                                                 const std::string& sceneId,
                                                 const std::string& sceneDirectory) {
    namespace fs = std::filesystem;
    SceneSwitchPreflight preflight{};
    preflight.knownLargeName = SceneNameLooksLarge(scenePathString, sceneId);

    const fs::path scenePath(scenePathString);
    if (!HasExtensionCaseInsensitive(scenePath, ".scene")) {
        preflight.referencedAssetBytes = EstimateReferencedAssetBytes(scenePath);
        return preflight;
    }

    std::ifstream stream(scenePathString);
    if (!stream.is_open()) {
        return preflight;
    }

    std::unordered_set<std::string> seenAssets;
    std::string line;
    while (std::getline(stream, line)) {
        std::string trimmed = TrimAscii(line);
        if (trimmed.empty()) {
            continue;
        }

        const std::string lower = ToLowerAscii(trimmed);
        if (trimmed.front() == '#') {
            if (lower.find("loadpolicy=exclusive") != std::string::npos ||
                lower.find("load_policy=exclusive") != std::string::npos ||
                lower.find("scene-load=exclusive") != std::string::npos) {
                preflight.metadataExclusive = true;
            }
            if (lower.find("loadclass=large") != std::string::npos ||
                lower.find("load_class=large") != std::string::npos ||
                lower.find("large-scene") != std::string::npos) {
                preflight.metadataLarge = true;
            }
            continue;
        }

        if (lower.rfind("mesh", 0) != 0) {
            continue;
        }

        const std::string meshPath = ExtractDirectiveValue(trimmed, "path=");
        if (meshPath.empty()) {
            continue;
        }
        ++preflight.meshReferenceCount;

        const fs::path resolved = ResolveSceneAssetPath(scenePath, sceneDirectory, meshPath);
        std::error_code ec;
        const fs::path canonical = fs::weakly_canonical(resolved, ec);
        const std::string key = ec ? resolved.string() : canonical.string();
        ec.clear();
        if (!seenAssets.insert(key).second) {
            continue;
        }
        preflight.referencedAssetBytes =
            SaturatingAdd(preflight.referencedAssetBytes, EstimateReferencedAssetBytes(resolved));
    }

    return preflight;
}

struct MeshAggregateStats {
    uint32_t meshCount = 0u;
    uint64_t vertexCount = 0u;
    uint64_t indexCount = 0u;
    uint64_t triangleCount = 0u;
};

inline MeshAggregateStats CollectMeshAggregateStats(const PathTracer::SceneResources& resources) {
    MeshAggregateStats stats{};
    const auto& meshes = resources.meshes();
    stats.meshCount = static_cast<uint32_t>(meshes.size());
    for (const auto& mesh : meshes) {
        stats.vertexCount += static_cast<uint64_t>(mesh.vertices.size());
        stats.indexCount += static_cast<uint64_t>(mesh.indices.size());
    }
    stats.triangleCount = stats.indexCount / 3u;
    return stats;
}

struct GpuBufferSummary {
    uint32_t coreCount = 0u;
    uint32_t meshCount = 0u;
    uint64_t coreBytes = 0u;
    uint64_t meshBytes = 0u;
};

inline GpuBufferSummary CollectGpuBufferSummary(const PathTracer::SceneResources& resources) {
    GpuBufferSummary summary{};
    auto addCoreBuffer = [&](id<MTLBuffer> buffer) {
        if (!buffer) {
            return;
        }
        ++summary.coreCount;
        summary.coreBytes += static_cast<uint64_t>(buffer.length);
    };
    addCoreBuffer(resources.sphereBuffer());
    addCoreBuffer(resources.materialBuffer());
    addCoreBuffer(resources.rectangleBuffer());
    addCoreBuffer(resources.meshInfoBuffer());
    addCoreBuffer(resources.triangleBuffer());
    addCoreBuffer(resources.meshVertexBuffer());
    addCoreBuffer(resources.meshIndexBuffer());

    std::unordered_set<uintptr_t> seenMeshVertexBuffers;
    std::unordered_set<uintptr_t> seenMeshIndexBuffers;
    for (const auto& mesh : resources.meshes()) {
        if (mesh.vertexBuffer) {
            const uintptr_t key = reinterpret_cast<uintptr_t>(mesh.vertexBuffer);
            if (seenMeshVertexBuffers.insert(key).second) {
                ++summary.meshCount;
                summary.meshBytes += static_cast<uint64_t>(mesh.vertexBuffer.length);
            }
        }
        if (mesh.indexBuffer) {
            const uintptr_t key = reinterpret_cast<uintptr_t>(mesh.indexBuffer);
            if (seenMeshIndexBuffers.insert(key).second) {
                ++summary.meshCount;
                summary.meshBytes += static_cast<uint64_t>(mesh.indexBuffer.length);
            }
        }
    }
    return summary;
}

inline void LogCurrentAllocatedSize(const char* label, id<MTLDevice> device) {
    const uint64_t bytes = CurrentAllocatedSizeBytes(device);
    if (bytes == 0u) {
        return;
    }
    NSLog(@"[Metal] currentAllocatedSize %s %.1f MiB",
          label,
          BytesToMiB(bytes));
}

inline double CaptureDelaySeconds() {
    static const double seconds = []() {
        const char* value = std::getenv("PT_CAPTURE_DELAY_SECONDS");
        if (!value || !*value) {
            return 0.0;
        }
        char* end = nullptr;
        const double parsed = std::strtod(value, &end);
        if (end == value || !std::isfinite(parsed)) {
            return 0.0;
        }
        return std::max(0.0, parsed);
    }();
    return seconds;
}

inline void LogCommandBufferDiagnostics(id<MTLCommandBuffer> commandBuffer) {
    if (!commandBuffer) {
        return;
    }

    NSError* error = commandBuffer.error;
    if (error) {
        NSLog(@"[CB] error: %@", error);
        NSLog(@"[CB] error domain: %@", error.domain);
        NSLog(@"[CB] error code: %ld", static_cast<long>(error.code));
        NSLog(@"[CB] error userInfo: %@", error.userInfo);
    }

    if ([commandBuffer respondsToSelector:@selector(logs)]) {
        id logs = [(id)commandBuffer valueForKey:@"logs"];
        NSLog(@"[CB] logs: %@", logs);
        if ([logs respondsToSelector:@selector(count)]) {
            for (id log in logs) {
                id function = nil;
                id debugLocation = nil;
                @try {
                    function = [log valueForKey:@"function"];
                } @catch (__unused NSException* ex) {}
                @try {
                    debugLocation = [log valueForKey:@"debugLocation"];
                } @catch (__unused NSException* ex) {}
                NSLog(@"[GPULog] entry=%@", log);
                if (function || debugLocation) {
                    NSLog(@"[GPULog] function=%@ debugLocation=%@",
                          function ?: @"<nil>",
                          debugLocation ?: @"<nil>");
                }
            }
        }
    }
}

inline float ClampRenderScale(float value) {
    return std::clamp(value, kMinRenderScale, kMaxRenderScale);
}

inline float WrapRadians(float radians) {
    if (!std::isfinite(radians)) {
        return 0.0f;
    }
    float wrapped = std::fmod(radians + kPi, kTwoPi);
    if (wrapped < 0.0f) {
        wrapped += kTwoPi;
    }
    return wrapped - kPi;
}

inline float ShortestAngleDelta(float target, float current) {
    return WrapRadians(target - current);
}

inline bool IsFiniteFloat3(const simd::float3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline simd::float3 SafeNormalize(const simd::float3& v, const simd::float3& fallback) {
    const float lenSq = simd::dot(v, v);
    if (!(lenSq > 1.0e-12f) || !std::isfinite(lenSq)) {
        return fallback;
    }
    return v / std::sqrt(lenSq);
}

inline simd::float3 CameraForwardFromYawPitch(float yaw, float pitch) {
    const float cosPitch = std::cos(pitch);
    return simd_make_float3(-cosPitch * std::cos(yaw),
                            -std::sin(pitch),
                            -cosPitch * std::sin(yaw));
}

inline simd::float3 CameraOrbitEye(const PathTracer::RenderSettings& settings) {
    const float distance = std::max(settings.cameraDistance, 0.1f);
    const float cosPitch = std::cos(settings.cameraPitch);
    const simd::float3 offset = simd_make_float3(
        distance * cosPitch * std::cos(settings.cameraYaw),
        distance * std::sin(settings.cameraPitch),
        distance * cosPitch * std::sin(settings.cameraYaw));
    return settings.cameraTarget + offset;
}

inline bool IntersectAabb(const simd::float3& origin,
                          const simd::float3& direction,
                          const simd::float3& boundsMin,
                          const simd::float3& boundsMax,
                          float maxDistance) {
    float tMin = 0.0f;
    float tMax = maxDistance;
    for (int axis = 0; axis < 3; ++axis) {
        const float o = origin[axis];
        const float d = direction[axis];
        const float b0 = boundsMin[axis];
        const float b1 = boundsMax[axis];
        if (std::fabs(d) < 1.0e-8f) {
            if (o < b0 || o > b1) {
                return false;
            }
            continue;
        }
        float invD = 1.0f / d;
        float t0 = (b0 - o) * invD;
        float t1 = (b1 - o) * invD;
        if (t0 > t1) {
            std::swap(t0, t1);
        }
        tMin = std::max(tMin, t0);
        tMax = std::min(tMax, t1);
        if (tMax < tMin) {
            return false;
        }
    }
    return tMin <= maxDistance && tMax >= 0.0f;
}

inline bool IntersectTriangle(const simd::float3& origin,
                              const simd::float3& direction,
                              const simd::float3& v0,
                              const simd::float3& v1,
                              const simd::float3& v2,
                              float maxDistance,
                              float& outT,
                              simd::float3& outNormal) {
    const simd::float3 edge1 = v1 - v0;
    const simd::float3 edge2 = v2 - v0;
    const simd::float3 pvec = simd::cross(direction, edge2);
    const float det = simd::dot(edge1, pvec);
    if (std::fabs(det) < 1.0e-8f) {
        return false;
    }
    const float invDet = 1.0f / det;
    const simd::float3 tvec = origin - v0;
    const float u = simd::dot(tvec, pvec) * invDet;
    if (u < 0.0f || u > 1.0f) {
        return false;
    }
    const simd::float3 qvec = simd::cross(tvec, edge1);
    const float v = simd::dot(direction, qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) {
        return false;
    }
    const float t = simd::dot(edge2, qvec) * invDet;
    if (!(t >= 0.0f) || t > maxDistance || !std::isfinite(t)) {
        return false;
    }
    outT = t;
    outNormal = SafeNormalize(simd::cross(edge1, edge2), simd_make_float3(0.0f, 1.0f, 0.0f));
    if (simd::dot(outNormal, direction) > 0.0f) {
        outNormal = -outNormal;
    }
    return true;
}

inline bool MakeExplicitCameraOrbitable(PathTracer::RenderSettings& settings) {
    if (!settings.explicitCameraEnabled ||
        !IsFiniteFloat3(settings.explicitCameraPosition)) {
        return false;
    }

    const simd::float3 position = settings.explicitCameraPosition;
    simd::float3 target = settings.cameraTarget;
    simd::float3 offset = position - target;
    float distanceSq = simd::dot(offset, offset);
    float distance = (distanceSq > 1.0e-12f && std::isfinite(distanceSq))
        ? std::sqrt(distanceSq)
        : 0.0f;
    bool useSceneTarget = distance > 1.0e-4f && IsFiniteFloat3(target);
    if (useSceneTarget) {
        const simd::float3 targetForward = SafeNormalize(target - position,
                                                         simd_make_float3(0.0f, 0.0f, -1.0f));
        const simd::float3 explicitForward = SafeNormalize(settings.explicitCameraForward,
                                                           targetForward);
        useSceneTarget = simd::dot(targetForward, explicitForward) > 0.999f;
    }

    if (!useSceneTarget) {
        distance = settings.cameraFocusDistance;
        if (!(distance > 1.0e-4f) || !std::isfinite(distance)) {
            distance = settings.cameraDistance;
        }
        if (!(distance > 1.0e-4f) || !std::isfinite(distance)) {
            distance = 1.0f;
        }

        const simd::float3 forward =
            SafeNormalize(settings.explicitCameraForward, simd_make_float3(0.0f, 0.0f, -1.0f));
        target = position + forward * distance;
        offset = position - target;
    }

    const float horizontalDistance =
        std::sqrt(std::max(offset.x * offset.x + offset.z * offset.z, 0.0f));
    settings.cameraTarget = target;
    settings.cameraDistance = std::max(distance, 0.1f);
    settings.cameraYaw = WrapRadians(std::atan2(offset.z, offset.x));
    settings.cameraPitch = std::clamp(std::atan2(offset.y, horizontalDistance),
                                      -kCameraPitchLimitRadians,
                                      kCameraPitchLimitRadians);
    settings.firstPersonCameraPosition = position;
    settings.explicitCameraEnabled = false;
    return true;
}

// The three Cpu* BRDF helpers are used only by the PT_DEBUG_TOOLS material dump.
[[maybe_unused]] float CpuGgxG1(float alpha, float cosTheta) {
    float a2 = alpha * alpha;
    float c2 = cosTheta * cosTheta;
    return 2.0f * cosTheta /
           (cosTheta + std::sqrt(std::max(a2 + (1.0f - a2) * c2, 1.0e-6f)));
}

[[maybe_unused]] float CpuGgxDistribution(float alpha, float cosThetaH) {
    float a2 = alpha * alpha;
    float c2 = cosThetaH * cosThetaH;
    float denom = c2 * (a2 - 1.0f) + 1.0f;
    return a2 / (static_cast<float>(M_PI) * denom * denom + 1.0e-6f);
}

[[maybe_unused]] simd::float3 CpuSchlickFresnel(const simd::float3& f0, float cosTheta) {
    float m = std::clamp(1.0f - cosTheta, 0.0f, 1.0f);
    float m2 = m * m;
    float weight = m2 * m2 * m;
    return f0 + (simd_make_float3(1.0f, 1.0f, 1.0f) - f0) * weight;
}
}  // namespace

// DEBUG: Render path tracer at fixed internal resolution, independent of drawable size
// Set to 1 to enable fixed 1280x720 internal rendering while keeping UI at full resolution
#ifndef DEBUG_FIXED_RENDER_RESOLUTION
#define DEBUG_FIXED_RENDER_RESOLUTION 0
#endif

#if DEBUG_FIXED_RENDER_RESOLUTION
constexpr uint32_t kDebugRenderWidth = 1280;
constexpr uint32_t kDebugRenderHeight = 720;
#endif

using PathTracerShaderTypes::MaterialType;
using PathTracerShaderTypes::kMaxMaterials;
using PathTracerShaderTypes::kMaxSpheres;
using PathTracerShaderTypes::PathtraceStats;
using PathTracerShaderTypes::PathtraceDebugBuffer;
using PathTracerShaderTypes::QueueCounters;
using PathTracerShaderTypes::WavefrontQueueHeader;
using PathTracer::RenderSettings;
using PathTracer::ScenePanelProvider;
using PathTracer::MaterialDisplayInfo;
using PathTracer::ObjectDisplayInfo;
using PathTracer::FrameResult;
using PathTracer::PerformanceStats;
using PathTracer::SceneManager;
using PathTracer::EnvGpuHandles;
using PathTracer::HistoryResetReason;

class MetalRenderer::Impl : public std::enable_shared_from_this<Impl> {
public:
    bool initialize(NSWindow* window, const MetalRendererOptions& options);
    void drawFrame(std::string* budgetError);
    void logFrameGap(CFAbsoluteTime now, double gapMs, bool pathTraceInFlight);
    void logFrameGapSummary(const PathTracer::FrameGapCollapse::Decision& decision, const char* flushedBy);
    void flushFrameGapSummary(const char* flushedBy);
    void updateBackgroundBuildPriority();
    void endIntegrateWait(const char* nextNeed);
    void endWavefrontShadeWait(const char* nextNeed);
    void resize(int width, int height);
    void resetAccumulation();
    void setTonemapMode(uint32_t mode);
    void setPresentationEnabled(bool enabled);
    bool presentationEnabled() const { return m_presentationSettings.enabled; }
    void togglePresentationUIPanels();
    void shutdown();
    bool exportToPPM(const char* filepath);
    bool loadScene(const std::string& identifier);
    bool loadSceneFromPath(const std::string& path);
    bool useSceneResources(PathTracer::SceneResources& resources, const std::string& identifier);
    std::vector<std::string> sceneIdentifiers() const;
    RenderSettings currentSettings() const { return m_settings; }
    void applySettings(const RenderSettings& settings, bool resetAccumulation);
    void setSamplesPerFrame(uint32_t samples) { m_settings.samplesPerFrame = std::max<uint32_t>(1u, samples); }
    uint32_t sampleCount() const { return m_accumulation.sampleCount(); }
    bool exportAccumulationState(PathTracer::AccumulationState& state, std::string& error) {
        if (!m_accumulation.exportState(m_context.commandQueue(), state, error)) {
            return false;
        }
        state.fireflyClampEvents = m_clampEventTotal;
        state.fireflyClampEventsKnown = true;
        return true;
    }
    // A resumed render continues the clamp count of the state's samples (exportAccumulationState saves it), so the
    // count stays the render's total. An older state file has no count: the count then covers only this run.
    void restoreClampEventTotal(const PathTracer::AccumulationState& state) {
        m_clampEventTotal = state.fireflyClampEventsKnown ? state.fireflyClampEvents : 0;
        m_pbrMetricsSnapshot.clampEventCount = m_clampEventTotal;
        if (!state.fireflyClampEventsKnown) {
            NSLog(@"[Checkpoint] The state has no firefly clamp count (written before the count was saved): "
                  @"fireflyClampEvents counts only the samples rendered after the resume");
        }
        NSLog(@"[Checkpoint] PBR metric counters other than fireflyClampEvents are not saved in the state: they "
              @"count only the samples rendered after the resume");
    }
    void setPendingAccumulationImport(PathTracer::AccumulationState state) {
        m_pendingAccumulationImport = std::move(state);
        m_hasPendingAccumulationImport = true;
        m_accumulationImportError.clear();
    }
    std::string accumulationImportError() const { return m_accumulationImportError; }
    bool importAccumulationStateNow(PathTracer::AccumulationState state, std::string& error) {
        evaluateAccumulationState();
        serviceAccumulationReset();
        const CGSize renderSize = targetRenderSize();
        PathTracer::RenderPassGraphDesc allocationGraph =
            PathTracer::BuildRenderPassGraph(m_settings,
                                             m_accumulation.needsClear(),
                                             activeSceneResources().isDirty(),
                                             false,
                                             true);
        m_accumulation.ensureTextures(renderSize, allocationGraph);
        if (!m_accumulation.importState(m_context.commandQueue(), state, error)) {
            return false;
        }
        restoreClampEventTotal(state);
        return true;
    }
    PathTracer::AccumulationState m_pendingAccumulationImport;
    bool m_hasPendingAccumulationImport = false;
    std::string m_accumulationImportError;
    bool captureCpuDenoisedImage(std::vector<float>& outLinearRGB,
                                 uint32_t& width,
                                 uint32_t& height,
                                 std::vector<float>* outSampleCounts,
                                 bool windowShowsDenoisedImage);
    bool captureAverageImage(std::vector<float>& outLinearRGB,
                             uint32_t& width,
                             uint32_t& height,
                             std::vector<float>* outSampleCounts);
    bool captureRawImage(std::vector<float>& outLinearRGB,
                         uint32_t& width,
                         uint32_t& height,
                         std::vector<float>* outSampleCounts);
    bool captureAuxiliaryImages(std::vector<float>* outAlbedoRGB,
                                std::vector<float>* outNormalRGB,
                                uint32_t& width,
                                uint32_t& height);
    RuntimeStatsSnapshot runtimeStatsSnapshot() const;
    PbrMetricsSnapshot pbrMetricsSnapshot() const { return m_pbrMetricsSnapshot; }
    bool captureMaterialMrDebugDump(HeadlessRenderOutput::MaterialMrDebugDump& outDump) const;
    bool captureDirectLightAuditDump(HeadlessRenderOutput::DirectLightAuditDump& outDump) const;
    std::string liveFeatureGates() {
        const auto probe = PathTracer::UniformBuilder::buildPathtraceUniforms(
            m_settings, m_accumulation, activeSceneResources(), m_accumulation.currentSize());
        return PathTracer::UniformBuilder::liveFeatureGates(probe);
    }
    ~Impl();

private:
    struct SceneLoadRequest;
    struct SceneLoadCompleted;

    PathTracer::SceneResources& activeSceneResources();
    const PathTracer::SceneResources& activeSceneResources() const;
    CGSize targetRenderSize();
    bool initializeOverlay();
    void updatePerformanceStats(MTLCommandBufferHandle commandBuffer,
                                MTLBufferHandle statsBuffer,
                                MTLBufferHandle queueCountersBuffer,
                                MTLBufferHandle debugBuffer,
                                CGSize renderSize,
                                uint32_t finalSampleCount,
                                const FrameResult& frameResult,
                                bool startsAccumulation);
    void refreshTextureBudgetStats();
    void recordInteractiveStatsSample(CFAbsoluteTime now);
    void logInteractiveStatsIfNeeded(CFAbsoluteTime now);
    void resetInteractiveStatsWindow(CFAbsoluteTime now);
    void writeInteractiveStatsJson();
    std::string interactiveStatsSegmentKey(const std::string& scene,
                                           const std::string& backend,
                                           const std::string& execution,
                                           const std::string& wavefrontPolicy,
                                           const std::string& restir,
                                           const std::string& denoiser,
                                           const std::string& viewportPreset,
                                           const std::string& viewportMaturity,
                                           bool viewportPresetOverridden) const;
    static const char* executionModeLabel(uint32_t mode);
    static const char* intersectionModeLabel(uint32_t mode);
    static const char* wavefrontPolicyLabel(uint32_t policy);
    const char* denoiserStateLabel() const;
    std::string restirStateLabel() const;
    void handleCameraInput();
    void rebuildCameraCollisionCacheIfNeeded();
    bool traceCameraCollision(const simd::float3& origin,
                              const simd::float3& direction,
                              float maxDistance,
                              float& outDistance,
                              simd::float3& outNormal) const;
    bool moveFirstPersonCamera(const simd::float3& displacement, bool snapToWalkableGround = false);
    bool moveFirstPersonVertical(const simd::float3& displacement);
    void resetFirstPersonMotion();
    void setupDefaultScene();
    void buildProceduralScene();
    // The window's switch to the procedural scene: waits for the frames in flight, resets the settings that
    // ResetPerSceneRenderSettings covers as a scene load does, then builds the procedural scene in place of the active
    // scene.
    void switchToProceduralScene();
    // Waits until the GPU has run every command buffer committed so far and the path trace frame's completed handler
    // has read its stats, which reads the active scene. Call it before the active scene is destroyed or rebuilt.
    void waitForFramesInFlightBeforeSceneRelease(const char* reason);
    uint32_t addMaterial(const simd::float3& baseColor,
                         float roughness,
                         MaterialType type,
                         float indexOfRefraction,
                         const simd::float3& conductorEta = simd_make_float3(0.0f, 0.0f, 0.0f),
                         const simd::float3& conductorK = simd_make_float3(0.0f, 0.0f, 0.0f),
                         bool hasConductorParameters = false);
    void addSphere(const simd::float3& center, float radius, uint32_t materialIndex);
    void handleSaveExrRequest(const std::string& path);
    void updateDrawableSize();
    void applyPresentationSettings(bool force);
    void keepPresentationLockAfterSceneLoad();
    NSScreen* resolvePresentationScreen(const PathTracer::PresentationSettings& settings) const;
    void noteWindowInteraction();
    bool isMouseInsideRenderView() const;
    void applyBackgroundSettings();
    bool syncEnvironmentMap(bool* outChanged = nullptr);
    bool captureTextureImage(MTLTextureHandle sourceTexture,
                             std::vector<float>& outLinearRGB,
                             uint32_t& width,
                             uint32_t& height,
                             std::vector<float>* outAlpha = nullptr,
                             bool decodeNormal = false);
    void syncCameraSmoothingToTarget();
    void updateCameraSmoothing(float deltaSeconds);
    void evaluateAccumulationState();
    void serviceAccumulationReset();
    bool pathTraceFrameInFlight() const;
    void syncRadiometricBaseline();
    void serviceSceneLoadState(bool allowGpuWork);
    bool sceneLoadUiOnlyInProgress() const;
    bool shouldUseExclusiveSceneSwitch(const std::string& scenePath,
                                       const std::string& activeSceneId,
                                       const RenderSettings& startingSettings,
                                       std::string* reason) const;
    void releaseActiveSceneForExclusiveLoad(const std::string& nextSceneId);
    bool queueSceneLoadFromResolvedPath(const std::string& scenePath,
                                        const std::string& activeSceneId,
                                        const RenderSettings& startingSettings);
    void startQueuedSceneLoadIfPossible();
    void launchSceneLoadWorker(SceneLoadRequest request, uint64_t generation);
    void handleSceneLoadWorkerCompletion(uint64_t generation,
                                         std::shared_ptr<SceneLoadCompleted> completion);
    void cancelPendingSceneLoad();
    MetalRendererOptions m_options{};

    PathTracer::MetalContext m_context{};
    PathTracer::Pipelines m_pipelines{};
    // Pipelines compiled with PT_SOURCE_FEATURES=1, built the first time a scene uses source features. The legacy
    // m_pipelines compile none of that code and stay in use for every other scene.
    std::unique_ptr<PathTracer::Pipelines> m_sourcePipelines;
    MTLPixelFormat m_pipelineDisplayFormat = MTLPixelFormatBGRA8Unorm;
    bool m_sourcePipelinesBuilding = false;  // the window's background build of m_sourcePipelines is running
    // The window's last background build of m_sourcePipelines failed. No new build starts until the next scene
    // activation (resolveSourceFeaturesForActivatedScene): a failure that repeats (a shader that does not compile, a
    // compiler crash) restarted the whole build every frame.
    bool m_sourcePipelinesFailed = false;
    bool m_wavefrontShadeWaiting = false;     // a wavefront frame waits for a shade pipeline built in the background
    CFAbsoluteTime m_wavefrontShadeWaitStart = 0.0;
    bool m_wavefrontShadeWaitSource = false;         // the shade wait is on the source-feature library
    bool m_wavefrontShadeWaitResolved = false;       // the wait needs the resolved-surface shade pipeline too
    bool m_wavefrontShadeWaitDefaultServes = false;  // the default-features shade pipeline serves the waiting frame
    bool m_integrateWaiting = false;  // a megakernel frame waits for an integrate pipeline built in the background
    CFAbsoluteTime m_integrateWaitStart = 0.0;
    std::string m_integrateWaitLabel;
    bool m_integrateWaitSource = false;  // the integrate wait is on the source-feature library
    int m_integrateWaitVariant = 0;      // the variant (RenderLoop's number) the wait is for
    // Headless: builds them here. Window: starts a background build and returns false until it has installed them.
    bool ensureSourcePipelines();
    // Window: sets m_settings.sourceFeatures from the scene that has just become active, and clears a failed
    // source-feature build so that the next frame tries it again only when this scene uses the library.
    void resolveSourceFeaturesForActivatedScene(const char* sceneLabel);
    bool wavefrontFrameNeedsOnlyDefaultShade() {
        return wavefrontFrameNeedsOnlyDefaultShade(m_settings, activePipelines());
    }
    bool wavefrontFrameNeedsOnlyDefaultShade(const RenderSettings& settings, const PathTracer::Pipelines& library);
    bool wavefrontFrameDefaultShadeMissing();
    const PathTracer::Pipelines& activePipelines() const {
        return (m_settings.sourceFeatures && m_sourcePipelines) ? *m_sourcePipelines : m_pipelines;
    }
    PathTracer::Accumulation m_accumulation{};
    PathTracer::SceneResources m_sceneResources{};
    std::unique_ptr<PathTracer::SceneResources> m_loadedSceneResources;
    PathTracer::SceneResources* m_externalSceneResources = nullptr;
    PathTracer::SceneManager m_sceneManager{};
    PathTracer::DenoiserContext m_denoiser{};
    PathTracer::RenderLoop m_renderLoop{};
    PathTracer::RenderSettings m_settings{};
    PathTracer::UIOverlay m_overlay{};
    PathTracer::PresentationSettings m_presentationSettings{};
    PathTracer::PerformanceStats m_performanceStats{};
    bool m_lastCommandBufferCompleted = true;
    uint32_t m_lastDebugLogCount = 0;
    uint32_t m_lastParityLogCount = 0;
    std::string m_activeSceneId{};
    std::vector<std::string> m_sceneLabels{};
    std::vector<const char*> m_sceneLabelPointers{};
    std::vector<std::string> m_sceneIdentifiers{};

    bool m_overlayInitialized = false;
    bool m_shutdown = false;

    float m_contentScale = 1.0f;
    id m_backingChangeObserver = nil;
    id m_windowResizeObserver = nil;
    id m_windowMoveObserver = nil;
    id m_windowWillMoveObserver = nil;
    double m_cameraInputSuppressionDeadline = 0.0;
    bool m_cameraOrbitActive = false;
    bool m_cameraZoomActive = false;
    bool m_firstPersonLookActive = false;
    bool m_cameraMotionActive = false;
    float m_smoothYaw = 0.0f;
    float m_smoothPitch = 0.0f;
    simd::float3 m_firstPersonVelocity = {0.0f, 0.0f, 0.0f};
    float m_firstPersonEyeHeight = 1.6f;
    bool m_firstPersonEyeHeightInitialized = false;
    bool m_cameraSmoothingInitialized = false;
    CFAbsoluteTime m_lastCameraInteractionTime = 0.0;

    CFAbsoluteTime m_lastFrameTimestamp = 0.0;
    double m_lastFrameTimeMs = 0.0;
    // The window's [FrameGap] line (logFrameGap).
    std::atomic<double> m_lastPathFrameGpuMs{0.0};  // written by the path-trace command buffer's completed handler
    std::atomic<uint64_t> m_completedPathFrames{0u};
    uint64_t m_frameGapLastCompletedPathFrames = 0u;
    CFAbsoluteTime m_frameGapFirstFrameTime = 0.0;
    CFAbsoluteTime m_frameGapResetTime = 0.0;
    CFAbsoluteTime m_frameGapSceneLoadTime = 0.0;
    PathTracer::FrameGapCollapse m_frameGapCollapse{};
    // What the window thread and the GPU did between two accepted frames, for the [FrameGap] line. Draw calls that
    // return before the frame timestamp (both frames in flight, the overlay frame of a refused wavefront frame in
    // flight, or no pipelines yet) are counted here. m_gapSkippedInFlight counts the draws that returned with a path
    // frame and a UI frame in flight, m_gapSkippedRefused those that returned after a refused wavefront frame (O94).
    uint32_t m_gapDrawCalls = 0u;
    uint32_t m_gapSkippedInFlight = 0u;
    uint32_t m_gapSkippedRefused = 0u;
    CFTimeInterval m_gapLastDrawEntry = 0.0;
    double m_gapMaxBetweenDrawsMs = 0.0;
    double m_gapInsideDrawMs = 0.0;
    // Command-buffer times on the CACurrentMediaTime clock (the clock of GPUStartTime / GPUEndTime). Written by the
    // window thread (commit) and the completed handlers.
    struct GapCommandBufferTimes {
        std::atomic<double> commit{0.0};
        std::atomic<double> gpuStart{0.0};
        std::atomic<double> gpuEnd{0.0};
        std::atomic<double> handler{0.0};
    };
    GapCommandBufferTimes m_gapPathTimes;
    GapCommandBufferTimes m_gapUiTimes;
    uint32_t m_previousSampleCount = 0;
    uint32_t m_activeSamplesPerFrame = 0;
    double m_lastDrawableWaitMs = 0.0;
    double m_lastCpuEncodeMs = 0.0;
    float m_currentRenderScale = 1.0f;
    bool m_hasRadiometricBaseline = false;
    bool m_accumDirty = false;
    std::string m_accumDirtyReason;
    bool m_deferredAccumulationReset = false;
    RenderSettings m_radiometricBaseline{};
    struct PresentationRestoreState {
        bool valid = false;
        NSRect frame = NSZeroRect;
        NSWindowStyleMask styleMask = 0;
        NSInteger level = 0;
        NSApplicationPresentationOptions appOptions = 0;
        bool overlayMainVisible = true;
        bool overlayMinimalVisible = false;
        bool forcedContentScaleEnabled = false;
        float forcedContentScale = 1.0f;
        uint32_t renderWidth = 0;
        uint32_t renderHeight = 0;
        float renderScale = 1.0f;
    };
    PresentationRestoreState m_presentationRestore{};
    PathTracer::PresentationSettings m_presentationAppliedSettings{};
    bool m_presentationActive = false;
    bool m_presentationRenderLockApplied = false;
    CGSize m_viewSizePoints = CGSizeMake(1.0, 1.0);
    CGSize m_drawablePixelSize = CGSizeMake(1.0, 1.0);
    bool m_renderClampWarningLogged = false;
    bool m_renderPixelClampLogged = false;
    std::string m_lastRenderSizeLog;
    // The last [Spectral] line (logSpectralStateIfChanged); empty until spectral mode is first turned on.
    std::string m_lastSpectralLog;
    void logSpectralStateIfChanged();
    void applyWindowSpectralFlags(RenderSettings& settings) const;
    bool refuseUnsupportedSpectral(const char* cause);
    bool m_verboseTiming = false;
    bool m_firstDispatchTimingLogged = false;
    bool m_firstStatsTimingLogged = false;
    bool m_mneeAccountingLogged = false;
    PbrMetricsSnapshot m_pbrMetricsSnapshot{};
    // The GPU clears its clamp counter every frame; this sums it over the frames since the last accumulation reset.
    uint64_t m_clampEventTotal = 0;
    // Random-walk losses are logged once per accumulation; the counters are cleared with the history.
    uint64_t m_sssWalkLossLastWalks = 0;
    bool m_sssWalkLossLogged = false;
    // The [AlphaHole] line was logged for this accumulation (holes past the per-trace limit).
    bool m_alphaHoleLimitLogged = false;
    CFAbsoluteTime m_lastCommandBufferFailureLogTime = 0.0;
    struct InteractiveStatsAggregate {
        std::string scene;
        uint64_t frameCount = 0;
        uint64_t gpuTimedFrameCount = 0;
        uint64_t rayTimedFrameCount = 0;
        uint64_t samplesAccumulated = 0;
        uint32_t lastSampleCount = 0;
        bool hasLastSampleCount = false;
        uint32_t lastRenderWidth = 0;
        uint32_t lastRenderHeight = 0;
        double lastRenderScale = 1.0;
        uint32_t lastSamplesPerFrame = 0;
        uint32_t lastTriangleCount = 0;
        std::string lastBackend;
        std::string lastExecution;
        std::string lastWavefrontPolicy;
        bool lastWavefrontCompactionEnabled = false;
        std::string lastRestir;
        std::string lastDenoiser;
        std::string lastViewportPreset;
        std::string lastViewportPresetMaturity;
        bool lastViewportPresetOverridden = false;
        double sumAppFrameMs = 0.0;
        double sumPathGpuMs = 0.0;
        double sumCpuEncodeMs = 0.0;
        double sumDrawableWaitMs = 0.0;
        double sumAppSppPerSec = 0.0;
        double sumPathSppPerSec = 0.0;
        double sumRaysPerSec = 0.0;
        uint64_t sumRaysThisFrame = 0;
        double minAppFrameMs = std::numeric_limits<double>::infinity();
        double maxAppFrameMs = 0.0;
        double minPathGpuMs = std::numeric_limits<double>::infinity();
        double maxPathGpuMs = 0.0;
        std::vector<double> appFrameTimesMs;
        std::vector<double> pathGpuTimesMs;
    };
    CFAbsoluteTime m_lastInteractiveStatsLogTime = 0.0;
    CFAbsoluteTime m_interactiveStatsWindowStartTime = 0.0;
    CFAbsoluteTime m_lastInteractiveStatsSummaryTime = 0.0;
    uint32_t m_interactiveStatsWindowStartSample = 0;
    std::string m_interactiveStatsWindowSceneId;
    std::vector<double> m_interactiveStatsWindowFrameTimes;
    std::vector<double> m_interactiveStatsWindowGpuTimes;
    uint64_t m_interactiveStatsWindowRays = 0;
    double m_interactiveStatsWindowRaySeconds = 0.0;
    uint64_t m_interactiveStatsWindowSamples = 0;
    std::unordered_map<std::string, InteractiveStatsAggregate> m_interactiveStatsBySegment;
    std::vector<std::string> m_interactiveStatsSegmentOrder;
    CFAbsoluteTime m_interactiveStatsSessionStartTime = 0.0;
    CFAbsoluteTime m_interactiveStatsSessionEndTime = 0.0;
    std::string m_interactiveStatsStartedAt;
    std::string m_interactiveStatsEndedAt;
    bool m_interactiveStatsJsonWritten = false;
    std::atomic_bool m_pathTraceFrameInFlight{false};
    std::atomic_bool m_interactiveUiFrameInFlight{false};
    // True after the window logged a path trace frame skipped for a nil command buffer; false again after a buffer.
    bool m_pathFrameNilCommandBufferLogged = false;
    bool m_wavefrontFrameRefused = false;
    struct CameraCollisionMesh {
        const PathTracer::SceneResources::Mesh* mesh = nullptr;
        simd::float3 localBoundsMin = {0.0f, 0.0f, 0.0f};
        simd::float3 localBoundsMax = {0.0f, 0.0f, 0.0f};
    };
    const PathTracer::SceneResources* m_cameraCollisionSource = nullptr;
    size_t m_cameraCollisionMeshCount = 0;
    std::vector<CameraCollisionMesh> m_cameraCollisionMeshes;
    std::vector<PathTracerShaderTypes::TriangleData> m_cameraCollisionTriangles;
    PathTracer::BvhBuildOutput m_cameraCollisionBvh{};

    struct SceneLoadRequest {
        std::string scenePath;
        std::string activeSceneId;
        RenderSettings startingSettings{};
        bool exclusive = false;
    };

    struct SceneLoadCompleted {
        bool success = false;
        std::unique_ptr<PathTracer::SceneResources> resources;
        RenderSettings settings{};
        std::string activeSceneId;
        std::string errorMessage;
        bool exclusive = false;
    };

    enum class SceneLoadStage : uint32_t {
        Idle = 0,
        LoadScene = 1,
        Activate = 2,
        Failed = 3,
    };

    std::optional<SceneLoadRequest> m_queuedSceneLoad;
    std::optional<SceneLoadCompleted> m_pendingSceneLoadResult;
    SceneLoadStage m_sceneLoadStage = SceneLoadStage::Idle;
    std::shared_ptr<std::atomic<uint64_t>> m_sceneLoadGeneration =
        std::make_shared<std::atomic<uint64_t>>(0u);
    dispatch_queue_t m_sceneLoadWorkerQueue = nullptr;
    bool m_sceneLoadWorkerActive = false;
    bool m_sceneLoadExclusiveActive = false;
    MTLCommandBufferHandle m_sceneSwapDrainCommandBuffer = nil;
    CFAbsoluteTime m_sceneSwapDrainStartTime = 0.0;
    bool m_sceneSwapDrainWarningLogged = false;
};

bool MetalRenderer::Impl::initialize(NSWindow* window, const MetalRendererOptions& options) {
    m_options = options;
    if (!options.headless) {
        m_settings.applyViewportQualityPreset(RenderSettings::ViewportQualityPreset::Interactive);
        // Test only: the window's samples per frame without the UI, for checks of the megakernel sample loop at the
        // window's batch sizes (the preset combo and the slider are the only other way). Scene loads keep it
        // (PreserveViewportQualityAfterInteractiveSceneLoad). Unset: nothing changes and nothing is logged. A value
        // that does not parse or lies outside 1-16 is logged and ignored, never clamped.
        if (const char* value = std::getenv("PT_TEST_WINDOW_SAMPLES_PER_FRAME")) {
            char* end = nullptr;
            const bool digitsOnly = value[0] >= '0' && value[0] <= '9';
            const unsigned long samples = digitsOnly ? std::strtoul(value, &end, 10) : 0ul;
            if (!digitsOnly || end == value || *end != '\0') {
                NSLog(@"[Test] PT_TEST_WINDOW_SAMPLES_PER_FRAME=%s ignored: not an unsigned integer", value);
            } else if (samples < 1ul || samples > 16ul) {
                NSLog(@"[Test] PT_TEST_WINDOW_SAMPLES_PER_FRAME=%s ignored: outside 1-16", value);
            } else {
                m_settings.samplesPerFrame = static_cast<uint32_t>(samples);
                NSLog(@"[Test] window samples per frame: %lu (PT_TEST_WINDOW_SAMPLES_PER_FRAME)", samples);
            }
        }
    }
    m_settings.fixedRngSeed = options.fixedRngSeed;
    m_settings.enableSoftwareRayTracing = options.enableSoftwareRayTracing;
    m_verboseTiming = options.headless && options.verbose;
    m_presentationSettings.enabled = options.presentationMode;

#if PT_MNEE_SWRT_RAYS
    NSLog(@"[Warning] PT_MNEE_SWRT_RAYS enabled: MNEE rays use SWRT (slow diagnostic mode)");
#endif

    if (!options.headless && !window) {
        return false;
    }

    if (!m_context.initialize(window, options.headless)) {
        return false;
    }

    if (!m_sceneLoadWorkerQueue) {
        dispatch_queue_attr_t attr =
            dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,
                                                    QOS_CLASS_USER_INITIATED,
                                                    0);
        m_sceneLoadWorkerQueue =
            dispatch_queue_create("com.dariopagliaricci.PathTracer.SceneLoadWorker", attr);
    }

    m_accumulation.initialize(m_context.device());
    m_sceneResources.initialize(m_context);
    m_sceneResources.setSoftwareRayTracingOverride(m_settings.enableSoftwareRayTracing);

    if (!m_options.headless) {
        Impl* selfPtr = this;
        m_backingChangeObserver = [[NSNotificationCenter defaultCenter]
            addObserverForName:NSWindowDidChangeBackingPropertiesNotification
                        object:m_context.window()
                         queue:[NSOperationQueue mainQueue]
                    usingBlock:^(__unused NSNotification* note) {
                        if (selfPtr) {
                            selfPtr->updateDrawableSize();
                        }
                    }];
        m_context.setBackingChangeObserver(m_backingChangeObserver);

        // Update drawable size when the window resizes (autoResizeDrawable is disabled).
        m_windowResizeObserver = [[NSNotificationCenter defaultCenter]
            addObserverForName:NSWindowDidResizeNotification
                        object:m_context.window()
                         queue:[NSOperationQueue mainQueue]
                    usingBlock:^(__unused NSNotification* note) {
                        if (selfPtr) {
                            selfPtr->updateDrawableSize();
                        }
                    }];

        m_windowMoveObserver = [[NSNotificationCenter defaultCenter]
            addObserverForName:NSWindowDidMoveNotification
                        object:m_context.window()
                         queue:[NSOperationQueue mainQueue]
                    usingBlock:^(__unused NSNotification* note) {
                        if (selfPtr) {
                            selfPtr->noteWindowInteraction();
                        }
                    }];

        m_windowWillMoveObserver = [[NSNotificationCenter defaultCenter]
            addObserverForName:NSWindowWillMoveNotification
                        object:m_context.window()
                         queue:[NSOperationQueue mainQueue]
                    usingBlock:^(__unused NSNotification* note) {
                        if (selfPtr) {
                            selfPtr->noteWindowInteraction();
                        }
                    }];
    }

    updateDrawableSize();

    MTLPixelFormat displayFormat = MTLPixelFormatBGRA8Unorm;
    if (!m_options.headless) {
        MTKView* view = m_context.view();
        if (!view) {
            return false;
        }
        displayFormat = view.colorPixelFormat;
    }

    MTLDeviceHandle device = m_context.device();
    if (!device) {
        return false;
    }

#if PATH_TRACER_ENABLE_OIDN
    if (!m_denoiser.initialize(device, m_context.commandQueue())) {
        NSLog(@"[Denoise] OIDN init failed: %s", m_denoiser.lastError().c_str());
    } else if (!m_options.headless) {
        // Headless runs render with denoising off and denoise the finished image through OidnCpuDenoiser.
        // The window denoises on OIDN's Metal device; PT_GUI_OIDN_DEVICE=cpu selects the CPU device.
        PathTracer::DenoiserContext::AsyncDevice preferred = PathTracer::DenoiserContext::AsyncDevice::Metal;
        const char* deviceEnv = std::getenv("PT_GUI_OIDN_DEVICE");
        if (deviceEnv && std::strcmp(deviceEnv, "cpu") == 0) {
            preferred = PathTracer::DenoiserContext::AsyncDevice::Cpu;
        } else if (deviceEnv && *deviceEnv && std::strcmp(deviceEnv, "metal") != 0) {
            NSLog(@"[Denoise] PT_GUI_OIDN_DEVICE='%s' is not cpu or metal; using the Metal device", deviceEnv);
        }
        if (m_denoiser.enableAsync(preferred)) {
            const bool metal = m_denoiser.asyncUsesMetal();
            const std::string note = m_denoiser.asyncDeviceNote();
            const bool cpuRequested = preferred == PathTracer::DenoiserContext::AsyncDevice::Cpu;
            NSLog(@"[Denoise] OIDN (%s device%s%s) runs on a worker thread: the window keeps rendering and shows the "
                  "latest finished denoised image. At most one denoise runs at a time; a frame due for one while it "
                  "runs is skipped. A result started before a camera move, settings reset, scene switch or resize is "
                  "dropped.%s",
                  metal ? "Metal" : "CPU",
                  cpuRequested ? ", PT_GUI_OIDN_DEVICE=cpu" : (note.empty() ? "" : "; the Metal device is unavailable: "),
                  cpuRequested ? "" : note.c_str(),
                  metal ? " Saved images are denoised again on the CPU device." : "");
        }
    }
#endif

    if (!m_renderLoop.initialize(m_context, &m_denoiser)) {
        return false;
    }

    m_pipelines.setVerboseTiming(m_verboseTiming);
    if (!m_pipelines.initialize(m_context, displayFormat)) {
        return false;
    }
    m_pipelineDisplayFormat = displayFormat;

#if HAS_IMGUI
    if (!m_options.headless) {
        m_overlayInitialized = initializeOverlay();
        if (!m_overlayInitialized) {
            return false;
        }
    }
#endif

    if (!m_options.headless) {
        setupDefaultScene();
        applyPresentationSettings(true);
        resetAccumulation();
    }
    return true;
}

void MetalRenderer::Impl::resize(int width, int height) {
    if (m_options.headless) {
        return;
    }

    MTKView* view = m_context.view();
    if (!view) {
        return;
    }

    NSRect frame = view.frame;
    frame.size.width = std::max(width, 1);
    frame.size.height = std::max(height, 1);
    [view setFrame:frame];
    updateDrawableSize();
}

void MetalRenderer::Impl::updateDrawableSize() {
    if (m_options.headless) {
        return;
    }

    m_context.updateDrawableSize();
    m_contentScale = m_context.contentScale();

    MTKView* view = m_context.view();
    if (!view) {
        return;
    }

    m_viewSizePoints = view.bounds.size;
    CGSize drawable = m_context.drawableSize();
    if (drawable.width >= 1.0f && drawable.height >= 1.0f) {
        m_drawablePixelSize = drawable;
    }

#if HAS_IMGUI
    m_overlay.updateDisplayMetrics(m_viewSizePoints, m_contentScale);
#endif
}

NSScreen* MetalRenderer::Impl::resolvePresentationScreen(
    const PathTracer::PresentationSettings& settings) const {
    NSWindow* window = m_context.window();
    NSScreen* current = window ? window.screen : nil;
    NSScreen* main = [NSScreen mainScreen];
    NSArray<NSScreen*>* screens = [NSScreen screens];

    auto findExternal = ^NSScreen*() {
        for (NSScreen* screen in screens) {
            if (screen && screen != main) {
                return screen;
            }
        }
        return (NSScreen*)nil;
    };

    switch (settings.targetScreen) {
        case PathTracer::PresentationSettings::TargetScreen::Primary:
            return main ?: current;
        case PathTracer::PresentationSettings::TargetScreen::External: {
            NSScreen* external = findExternal();
            return external ?: (current ?: main);
        }
        case PathTracer::PresentationSettings::TargetScreen::Auto:
        default: {
            NSScreen* external = findExternal();
            return external ?: (current ?: main);
        }
    }
}

void MetalRenderer::Impl::applyPresentationSettings(bool force) {
    if (m_options.headless) {
        return;
    }

    NSWindow* window = m_context.window();
    if (!window) {
        return;
    }

    const PathTracer::PresentationSettings& settings = m_presentationSettings;

    auto applyOverlayVisibility = [&]() {
#if HAS_IMGUI
        if (m_overlayInitialized) {
            m_overlay.setMainPanelVisible(!settings.hideUIPanels);
            m_overlay.setMinimalOverlayVisible(settings.minimalOverlay);
        }
#endif
    };

    auto applyContentScale = [&]() {
        switch (settings.contentScale) {
            case PathTracer::PresentationSettings::ContentScaleMode::Scale1x:
                m_context.setForcedContentScale(1.0f, true);
#if HAS_IMGUI
                if (m_overlayInitialized) {
                    m_overlay.setForcedContentScale(1.0f, true);
                }
#endif
                break;
            case PathTracer::PresentationSettings::ContentScaleMode::Scale2x:
                m_context.setForcedContentScale(2.0f, true);
#if HAS_IMGUI
                if (m_overlayInitialized) {
                    m_overlay.setForcedContentScale(2.0f, true);
                }
#endif
                break;
            case PathTracer::PresentationSettings::ContentScaleMode::Auto:
            default:
                m_context.setForcedContentScale(1.0f, false);
#if HAS_IMGUI
                if (m_overlayInitialized) {
                    m_overlay.setForcedContentScale(1.0f, false);
                }
#endif
                break;
        }
    };

    auto applyWindowPresentation = [&]() {
        NSScreen* target = resolvePresentationScreen(settings);
        if (!target) {
            target = window.screen ?: [NSScreen mainScreen];
        }
        if (!target) {
            return;
        }

        bool borderless =
            settings.windowMode == PathTracer::PresentationSettings::WindowMode::BorderlessFullscreen;
        NSRect targetFrame = borderless ? target.frame : target.visibleFrame;
        if (targetFrame.size.width < 1.0 || targetFrame.size.height < 1.0) {
            borderless = false;
            targetFrame = target.visibleFrame;
        }

        if (borderless) {
            SuspendCenteredWindowTitle(window);
            [window setStyleMask:NSWindowStyleMaskBorderless];
            [window setLevel:NSMainMenuWindowLevel + 1];
            const NSApplicationPresentationOptions options =
                m_presentationRestore.appOptions |
                NSApplicationPresentationHideDock |
                NSApplicationPresentationHideMenuBar;
            [NSApp setPresentationOptions:options];
        } else {
            NSWindowStyleMask restoredMask = m_presentationRestore.styleMask;
            if ((restoredMask & NSWindowStyleMaskTitled) == 0) {
                restoredMask = NSWindowStyleMaskTitled |
                               NSWindowStyleMaskClosable |
                               NSWindowStyleMaskMiniaturizable |
                               NSWindowStyleMaskResizable;
            }
            [window setStyleMask:restoredMask];
            ConfigureCenteredWindowTitle(window, m_options.windowTitle);
            [window setLevel:m_presentationRestore.level];
            [NSApp setPresentationOptions:m_presentationRestore.appOptions];
        }

        [window setFrame:targetFrame display:YES];
        updateDrawableSize();
    };

    auto applyResolutionLock = [&](PathTracer::PresentationSettings::RenderResolutionLock lockMode) {
        ApplyPresentationResolutionLock(m_settings, lockMode);
    };

    if (!m_presentationActive && !settings.enabled) {
        m_presentationAppliedSettings = settings;
        return;
    }

    if (!m_presentationActive && settings.enabled) {
        m_presentationRestore.valid = true;
        m_presentationRestore.frame = window.frame;
        m_presentationRestore.styleMask = window.styleMask;
        m_presentationRestore.level = window.level;
        m_presentationRestore.appOptions = [NSApp presentationOptions];
        m_presentationRestore.forcedContentScaleEnabled = m_context.hasForcedContentScale();
        m_presentationRestore.forcedContentScale = m_context.forcedContentScale();
        m_presentationRestore.renderWidth = m_settings.renderWidth;
        m_presentationRestore.renderHeight = m_settings.renderHeight;
        m_presentationRestore.renderScale = m_settings.renderScale;
#if HAS_IMGUI
        if (m_overlayInitialized) {
            m_presentationRestore.overlayMainVisible = m_overlay.isMainPanelVisible();
            m_presentationRestore.overlayMinimalVisible = m_overlay.isMinimalOverlayVisible();
        }
#endif

        m_presentationActive = true;
        m_presentationRenderLockApplied = false;
        applyOverlayVisibility();
        applyContentScale();
        applyWindowPresentation();

        bool resetIssued = false;
        if (settings.resolutionLock !=
            PathTracer::PresentationSettings::RenderResolutionLock::Off) {
            applyResolutionLock(settings.resolutionLock);
            m_presentationRenderLockApplied = true;
            resetAccumulation();
            resetIssued = true;
        }

        if (settings.resetAccumulationOnToggle && !resetIssued) {
            resetAccumulation();
        }

        m_presentationAppliedSettings = settings;
        return;
    }

    if (m_presentationActive && !settings.enabled) {
        if (m_presentationRestore.valid) {
            [window setStyleMask:m_presentationRestore.styleMask];
            ConfigureCenteredWindowTitle(window, m_options.windowTitle);
            [window setLevel:m_presentationRestore.level];
            [NSApp setPresentationOptions:m_presentationRestore.appOptions];
            [window setFrame:m_presentationRestore.frame display:YES];
        }

#if HAS_IMGUI
        if (m_overlayInitialized) {
            m_overlay.setMainPanelVisible(m_presentationRestore.overlayMainVisible);
            m_overlay.setMinimalOverlayVisible(m_presentationRestore.overlayMinimalVisible);
        }
#endif

        if (m_presentationRestore.forcedContentScaleEnabled) {
            m_context.setForcedContentScale(m_presentationRestore.forcedContentScale, true);
#if HAS_IMGUI
            if (m_overlayInitialized) {
                m_overlay.setForcedContentScale(m_presentationRestore.forcedContentScale, true);
            }
#endif
        } else {
            m_context.setForcedContentScale(1.0f, false);
#if HAS_IMGUI
            if (m_overlayInitialized) {
                m_overlay.setForcedContentScale(1.0f, false);
            }
#endif
        }

        if (m_presentationRenderLockApplied && m_presentationRestore.valid) {
            m_settings.renderWidth = m_presentationRestore.renderWidth;
            m_settings.renderHeight = m_presentationRestore.renderHeight;
            m_settings.renderScale = m_presentationRestore.renderScale;
            m_presentationRenderLockApplied = false;
        }

        updateDrawableSize();

        if (settings.resetAccumulationOnToggle) {
            resetAccumulation();
        }

        m_presentationActive = false;
        m_presentationAppliedSettings = settings;
        return;
    }

    bool needsWindowUpdate =
        force ||
        settings.windowMode != m_presentationAppliedSettings.windowMode ||
        settings.targetScreen != m_presentationAppliedSettings.targetScreen;
    if (needsWindowUpdate) {
        applyWindowPresentation();
    }

    if (force ||
        settings.hideUIPanels != m_presentationAppliedSettings.hideUIPanels ||
        settings.minimalOverlay != m_presentationAppliedSettings.minimalOverlay) {
        applyOverlayVisibility();
    }

    if (force || settings.contentScale != m_presentationAppliedSettings.contentScale) {
        applyContentScale();
    }

    if (force || settings.resolutionLock != m_presentationAppliedSettings.resolutionLock) {
        if (settings.resolutionLock ==
            PathTracer::PresentationSettings::RenderResolutionLock::Off) {
            if (m_presentationRenderLockApplied && m_presentationRestore.valid) {
                m_settings.renderWidth = m_presentationRestore.renderWidth;
                m_settings.renderHeight = m_presentationRestore.renderHeight;
                m_settings.renderScale = m_presentationRestore.renderScale;
                m_presentationRenderLockApplied = false;
            }
        } else {
            if (!m_presentationRenderLockApplied) {
                m_presentationRestore.renderWidth = m_settings.renderWidth;
                m_presentationRestore.renderHeight = m_settings.renderHeight;
                m_presentationRestore.renderScale = m_settings.renderScale;
            }
            applyResolutionLock(settings.resolutionLock);
            m_presentationRenderLockApplied = true;
        }
        resetAccumulation();
    }

    m_presentationAppliedSettings = settings;
}

// A scene activation replaces m_settings with the new scene's settings, which carry the scene's renderer size and the
// render scale captured when the load was queued. Under a Presentation Mode resolution lock, keep the lock, and make
// the new scene's size the one restored when the lock ends. The restored scale stays the viewport scale saved when the
// lock started, since a scene load keeps the viewport quality.
void MetalRenderer::Impl::keepPresentationLockAfterSceneLoad() {
    if (!m_presentationRenderLockApplied || !m_presentationRestore.valid) {
        return;
    }
    m_presentationRestore.renderWidth = m_settings.renderWidth;
    m_presentationRestore.renderHeight = m_settings.renderHeight;
    ApplyPresentationResolutionLock(m_settings, m_presentationAppliedSettings.resolutionLock);
    NSLog(@"[Presentation] scene load under the resolution lock: render size stays %u x %u at scale %.2f; leaving "
          @"Presentation Mode restores the scene's %u x %u at scale %.2f",
          m_settings.renderWidth,
          m_settings.renderHeight,
          static_cast<double>(m_settings.renderScale),
          m_presentationRestore.renderWidth,
          m_presentationRestore.renderHeight,
          static_cast<double>(m_presentationRestore.renderScale));
}

void MetalRenderer::Impl::noteWindowInteraction() {
    constexpr double kCameraSuppressionSeconds = 0.35;
    const double deadline = CFAbsoluteTimeGetCurrent() + kCameraSuppressionSeconds;
    m_cameraInputSuppressionDeadline = std::max(m_cameraInputSuppressionDeadline, deadline);
    m_cameraOrbitActive = false;
    m_cameraZoomActive = false;
    m_firstPersonLookActive = false;
}

void MetalRenderer::Impl::resetFirstPersonMotion() {
    m_firstPersonVelocity = simd_make_float3(0.0f, 0.0f, 0.0f);
    m_firstPersonEyeHeightInitialized = false;
    m_firstPersonLookActive = false;
}

bool MetalRenderer::Impl::isMouseInsideRenderView() const {
    if (m_options.headless) {
        return false;
    }
    NSWindow* window = m_context.window();
    MTKView* view = m_context.view();
    if (!window || !view) {
        return false;
    }

    NSRect viewBounds = [view bounds];
    NSRect viewRectInWindow = [view convertRect:viewBounds toView:nil];
    NSRect viewRectOnScreen = [window convertRectToScreen:viewRectInWindow];
    NSPoint screenLocation = [NSEvent mouseLocation];
    return NSPointInRect(screenLocation, viewRectOnScreen);
}

// The window's [FrameGap] line: a frame that starts more than kGapLogMs (100 ms) past the GPU time of a path frame
// that completed in the gap (or more than 100 ms when no path frame completed) is logged with the samples so far, the
// time since the last reset and scene load, the last frame's timings, the background pipeline builds still running,
// and what ended in the gap (FrameGapEvents: pipeline builds and waits, denoises, scene activations, saves). Logging
// only. Steady GPU-bound frames do not exceed that threshold. When a run of gaps does exceed it, the first 10 are
// logged one by one, then one summary line per 10 s (keeping the count and the longest gap) while nothing notable
// ended in them (routine worker denoises do not break the collapse), until 2 s pass with no gap
// (FrameGapCollapse::kRunEndSeconds) or a notable event ends in a gap. A pending summary is flushed when, for 2 s, the
// window accepts no frame and sees no path frame in flight; when a scene load or a switch to the procedural scene
// starts; and at shutdown (flushFrameGapSummary).
void MetalRenderer::Impl::logFrameGapSummary(const PathTracer::FrameGapCollapse::Decision& decision,
                                              const char* flushedBy) {
    if (!decision.hasSummary) {
        return;
    }
    const char* endedText = decision.summary.hadRoutineEvents ? "only routine denoises" : "nothing";
    if (decision.summary.count == 1u) {
        NSLog(@"[FrameGap] 1 more frame gap (over %.0f ms plus the GPU time of a path frame that finished in it, if "
              @"any) of %.0f ms; %s ended in it%s%s",
              PathTracer::FrameGapCollapse::kGapLogMs, decision.summary.longestGapMs, endedText,
              flushedBy ? "; flushed: " : "", flushedBy ? flushedBy : "");
        return;
    }
    NSLog(@"[FrameGap] %u more frame gaps (each over %.0f ms plus the GPU time of a path frame that finished in it, "
          @"if any) in %.1f s, longest gap %.0f ms; %s ended in their gaps%s%s",
          decision.summary.count, PathTracer::FrameGapCollapse::kGapLogMs, decision.summary.elapsedSeconds,
          decision.summary.longestGapMs, endedText, flushedBy ? "; flushed: " : "", flushedBy ? flushedBy : "");
}

// Ends the [FrameGap] run and logs its pending summary now, so no collapsed gap goes unreported while the process runs
// to its normal end: a scene load or a switch to the procedural scene starts, or the renderer shuts down (a process
// killed by a signal skips shutdown). drawFrame's idle flush logs through logFrameGapSummary directly.
void MetalRenderer::Impl::flushFrameGapSummary(const char* flushedBy) {
    if (m_options.headless) {
        return;
    }
    logFrameGapSummary(m_frameGapCollapse.flush(), flushedBy);
}

void MetalRenderer::Impl::logFrameGap(CFAbsoluteTime now, double gapMs, bool pathTraceInFlight) {
    if (m_frameGapFirstFrameTime == 0.0) {
        m_frameGapFirstFrameTime = now;
    }
    const std::vector<PathTracer::FrameGapEvents::Event> ended = PathTracer::FrameGapEvents::takeAll();
    // What the window thread did since the previous accepted frame; this drawFrame call is counted in it.
    const uint32_t drawCalls = m_gapDrawCalls;
    const uint32_t skippedInFlight = m_gapSkippedInFlight;
    const uint32_t skippedRefused = m_gapSkippedRefused;
    const double maxBetweenDrawsMs = m_gapMaxBetweenDrawsMs;
    const double insideDrawMs = m_gapInsideDrawMs;
    m_gapDrawCalls = 0u;
    m_gapSkippedInFlight = 0u;
    m_gapSkippedRefused = 0u;
    m_gapMaxBetweenDrawsMs = 0.0;
    m_gapInsideDrawMs = 0.0;
    // Synchronize with updatePerformanceStats's release on m_completedPathFrames after storing m_lastPathFrameGpuMs.
    const uint64_t completedPathFrames = m_completedPathFrames.load(std::memory_order_acquire);
    const bool pathFrameCompletedInGap = (completedPathFrames != m_frameGapLastCompletedPathFrames);
    m_frameGapLastCompletedPathFrames = completedPathFrames;
    const double lastPathFrameGpuMs = m_lastPathFrameGpuMs.load(std::memory_order_relaxed);
    const double completedPathFrameGpuMs = pathFrameCompletedInGap ? lastPathFrameGpuMs : 0.0;
    const PathTracer::FrameGapCollapse::Decision decision =
        m_frameGapCollapse.observe(now, gapMs, completedPathFrameGpuMs, pathTraceInFlight, ended);
    logFrameGapSummary(decision, nullptr);
    if (decision.action != PathTracer::FrameGapCollapse::Action::LogGap) {
        return;
    }
    std::string endedText;
    for (const PathTracer::FrameGapEvents::Event& event : ended) {
        endedText += endedText.empty() ? "" : "; ";
        endedText += event.text;
    }
    if (endedText.empty()) {
        endedText = "nothing";
    }
    const bool hadReset = m_frameGapResetTime > 0.0;
    const bool hadLoad = m_frameGapSceneLoadTime > 0.0;
    NSLog(@"[FrameGap] %.0f ms since the previous frame, at %u spp; %.1f s after %s, %.1f s after %s; previous frame: "
          @"encode %.0f ms, drawable wait %.0f ms; last path frame GPU %.0f ms; background pipeline builds running: "
          @"%d; ended in the gap: %s",
          gapMs, m_accumulation.sampleCount(),
          now - (hadReset ? m_frameGapResetTime : m_frameGapFirstFrameTime),
          hadReset ? "the last reset" : "the first frame",
          now - (hadLoad ? m_frameGapSceneLoadTime : m_frameGapFirstFrameTime),
          hadLoad ? "the last scene load" : "the first frame",
          m_lastCpuEncodeMs, m_lastDrawableWaitMs, lastPathFrameGpuMs,
          PathTracer::FrameGapEvents::backgroundBuildsRunning(), endedText.c_str());
    // The window thread and the GPU in the same gap: how often drawFrame was called and why it returned early, and
    // where the last path-trace and UI command buffers spent their time (commit -> GPU start -> GPU end -> handler).
    const CFTimeInterval mediaNow = CACurrentMediaTime();
    auto describe = [mediaNow](const GapCommandBufferTimes& t) -> std::string {
        const double commit = t.commit.load(std::memory_order_relaxed);
        const double gpuStart = t.gpuStart.load(std::memory_order_relaxed);
        const double gpuEnd = t.gpuEnd.load(std::memory_order_relaxed);
        const double handler = t.handler.load(std::memory_order_relaxed);
        char text[192];
        if (commit <= 0.0) {
            return "none yet";
        }
        if (handler < commit) {
            std::snprintf(text, sizeof(text), "in flight, committed %.0f ms ago", (mediaNow - commit) * 1000.0);
        } else {
            std::snprintf(text, sizeof(text),
                          "committed %.0f ms ago, commit to GPU start %.0f ms, GPU %.0f ms, GPU end to handler %.0f ms",
                          (mediaNow - commit) * 1000.0, (gpuStart - commit) * 1000.0, (gpuEnd - gpuStart) * 1000.0,
                          (handler - gpuEnd) * 1000.0);
        }
        return text;
    };
    NSLog(@"[FrameGap]   draw calls in the gap: %u (%u returned with a path frame and a UI frame in flight, %u with "
          @"the overlay frame of a refused wavefront frame in flight), longest time between draw calls %.0f ms, inside "
          @"drawFrame %.0f ms; last path frame: %s; last UI frame: %s",
          drawCalls, skippedInFlight, skippedRefused, maxBetweenDrawsMs, insideDrawMs,
          describe(m_gapPathTimes).c_str(), describe(m_gapUiTimes).c_str());
}

// The window has two Pipelines objects, each with its own background build: the base one, and the source-feature one
// for scenes with source features. Run at the same time, the two builds share the compiler, and the build the scene
// does not use slowed the one it waits for (a cold Bitterli switch: the base build went on for 72 s next to it). So
// the object the scene does not use pauses between two variants while the other one still has variants to build,
// or while the source-feature library itself builds; it resumes once that work is done.
void MetalRenderer::Impl::updateBackgroundBuildPriority() {
    if (m_options.headless) {
        return;
    }
    const bool sourceScene = m_settings.sourceFeatures;
    PathTracer::Pipelines* active = sourceScene ? m_sourcePipelines.get() : &m_pipelines;
    PathTracer::Pipelines* inactive = sourceScene ? &m_pipelines : m_sourcePipelines.get();
    const bool activeHasWork =
        sourceScene ? (m_sourcePipelinesBuilding || (m_sourcePipelines && !m_sourcePipelines->backgroundBuildComplete()))
                    : !m_pipelines.backgroundBuildComplete();
    if (active) {
        active->setBackgroundBuildPaused(false);
    }
    if (inactive) {
        // No frame of the window uses this library now, so a request an earlier frame stored on it is stale: when
        // the loop resumes, it must not compile that variant first at the user-initiated QoS.
        inactive->clearPreferredIntegrate();
        inactive->setBackgroundBuildPaused(activeHasWork);
    }
}

// Ends the window's integrate wait and logs how it ended. nextNeed is null when the frame waits on nothing, or names
// what the frame waits for now (a switch during the wait that needs another pipeline).
void MetalRenderer::Impl::endIntegrateWait(const char* nextNeed) {
    if (!m_integrateWaiting) {
        return;
    }
    m_integrateWaiting = false;
    const double waitedSeconds = CFAbsoluteTimeGetCurrent() - m_integrateWaitStart;
    const PathTracer::Pipelines* waitedLibrary = m_integrateWaitSource ? m_sourcePipelines.get() : &m_pipelines;
    if (waitedLibrary && waitedLibrary->integrateVariantFailed(m_integrateWaitVariant)) {
        NSLog(@"[Pipelines] Stopped waiting for %s after %.1f s: its background build failed (its error is logged)",
              m_integrateWaitLabel.c_str(), waitedSeconds);
        PathTracer::FrameGapEvents::record("stopped waiting for %s after %.1f s: its build failed",
                                           m_integrateWaitLabel.c_str(), waitedSeconds);
    } else if (waitedLibrary && !waitedLibrary->integrateVariantPending(m_integrateWaitVariant)) {
        NSLog(@"[Pipelines] Waited %.1f s for %s (the window showed the UI)", waitedSeconds,
              m_integrateWaitLabel.c_str());
        PathTracer::FrameGapEvents::record("waited %.1f s for %s, showing the UI", waitedSeconds,
                                           m_integrateWaitLabel.c_str());
    } else {
        // A switch ended the wait before the variant was built: the frame no longer needs it, or needs the other
        // library. Only a built variant was waited for.
        NSLog(@"[Pipelines] Stopped waiting for %s after %.1f s: the window's frame no longer needs it%s%s; it builds "
              @"on in the background",
              m_integrateWaitLabel.c_str(), waitedSeconds, nextNeed ? ", it waits for " : "", nextNeed ? nextNeed : "");
        PathTracer::FrameGapEvents::record("stopped waiting for %s after %.1f s", m_integrateWaitLabel.c_str(),
                                           waitedSeconds);
    }
}

// Ends the window's wavefront shade wait and logs how it ended; nextNeed as for endIntegrateWait.
void MetalRenderer::Impl::endWavefrontShadeWait(const char* nextNeed) {
    if (!m_wavefrontShadeWaiting) {
        return;
    }
    m_wavefrontShadeWaiting = false;
    const double waitedSeconds = CFAbsoluteTimeGetCurrent() - m_wavefrontShadeWaitStart;
    // A switch can end the wait before its shade pipeline is built (to a scene of the other library, or to the
    // megakernel); the wait is then not "waited for", and the pipeline builds on in the background (the shade wait
    // of a caustics frame was logged as waited 4.2 s before that shade was built).
    const PathTracer::Pipelines* waitedLibrary = m_wavefrontShadeWaitSource ? m_sourcePipelines.get() : &m_pipelines;
    // A failed build ends the wait too. A failure is stored apart from "ready" (wavefrontShadeDefaultFeaturesReady
    // stays false), so it is read here as shadeFailed: the frame then needs the general pipeline, or fetches the
    // failed one and stops the run.
    const bool shadeFailed =
        waitedLibrary && (m_wavefrontShadeWaitDefaultServes
                              ? waitedLibrary->wavefrontShadeDefaultFeaturesFailed()
                              : waitedLibrary->wavefrontShadeFailed(m_wavefrontShadeWaitResolved));
    const bool shadeBuilt =
        waitedLibrary && (waitedLibrary->wavefrontShadeReady(m_wavefrontShadeWaitResolved) ||
                          (m_wavefrontShadeWaitDefaultServes && waitedLibrary->wavefrontShadeDefaultFeaturesReady()));
    if (shadeFailed) {
        NSLog(@"[Pipelines] Stopped waiting for a wavefront shade pipeline%s after %.1f s: its background build failed "
              @"(its error is logged)%s%s",
              m_wavefrontShadeWaitDefaultServes ? " (default features)" : "", waitedSeconds,
              nextNeed ? "; the frame waits for " : "", nextNeed ? nextNeed : "");
    } else if (shadeBuilt) {
        NSLog(@"[Pipelines] Waited %.1f s for a wavefront shade pipeline", waitedSeconds);
    } else {
        NSLog(@"[Pipelines] Stopped waiting for a wavefront shade pipeline after %.1f s: the window's frame no longer "
              @"needs it%s%s; it builds on in the background",
              waitedSeconds, nextNeed ? ", it waits for " : "", nextNeed ? nextNeed : "");
    }
}

// The window's spectral flags (src/main.mm parses them, the same as PathTracerHeadless's). As in headless, they apply
// after the scene's spectral tokens: after every scene load, which resets the spectral mode, dispersion strength and
// wavelengths per path to the scene's (ResetPerSceneRenderSettings), and on the procedural scene. Not before the
// first scene is active, so the window never logs spectral mode on for a scene that then refuses it. The nm range and
// the debug view are not scene settings and keep the last value the flags or the Spectral panel set.
void MetalRenderer::Impl::applyWindowSpectralFlags(RenderSettings& settings) const {
    if (m_options.spectralHeroWavelength) {
        settings.spectralRenderingMode = *m_options.spectralHeroWavelength
                                             ? RenderSettings::SpectralRenderingMode::HeroWavelength
                                             : RenderSettings::SpectralRenderingMode::Off;
    }
    if (m_options.spectralMinWavelengthNm) {
        settings.spectralMinWavelengthNm = *m_options.spectralMinWavelengthNm;
    }
    if (m_options.spectralMaxWavelengthNm) {
        settings.spectralMaxWavelengthNm = *m_options.spectralMaxWavelengthNm;
    }
    // Headless's range rule, applied as headless applies it: after the tokens and the flags, whether or not a flag is
    // set. A range the Spectral panel set is already in that form and stays the same.
    {
        const SpectralSensor::WavelengthRange range =
            SpectralSensor::NormalizeRequestedRange(settings.spectralMinWavelengthNm, settings.spectralMaxWavelengthNm);
        settings.spectralMinWavelengthNm = range.minNm;
        settings.spectralMaxWavelengthNm = range.maxNm;
    }
    if (m_options.spectralDispersionStrength) {
        settings.spectralDispersionStrength = std::max(*m_options.spectralDispersionStrength, 0.0f);
    }
    if (m_options.spectralWavelengthsPerPath) {
        settings.spectralWavelengthsPerPath = *m_options.spectralWavelengthsPerPath;
    }
    if (m_options.spectralDebug) {
        settings.spectralDebug = *m_options.spectralDebug;
    }
}

// Spectral mode stays off when the settings are a combination it does not support (SpectralUnsupportedCombination,
// the check PathTracerHeadless refuses a run with). The window turns no other setting off by itself: the [Spectral]
// line and the Spectral panel name the setting to turn off, and the user turns Spectral on again after that. cause
// says what asked for spectral mode (the flags or the scene's tokens at a load) or what turned a refused setting on.
// Call it once the scene is active: it reads the active scene's materials. It returns true when it turned spectral
// mode off.
bool MetalRenderer::Impl::refuseUnsupportedSpectral(const char* cause) {
    if (m_settings.spectralRenderingMode == RenderSettings::SpectralRenderingMode::Off) {
        return false;
    }
    // The check reads sourceFeatures, which a scene load carries over from the previous scene and drawFrame resolves
    // only after this call. It tests a copy resolved from the active scene, as headless refuses after
    // ResolveSourceCapabilities.
    RenderSettings resolved = m_settings;
    std::string sourceDiagnostic;
    PathTracer::ResolveSourceCapabilities(activeSceneResources(), resolved, false, false, sourceDiagnostic);
    const std::string refusal = PathTracer::SpectralUnsupportedCombination(resolved);
    if (refusal.empty()) {
        return false;
    }
    // UniformBuilder folds spectral mode off as soon as a refused setting is on, so turning the mode off here changes
    // no uniform. The switch from spectral to RGB samples happened when the setting turned on, which does not always
    // reset accumulation (a Live Debug AOV does not): drawFrame resets it after a refusal.
    m_settings.spectralRenderingMode = RenderSettings::SpectralRenderingMode::Off;
    NSLog(@"[Spectral] hero_wavelength refused (%s): spectral mode does not support %s; spectral mode is off. "
          @"Turn that setting off, then turn Spectral (hero wavelength) on in the Spectral panel.",
          cause,
          refusal.c_str());
    return true;
}

// The window's [Spectral] line, written when spectral mode turns on or off and when one of its settings changes.
// refuseUnsupportedSpectral runs first, so spectral mode is on here only with a combination it supports.
void MetalRenderer::Impl::logSpectralStateIfChanged() {
    std::string line;
    if (m_settings.spectralRenderingMode != RenderSettings::SpectralRenderingMode::Off) {
        const SpectralSensor::WavelengthRange range =
            SpectralSensor::ClampRange(m_settings.spectralMinWavelengthNm, m_settings.spectralMaxWavelengthNm);
        char text[256];
        std::snprintf(text,
                      sizeof(text),
                      "[Spectral] hero_wavelength on: %u wavelength%s per path, %.0f-%.0f nm, dispersion strength "
                      "%.4f%s",
                      m_settings.spectralWavelengthsPerPath == 1u ? 1u : 3u,
                      m_settings.spectralWavelengthsPerPath == 1u ? "" : "s",
                      static_cast<double>(range.minNm),
                      static_cast<double>(range.maxNm),
                      static_cast<double>(std::max(m_settings.spectralDispersionStrength, 0.0f)),
                      m_settings.spectralDebug ? ", debug on" : "");
        line = text;
    } else if (!m_lastSpectralLog.empty()) {
        line = "[Spectral] off: the window renders RGB";
    }
    if (line != m_lastSpectralLog) {
        // A Spectral panel slider changes the line every frame while it is dragged: the line waits for the drag to
        // end. Spectral mode turning on or off is logged at once.
        const char* const onPrefix = "[Spectral] hero_wavelength on";
        const bool onOffChanged = (line.rfind(onPrefix, 0) == 0) != (m_lastSpectralLog.rfind(onPrefix, 0) == 0);
#if HAS_IMGUI
        if (!onOffChanged && ImGui::GetCurrentContext() != nullptr && ImGui::IsAnyItemActive()) {
            return;
        }
#endif
        m_lastSpectralLog = line;
        if (!line.empty()) {
            NSLog(@"%s", line.c_str());
        }
    }
}

void MetalRenderer::Impl::drawFrame(std::string* budgetError) {
    const CFTimeInterval drawEntry = CACurrentMediaTime();
    if (!m_options.headless) {
        ++m_gapDrawCalls;
        if (m_gapLastDrawEntry > 0.0) {
            m_gapMaxBetweenDrawsMs = std::max(m_gapMaxBetweenDrawsMs, (drawEntry - m_gapLastDrawEntry) * 1000.0);
        }
        m_gapLastDrawEntry = drawEntry;
        // drawFrame runs about 120 times a second from the window loop but may return early before it accepts a
        // frame; after kRunEndSeconds in which it accepted no frame and saw no path frame in flight, a pending
        // [FrameGap] summary is logged now (FrameGapCollapse::flushIfIdle).
        const PathTracer::FrameGapCollapse::Decision idle = m_frameGapCollapse.flushIfIdle(
            CFAbsoluteTimeGetCurrent(), m_pathTraceFrameInFlight.load(std::memory_order_acquire));
        if (idle.hasSummary) {
            char flushedBy[96];
            std::snprintf(flushedBy, sizeof(flushedBy), "the window accepted no frame for %.0f s",
                          PathTracer::FrameGapCollapse::kRunEndSeconds);
            logFrameGapSummary(idle, flushedBy);
        }
    }
    struct InsideDrawTimer {
        double& total;
        CFTimeInterval start;
        ~InsideDrawTimer() { total += (CACurrentMediaTime() - start) * 1000.0; }
    } insideDrawTimer{m_gapInsideDrawMs, drawEntry};
    serviceSceneLoadState(false);

    id<MTLCommandQueue> commandQueue = m_context.commandQueue();
    if (!commandQueue) {
        return;
    }

    if (!m_pipelines.integrateAvailable() || !m_pipelines.present()) {
        return;
    }

    // Render pipeline only needed for windowed mode
    if (!m_options.headless) {
        MTKView* view = m_context.view();
        if (!view || !m_pipelines.display()) {
            return;
        }
    }

    const bool pathTraceInFlightAtEntry =
        !m_options.headless && m_pathTraceFrameInFlight.load(std::memory_order_acquire);
    // Skip while a path frame is in flight and the last wavefront frame was refused or a UI frame is in flight: a
    // refused frame already shows the overlay, and a display-only draw would present stale pixels. The [FrameGap]
    // detail line counts the two reasons apart; a draw that meets both counts as a refusal skip (O94).
    if (pathTraceInFlightAtEntry && m_wavefrontFrameRefused) {
        ++m_gapSkippedRefused;
        return;
    }
    if (pathTraceInFlightAtEntry && m_interactiveUiFrameInFlight.load(std::memory_order_acquire)) {
        ++m_gapSkippedInFlight;
        return;
    }

    CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
    const CFAbsoluteTime previousFrameTimestamp = m_lastFrameTimestamp;
    if (m_lastFrameTimestamp > 0.0) {
        m_lastFrameTimeMs = (now - m_lastFrameTimestamp) * 1000.0;
    }
    m_lastFrameTimestamp = now;
    if (!m_options.headless) {
        logFrameGap(now,
                    previousFrameTimestamp > 0.0 ? (now - previousFrameTimestamp) * 1000.0 : 0.0,
                    pathTraceInFlightAtEntry);
    }

    MTLRenderPassDescriptor* renderPassDescriptor = nil;
    id<CAMetalDrawable> drawable = nil;
    CGSize renderSize = CGSizeZero;
    std::string pendingSavePath;

#if HAS_IMGUI
    // The loading panel (scene load, source-feature, shade or integrate compile) is drawn by the frame that is about to
    // render the overlay, not where the ImGui frame is built. Before, it was drawn before the wait flags were set
    // (m_wavefrontShadeWaiting, m_integrateWaiting) and cleared: the first wait frame had no panel, and the first path
    // frame after the wait still had it. Each rendering path below calls it right before it renders the overlay.
    auto drawLoadingPanel = [&]() {
        if (m_options.headless || !m_overlayInitialized) {
            return;
        }
        const bool sourcePipelinesWait = m_settings.sourceFeatures && m_sourcePipelinesBuilding;
        const bool sourcePipelinesFailed =
            m_settings.sourceFeatures && m_sourcePipelinesFailed && !m_sourcePipelinesBuilding;
        if (m_sceneLoadStage == SceneLoadStage::LoadScene ||
            m_sceneLoadStage == SceneLoadStage::Activate || sourcePipelinesWait || sourcePipelinesFailed ||
            m_wavefrontShadeWaiting || m_integrateWaiting) {
            static const char* const kSourceFailedLabel =
                "Source-feature shaders failed to build (see the log). Load a scene to try again.";
            const char* phaseLabel = (m_sceneLoadStage == SceneLoadStage::Activate)
                ? "Activating scene"
                : (m_sceneLoadStage == SceneLoadStage::LoadScene
                       ? (m_sceneLoadExclusiveActive ? "Preparing scene (exclusive)" : "Preparing scene")
                       : (sourcePipelinesWait      ? "Compiling source-feature shaders"
                          : sourcePipelinesFailed   ? kSourceFailedLabel
                          : m_wavefrontShadeWaiting ? "Compiling wavefront shade shaders"
                                                    : "Compiling integrate shaders"));
            const float progress = (m_sceneLoadStage == SceneLoadStage::Activate) ? 0.95f : 0.55f;
            ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
            ImGui::Begin("Loading",
                         nullptr,
                         ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize);
            ImGui::Text("%s", phaseLabel);
            if (phaseLabel != kSourceFailedLabel) {
                ImGui::ProgressBar(progress, ImVec2(240.0f, 0.0f));
            }
            ImGui::End();
        }
    };
#endif

    auto encodeOverlayOnly = [&](id<MTLCommandBuffer> uiOnlyCommandBuffer) {
        if (renderPassDescriptor && drawable) {
            id<MTLRenderCommandEncoder> renderEncoder =
                [uiOnlyCommandBuffer renderCommandEncoderWithDescriptor:renderPassDescriptor];
            if (renderEncoder) {
#if HAS_IMGUI
                if (m_overlayInitialized) {
                    m_overlay.render(uiOnlyCommandBuffer, renderEncoder);
                }
#endif
                [renderEncoder endEncoding];
            }
        }
    };

    // The window's UI-only frame: the overlay alone (with its compiling or loading panel), presented, while a scene
    // loads or a pipeline the frame needs builds in the background. A save requested meanwhile is still handled, and
    // the scene-load state is serviced as at the end of a path-trace frame. The ImGui frame begun above is rendered.
    auto presentUiOnlyFrame = [&](NSString* label) {
        id<MTLCommandBuffer> uiOnlyCommandBuffer = [commandQueue commandBuffer];
        if (!uiOnlyCommandBuffer) {
            return;
        }
        uiOnlyCommandBuffer.label = label;

#if HAS_IMGUI
        drawLoadingPanel();
#endif
        encodeOverlayOnly(uiOnlyCommandBuffer);
        if (renderPassDescriptor && drawable) {
            [uiOnlyCommandBuffer presentDrawable:drawable];
        }

        [uiOnlyCommandBuffer commit];
        if (!pendingSavePath.empty()) {
            handleSaveExrRequest(pendingSavePath);
        }
        serviceSceneLoadState(true);
    };

    if (!m_options.headless) {
        MTKView* view = m_context.view();
        if (!view) {
            return;
        }

        CFAbsoluteTime drawableWaitStart = CFAbsoluteTimeGetCurrent();
        CAMetalLayer* metalLayer = (CAMetalLayer*)view.layer;
        if (!metalLayer || ![metalLayer isKindOfClass:[CAMetalLayer class]]) {
            return;
        }

        drawable = [metalLayer nextDrawable];
        CFAbsoluteTime drawableWaitEnd = CFAbsoluteTimeGetCurrent();
        m_lastDrawableWaitMs = (drawableWaitEnd - drawableWaitStart) * 1000.0;
        if (!drawable) {
            return;
        }

        renderPassDescriptor = [MTLRenderPassDescriptor renderPassDescriptor];
        renderPassDescriptor.colorAttachments[0].texture = drawable.texture;
        renderPassDescriptor.colorAttachments[0].loadAction = MTLLoadActionClear;
        renderPassDescriptor.colorAttachments[0].storeAction = MTLStoreActionStore;
        renderPassDescriptor.colorAttachments[0].clearColor = view.clearColor;

#if HAS_IMGUI
        if (!m_overlayInitialized) {
            m_overlayInitialized = initializeOverlay();
        }
        if (m_overlayInitialized) {
            m_overlay.beginFrame(renderPassDescriptor);

            bool uiRequestedReset = false;

            m_sceneLabels.clear();
            m_sceneLabelPointers.clear();
            m_sceneIdentifiers.clear();
            int currentSceneIndex = 0;

            if (m_sceneManager.refresh(nullptr)) {
                const auto& scenes = m_sceneManager.scenes();
                m_sceneLabels.reserve(scenes.size() + 1);
                m_sceneIdentifiers.reserve(scenes.size() + 1);
                m_sceneLabelPointers.reserve(scenes.size() + 1);

                m_sceneLabels.emplace_back("Procedural (Randomized RTOW)");
                m_sceneLabelPointers.push_back(m_sceneLabels.back().c_str());
                m_sceneIdentifiers.emplace_back("");

                currentSceneIndex = 0;
                bool matchedActiveScene = false;
                for (size_t i = 0; i < scenes.size(); ++i) {
                    const auto& info = scenes[i];
                    std::string label;
                    if (!info.displayName.empty()) {
                        label = info.displayName + " [" + info.identifier + "]";
                    } else {
                        label = info.identifier;
                    }
                    m_sceneLabels.push_back(std::move(label));
                    m_sceneLabelPointers.push_back(m_sceneLabels.back().c_str());
                    m_sceneIdentifiers.push_back(info.identifier);
                    if (!m_activeSceneId.empty() && info.identifier == m_activeSceneId) {
                        currentSceneIndex = static_cast<int>(m_sceneIdentifiers.size() - 1);
                        matchedActiveScene = true;
                    }
                }
                if (!m_activeSceneId.empty() && !matchedActiveScene) {
                    m_sceneLabels.emplace_back("External Scene [" + m_activeSceneId + "]");
                    m_sceneLabelPointers.push_back(m_sceneLabels.back().c_str());
                    m_sceneIdentifiers.push_back(m_activeSceneId);
                    currentSceneIndex = static_cast<int>(m_sceneIdentifiers.size() - 1);
                }
            } else {
                m_sceneLabels.emplace_back("Procedural (Randomized RTOW)");
                m_sceneLabelPointers.push_back(m_sceneLabels.back().c_str());
                m_sceneIdentifiers.emplace_back("");
            }

            ScenePanelProvider panelProvider{};
            panelProvider.materialCount = [this]() -> uint32_t {
                return activeSceneResources().materialCount();
            };
            panelProvider.readMaterial = [this](uint32_t index, MaterialDisplayInfo& info) -> bool {
                auto& sceneResources = activeSceneResources();
                if (index >= sceneResources.materialCount()) {
                    return false;
                }
                info.name = sceneResources.materialName(index);
                const PathTracerShaderTypes::MaterialData* materials = sceneResources.materialsData();
                if (!materials) {
                    return false;
                }
                info.data = materials[index];
                return true;
            };
            panelProvider.applyMaterial = [this](uint32_t index, const MaterialDisplayInfo& info) {
                if (activeSceneResources().updateMaterial(index, info.data)) {
                    m_accumDirty = true;
                    m_accumDirtyReason = "MATERIAL_EDIT";
                }
            };
            panelProvider.resetMaterial = [this](uint32_t index) {
                if (activeSceneResources().resetMaterial(index)) {
                    m_accumDirty = true;
                    m_accumDirtyReason = "MATERIAL_RESET";
                }
            };

            panelProvider.objectCount = [this]() -> uint32_t {
                return static_cast<uint32_t>(activeSceneResources().meshes().size());
            };
            panelProvider.readObject = [this](uint32_t index, ObjectDisplayInfo& info) -> bool {
                const auto& meshes = activeSceneResources().meshes();
                if (index >= meshes.size()) {
                    return false;
                }
                const auto& mesh = meshes[index];
                info.name = mesh.name;
                info.meshIndex = index;
                info.materialIndex = mesh.materialIndex;
                info.transform = mesh.localToWorld;
                return true;
            };
            panelProvider.applyObjectTransform = [this](uint32_t meshIndex, const ObjectDisplayInfo& info) {
                if (activeSceneResources().setMeshTransform(meshIndex, info.transform)) {
                    m_cameraCollisionSource = nullptr;
                    m_accumDirty = true;
                    m_accumDirtyReason = "OBJECT_TRANSFORM";
                }
            };
            panelProvider.resetObjectTransform = [this](uint32_t meshIndex) {
                if (activeSceneResources().resetMeshTransform(meshIndex)) {
                    m_cameraCollisionSource = nullptr;
                    m_accumDirty = true;
                    m_accumDirtyReason = "OBJECT_RESET";
                }
            };
            m_overlay.setScenePanelProvider(std::move(panelProvider));

            int selectedSceneIndex = currentSceneIndex;
            bool previousSoftwareOverride = m_settings.enableSoftwareRayTracing;
            const RenderSettings::CameraControlMode previousCameraControlMode =
                m_settings.cameraControlMode;
            refreshTextureBudgetStats();
            m_overlay.buildUI(m_performanceStats,
                              m_settings,
                              uiRequestedReset,
                              m_sceneLabelPointers,
                              selectedSceneIndex,
                              m_presentationSettings);
            if (m_settings.cameraControlMode != previousCameraControlMode) {
                if (m_settings.cameraControlMode == RenderSettings::CameraControlMode::FirstPerson &&
                    previousCameraControlMode == RenderSettings::CameraControlMode::Orbit) {
                    m_settings.firstPersonCameraPosition = CameraOrbitEye(m_settings);
                }
                resetFirstPersonMotion();
                noteWindowInteraction();
            }

            if (selectedSceneIndex != currentSceneIndex) {
                if (selectedSceneIndex <= 0 ||
                    selectedSceneIndex >= static_cast<int>(m_sceneIdentifiers.size())) {
                    switchToProceduralScene();
                } else {
                    const size_t sceneIdx = static_cast<size_t>(selectedSceneIndex);
                    const std::string& chosenId = m_sceneIdentifiers[sceneIdx];
                    if (!loadScene(chosenId)) {
                        NSLog(@"Failed to switch to scene '%s'", chosenId.c_str());
                    }
                }
            } else if (uiRequestedReset) {
                resetAccumulation();
            }

            if (m_settings.enableSoftwareRayTracing != previousSoftwareOverride) {
                activeSceneResources().setSoftwareRayTracingOverride(m_settings.enableSoftwareRayTracing);
                resetAccumulation();
            }

            if (m_overlay.consumeSaveExrRequest(pendingSavePath)) {
                // Defer save until after this frame is committed so capture includes
                // the latest presentation/denoise results.
            }
        }
#endif

        applyPresentationSettings(false);

        // A scene with source features waits for its pipelines with the UI-only frame (ensureSourcePipelines).
        const bool sourcePipelinesPending = m_settings.sourceFeatures && !ensureSourcePipelines();
        if (sceneLoadUiOnlyInProgress() || sourcePipelinesPending) {
            if (sourcePipelinesPending) {
                // This exit comes before the priority guard below, so it pauses the base loop itself while the
                // source-feature library builds (#243). No frame request is stored on this exit and the source library
                // has no background loop yet, so the order against a request does not matter here.
                updateBackgroundBuildPriority();
                // The frame now waits for the source-feature library, not for a pipeline of the base library.
                endIntegrateWait("the source-feature pipelines");
                endWavefrontShadeWait("the source-feature pipelines");
            }
            presentUiOnlyFrame(@"Scene Loading UI");
            return;
        }

        handleCameraInput();

        const CFAbsoluteTime motionNow = CFAbsoluteTimeGetCurrent();
        bool recentMotion = false;
        if (m_lastCameraInteractionTime > 0.0) {
            constexpr double kMotionHoldSeconds = 0.25;
            recentMotion = (motionNow - m_lastCameraInteractionTime) < kMotionHoldSeconds;
        }
        m_cameraMotionActive = recentMotion;
    }
    else {
        m_lastDrawableWaitMs = 0.0;
        m_cameraMotionActive = false;
    }

    bool environmentChanged = false;
    if (!syncEnvironmentMap(&environmentChanged)) {
        if (!m_settings.environmentMapPath.empty()) {
            NSLog(@"Failed to reload environment map: %s", m_settings.environmentMapPath.c_str());
        }
    } else if (environmentChanged) {
        resetAccumulation();
    }

    // A refusal resets accumulation before this frame renders, so its RGB samples never land on spectral ones.
    if (!m_options.headless && refuseUnsupportedSpectral("a setting spectral mode does not support was turned on") &&
        !m_accumDirty) {
        m_accumDirty = true;
        m_accumDirtyReason = "SPECTRAL_REFUSED";
    }
    evaluateAccumulationState();
    serviceAccumulationReset();
    if (!m_options.headless) {
        logSpectralStateIfChanged();
    }

    renderSize = targetRenderSize();
    {
        PathTracer::RenderPassGraphDesc allocationGraph =
            PathTracer::BuildRenderPassGraph(m_settings,
                                             m_accumulation.needsClear(),
                                             activeSceneResources().isDirty(),
                                             false,
                                             true);
        m_accumulation.ensureTextures(renderSize, allocationGraph);
    }
    if (m_hasPendingAccumulationImport) {
        m_hasPendingAccumulationImport = false;
        std::string importError;
        if (!m_accumulation.importState(m_context.commandQueue(), m_pendingAccumulationImport, importError)) {
            m_accumulationImportError = importError.empty() ? "accumulation state import failed" : importError;
            NSLog(@"[Checkpoint] %s", m_accumulationImportError.c_str());
        } else {
            restoreClampEventTotal(m_pendingAccumulationImport);
        }
        m_pendingAccumulationImport = PathTracer::AccumulationState{};
    }

    m_performanceStats.renderWidth = static_cast<uint32_t>(std::max<CGFloat>(renderSize.width, 0.0f));
    m_performanceStats.renderHeight = static_cast<uint32_t>(std::max<CGFloat>(renderSize.height, 0.0f));
    m_performanceStats.frameTimeMs = m_lastFrameTimeMs;
    if (auto envTex = activeSceneResources().environmentTexture()) {
        m_performanceStats.envRadianceMipCount =
            static_cast<uint32_t>(envTex.mipmapLevelCount);
    } else {
        m_performanceStats.envRadianceMipCount = 0;
    }

    const bool pathTraceFrameInFlight =
        !m_options.headless && m_pathTraceFrameInFlight.load(std::memory_order_acquire);
    if (!m_options.headless && pathTraceFrameInFlight) {
        CFAbsoluteTime encodeCpuStart = CFAbsoluteTimeGetCurrent();
        id<MTLCommandBuffer> uiCommandBuffer = [commandQueue commandBuffer];
        if (!uiCommandBuffer) {
            return;
        }
        uiCommandBuffer.label = @"Interactive UI Frame (Path Trace In Flight)";

#if HAS_IMGUI
        drawLoadingPanel();
#endif
        m_renderLoop.encodeDisplayOnlyFrame(uiCommandBuffer,
                                            renderPassDescriptor,
                                            drawable,
                                            m_accumulation,
                                            activePipelines(),
                                            m_overlay,
                                            m_settings);
        if (drawable) {
            [uiCommandBuffer presentDrawable:drawable];
        }
        m_lastCpuEncodeMs = (CFAbsoluteTimeGetCurrent() - encodeCpuStart) * 1000.0;
        std::weak_ptr<Impl> weakSelf = shared_from_this();
        m_interactiveUiFrameInFlight.store(true, std::memory_order_release);
        [uiCommandBuffer addCompletedHandler:^(id<MTLCommandBuffer> cb) {
            if (auto strongSelf = weakSelf.lock()) {
                strongSelf->m_gapUiTimes.gpuStart.store(cb.GPUStartTime, std::memory_order_relaxed);
                strongSelf->m_gapUiTimes.gpuEnd.store(cb.GPUEndTime, std::memory_order_relaxed);
                strongSelf->m_gapUiTimes.handler.store(CACurrentMediaTime(), std::memory_order_relaxed);
                strongSelf->m_interactiveUiFrameInFlight.store(false, std::memory_order_release);
            }
        }];
        m_gapUiTimes.commit.store(CACurrentMediaTime(), std::memory_order_relaxed);
        [uiCommandBuffer commit];

        if (!pendingSavePath.empty()) {
            handleSaveExrRequest(pendingSavePath);
        }
        return;
    }

    const float deltaSeconds =
        (m_lastFrameTimeMs > 0.0) ? static_cast<float>(m_lastFrameTimeMs * 0.001) : (1.0f / 60.0f);
    updateCameraSmoothing(deltaSeconds);

    std::string sourceDiagnostic;
    PathTracer::ResolveSourceCapabilities(activeSceneResources(), m_settings, false, false, sourceDiagnostic);
    if (!sourceDiagnostic.empty()) std::cerr << "[Source capabilities] " << sourceDiagnostic << std::endl;
    // The background builds' pause is decided here, on every exit of the frame from this point on, and not at the top
    // of drawFrame. At the top, m_settings.sourceFeatures is the value the scene's activation set
    // (resolveSourceFeaturesForActivatedScene); ResolveSourceCapabilities settles it and the rest of the source
    // capabilities just above. And resuming the loop earlier in this frame is not enough: the
    // loop re-picks its next variant after its pause (PR #247), and it must find the request this frame stores
    // (preferredIntegrate for an integrate wait, the shade order for a shade wait) or it takes the stale variant. The
    // guard runs after the source-pipeline return, the shade-wait return, the integrate-wait return and the end of a
    // path frame, so the request is always stored before the active library's loop resumes (the log of a Bitterli
    // switch showed it working only because of a one-frame lag: the wait was logged in one frame and "Background build
    // resumed" in the next).
    struct BackgroundBuildPriorityGuard {
        Impl& impl;
        ~BackgroundBuildPriorityGuard() { impl.updateBackgroundBuildPriority(); }
    } backgroundBuildPriorityGuard{*this};
    // Legacy scenes keep the pipelines that compile no source code; a scene with source features switches to the
    // source pipelines (built on first use) and back when a legacy scene is loaded again.
    if (m_settings.sourceFeatures && !ensureSourcePipelines()) {
        if (!m_sourcePipelinesBuilding) {
            std::cerr << "[Pipelines] Failed to build the source-feature pipelines; frame skipped" << std::endl;
        }
        return;
    }
    // The shade pipelines are built on first use (Pipelines). The window does not compile one on its thread: until the
    // general shade pipeline is built (and the resolved-surface one, when the frame shades resolved surfaces), a
    // wavefront frame shows the UI-only frame (as during the source-feature build) while the background build takes
    // the shade pipelines first. The general pipeline serves any frame, research gates on or off. Headless builds them
    // in the frame that needs them.
    // A direct-surface frame with every research and debug gate off shades with the default-features pipeline only, so
    // it waits for that one, which the background build then takes first; the general one follows in the background
    // (on bitterli_living_room_3 the first frame waited 12.6 s for the general shade, then the default-features one
    // was taken 8.6 s later). A frame that needs the general pipeline, or whose default-features build failed, waits
    // for the general one as before.
    // RenderLoop shades the direct surface when volume transport is on (WavefrontResolvedShadeActive).
    const bool shadeResolvedSurface = WavefrontResolvedShadeRequested(m_settings);
    if (!m_options.headless &&
        m_settings.executionMode == RenderSettings::ExecutionMode::Wavefront &&
        activePipelines().wavefrontShadeAvailable() &&
        !activePipelines().wavefrontShadeReady(shadeResolvedSurface) &&
        !(wavefrontFrameNeedsOnlyDefaultShade() && activePipelines().wavefrontShadeDefaultFeaturesReady())) {
        const bool defaultShadeServes = wavefrontFrameNeedsOnlyDefaultShade();
        activePipelines().preferDefaultFeaturesShade(defaultShadeServes);
        if (!defaultShadeServes && activePipelines().wavefrontShadeFailed(shadeResolvedSurface)) {
            // The background build failed (its error is logged): as for a failed integrate variant, the foreground
            // fetch of the failed one logs the failure and stops the run, instead of waiting for a pipeline that will
            // never be built. Only the failed one is fetched, so the other is not compiled on this thread first.
            if (activePipelines().wavefrontShadeFailed(/*resolvedSurface=*/false)) {
                (void)activePipelines().wavefrontShade();
            } else {
                (void)activePipelines().wavefrontShadeResolved();
            }
        }
        // This frame waits on a shade pipeline, not on an integrate variant: an earlier frame's request for one (a
        // megakernel frame before a switch to the wavefront executor) must not keep the loop picking it first.
        activePipelines().clearPreferredIntegrate();
        endIntegrateWait("a wavefront shade pipeline");
        activePipelines().buildIntegrateVariantsInBackground(/*wavefrontFirst=*/true);
        if (m_wavefrontShadeWaiting && (m_wavefrontShadeWaitSource != m_settings.sourceFeatures ||
                                        m_wavefrontShadeWaitResolved != shadeResolvedSurface ||
                                        m_wavefrontShadeWaitDefaultServes != defaultShadeServes)) {
            // The frame needs another shade pipeline than the one the wait started for (a switch, or the resolved
            // surface turned on): its "Waited" or "Stopped waiting" line must name the pipeline it needed then.
            endWavefrontShadeWait("another wavefront shade pipeline");
        }
        if (!m_wavefrontShadeWaiting) {
            m_wavefrontShadeWaiting = true;
            m_wavefrontShadeWaitStart = CFAbsoluteTimeGetCurrent();
            m_wavefrontShadeWaitSource = m_settings.sourceFeatures;
            m_wavefrontShadeWaitResolved = shadeResolvedSurface;
            m_wavefrontShadeWaitDefaultServes = defaultShadeServes;
            NSLog(@"[Pipelines] Waiting for a wavefront shade pipeline, compiling in the background; the window shows "
                  @"the UI until it is ready");
        }
        presentUiOnlyFrame(@"Wavefront Shade Wait UI");
        return;
    }
    endWavefrontShadeWait(nullptr);
    // A frame with every research and debug gate off does not wait above when the general shade pipelines it needs are
    // ready and the default-features one it fetches is not (the archive holds the general pipelines only: a headless
    // gates-on run wrote them, or a session quit between the builds). The background build starts only after the first
    // frame is on screen, so RenderLoop's fetch of the default-features shade (lazyVariantWithoutWaiting) compiled it
    // on the window's thread: 8-28 s with no panel. Starting the background build here makes the fetch return nil: the
    // frame shades with the general pipelines, and the default-features ones come from the background (the
    // direct-surface one first). wavefrontFrameDefaultShadeMissing says whether the default-features variant the frame
    // fetches (resolved surface or direct surface) is neither built nor failed.
    if (!m_options.headless && m_settings.executionMode == RenderSettings::ExecutionMode::Wavefront &&
        activePipelines().wavefrontShadeAvailable() && !activePipelines().backgroundBuildStarted() &&
        wavefrontFrameDefaultShadeMissing()) {
        NSLog(@"[Pipelines] The general wavefront shade is ready and the default-features %@ shade this frame fetches "
              @"is not: the frame shades with the general one while the background build takes the default-features "
              @"ones first",
              WavefrontResolvedShadeRequested(m_settings) ? @"resolved-surface" : @"direct-surface");
        activePipelines().preferDefaultFeaturesShade(true);
        activePipelines().buildIntegrateVariantsInBackground(/*wavefrontFirst=*/true);
    }
    // Nor does a megakernel frame wait on the window's thread for its integrate pipeline. When the variant it
    // dispatches is not built yet, the background build takes that variant next (after the one compiling now), and
    // the window shows the UI-only frame until it is ready. Before, the frame took the lazy-build mutex and waited on
    // it while the background build compiled, with no frame drawn: 4.0 to 4.5 s after each cold switch to the Miura,
    // and the whole software variant's compile (15 s) at a cold launch. A variant that failed to build is still
    // fetched by the frame, which logs the error and stops the run. A wavefront frame that falls back to the
    // megakernel (logged as wavefront_megakernel_fallback) still fetches its variant and waits for it.
    // With every integrate variant built (or failed, or not applicable to the device) there is nothing to wait for, and
    // the variant is not selected: selecting it builds the frame's uniforms once more (megakernelIntegrateVariant),
    // which every megakernel frame paid for long after the last variant was built.
    if (!m_options.headless && m_settings.executionMode == RenderSettings::ExecutionMode::Megakernel &&
        activePipelines().integrateAvailable() && activePipelines().integrateVariantsPending()) {
        const int integrateVariant = m_renderLoop.megakernelIntegrateVariant(
            activePipelines(), activeSceneResources(), m_accumulation, m_settings);
        if (activePipelines().integrateVariantPending(integrateVariant)) {
            activePipelines().buildIntegrateVariantFirst(integrateVariant);
            std::string label = activePipelines().integrateVariantLabel(integrateVariant);
            if (m_integrateWaiting && label != m_integrateWaitLabel) {
                // A switch during the wait that needs another variant (the label names the library too): the old wait
                // ends with its own line.
                endIntegrateWait(label.c_str());
            }
            if (!m_integrateWaiting) {
                // A new wait: it counts from here.
                m_integrateWaiting = true;
                m_integrateWaitStart = CFAbsoluteTimeGetCurrent();
                m_integrateWaitLabel = std::move(label);
                m_integrateWaitSource = m_settings.sourceFeatures;
                m_integrateWaitVariant = integrateVariant;
                NSLog(@"[Pipelines] Waiting for %s, compiling in the background; the window shows the UI until it is "
                      @"ready",
                      m_integrateWaitLabel.c_str());
            }
            presentUiOnlyFrame(@"Integrate Wait UI");
            return;
        }
    }
    // This frame waits on no integrate variant (a megakernel frame that waited on one has returned above): withdraw
    // the request of an earlier frame, so the background loop goes on in its default order.
    activePipelines().clearPreferredIntegrate();
    endIntegrateWait(nullptr);
    RenderSettings frameSettings = m_settings;
    frameSettings.cameraYaw = m_smoothYaw;
    frameSettings.cameraPitch = m_smoothPitch;
    if (m_cameraMotionActive) {
        frameSettings.samplesPerFrame = 1u;
    }
    frameSettings.samplesPerFrame = std::max<uint32_t>(1u, frameSettings.samplesPerFrame);
    m_performanceStats.renderExecutionMode = static_cast<uint32_t>(frameSettings.executionMode);
    m_performanceStats.wavefrontSchedulingPolicy =
        static_cast<uint32_t>(frameSettings.wavefrontSchedulingPolicy);
    m_performanceStats.wavefrontCompactionEnabled =
        (frameSettings.wavefrontSchedulingPolicy !=
             PathTracer::RenderSettings::WavefrontSchedulingPolicy::Preview &&
         frameSettings.wavefrontCompactionEnabled)
            ? 1u
            : 0u;

    CFAbsoluteTime encodeCpuStart = CFAbsoluteTimeGetCurrent();
    id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
    if (!commandBuffer && !m_options.headless) {
        // Without a command buffer no completed handler runs, so this frame must not set m_pathTraceFrameInFlight:
        // the flag would stay true, the window would show UI-only frames, and a scene switch would wait for ever.
        if (!m_pathFrameNilCommandBufferLogged) {
            m_pathFrameNilCommandBufferLogged = true;
            NSLog(@"[Frame] Metal returned no command buffer for the path trace frame; the frame is skipped (logged "
                  @"once until a buffer is returned again)");
        }
        return;
    }
    m_pathFrameNilCommandBufferLogged = false;
    commandBuffer.label = @"Pathtracer Frame";
    // Only ensureTextures, reset and release set the sample count to 0, and none of them runs inside encodeFrame,
    // so a count of 0 here means this frame starts an accumulation (a reset, a new render size or the first frame).
    const bool startsAccumulation = m_accumulation.sampleCount() == 0;

#if HAS_IMGUI
    drawLoadingPanel();
#endif
    FrameResult frameResult = m_renderLoop.encodeFrame(
        commandBuffer,
        renderPassDescriptor,
        drawable,
        m_context,
        m_accumulation,
        activePipelines(),
        activeSceneResources(),
        m_overlay,
        frameSettings);

    if (!frameResult.wavefrontBudgetError.empty()) {
        if (budgetError) {
            *budgetError = frameResult.wavefrontBudgetError;
        }
        if (!m_wavefrontFrameRefused) {
            NSLog(@"[Wavefront] %s", frameResult.wavefrontBudgetError.c_str());
            m_wavefrontFrameRefused = true;
        }
        // Commit any earlier clears as usual. Keep the controls usable without showing or saving stale pixels.
        if (!pendingSavePath.empty()) {
            NSLog(@"[Wavefront] EXR save skipped because the frame was refused");
            pendingSavePath.clear();
        }
        if (!m_options.headless) {
#if HAS_IMGUI
            if (m_overlayInitialized) {
                ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
                ImGui::Begin("Render refused", nullptr,
                             ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize);
                ImGui::PushTextWrapPos(std::min(420.0f, ImGui::GetIO().DisplaySize.x - 40.0f));
                ImGui::TextUnformatted(frameResult.wavefrontBudgetError.c_str());
                ImGui::PopTextWrapPos();
                ImGui::End();
            }
#endif
            encodeOverlayOnly(commandBuffer);
        }
    } else {
        m_wavefrontFrameRefused = false;
    }

    m_lastCpuEncodeMs = (CFAbsoluteTimeGetCurrent() - encodeCpuStart) * 1000.0;
    if (m_verboseTiming && !m_firstDispatchTimingLogged) {
        NSLog(@"[Timing] FirstDispatchEncodeMs=%.2f", m_lastCpuEncodeMs);
    }
    if (frameResult.samplesDispatched > 0) {
        m_activeSamplesPerFrame = frameResult.samplesDispatched;
    } else {
        m_activeSamplesPerFrame = frameSettings.samplesPerFrame;
    }

    MTLBufferHandle statsBuffer = m_renderLoop.statsBuffer();
    MTLBufferHandle queueCountersBuffer = m_renderLoop.queueCountersBuffer();
    MTLBufferHandle debugBuffer = nullptr;
#if PT_DEBUG_TOOLS
    debugBuffer = m_renderLoop.debugBuffer();
#endif
    const uint32_t finalSampleCount = m_accumulation.sampleCount();
    id<MTLDevice> allocatedSizeDevice = m_context.device();
    const bool logAllocatedSizeThisDispatch = m_options.headless && !m_firstDispatchTimingLogged;

    std::weak_ptr<Impl> weakSelf = shared_from_this();
    [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer> cb) {
        if (logAllocatedSizeThisDispatch) {
            LogCurrentAllocatedSize("at-completion:", allocatedSizeDevice);
        }
        if (auto strongSelf = weakSelf.lock()) {
            if (!strongSelf->m_options.headless) {
                strongSelf->m_gapPathTimes.gpuStart.store(cb.GPUStartTime, std::memory_order_relaxed);
                strongSelf->m_gapPathTimes.gpuEnd.store(cb.GPUEndTime, std::memory_order_relaxed);
                strongSelf->m_gapPathTimes.handler.store(CACurrentMediaTime(), std::memory_order_relaxed);
            }
            strongSelf->updatePerformanceStats(cb,
                                               statsBuffer,
                                               queueCountersBuffer,
                                               debugBuffer,
                                               renderSize,
                                               finalSampleCount,
                                               frameResult,
                                               startsAccumulation);
            // The frame stays in flight until its stats are read: while it is, resetAccumulation defers and the next
            // path trace frame is not encoded, so neither can clear the sums or the stats buffer under this readback.
            if (!strongSelf->m_options.headless) {
                strongSelf->m_pathTraceFrameInFlight.store(false, std::memory_order_release);
            }
        }
    }];

    if (!m_options.headless && drawable) {
        [commandBuffer presentDrawable:drawable];
        // The integrate pipelines are built on first use. With a frame on screen, build the others in the
        // background, so an executor or feature switch does not stall on a cold compile (starts once).
        activePipelines().buildIntegrateVariantsInBackground(
            frameSettings.executionMode == RenderSettings::ExecutionMode::Wavefront);
    }

    if (logAllocatedSizeThisDispatch) {
        LogCurrentAllocatedSize("pre-dispatch:", allocatedSizeDevice);
    }

    if (m_options.headless && logAllocatedSizeThisDispatch) {
        const double captureDelay = CaptureDelaySeconds();
        if (captureDelay > 0.0) {
            NSLog(@"[Capture] delaying first headless command buffer commit for %.2f seconds", captureDelay);
            [NSThread sleepForTimeInterval:captureDelay];
        }
    }

    CFAbsoluteTime commitStart = CFAbsoluteTimeGetCurrent();
    if (!m_options.headless) {
        m_pathTraceFrameInFlight.store(true, std::memory_order_release);
        m_gapPathTimes.commit.store(CACurrentMediaTime(), std::memory_order_relaxed);
    }
    [commandBuffer commit];
    CFAbsoluteTime commitEnd = CFAbsoluteTimeGetCurrent();
    if (m_verboseTiming && !m_firstDispatchTimingLogged) {
        double commitMs = (commitEnd - commitStart) * 1000.0;
        NSLog(@"[Timing] CommandBufferCommitMs=%.2f", commitMs);
    }

    if (m_options.headless) {
        CFAbsoluteTime waitStart = CFAbsoluteTimeGetCurrent();
        [commandBuffer waitUntilCompleted];
        CFAbsoluteTime waitEnd = CFAbsoluteTimeGetCurrent();
        m_lastCommandBufferCompleted =
            (commandBuffer.status == MTLCommandBufferStatusCompleted);
        if (commandBuffer.status != MTLCommandBufferStatusCompleted) {
            NSError* commandError = commandBuffer.error;
            if (commandError) {
                NSLog(@"[Headless] Command buffer failed status=%ld error=%@",
                      static_cast<long>(commandBuffer.status),
                      commandError);
            } else {
                NSLog(@"[Headless] Command buffer failed status=%ld with no NSError",
                      static_cast<long>(commandBuffer.status));
            }
            LogCommandBufferDiagnostics(commandBuffer);
        }
        if (m_verboseTiming && !m_firstDispatchTimingLogged) {
            double waitMs = (waitEnd - waitStart) * 1000.0;
            NSLog(@"[Timing] FirstDispatchToCompletionMs=%.2f", waitMs);
            m_firstDispatchTimingLogged = true;
        }
    }

    if (!pendingSavePath.empty()) {
        handleSaveExrRequest(pendingSavePath);
    }

    // Submit scene-load GPU work after the frame command buffer has been queued so
    // interactive rendering keeps priority and UI remains responsive.
    serviceSceneLoadState(true);
}

CGSize MetalRenderer::Impl::targetRenderSize() {
    const float requestedScale = ClampRenderScale(m_settings.renderScale);
    float appliedScale = requestedScale;

    auto clampDimension = [](uint32_t overrideValue, CGFloat fallback) -> CGFloat {
        if (overrideValue >= 8u) {
            return static_cast<CGFloat>(overrideValue);
        }
        return std::max<CGFloat>(fallback, 1.0f);
    };

    CGFloat fallbackWidth = 1.0f;
    CGFloat fallbackHeight = 1.0f;

    if (m_options.headless) {
        fallbackWidth = std::max<CGFloat>(m_options.width, 8);
        fallbackHeight = std::max<CGFloat>(m_options.height, 8);
    }
#if !DEBUG_FIXED_RENDER_RESOLUTION
    else {
        if (m_drawablePixelSize.width >= 1.0f && m_drawablePixelSize.height >= 1.0f) {
            fallbackWidth = m_drawablePixelSize.width;
            fallbackHeight = m_drawablePixelSize.height;
        } else if (MTKView* view = m_context.view()) {
            CGSize drawable = view.drawableSize;
            fallbackWidth = std::max<CGFloat>(drawable.width, 1.0f);
            fallbackHeight = std::max<CGFloat>(drawable.height, 1.0f);
        }
    }
#endif

    // In the window the drawable is the base size for every scene, and the viewport quality scale multiplies it.
    // A scene's renderer width/height is its headless output size: in the window the camera keeps the vertical
    // field of view, so the window's aspect shows more of the scene sideways instead of stretching it. Headless
    // runs and a locked presentation resolution keep the size they were given.
    const bool explicitRenderSize = m_options.headless || m_presentationRenderLockApplied;
    CGFloat baseWidth = fallbackWidth;
    CGFloat baseHeight = fallbackHeight;
    if (explicitRenderSize) {
        baseWidth = clampDimension(m_settings.renderWidth, fallbackWidth);
        baseHeight = clampDimension(m_settings.renderHeight, fallbackHeight);
    }

#if DEBUG_FIXED_RENDER_RESOLUTION
    baseWidth = clampDimension(static_cast<uint32_t>(kDebugRenderWidth), baseWidth);
    baseHeight = clampDimension(static_cast<uint32_t>(kDebugRenderHeight), baseHeight);
#endif

    baseWidth = std::max<CGFloat>(baseWidth, 1.0f);
    baseHeight = std::max<CGFloat>(baseHeight, 1.0f);

    bool pixelClamped = false;
    if (!m_options.headless) {
        const double requestedPixels =
            static_cast<double>(baseWidth) * static_cast<double>(baseHeight) *
            static_cast<double>(appliedScale) * static_cast<double>(appliedScale);
        if (requestedPixels > kMaxRenderPixels && kMaxRenderPixels > 0.0) {
            const double reduction = std::sqrt(kMaxRenderPixels / requestedPixels);
            appliedScale *= static_cast<float>(reduction);
            pixelClamped = true;
        }
    }

    CGFloat scaledWidth = std::max<CGFloat>(static_cast<CGFloat>(std::round(baseWidth * appliedScale)), 1.0f);
    CGFloat scaledHeight = std::max<CGFloat>(static_cast<CGFloat>(std::round(baseHeight * appliedScale)), 1.0f);

    bool clamped = false;
    if (scaledWidth > kMaxRenderDimension) {
        scaledWidth = kMaxRenderDimension;
        clamped = true;
    }
    if (scaledHeight > kMaxRenderDimension) {
        scaledHeight = kMaxRenderDimension;
        clamped = true;
    }

    if (clamped && !m_renderClampWarningLogged) {
        m_renderClampWarningLogged = true;
        NSLog(@"[Renderer] Internal render size clamped to %.0f x %.0f (max %.0f)",
              scaledWidth,
              scaledHeight,
              static_cast<double>(kMaxRenderDimension));
    }

    if (pixelClamped && !m_renderPixelClampLogged) {
        m_renderPixelClampLogged = true;
        const double megaPixels = (static_cast<double>(scaledWidth) * static_cast<double>(scaledHeight)) / 1.0e6;
        NSLog(@"[Renderer] Internal render resolution reduced to %.0f x %.0f (~%.1f MP) for responsiveness",
              scaledWidth,
              scaledHeight,
              megaPixels);
    }

    const float widthScale =
        baseWidth > 0.0f ? static_cast<float>(scaledWidth / baseWidth) : appliedScale;
    const float heightScale =
        baseHeight > 0.0f ? static_cast<float>(scaledHeight / baseHeight) : appliedScale;
    appliedScale = std::max(widthScale, heightScale);

    if (!m_options.headless) {
        // Log each change of the window's render size and what set its base. A scene's renderer width/height is
        // named when the window does not use it, so the log shows it is only the headless size.
#if DEBUG_FIXED_RENDER_RESOLUTION
        const char* baseSource = "debug fixed size";
#else
        const char* baseSource = m_presentationRenderLockApplied ? "presentation lock" : "drawable";
#endif
        char line[256];
        const int length = std::snprintf(line,
                                         sizeof(line),
                                         "[RenderSize] %.0f x %.0f = base %.0f x %.0f (%s) x scale %.3f",
                                         static_cast<double>(scaledWidth),
                                         static_cast<double>(scaledHeight),
                                         static_cast<double>(baseWidth),
                                         static_cast<double>(baseHeight),
                                         baseSource,
                                         static_cast<double>(appliedScale));
        if (!explicitRenderSize && m_settings.renderWidth >= 8u && m_settings.renderHeight >= 8u &&
            length > 0 && static_cast<size_t>(length) < sizeof(line)) {
            std::snprintf(line + length,
                          sizeof(line) - static_cast<size_t>(length),
                          "; scene renderer %u x %u is its headless size",
                          m_settings.renderWidth,
                          m_settings.renderHeight);
        }
        if (m_lastRenderSizeLog != line) {
            m_lastRenderSizeLog = line;
            NSLog(@"%s", line);
        }
    }

    m_currentRenderScale = appliedScale;
    m_settings.renderScale = requestedScale;
    return CGSizeMake(scaledWidth, scaledHeight);
}

bool MetalRenderer::Impl::initializeOverlay() {
#if HAS_IMGUI
    if (m_options.headless) {
        return false;
    }
    MTKView* view = m_context.view();
    MTLDeviceHandle device = m_context.device();
    if (!view || !device) {
        return false;
    }
    if (!m_overlay.initialize(view, device, m_contentScale)) {
        return false;
    }
    m_overlay.updateDisplayMetrics(m_viewSizePoints, m_contentScale);
    return true;
#else
    return false;
#endif
}

void MetalRenderer::Impl::updatePerformanceStats(MTLCommandBufferHandle commandBuffer,
                                                 MTLBufferHandle statsBuffer,
                                                 MTLBufferHandle queueCountersBuffer,
                                                 MTLBufferHandle debugBuffer,
                                                 CGSize renderSize,
                                                 uint32_t finalSampleCount,
                                                 const FrameResult& frameResult,
                                                 bool startsAccumulation) {
    if (!frameResult.wavefrontBudgetError.empty()) {
        return;
    }
    if (startsAccumulation) {
        // This frame is the first of an accumulation, so the PBR counter sums start again here. resetAccumulation
        // clears them too, but a new render size restarts the accumulation inside ensureTextures without it.
        m_clampEventTotal = 0;
        m_pbrMetricsSnapshot = PbrMetricsSnapshot{};
        m_alphaHoleLimitLogged = false;
    }
    if (!commandBuffer) {
        return;
    }
    if (!m_options.headless && commandBuffer.status != MTLCommandBufferStatusCompleted) {
        const CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
        constexpr double kFailureLogIntervalSeconds = 1.0;
        if (m_lastCommandBufferFailureLogTime <= 0.0 ||
            (now - m_lastCommandBufferFailureLogTime) >= kFailureLogIntervalSeconds) {
            const char* sceneLabel = m_activeSceneId.empty() ? "<none>" : m_activeSceneId.c_str();
            NSError* commandError = commandBuffer.error;
            if (commandError) {
                NSLog(@"[Render] Command buffer failed scene='%s' status=%ld error=%@",
                      sceneLabel,
                      static_cast<long>(commandBuffer.status),
                      commandError);
            } else {
                NSLog(@"[Render] Command buffer failed scene='%s' status=%ld (no NSError)",
                      sceneLabel,
                      static_cast<long>(commandBuffer.status));
            }
            if (id<MTLDevice> device = m_context.device()) {
                const uint64_t allocatedWorkingSet = CurrentAllocatedSizeBytes(device);
                uint64_t recommendedWorkingSet = 0u;
                if ([device respondsToSelector:@selector(recommendedMaxWorkingSetSize)]) {
                    recommendedWorkingSet = static_cast<uint64_t>(device.recommendedMaxWorkingSetSize);
                }
                if (allocatedWorkingSet > 0u || recommendedWorkingSet > 0u) {
                    NSLog(@"[Render] memory currentAllocatedSize=%.2f MiB recommendedMaxWorkingSetSize=%.2f MiB",
                          BytesToMiB(allocatedWorkingSet),
                          BytesToMiB(recommendedWorkingSet));
                }
            }
            LogCommandBufferDiagnostics(commandBuffer);
            m_lastCommandBufferFailureLogTime = now;
        }
    }
    CFAbsoluteTime statsStart = CFAbsoluteTimeGetCurrent();

    if (commandBuffer.GPUStartTime != 0 && commandBuffer.GPUEndTime != 0 &&
        commandBuffer.GPUEndTime > commandBuffer.GPUStartTime) {
        m_performanceStats.gpuTimeMs = (commandBuffer.GPUEndTime - commandBuffer.GPUStartTime) * 1000.0;
        m_lastPathFrameGpuMs.store(m_performanceStats.gpuTimeMs, std::memory_order_relaxed);
        m_completedPathFrames.fetch_add(1u, std::memory_order_release);
    } else {
        m_performanceStats.gpuTimeMs = 0.0;
    }

    m_performanceStats.cpuEncodeMs = m_lastCpuEncodeMs;
    m_performanceStats.drawableWaitMs = m_lastDrawableWaitMs;
    m_performanceStats.activeSamplesPerFrame = m_activeSamplesPerFrame;
    m_performanceStats.currentAllocatedBytes = CurrentAllocatedSizeBytes(m_context.device());
    if (id<MTLDevice> device = m_context.device();
        device && [device respondsToSelector:@selector(recommendedMaxWorkingSetSize)]) {
        m_performanceStats.recommendedMaxWorkingSetBytes =
            static_cast<uint64_t>(device.recommendedMaxWorkingSetSize);
    } else {
        m_performanceStats.recommendedMaxWorkingSetBytes = 0u;
    }
    m_performanceStats.totalComputeDispatchCount = frameResult.totalComputeDispatchCount;
    m_performanceStats.restirDiPathStatus = m_renderLoop.restirDiPathStatus();
    m_performanceStats.integrationDispatchCount = frameResult.integrationDispatchCount;
    m_performanceStats.presentationDispatchCount = frameResult.presentationDispatchCount;
    m_performanceStats.wavefrontResetDispatchCount = frameResult.wavefrontResetDispatchCount;
    m_performanceStats.wavefrontGenerateDispatchCount = frameResult.wavefrontGenerateDispatchCount;
    m_performanceStats.wavefrontBuildDispatchArgsDispatchCount =
        frameResult.wavefrontBuildDispatchArgsDispatchCount;
    m_performanceStats.wavefrontCompactQueueDispatchCount =
        frameResult.wavefrontCompactQueueDispatchCount;
    m_performanceStats.wavefrontPrepareDispatchCount = frameResult.wavefrontPrepareDispatchCount;
    m_performanceStats.wavefrontIntersectDispatchCount = frameResult.wavefrontIntersectDispatchCount;
    m_performanceStats.wavefrontShadeDispatchCount = frameResult.wavefrontShadeDispatchCount;
    m_performanceStats.wavefrontShadowDispatchCount = frameResult.wavefrontShadowDispatchCount;
    m_performanceStats.wavefrontSwapDispatchCount = frameResult.wavefrontSwapDispatchCount;
    m_performanceStats.wavefrontAccumulateDispatchCount = frameResult.wavefrontAccumulateDispatchCount;
    m_renderLoop.resolveGpuTiming(m_performanceStats.gpuTimeMs);
    m_performanceStats.gpuBucketTimingAvailable = m_renderLoop.gpuTimingAvailable();
    m_performanceStats.gpuBucketIntersectMs = m_renderLoop.gpuTimingIntersectMs();
    m_performanceStats.gpuBucketShadeMs = m_renderLoop.gpuTimingShadeMs();
    m_performanceStats.gpuBucketShadowQueueMs = m_renderLoop.gpuTimingShadowQueueMs();
    m_performanceStats.gpuBucketFusedIntegrateMs = m_renderLoop.gpuTimingFusedIntegrateMs();
    m_performanceStats.gpuBucketPresentationMs = m_renderLoop.gpuTimingPresentationMs();
    m_performanceStats.wavefrontQueueCompactionCostMs = m_renderLoop.gpuTimingCompactionMs();
    m_performanceStats.transportMemoryBytesTotal = m_renderLoop.transportMemoryBytesTotal();
    m_performanceStats.transportMemoryBytesPrivate = m_renderLoop.transportMemoryBytesPrivate();
    m_performanceStats.transportMemoryBytesShared = m_renderLoop.transportMemoryBytesShared();
    m_performanceStats.transportMemoryBytesStaging = m_renderLoop.transportMemoryBytesStaging();
    m_performanceStats.transportMemoryRecordCount = m_renderLoop.transportMemoryRecordCount();
    m_performanceStats.transportMemoryAllocatorBackedRecordCount =
        m_renderLoop.transportMemoryAllocatorBackedRecordCount();
    m_performanceStats.transportMemoryFrameGraphBackedRecordCount =
        m_renderLoop.transportMemoryFrameGraphBackedRecordCount();
    m_performanceStats.transportMemoryOwnershipGapRecordCount =
        m_renderLoop.transportMemoryOwnershipGapRecordCount();
    m_performanceStats.transportMemoryInvalidatedRecordCount =
        m_renderLoop.transportMemoryInvalidatedRecordCount();
    m_performanceStats.transportMemoryLastInvalidationReason =
        static_cast<uint32_t>(m_renderLoop.transportMemoryLastInvalidationReason());
    m_performanceStats.renderScale =
        static_cast<double>(std::clamp(m_currentRenderScale, kMinRenderScale, kMaxRenderScale));
    m_performanceStats.cameraMotionActive = m_cameraMotionActive;

    if (statsBuffer) {
        const auto* stats = reinterpret_cast<const PathtraceStats*>([statsBuffer contents]);
        if (stats) {
            const double totalRays = static_cast<double>(stats->primaryRayCount);
            const double shadowRays = static_cast<double>(stats->shadowRayCount);
            const double internalVisits = static_cast<double>(stats->internalNodeVisits);
            const double hardwareRays = static_cast<double>(stats->hardwareRayCount);
            const double hardwareHits = static_cast<double>(stats->hardwareHitCount);
            const double hardwareMisses = static_cast<double>(stats->hardwareMissCount);
            m_performanceStats.primaryRayCount = static_cast<uint64_t>(stats->primaryRayCount);
            m_performanceStats.shadowRayCount = static_cast<uint64_t>(stats->shadowRayCount);
            m_performanceStats.pathSegmentCount =
                static_cast<uint64_t>(stats->primaryRayCount) +
                static_cast<uint64_t>(stats->hardwareRayCount);
            m_performanceStats.tracedRayCount =
                m_performanceStats.pathSegmentCount + m_performanceStats.shadowRayCount;

            m_performanceStats.avgNodesVisited =
                totalRays > 0.0 ? static_cast<double>(stats->nodesVisited) / totalRays : 0.0;
            m_performanceStats.avgLeafPrimTests =
                totalRays > 0.0 ? static_cast<double>(stats->leafPrimTests) / totalRays : 0.0;
            m_performanceStats.shadowRayEarlyExitPct =
                shadowRays > 0.0
                    ? (static_cast<double>(stats->shadowRayEarlyExitCount) / shadowRays) * 100.0
                    : 0.0;
            m_performanceStats.bothChildrenVisitedPct =
                internalVisits > 0.0
                    ? (static_cast<double>(stats->internalBothVisited) / internalVisits) * 100.0
                    : 0.0;
            m_performanceStats.hardwareRayCount = static_cast<uint64_t>(stats->hardwareRayCount);
            m_performanceStats.hardwareHitCount = static_cast<uint64_t>(stats->hardwareHitCount);
            m_performanceStats.hardwareMissCount = static_cast<uint64_t>(stats->hardwareMissCount);
            m_performanceStats.hardwareResultNoneCount =
                static_cast<uint64_t>(stats->hardwareResultNoneCount);
            m_performanceStats.hardwareRejectedCount =
                static_cast<uint64_t>(stats->hardwareRejectedCount);
            m_performanceStats.hardwareUnavailableCount =
                static_cast<uint64_t>(stats->hardwareUnavailableCount);
            m_performanceStats.specularNeeOcclusionHitCount =
                static_cast<uint64_t>(stats->specularNeeOcclusionHitCount);
            m_performanceStats.specNeeEnvAddedCount =
                static_cast<uint64_t>(stats->specNeeEnvAddedCount);
            m_performanceStats.specNeeRectAddedCount =
                static_cast<uint64_t>(stats->specNeeRectAddedCount);
            m_performanceStats.mneeEnvHwOccludedCount =
                static_cast<uint64_t>(stats->mneeEnvHwOccludedCount);
            m_performanceStats.mneeEnvSwOccludedCount =
                static_cast<uint64_t>(stats->mneeEnvSwOccludedCount);
            m_performanceStats.mneeEnvHwSwMismatchCount =
                static_cast<uint64_t>(stats->mneeEnvHwSwMismatchCount);
            m_performanceStats.mneeRectHwOccludedCount =
                static_cast<uint64_t>(stats->mneeRectHwOccludedCount);
            m_performanceStats.mneeRectSwOccludedCount =
                static_cast<uint64_t>(stats->mneeRectSwOccludedCount);
            m_performanceStats.mneeRectHwSwMismatchCount =
                static_cast<uint64_t>(stats->mneeRectHwSwMismatchCount);
            m_performanceStats.mneeHitHwSwHitMissCount =
                static_cast<uint64_t>(stats->mneeHitHwSwHitMissCount);
            m_performanceStats.mneeHitHwSwNormalMismatchCount =
                static_cast<uint64_t>(stats->mneeHitHwSwNormalMismatchCount);
            m_performanceStats.mneeHitHwSwIdMismatchCount =
                static_cast<uint64_t>(stats->mneeHitHwSwIdMismatchCount);
            m_performanceStats.mneeHitHwSwTDiffCount =
                static_cast<uint64_t>(stats->mneeHitHwSwTDiffCount);
            m_performanceStats.mneeChainHwSwHitMissCount =
                static_cast<uint64_t>(stats->mneeChainHwSwHitMissCount);
            m_performanceStats.mneeChainHwSwNormalMismatchCount =
                static_cast<uint64_t>(stats->mneeChainHwSwNormalMismatchCount);
            m_performanceStats.mneeChainHwSwIdMismatchCount =
                static_cast<uint64_t>(stats->mneeChainHwSwIdMismatchCount);
            m_performanceStats.mneeChainHwSwTDiffCount =
                static_cast<uint64_t>(stats->mneeChainHwSwTDiffCount);
            m_performanceStats.mneeEligibleCount =
                static_cast<uint64_t>(stats->mneeEligibleCount);
            m_performanceStats.mneeEnvAttemptCount =
                static_cast<uint64_t>(stats->mneeEnvAttemptCount);
            m_performanceStats.mneeEnvAddedCount =
                static_cast<uint64_t>(stats->mneeEnvAddedCount);
            m_performanceStats.mneeRectAttemptCount =
                static_cast<uint64_t>(stats->mneeRectAttemptCount);
            m_performanceStats.mneeRectAddedCount =
                static_cast<uint64_t>(stats->mneeRectAddedCount);
            m_performanceStats.mneeContributionCount =
                static_cast<uint64_t>(stats->mneeContributionCount);
            const uint64_t mneeLumaSumFixed =
                (static_cast<uint64_t>(stats->mneeContributionLumaSumHi) << 32) |
                static_cast<uint64_t>(stats->mneeContributionLumaSumLo);
            m_performanceStats.mneeContributionLumaSumFixed = mneeLumaSumFixed;
            if (stats->defaultFeatureGateViolationCount != 0u) {
                NSLog(@"[Megakernel] ERROR: the default-features pipeline ran %u dispatch(es) with a "
                      "research or debug gate on. UniformBuilder::usesOnlyDefaultFeatures and "
                      "default_feature_gates_off() in shaders/common.metal have drifted apart.",
                      static_cast<unsigned>(stats->defaultFeatureGateViolationCount));
            }
            for (int i = 0; i < 32; ++i) {
                m_performanceStats.hardwareMissDistanceBins[i] =
                    static_cast<uint64_t>(stats->hardwareMissDistanceBins[i]);
            }
            for (int i = 0; i < 4; ++i) {
                m_performanceStats.hardwareExcludeRetryHistogram[i] =
                    static_cast<uint64_t>(stats->hardwareExcludeRetryHistogram[i]);
            }
            m_performanceStats.hardwareBandRejectionCount =
                static_cast<uint64_t>(stats->hardwareBandRejectionCount);
            m_performanceStats.hardwareBandBudgetSpentCount =
                static_cast<uint64_t>(stats->hardwareBandBudgetSpentCount);
            m_performanceStats.hardwareBandSegmentClampCount =
                static_cast<uint64_t>(stats->hardwareBandSegmentClampCount);
            float missDist = 0.0f;
            std::memcpy(&missDist, &stats->hardwareMissLastDistanceBits, sizeof(float));
            m_performanceStats.hardwareMissLastDistance = missDist;
            m_performanceStats.hardwareMissLastInstanceId = stats->hardwareMissLastInstanceId;
            m_performanceStats.hardwareMissLastPrimitiveId = stats->hardwareMissLastPrimitiveId;
            m_performanceStats.hardwareFallbackHitCount =
                static_cast<uint64_t>(stats->hardwareFallbackHitCount);
            m_performanceStats.hardwareFirstHitFallbackCount =
                static_cast<uint64_t>(stats->hardwareFirstHitFallbackCount);
            m_performanceStats.throughputNanInfCount =
                static_cast<uint64_t>(stats->throughputNanInfCount);
            m_performanceStats.radianceNanInfCount =
                static_cast<uint64_t>(stats->radianceNanInfCount);
            m_performanceStats.clampEventCount =
                static_cast<uint64_t>(stats->clampEventCount);
            m_performanceStats.restirDiRegirCandidateCount =
                static_cast<uint64_t>(stats->restirDiRegirCandidateCount);
            m_performanceStats.restirDiRegirAcceptedCount =
                static_cast<uint64_t>(stats->restirDiRegirAcceptedCount);
            m_performanceStats.restirDiRegirFallbackCount =
                static_cast<uint64_t>(stats->restirDiRegirFallbackCount);
            m_performanceStats.restirGiCandidateCount =
                static_cast<uint64_t>(stats->restirGiCandidateCount);
            m_performanceStats.restirGiReservoirUpdateCount =
                static_cast<uint64_t>(stats->restirGiReservoirUpdateCount);
            m_performanceStats.restirGiAcceptCount =
                static_cast<uint64_t>(stats->restirGiAcceptCount);
            m_performanceStats.restirGiRejectCount =
                static_cast<uint64_t>(stats->restirGiRejectCount);
            m_performanceStats.restirGiFallbackCount =
                static_cast<uint64_t>(stats->restirGiFallbackCount);
            m_performanceStats.pathGuidingCandidateCount =
                static_cast<uint64_t>(stats->pathGuidingCandidateCount);
            m_performanceStats.pathGuidingUsedCount =
                static_cast<uint64_t>(stats->pathGuidingUsedCount);
            m_performanceStats.pathGuidingFallbackCount =
                static_cast<uint64_t>(stats->pathGuidingFallbackCount);
            m_performanceStats.pathGuidingInvalidCount =
                static_cast<uint64_t>(stats->pathGuidingInvalidCount);
            m_performanceStats.restirPtCandidateCount =
                static_cast<uint64_t>(stats->restirPtCandidateCount);
            m_performanceStats.restirPtReservoirUpdateCount =
                static_cast<uint64_t>(stats->restirPtReservoirUpdateCount);
            m_performanceStats.restirPtRejectedInvalidCount =
                static_cast<uint64_t>(stats->restirPtRejectedInvalidCount);
            m_performanceStats.restirPtRejectedUnsupportedCount =
                static_cast<uint64_t>(stats->restirPtRejectedUnsupportedCount);
            m_performanceStats.restirPtDebugRecordCount =
                static_cast<uint64_t>(stats->restirPtDebugRecordCount);
            m_performanceStats.restirPtReuseCandidateCount =
                static_cast<uint64_t>(stats->restirPtReuseCandidateCount);
            m_performanceStats.restirPtReuseAppliedCount =
                static_cast<uint64_t>(stats->restirPtReuseAppliedCount);
            m_performanceStats.restirPtReuseRejectedInvalidCount =
                static_cast<uint64_t>(stats->restirPtReuseRejectedInvalidCount);
            m_performanceStats.restirPtReuseFallbackCount =
                static_cast<uint64_t>(stats->restirPtReuseFallbackCount);
            m_performanceStats.restirPtEnhancedCandidateCount =
                static_cast<uint64_t>(stats->restirPtEnhancedCandidateCount);
            m_performanceStats.restirPtEnhancedInitialSelectedCount =
                static_cast<uint64_t>(stats->restirPtEnhancedInitialSelectedCount);
            m_performanceStats.restirPtEnhancedTemporalAcceptedCount =
                static_cast<uint64_t>(stats->restirPtEnhancedTemporalAcceptedCount);
            m_performanceStats.restirPtEnhancedTemporalRejectedCount =
                static_cast<uint64_t>(stats->restirPtEnhancedTemporalRejectedCount);
            m_performanceStats.restirPtEnhancedSpatialAcceptedCount =
                static_cast<uint64_t>(stats->restirPtEnhancedSpatialAcceptedCount);
            m_performanceStats.restirPtEnhancedSpatialRejectedCount =
                static_cast<uint64_t>(stats->restirPtEnhancedSpatialRejectedCount);
            m_performanceStats.restirPtEnhancedInvalidShiftGeometryCount =
                static_cast<uint64_t>(stats->restirPtEnhancedInvalidShiftGeometryCount);
            m_performanceStats.restirPtEnhancedInvalidShiftMaterialCount =
                static_cast<uint64_t>(stats->restirPtEnhancedInvalidShiftMaterialCount);
            m_performanceStats.restirPtEnhancedInvalidShiftPdfCount =
                static_cast<uint64_t>(stats->restirPtEnhancedInvalidShiftPdfCount);
            m_performanceStats.restirPtEnhancedInvalidShiftVisibilityCount =
                static_cast<uint64_t>(stats->restirPtEnhancedInvalidShiftVisibilityCount);
            m_performanceStats.restirPtEnhancedInvalidShiftInvertibilityCount =
                static_cast<uint64_t>(stats->restirPtEnhancedInvalidShiftInvertibilityCount);
            m_performanceStats.restirPtEnhancedInvalidShiftUnsupportedCount =
                static_cast<uint64_t>(stats->restirPtEnhancedInvalidShiftUnsupportedCount);
            m_performanceStats.restirPtEnhancedDuplicateScoreSum =
                static_cast<uint64_t>(stats->restirPtEnhancedDuplicateScoreSum);
            m_performanceStats.restirPtEnhancedBiasedCCapApplicationCount =
                static_cast<uint64_t>(stats->restirPtEnhancedBiasedCCapApplicationCount);
            m_performanceStats.restirPtEnhancedVectorWeightUseCount =
                static_cast<uint64_t>(stats->restirPtEnhancedVectorWeightUseCount);
            m_performanceStats.restirPtEnhancedReplayCompactionInputCount =
                static_cast<uint64_t>(stats->restirPtEnhancedReplayCompactionInputCount);
            m_performanceStats.restirPtEnhancedReplayCompactionOutputCount =
                static_cast<uint64_t>(stats->restirPtEnhancedReplayCompactionOutputCount);
            m_performanceStats.restirPtEnhancedFallbackCount =
                static_cast<uint64_t>(stats->restirPtEnhancedFallbackCount);
            m_performanceStats.restirPtEnhancedCanonicalSampleCount =
                static_cast<uint64_t>(stats->restirPtEnhancedCanonicalSampleCount);
            for (uint32_t i = 0u; i < PathTracerShaderTypes::kRestirPathReservoirDepthCount; ++i) {
                m_performanceStats.restirPtEnhancedPathLengthHistogram[i] =
                    static_cast<uint64_t>(stats->restirPtEnhancedPathLengthHistogram[i]);
                m_performanceStats.restirPtEnhancedReconnectionDepthHistogram[i] =
                    static_cast<uint64_t>(stats->restirPtEnhancedReconnectionDepthHistogram[i]);
            }
            m_performanceStats.radianceCacheQueryCount =
                static_cast<uint64_t>(stats->radianceCacheQueryCount);
            m_performanceStats.radianceCacheHitCount =
                static_cast<uint64_t>(stats->radianceCacheHitCount);
            m_performanceStats.radianceCacheMissCount =
                static_cast<uint64_t>(stats->radianceCacheMissCount);
            m_performanceStats.radianceCacheTrainCount =
                static_cast<uint64_t>(stats->radianceCacheTrainCount);
            m_performanceStats.radianceCacheFallbackCount =
                static_cast<uint64_t>(stats->radianceCacheFallbackCount);
            m_performanceStats.radianceCacheInvalidCount =
                static_cast<uint64_t>(stats->radianceCacheInvalidCount);
            m_performanceStats.causticEyeVertexCount =
                static_cast<uint64_t>(stats->causticEyeVertexCount);
            m_performanceStats.causticLightVertexCount =
                static_cast<uint64_t>(stats->causticLightVertexCount);
            m_performanceStats.causticConnectionCandidateCount =
                static_cast<uint64_t>(stats->causticConnectionCandidateCount);
            m_performanceStats.causticDeltaChainCount =
                static_cast<uint64_t>(stats->causticDeltaChainCount);
            m_performanceStats.causticDebugClassificationCount =
                static_cast<uint64_t>(stats->causticDebugClassificationCount);
            m_performanceStats.volumeTransmittanceQueryCount =
                static_cast<uint64_t>(stats->volumeTransmittanceQueryCount);
            m_performanceStats.volumeScatterEventCount =
                static_cast<uint64_t>(stats->volumeScatterEventCount);
            m_performanceStats.volumeNeeRayCount =
                static_cast<uint64_t>(stats->volumeNeeRayCount);
            m_performanceStats.volumePhaseSampleCount =
                static_cast<uint64_t>(stats->volumePhaseSampleCount);
            m_performanceStats.volumeMediumBoundaryEventCount =
                static_cast<uint64_t>(stats->volumeMediumBoundaryEventCount);
            m_performanceStats.volumeFallbackCount =
                static_cast<uint64_t>(stats->volumeFallbackCount);
            m_performanceStats.spectralWavelengthSampleCount =
                static_cast<uint64_t>(stats->spectralWavelengthSampleCount);
            m_performanceStats.spectralMaterialLookupCount =
                static_cast<uint64_t>(stats->spectralMaterialLookupCount);
            m_performanceStats.spectralDispersionEventCount =
                static_cast<uint64_t>(stats->spectralDispersionEventCount);
            m_performanceStats.spectralFallbackCount =
                static_cast<uint64_t>(stats->spectralFallbackCount);
            m_performanceStats.wavefrontActiveRayCount =
                static_cast<uint32_t>(stats->wavefrontActiveRayCount);
            m_performanceStats.wavefrontNextRayCount =
                static_cast<uint32_t>(stats->wavefrontNextRayCount);
            m_performanceStats.wavefrontShadowRayCount =
                static_cast<uint32_t>(stats->wavefrontShadowRayCount);
            m_performanceStats.wavefrontTerminatedCount =
                static_cast<uint32_t>(stats->wavefrontTerminatedCount);
            m_performanceStats.wavefrontOverflowFlag =
                static_cast<uint32_t>(stats->wavefrontOverflowFlag);
            m_performanceStats.wavefrontTerminateMissCount =
                static_cast<uint64_t>(stats->wavefrontTerminateMissCount);
            m_performanceStats.wavefrontTerminateEmissiveCount =
                static_cast<uint64_t>(stats->wavefrontTerminateEmissiveCount);
            m_performanceStats.wavefrontTerminateMaxDepthCount =
                static_cast<uint64_t>(stats->wavefrontTerminateMaxDepthCount);
            m_performanceStats.wavefrontTerminateOverflowCount =
                static_cast<uint64_t>(stats->wavefrontTerminateOverflowCount);
            m_performanceStats.wavefrontEnvShadowRayCount =
                static_cast<uint32_t>(stats->wavefrontEnvShadowRayCount);
            m_performanceStats.wavefrontAovAlbedoValidCount =
                static_cast<uint32_t>(stats->wavefrontAovAlbedoValidCount);
            m_performanceStats.wavefrontAovNormalValidCount =
                static_cast<uint32_t>(stats->wavefrontAovNormalValidCount);
            m_performanceStats.wavefrontPrimaryGeneratedCount =
                static_cast<uint64_t>(stats->wavefrontPrimaryGeneratedCount);
            m_performanceStats.wavefrontIntersectProcessedCount =
                static_cast<uint64_t>(stats->wavefrontIntersectProcessedCount);
            m_performanceStats.wavefrontShadeProcessedCount =
                static_cast<uint64_t>(stats->wavefrontShadeProcessedCount);
            m_performanceStats.wavefrontShadowProcessedCount =
                static_cast<uint64_t>(stats->wavefrontShadowProcessedCount);
            m_performanceStats.wavefrontNextRayEnqueueCount =
                static_cast<uint64_t>(stats->wavefrontNextRayEnqueueCount);
            m_performanceStats.wavefrontShadowRayEnqueueCount =
                static_cast<uint64_t>(stats->wavefrontShadowRayEnqueueCount);
            if (queueCountersBuffer) {
                const auto* queueCounters =
                    reinterpret_cast<const QueueCounters*>([queueCountersBuffer contents]);
                const WavefrontQueueHeader* headers[] = {
                    &queueCounters->primaryRayQueue,
                    &queueCounters->diffuseRayQueue,
                    &queueCounters->glossyRayQueue,
                    &queueCounters->specularRayQueue,
                    &queueCounters->transmissionRayQueue,
                    &queueCounters->shadowRayQueue,
                    &queueCounters->materialEvalQueue,
                    &queueCounters->reservoirUpdateQueue,
                    &queueCounters->mediumQueue,
                    &queueCounters->cacheQueryQueue,
                    &queueCounters->cacheTrainingQueue,
                    &queueCounters->guidingTrainingQueue,
                };
                for (uint32_t i = 0u; i < PerformanceStats::kWavefrontQueueMetricCount; ++i) {
                    const uint32_t active = static_cast<uint32_t>(headers[i]->activeCount);
                    const uint32_t peakActive = static_cast<uint32_t>(headers[i]->peakActiveCount);
                    const uint32_t capacity = headers[i]->capacity;
                    m_performanceStats.wavefrontQueueActiveCounts[i] = active;
                    m_performanceStats.wavefrontQueuePeakActiveCounts[i] = peakActive;
                    m_performanceStats.wavefrontQueueCapacities[i] = capacity;
                    m_performanceStats.wavefrontQueueOverflowCounts[i] =
                        static_cast<uint32_t>(headers[i]->overflowCount);
                    m_performanceStats.wavefrontQueueOccupancyRatios[i] =
                        (capacity > 0u) ? static_cast<double>(active) / static_cast<double>(capacity) : 0.0;
                    m_performanceStats.wavefrontQueuePeakOccupancyRatios[i] =
                        (capacity > 0u) ? static_cast<double>(peakActive) / static_cast<double>(capacity) : 0.0;
                }
            }
            {
                // Random walks that ended with no light (step limit or a mesh that is not closed), per material.
                namespace st = PathTracerShaderTypes;
                const auto& sssScene = activeSceneResources();
                const uint32_t materialCount = std::min(sssScene.materialCount(), st::kMaxMaterials);
                auto count = [stats](uint32_t m, uint32_t i) {
                    const auto& counter = stats->sssWalkStats[m * st::kSssWalkStatCount + i];
                    return (static_cast<uint64_t>(counter.hi) << 32u) | static_cast<uint64_t>(counter.lo);
                };
                uint64_t walks = 0u;
                uint64_t losses = 0u;
                for (uint32_t m = 0u; m < materialCount; ++m) {
                    walks += count(m, st::kSssWalkStatWalks);
                    losses += count(m, st::kSssWalkStatOpenMesh) + count(m, st::kSssWalkStatStepLimit);
                }
                if (walks < m_sssWalkLossLastWalks) {
                    m_sssWalkLossLogged = false;
                }
                m_sssWalkLossLastWalks = walks;
                if (!m_sssWalkLossLogged && losses > 0u) {
                    m_sssWalkLossLogged = true;
                    for (uint32_t m = 0u; m < materialCount; ++m) {
                        const std::string line = PathTracer::SubsurfaceWalkLossDiagnostic(
                            sssScene.materialName(m), count(m, st::kSssWalkStatWalks),
                            count(m, st::kSssWalkStatOpenMesh), count(m, st::kSssWalkStatStepLimit),
                            m_settings.sssMaxSteps, PathTracer::SubsurfaceWalkRouletteCap(m_settings));
                        if (!line.empty()) {
                            NSLog(@"[SSS] %s", line.c_str());
                        }
                    }
                }
            }
            m_pbrMetricsSnapshot.available = true;
            m_pbrMetricsSnapshot.throughputNanInfCount +=
                static_cast<uint64_t>(stats->throughputNanInfCount);
            m_pbrMetricsSnapshot.radianceNanInfCount +=
                static_cast<uint64_t>(stats->radianceNanInfCount);
            // The stats buffer is cleared before every frame, so each counter here adds this frame's count: the
            // snapshot holds the render's totals, as Embree's counters do (a 64 spp run is several frames). The
            // radianceCacheStats[] array is already whole-render on the GPU and is copied, not added. The clamp
            // count keeps its own total, because a resumed render restores it (restoreClampEventTotal).
            m_clampEventTotal += static_cast<uint64_t>(stats->clampEventCount);
            m_pbrMetricsSnapshot.clampEventCount = m_clampEventTotal;
            m_pbrMetricsSnapshot.hardwareBandRejectionCount +=
                static_cast<uint64_t>(stats->hardwareBandRejectionCount);
            const uint64_t bandBudgetSpentBefore = m_pbrMetricsSnapshot.hardwareBandBudgetSpentCount;
            m_pbrMetricsSnapshot.hardwareBandBudgetSpentCount +=
                static_cast<uint64_t>(stats->hardwareBandBudgetSpentCount);
            if (bandBudgetSpentBefore == 0u && m_pbrMetricsSnapshot.hardwareBandBudgetSpentCount > 0u) {
                // Logged once per accumulation, also without --pbrMetrics: the snapshot restarts with every
                // accumulation, so the window logs the first frame that spends the budget, not every frame.
                NSLog(@"[HWRT] Alpha-hole band budget spent in this accumulation: %llu hardware queries in this "
                      @"frame used the band's last rejection and moved to tMin, which can skip a triangle between "
                      @"the rejected hit and tMin. The render total is hardware_band_budget_spent_count in the "
                      @"output metadata and the PBR metrics.",
                      static_cast<unsigned long long>(m_pbrMetricsSnapshot.hardwareBandBudgetSpentCount));
            }
            m_pbrMetricsSnapshot.hardwareBandSegmentClampCount +=
                static_cast<uint64_t>(stats->hardwareBandSegmentClampCount);
            m_pbrMetricsSnapshot.specNeeEnvAddedCount +=
                static_cast<uint64_t>(stats->specNeeEnvAddedCount);
            m_pbrMetricsSnapshot.specNeeRectAddedCount +=
                static_cast<uint64_t>(stats->specNeeRectAddedCount);
            m_pbrMetricsSnapshot.mneeEligibleCount +=
                static_cast<uint64_t>(stats->mneeEligibleCount);
            m_pbrMetricsSnapshot.mneeEnvAttemptCount +=
                static_cast<uint64_t>(stats->mneeEnvAttemptCount);
            m_pbrMetricsSnapshot.mneeEnvAddedCount +=
                static_cast<uint64_t>(stats->mneeEnvAddedCount);
            m_pbrMetricsSnapshot.wavefrontShadowOriginRetraceCount +=
                static_cast<uint64_t>(stats->wavefrontShadowOriginRetraceCount);
            m_pbrMetricsSnapshot.shadowOriginAttemptsUsedUpCount +=
                static_cast<uint64_t>(stats->shadowOriginAttemptsUsedUpCount);
            m_pbrMetricsSnapshot.shadowAlphaSkipsUsedUpCount +=
                static_cast<uint64_t>(stats->shadowAlphaSkipsUsedUpCount);
            m_pbrMetricsSnapshot.mneeRectAddedCount +=
                static_cast<uint64_t>(stats->mneeRectAddedCount);
            m_pbrMetricsSnapshot.mneeContributionCount +=
                static_cast<uint64_t>(stats->mneeContributionCount);
            m_pbrMetricsSnapshot.restirDiRegirCandidateCount +=
                static_cast<uint64_t>(stats->restirDiRegirCandidateCount);
            m_pbrMetricsSnapshot.restirDiRegirAcceptedCount +=
                static_cast<uint64_t>(stats->restirDiRegirAcceptedCount);
            m_pbrMetricsSnapshot.restirDiRegirFallbackCount +=
                static_cast<uint64_t>(stats->restirDiRegirFallbackCount);
            m_pbrMetricsSnapshot.restirGiCandidateCount +=
                static_cast<uint64_t>(stats->restirGiCandidateCount);
            m_pbrMetricsSnapshot.restirGiReservoirUpdateCount +=
                static_cast<uint64_t>(stats->restirGiReservoirUpdateCount);
            m_pbrMetricsSnapshot.restirGiAcceptCount +=
                static_cast<uint64_t>(stats->restirGiAcceptCount);
            m_pbrMetricsSnapshot.restirGiRejectCount +=
                static_cast<uint64_t>(stats->restirGiRejectCount);
            m_pbrMetricsSnapshot.restirGiFallbackCount +=
                static_cast<uint64_t>(stats->restirGiFallbackCount);
            m_pbrMetricsSnapshot.pathGuidingCandidateCount +=
                static_cast<uint64_t>(stats->pathGuidingCandidateCount);
            m_pbrMetricsSnapshot.pathGuidingUsedCount +=
                static_cast<uint64_t>(stats->pathGuidingUsedCount);
            m_pbrMetricsSnapshot.pathGuidingFallbackCount +=
                static_cast<uint64_t>(stats->pathGuidingFallbackCount);
            m_pbrMetricsSnapshot.pathGuidingInvalidCount +=
                static_cast<uint64_t>(stats->pathGuidingInvalidCount);
            m_pbrMetricsSnapshot.restirPtCandidateCount +=
                static_cast<uint64_t>(stats->restirPtCandidateCount);
            m_pbrMetricsSnapshot.restirPtReservoirUpdateCount +=
                static_cast<uint64_t>(stats->restirPtReservoirUpdateCount);
            m_pbrMetricsSnapshot.restirPtRejectedInvalidCount +=
                static_cast<uint64_t>(stats->restirPtRejectedInvalidCount);
            m_pbrMetricsSnapshot.restirPtRejectedUnsupportedCount +=
                static_cast<uint64_t>(stats->restirPtRejectedUnsupportedCount);
            m_pbrMetricsSnapshot.restirPtDebugRecordCount +=
                static_cast<uint64_t>(stats->restirPtDebugRecordCount);
            m_pbrMetricsSnapshot.restirPtReuseCandidateCount +=
                static_cast<uint64_t>(stats->restirPtReuseCandidateCount);
            m_pbrMetricsSnapshot.restirPtReuseAppliedCount +=
                static_cast<uint64_t>(stats->restirPtReuseAppliedCount);
            m_pbrMetricsSnapshot.restirPtReuseRejectedInvalidCount +=
                static_cast<uint64_t>(stats->restirPtReuseRejectedInvalidCount);
            m_pbrMetricsSnapshot.restirPtReuseFallbackCount +=
                static_cast<uint64_t>(stats->restirPtReuseFallbackCount);
            m_pbrMetricsSnapshot.restirPtEnhancedCandidateCount +=
                static_cast<uint64_t>(stats->restirPtEnhancedCandidateCount);
            m_pbrMetricsSnapshot.restirPtEnhancedInitialSelectedCount +=
                static_cast<uint64_t>(stats->restirPtEnhancedInitialSelectedCount);
            m_pbrMetricsSnapshot.restirPtEnhancedTemporalAcceptedCount +=
                static_cast<uint64_t>(stats->restirPtEnhancedTemporalAcceptedCount);
            m_pbrMetricsSnapshot.restirPtEnhancedTemporalRejectedCount +=
                static_cast<uint64_t>(stats->restirPtEnhancedTemporalRejectedCount);
            m_pbrMetricsSnapshot.restirPtEnhancedSpatialAcceptedCount +=
                static_cast<uint64_t>(stats->restirPtEnhancedSpatialAcceptedCount);
            m_pbrMetricsSnapshot.restirPtEnhancedSpatialRejectedCount +=
                static_cast<uint64_t>(stats->restirPtEnhancedSpatialRejectedCount);
            m_pbrMetricsSnapshot.restirPtEnhancedInvalidShiftGeometryCount +=
                static_cast<uint64_t>(stats->restirPtEnhancedInvalidShiftGeometryCount);
            m_pbrMetricsSnapshot.restirPtEnhancedInvalidShiftMaterialCount +=
                static_cast<uint64_t>(stats->restirPtEnhancedInvalidShiftMaterialCount);
            m_pbrMetricsSnapshot.restirPtEnhancedInvalidShiftPdfCount +=
                static_cast<uint64_t>(stats->restirPtEnhancedInvalidShiftPdfCount);
            m_pbrMetricsSnapshot.restirPtEnhancedInvalidShiftVisibilityCount +=
                static_cast<uint64_t>(stats->restirPtEnhancedInvalidShiftVisibilityCount);
            m_pbrMetricsSnapshot.restirPtEnhancedInvalidShiftInvertibilityCount +=
                static_cast<uint64_t>(stats->restirPtEnhancedInvalidShiftInvertibilityCount);
            m_pbrMetricsSnapshot.restirPtEnhancedInvalidShiftUnsupportedCount +=
                static_cast<uint64_t>(stats->restirPtEnhancedInvalidShiftUnsupportedCount);
            m_pbrMetricsSnapshot.restirPtEnhancedDuplicateScoreSum +=
                static_cast<uint64_t>(stats->restirPtEnhancedDuplicateScoreSum);
            m_pbrMetricsSnapshot.restirPtEnhancedBiasedCCapApplicationCount +=
                static_cast<uint64_t>(stats->restirPtEnhancedBiasedCCapApplicationCount);
            m_pbrMetricsSnapshot.restirPtEnhancedVectorWeightUseCount +=
                static_cast<uint64_t>(stats->restirPtEnhancedVectorWeightUseCount);
            m_pbrMetricsSnapshot.restirPtEnhancedReplayCompactionInputCount +=
                static_cast<uint64_t>(stats->restirPtEnhancedReplayCompactionInputCount);
            m_pbrMetricsSnapshot.restirPtEnhancedReplayCompactionOutputCount +=
                static_cast<uint64_t>(stats->restirPtEnhancedReplayCompactionOutputCount);
            m_pbrMetricsSnapshot.restirPtEnhancedFallbackCount +=
                static_cast<uint64_t>(stats->restirPtEnhancedFallbackCount);
            m_pbrMetricsSnapshot.restirPtEnhancedCanonicalSampleCount +=
                static_cast<uint64_t>(stats->restirPtEnhancedCanonicalSampleCount);
            for (uint32_t i = 0u; i < PathTracerShaderTypes::kRestirPathReservoirDepthCount; ++i) {
                m_pbrMetricsSnapshot.restirPtEnhancedPathLengthHistogram[i] +=
                    static_cast<uint64_t>(stats->restirPtEnhancedPathLengthHistogram[i]);
                m_pbrMetricsSnapshot.restirPtEnhancedReconnectionDepthHistogram[i] +=
                    static_cast<uint64_t>(stats->restirPtEnhancedReconnectionDepthHistogram[i]);
            }
            m_pbrMetricsSnapshot.radianceCacheQueryCount +=
                static_cast<uint64_t>(stats->radianceCacheQueryCount);
            m_pbrMetricsSnapshot.radianceCacheHitCount +=
                static_cast<uint64_t>(stats->radianceCacheHitCount);
            m_pbrMetricsSnapshot.radianceCacheMissCount +=
                static_cast<uint64_t>(stats->radianceCacheMissCount);
            m_pbrMetricsSnapshot.radianceCacheTrainCount +=
                static_cast<uint64_t>(stats->radianceCacheTrainCount);
            m_pbrMetricsSnapshot.radianceCacheFallbackCount +=
                static_cast<uint64_t>(stats->radianceCacheFallbackCount);
            m_pbrMetricsSnapshot.radianceCacheInvalidCount +=
                static_cast<uint64_t>(stats->radianceCacheInvalidCount);
            static_assert(PathTracerShaderTypes::kRadianceCacheStatCount ==
                              PathTracer::RadianceCacheTraining::kStatCount,
                          "radiance cache stat layout mismatch");
            for (uint32_t i = 0u; i < PathTracer::RadianceCacheTraining::kStatCount; ++i) {
                m_pbrMetricsSnapshot.radianceCacheStats[i] =
                    (static_cast<uint64_t>(stats->radianceCacheStats[i].hi) << 32u) |
                    static_cast<uint64_t>(stats->radianceCacheStats[i].lo);
            }
            m_pbrMetricsSnapshot.causticEyeVertexCount +=
                static_cast<uint64_t>(stats->causticEyeVertexCount);
            m_pbrMetricsSnapshot.causticLightVertexCount +=
                static_cast<uint64_t>(stats->causticLightVertexCount);
            m_pbrMetricsSnapshot.causticConnectionCandidateCount +=
                static_cast<uint64_t>(stats->causticConnectionCandidateCount);
            m_pbrMetricsSnapshot.causticDeltaChainCount +=
                static_cast<uint64_t>(stats->causticDeltaChainCount);
            m_pbrMetricsSnapshot.causticDebugClassificationCount +=
                static_cast<uint64_t>(stats->causticDebugClassificationCount);
            m_pbrMetricsSnapshot.volumeTransmittanceQueryCount +=
                static_cast<uint64_t>(stats->volumeTransmittanceQueryCount);
            m_pbrMetricsSnapshot.volumeScatterEventCount +=
                static_cast<uint64_t>(stats->volumeScatterEventCount);
            m_pbrMetricsSnapshot.volumeNeeRayCount +=
                static_cast<uint64_t>(stats->volumeNeeRayCount);
            m_pbrMetricsSnapshot.volumePhaseSampleCount +=
                static_cast<uint64_t>(stats->volumePhaseSampleCount);
            m_pbrMetricsSnapshot.volumeMediumBoundaryEventCount +=
                static_cast<uint64_t>(stats->volumeMediumBoundaryEventCount);
            m_pbrMetricsSnapshot.volumeFallbackCount +=
                static_cast<uint64_t>(stats->volumeFallbackCount);
            m_pbrMetricsSnapshot.spectralWavelengthSampleCount +=
                static_cast<uint64_t>(stats->spectralWavelengthSampleCount);
            m_pbrMetricsSnapshot.spectralMaterialLookupCount +=
                static_cast<uint64_t>(stats->spectralMaterialLookupCount);
            m_pbrMetricsSnapshot.spectralDispersionEventCount +=
                static_cast<uint64_t>(stats->spectralDispersionEventCount);
            m_pbrMetricsSnapshot.spectralFallbackCount +=
                static_cast<uint64_t>(stats->spectralFallbackCount);
            m_pbrMetricsSnapshot.spectralCollapseCount +=
                static_cast<uint64_t>(stats->spectralCollapseCount);
            m_pbrMetricsSnapshot.spectralWavelengthChannelSampleCount +=
                static_cast<uint64_t>(stats->spectralWavelengthChannelSampleCount);
            m_pbrMetricsSnapshot.alphaHoleLimitCount +=
                static_cast<uint64_t>(stats->alphaHoleLimitCount);
            // A hole past the per-trace limit uses a depth, a bias. Log it once per accumulation, as the [SSS]
            // line, so the window does not hide it (headless prints its own [AlphaHole] line with the total).
            if (!m_alphaHoleLimitLogged && m_pbrMetricsSnapshot.alphaHoleLimitCount > 0u) {
                m_alphaHoleLimitLogged = true;
                NSLog(@"[AlphaHole] holes past the limit of 64 per trace (each used a depth, a bias): %llu in the "
                      @"first %u samples of this render",
                      static_cast<unsigned long long>(m_pbrMetricsSnapshot.alphaHoleLimitCount),
                      finalSampleCount);
            }
            m_pbrMetricsSnapshot.maxThroughputByBounce.clear();
            m_performanceStats.hardwareLastResultType = stats->hardwareLastResultType;
            m_performanceStats.hardwareLastInstanceId = stats->hardwareLastInstanceId;
            m_performanceStats.hardwareLastPrimitiveId = stats->hardwareLastPrimitiveId;
            float lastDistance = 0.0f;
            static_assert(sizeof(uint32_t) == sizeof(float), "uint32_t must match float");
            std::memcpy(&lastDistance, &stats->hardwareLastDistanceBits, sizeof(float));
            m_performanceStats.hardwareLastDistance = lastDistance;
            if (hardwareRays > 0.0) {
                m_performanceStats.hardwareRayPctHit = (hardwareHits / hardwareRays) * 100.0;
                m_performanceStats.hardwareRayPctMiss = (hardwareMisses / hardwareRays) * 100.0;
            } else {
                m_performanceStats.hardwareRayPctHit = 0.0;
                m_performanceStats.hardwareRayPctMiss = 0.0;
            }
            m_performanceStats.wavefrontQueueBytesActive =
                m_renderLoop.wavefrontQueueBytesActive();
            m_performanceStats.wavefrontQueueBytesNext =
                m_renderLoop.wavefrontQueueBytesNext();
            m_performanceStats.wavefrontQueueBytesHit =
                m_renderLoop.wavefrontQueueBytesHit();
            m_performanceStats.wavefrontQueueBytesShadow =
                m_renderLoop.wavefrontQueueBytesShadow();
            m_performanceStats.wavefrontQueueBytesPathState =
                m_renderLoop.wavefrontQueueBytesPathState();
            m_performanceStats.wavefrontQueueBytesTotal =
                m_renderLoop.wavefrontQueueBytesTotal();
            m_performanceStats.wavefrontBudgetBytes =
                m_renderLoop.wavefrontBudgetBytes();
            m_performanceStats.wavefrontBudgetUsagePercent =
                (m_performanceStats.wavefrontBudgetBytes > 0u)
                    ? (static_cast<double>(m_performanceStats.wavefrontQueueBytesTotal) /
                       static_cast<double>(m_performanceStats.wavefrontBudgetBytes)) * 100.0
                    : 0.0;
            if (stats->hardwareRayCount > 0 && stats->hardwareHitCount == 0) {
                NSLog(@"Warning: Hardware RT rays=%u resultNone=%u rejected=%u unavailable=%u type=%u dist=%f inst=%u prim=%u",
                      stats->hardwareRayCount,
                      stats->hardwareResultNoneCount,
                      stats->hardwareRejectedCount,
                      stats->hardwareUnavailableCount,
                      stats->hardwareLastResultType,
                      lastDistance,
                      stats->hardwareLastInstanceId,
                      stats->hardwareLastPrimitiveId);
            } else if (stats->hardwareHitCount > 0) {
                static bool loggedHardwareSuccess = false;
                if (!loggedHardwareSuccess) {
                    loggedHardwareSuccess = true;
                    NSLog(@"Hardware RT active: rays=%u hits=%u misses=%u none=%u",
                          stats->hardwareRayCount,
                          stats->hardwareHitCount,
                          stats->hardwareMissCount,
                          stats->hardwareResultNoneCount);
#if PT_MNEE_OCCLUSION_PARITY
                    static bool loggedMneeParity = false;
                    if (!loggedMneeParity) {
                        loggedMneeParity = true;
                        NSLog(@"MNEE HW/SW visibility: env(hw=%u sw=%u mismatch=%u) rect(hw=%u sw=%u mismatch=%u)",
                              stats->mneeEnvHwOccludedCount,
                              stats->mneeEnvSwOccludedCount,
                              stats->mneeEnvHwSwMismatchCount,
                              stats->mneeRectHwOccludedCount,
                              stats->mneeRectSwOccludedCount,
                              stats->mneeRectHwSwMismatchCount);
                        NSLog(@"MNEE HW/SW hit parity: hitMiss=%u normal=%u id=%u tdiff=%u",
                              stats->mneeHitHwSwHitMissCount,
                              stats->mneeHitHwSwNormalMismatchCount,
                              stats->mneeHitHwSwIdMismatchCount,
                              stats->mneeHitHwSwTDiffCount);
                    }
#endif
                }
            }
            if (m_verboseTiming && !m_mneeAccountingLogged) {
                m_mneeAccountingLogged = true;
                constexpr double kMneeLumaScale = 1024.0;
                const uint64_t lumaFixed =
                    (static_cast<uint64_t>(stats->mneeContributionLumaSumHi) << 32) |
                    static_cast<uint64_t>(stats->mneeContributionLumaSumLo);
                const double lumaSum = static_cast<double>(lumaFixed) / kMneeLumaScale;
                const double lumaAvg = (stats->mneeContributionCount > 0)
                                           ? (lumaSum / static_cast<double>(stats->mneeContributionCount))
                                           : 0.0;
                NSLog(@"MNEE accounting: eligible=%u env(attempt=%u added=%u) rect(attempt=%u added=%u) contrib(count=%u lumaSum=%.6f avg=%.6f)",
                      stats->mneeEligibleCount,
                      stats->mneeEnvAttemptCount,
                      stats->mneeEnvAddedCount,
                      stats->mneeRectAttemptCount,
                      stats->mneeRectAddedCount,
                      stats->mneeContributionCount,
                      lumaSum,
                      lumaAvg);
                NSLog(@"Spec-NEE accounting: env(added=%u) rect(added=%u) occlusionHits=%u",
                      stats->specNeeEnvAddedCount,
                      stats->specNeeRectAddedCount,
                      stats->specularNeeOcclusionHitCount);
            }
        } else {
            m_performanceStats.avgNodesVisited = 0.0;
            m_performanceStats.avgLeafPrimTests = 0.0;
            m_performanceStats.shadowRayEarlyExitPct = 0.0;
            m_performanceStats.bothChildrenVisitedPct = 0.0;
            m_performanceStats.hardwareRayCount = 0;
            m_performanceStats.hardwareHitCount = 0;
            m_performanceStats.hardwareMissCount = 0;
            m_performanceStats.hardwareResultNoneCount = 0;
            m_performanceStats.hardwareRejectedCount = 0;
            m_performanceStats.hardwareUnavailableCount = 0;
            m_performanceStats.specularNeeOcclusionHitCount = 0;
            m_performanceStats.specNeeEnvAddedCount = 0;
            m_performanceStats.specNeeRectAddedCount = 0;
            m_performanceStats.mneeEnvHwOccludedCount = 0;
            m_performanceStats.mneeEnvSwOccludedCount = 0;
            m_performanceStats.mneeEnvHwSwMismatchCount = 0;
            m_performanceStats.mneeRectHwOccludedCount = 0;
            m_performanceStats.mneeRectSwOccludedCount = 0;
            m_performanceStats.mneeRectHwSwMismatchCount = 0;
            m_performanceStats.mneeHitHwSwHitMissCount = 0;
            m_performanceStats.mneeHitHwSwNormalMismatchCount = 0;
            m_performanceStats.mneeHitHwSwIdMismatchCount = 0;
            m_performanceStats.mneeHitHwSwTDiffCount = 0;
            m_performanceStats.mneeChainHwSwHitMissCount = 0;
            m_performanceStats.mneeChainHwSwNormalMismatchCount = 0;
            m_performanceStats.mneeChainHwSwIdMismatchCount = 0;
            m_performanceStats.mneeChainHwSwTDiffCount = 0;
            m_performanceStats.mneeEligibleCount = 0;
            m_performanceStats.mneeEnvAttemptCount = 0;
            m_performanceStats.mneeEnvAddedCount = 0;
            m_performanceStats.mneeRectAttemptCount = 0;
            m_performanceStats.mneeRectAddedCount = 0;
            m_performanceStats.mneeContributionCount = 0;
            m_performanceStats.mneeContributionLumaSumFixed = 0;
            std::fill(std::begin(m_performanceStats.hardwareMissDistanceBins),
                      std::end(m_performanceStats.hardwareMissDistanceBins),
                      0ull);
            std::fill(std::begin(m_performanceStats.hardwareExcludeRetryHistogram),
                      std::end(m_performanceStats.hardwareExcludeRetryHistogram),
                      0ull);
            m_performanceStats.hardwareBandRejectionCount = 0;
            m_performanceStats.hardwareBandBudgetSpentCount = 0;
            m_performanceStats.hardwareBandSegmentClampCount = 0;
            m_performanceStats.hardwareMissLastDistance = 0.0f;
            m_performanceStats.hardwareMissLastInstanceId = 0;
            m_performanceStats.hardwareMissLastPrimitiveId = 0;
            m_performanceStats.hardwareFallbackHitCount = 0;
            m_performanceStats.hardwareFirstHitFallbackCount = 0;
            m_pbrMetricsSnapshot = PbrMetricsSnapshot{};
            m_alphaHoleLimitLogged = false;
            m_performanceStats.hardwareLastResultType = 0;
            m_performanceStats.hardwareLastInstanceId = 0;
            m_performanceStats.hardwareLastPrimitiveId = 0;
            m_performanceStats.hardwareLastDistance = 0.0f;
            m_performanceStats.hardwareRayPctHit = 0.0;
            m_performanceStats.hardwareRayPctMiss = 0.0;
        }
    } else {
        m_performanceStats.avgNodesVisited = 0.0;
        m_performanceStats.avgLeafPrimTests = 0.0;
        m_performanceStats.shadowRayEarlyExitPct = 0.0;
        m_performanceStats.bothChildrenVisitedPct = 0.0;
        m_performanceStats.hardwareRayCount = 0;
        m_performanceStats.hardwareHitCount = 0;
        m_performanceStats.hardwareMissCount = 0;
        m_performanceStats.hardwareResultNoneCount = 0;
        m_performanceStats.hardwareRejectedCount = 0;
        m_performanceStats.hardwareUnavailableCount = 0;
        m_performanceStats.specularNeeOcclusionHitCount = 0;
        m_performanceStats.specNeeEnvAddedCount = 0;
        m_performanceStats.specNeeRectAddedCount = 0;
        m_performanceStats.mneeEnvHwOccludedCount = 0;
        m_performanceStats.mneeEnvSwOccludedCount = 0;
        m_performanceStats.mneeEnvHwSwMismatchCount = 0;
        m_performanceStats.mneeRectHwOccludedCount = 0;
        m_performanceStats.mneeRectSwOccludedCount = 0;
        m_performanceStats.mneeRectHwSwMismatchCount = 0;
        m_performanceStats.mneeHitHwSwHitMissCount = 0;
        m_performanceStats.mneeHitHwSwNormalMismatchCount = 0;
        m_performanceStats.mneeHitHwSwIdMismatchCount = 0;
        m_performanceStats.mneeHitHwSwTDiffCount = 0;
        m_performanceStats.mneeChainHwSwHitMissCount = 0;
        m_performanceStats.mneeChainHwSwNormalMismatchCount = 0;
        m_performanceStats.mneeChainHwSwIdMismatchCount = 0;
        m_performanceStats.mneeChainHwSwTDiffCount = 0;
        m_performanceStats.mneeEligibleCount = 0;
        m_performanceStats.mneeEnvAttemptCount = 0;
        m_performanceStats.mneeEnvAddedCount = 0;
        m_performanceStats.mneeRectAttemptCount = 0;
        m_performanceStats.mneeRectAddedCount = 0;
        m_performanceStats.mneeContributionCount = 0;
        m_performanceStats.mneeContributionLumaSumFixed = 0;
        std::fill(std::begin(m_performanceStats.hardwareMissDistanceBins),
                  std::end(m_performanceStats.hardwareMissDistanceBins),
                  0ull);
        std::fill(std::begin(m_performanceStats.hardwareExcludeRetryHistogram),
                  std::end(m_performanceStats.hardwareExcludeRetryHistogram),
                  0ull);
        m_performanceStats.hardwareBandRejectionCount = 0;
        m_performanceStats.hardwareBandBudgetSpentCount = 0;
        m_performanceStats.hardwareBandSegmentClampCount = 0;
        m_performanceStats.hardwareMissLastDistance = 0.0f;
        m_performanceStats.hardwareMissLastInstanceId = 0;
        m_performanceStats.hardwareMissLastPrimitiveId = 0;
        m_performanceStats.hardwareFallbackHitCount = 0;
        m_performanceStats.hardwareFirstHitFallbackCount = 0;
        m_pbrMetricsSnapshot = PbrMetricsSnapshot{};
        m_performanceStats.hardwareLastResultType = 0;
        m_performanceStats.hardwareLastInstanceId = 0;
        m_performanceStats.hardwareLastPrimitiveId = 0;
        m_performanceStats.hardwareLastDistance = 0.0f;
        m_performanceStats.hardwareRayPctHit = 0.0;
        m_performanceStats.hardwareRayPctMiss = 0.0;
    }

    uint32_t debugEntryCount = 0;
    uint32_t debugMaxEntries = 0;
    uint32_t parityEntryCount = 0;
    uint32_t parityMaxEntries = 0;
    if (debugBuffer) {
#if PT_DEBUG_TOOLS
        const auto* debugData =
            reinterpret_cast<const PathtraceDebugBuffer*>([debugBuffer contents]);
        if (debugData) {
            debugMaxEntries = debugData->maxEntries;
            uint32_t recorded = debugData->writeIndex;
            debugEntryCount = std::min(recorded, debugMaxEntries);
            if (debugEntryCount > 0 && m_settings.enablePathDebug &&
                debugEntryCount != m_lastDebugLogCount) {
                const uint32_t entriesToLog = std::min(debugEntryCount, 32u);
                for (uint32_t i = 0; i < entriesToLog; ++i) {
                    const auto& entry = debugData->entries[i];
                    const char* integratorLabel = (entry.integrator == 0u) ? "SWRT" : "HWRT";
                    const char* eventLabel = "scatter";
                    switch (entry.eventKind) {
                        case 1u: eventLabel = "background"; break;
                        case 2u: eventLabel = "emitter"; break;
                        case 3u: eventLabel = "rectNee"; break;
                        case 4u: eventLabel = "envNee"; break;
                        case 5u: eventLabel = "specEnvNee"; break;
                        case 6u: eventLabel = "specRectNee"; break;
                        case 7u: eventLabel = "throughput"; break;
                        case 8u: eventLabel = "rectSample"; break;
                        case 9u: eventLabel = "rectEval"; break;
                        case 10u: eventLabel = "rectShadow"; break;
                        case 11u: eventLabel = "ray"; break;
                        case 12u: eventLabel = "shadingNormal"; break;
                        case 13u: eventLabel = "tbnBasis0"; break;
                        case 14u: eventLabel = "tbnBasis1"; break;
                        case 15u: eventLabel = "tbnBasis2"; break;
                        case 16u: eventLabel = "tbnBasis3"; break;
                        case 17u: eventLabel = "tbnBasis4"; break;
                        case 18u: eventLabel = "bsdfState"; break;
                        case 19u: eventLabel = "bsdfRng"; break;
                        case 20u: eventLabel = "bsdfMaterial0"; break;
                        case 21u: eventLabel = "bsdfMaterial1"; break;
                        case 22u: eventLabel = "bsdfMaterial2"; break;
                        case 23u: eventLabel = "bsdfGradients"; break;
                        default: break;
                    }
                    if (entry.eventKind >= 13u && entry.eventKind <= 16u) {
                        switch (entry.eventKind) {
                            case 13u:
                                NSLog(@"[PathDebug] %s sample=%u depth=%u kind=tbnBasis0 mat=%u "
                                      "uv=(%.6f %.6f) tangent_w=%.6f "
                                      "vtx_normal_raw=(%.4f %.4f %.4f) "
                                      "vtx_normal=(%.4f %.4f %.4f)",
                                      integratorLabel,
                                      entry.sampleIndex,
                                      entry.depth,
                                      entry.materialIndex,
                                      entry.scalars.x,
                                      entry.scalars.y,
                                      entry.scalars.z,
                                      entry.throughput.x,
                                      entry.throughput.y,
                                      entry.throughput.z,
                                      entry.aux.x,
                                      entry.aux.y,
                                      entry.aux.z);
                                break;
                            case 14u:
                                NSLog(@"[PathDebug] %s sample=%u depth=%u kind=tbnBasis1 mat=%u "
                                      "tangent_raw=(%.4f %.4f %.4f) "
                                      "tangent=(%.4f %.4f %.4f) "
                                      "bitangent=(%.4f %.4f %.4f)",
                                      integratorLabel,
                                      entry.sampleIndex,
                                      entry.depth,
                                      entry.materialIndex,
                                      entry.throughput.x,
                                      entry.throughput.y,
                                      entry.throughput.z,
                                      entry.scalars.x,
                                      entry.scalars.y,
                                      entry.scalars.z,
                                      entry.aux.x,
                                      entry.aux.y,
                                      entry.aux.z);
                                break;
                            case 15u:
                                NSLog(@"[PathDebug] %s sample=%u depth=%u kind=tbnBasis2 mat=%u "
                                      "texel_raw=(%.4f %.4f %.4f) "
                                      "texel_decoded=(%.4f %.4f %.4f) "
                                      "sn_tangent_space=(%.4f %.4f %.4f)",
                                      integratorLabel,
                                      entry.sampleIndex,
                                      entry.depth,
                                      entry.materialIndex,
                                      entry.throughput.x,
                                      entry.throughput.y,
                                      entry.throughput.z,
                                      entry.scalars.x,
                                      entry.scalars.y,
                                      entry.scalars.z,
                                      entry.aux.x,
                                      entry.aux.y,
                                      entry.aux.z);
                                break;
                            case 16u:
                                NSLog(@"[PathDebug] %s sample=%u depth=%u kind=tbnBasis3 mat=%u "
                                      "sn_world=(%.4f %.4f %.4f)",
                                      integratorLabel,
                                      entry.sampleIndex,
                                      entry.depth,
                                      entry.materialIndex,
                                      entry.aux.x,
                                      entry.aux.y,
                                      entry.aux.z);
                                break;
                            default:
                                break;
                        }
                        continue;
                    }
                    if (entry.eventKind == 17u) {
                        NSLog(@"[PathDebug] %s sample=%u depth=%u kind=tbnBasis4 mat=%u "
                              "bary=(%.6f %.6f %.6f) tri=(%.0f %.0f %.0f)",
                              integratorLabel,
                              entry.sampleIndex,
                              entry.depth,
                              entry.materialIndex,
                              entry.throughput.x,
                              entry.throughput.y,
                              entry.throughput.z,
                              entry.aux.x,
                              entry.aux.y,
                              entry.aux.z);
                        continue;
                    }
                    if (entry.eventKind == 18u) {
                        NSLog(@"[PathDebug] %s sample=%u depth=%u kind=bsdfState mat=%u "
                              "incident=(%.8f %.8f %.8f) "
                              "pdf=%.8f dirPdf=%.8f lobe=%.0f isDelta=%.0f "
                              "outgoing=(%.8f %.8f %.8f)",
                              integratorLabel,
                              entry.sampleIndex,
                              entry.depth,
                              entry.materialIndex,
                              entry.throughput.x,
                              entry.throughput.y,
                              entry.throughput.z,
                              entry.scalars.x,
                              entry.scalars.y,
                              entry.scalars.z,
                              entry.scalars.w,
                              entry.aux.x,
                              entry.aux.y,
                              entry.aux.z);
                        continue;
                    }
                    if (entry.eventKind == 19u) {
                        const uint32_t stateIn = std::bit_cast<uint32_t>(entry.scalars.x);
                        const uint32_t stateOut = std::bit_cast<uint32_t>(entry.scalars.y);
                        NSLog(@"[PathDebug] %s sample=%u depth=%u kind=bsdfRng mat=%u "
                              "rngIn=0x%08x rngOut=0x%08x type=%.0f usedRandomWalk=%.0f "
                              "shadingNormal=(%.8f %.8f %.8f) wo=(%.8f %.8f %.8f)",
                              integratorLabel,
                              entry.sampleIndex,
                              entry.depth,
                              entry.materialIndex,
                              stateIn,
                              stateOut,
                              entry.scalars.z,
                              entry.scalars.w,
                              entry.throughput.x,
                              entry.throughput.y,
                              entry.throughput.z,
                              entry.aux.x,
                              entry.aux.y,
                              entry.aux.z);
                        continue;
                    }
                    if (entry.eventKind == 20u) {
                        NSLog(@"[PathDebug] %s sample=%u depth=%u kind=bsdfMaterial0 mat=%u "
                              "uv=(%.6f %.6f) baseColor=(%.8f %.8f %.8f) "
                              "metallic=%.8f roughness=%.8f normalScale=%.8f transmission=%.8f",
                              integratorLabel,
                              entry.sampleIndex,
                              entry.depth,
                              entry.materialIndex,
                              entry.scalars.x,
                              entry.scalars.y,
                              entry.throughput.x,
                              entry.throughput.y,
                              entry.throughput.z,
                              entry.scalars.z,
                              entry.scalars.w,
                              entry.aux.x,
                              entry.aux.y);
                        continue;
                    }
                    if (entry.eventKind == 21u) {
                        NSLog(@"[PathDebug] %s sample=%u depth=%u kind=bsdfMaterial1 mat=%u "
                              "alpha=%.8f alphaCutoff=%.8f alphaMode=%.8f "
                              "emissive=(%.8f %.8f %.8f) "
                              "packedBaseColorRoughness=(%.8f %.8f %.8f %.8f)",
                              integratorLabel,
                              entry.sampleIndex,
                              entry.depth,
                              entry.materialIndex,
                              entry.scalars.x,
                              entry.scalars.y,
                              entry.scalars.z,
                              entry.throughput.x,
                              entry.throughput.y,
                              entry.throughput.z,
                              entry.aux.x,
                              entry.aux.y,
                              entry.aux.z,
                              entry.scalars.w);
                        continue;
                    }
                    if (entry.eventKind == 22u) {
                        NSLog(@"[PathDebug] %s sample=%u depth=%u kind=bsdfMaterial2 mat=%u "
                              "pbrParams=(%.8f %.8f %.8f %.8f) "
                              "pbrExtras=(%.8f %.8f %.8f %.8f)",
                              integratorLabel,
                              entry.sampleIndex,
                              entry.depth,
                              entry.materialIndex,
                              entry.scalars.x,
                              entry.scalars.y,
                              entry.scalars.z,
                              entry.scalars.w,
                              entry.throughput.x,
                              entry.throughput.y,
                              entry.throughput.z,
                              entry.aux.x);
                        continue;
                    }
                    if (entry.eventKind == 23u) {
                        NSLog(@"[PathDebug] %s sample=%u depth=%u kind=bsdfGradients mat=%u "
                              "hasIgehy=%.0f dUVdx=(%.8f %.8f) dUVdy=(%.8f %.8f) "
                              "uvPerWorld=%.8f normalLod=%.8f",
                              integratorLabel,
                              entry.sampleIndex,
                              entry.depth,
                              entry.materialIndex,
                              entry.scalars.x,
                              entry.throughput.x,
                              entry.throughput.y,
                              entry.throughput.z,
                              entry.scalars.y,
                              entry.scalars.z,
                              entry.scalars.w);
                        continue;
                    }
                    NSLog(@"[PathDebug] %s sample=%u depth=%u kind=%s medium=%u->%u event=%d "
                          "front=%u mat=%u throughput=(%.4f %.4f %.4f) "
                          "scalars=(%.6f %.6f %.6f %.6f) aux=(%.4f %.4f %.4f)",
                          integratorLabel,
                          entry.sampleIndex,
                          entry.depth,
                          eventLabel,
                          entry.mediumDepthBefore,
                          entry.mediumDepthAfter,
                          entry.mediumEvent,
                          entry.frontFace,
                          entry.materialIndex,
                          entry.throughput.x,
                          entry.throughput.y,
                          entry.throughput.z,
                          entry.scalars.x,
                          entry.scalars.y,
                          entry.scalars.z,
                          entry.scalars.w,
                          entry.aux.x,
                          entry.aux.y,
                          entry.aux.z);
                }
                m_lastDebugLogCount = debugEntryCount;
            } else if (debugEntryCount == 0) {
                m_lastDebugLogCount = 0;
            }

            parityMaxEntries = debugData->parityMaxEntries;
            uint32_t parityRecorded = debugData->parityWriteIndex;
            parityEntryCount = std::min(parityRecorded, parityMaxEntries);
            if (parityEntryCount > 0 && m_settings.parityAssertEnabled &&
                parityEntryCount != m_lastParityLogCount) {
                const uint32_t entriesToLog = std::min(parityEntryCount, 8u);
                for (uint32_t i = 0; i < entriesToLog; ++i) {
                    const auto& entry = debugData->parityEntries[i];
                    NSLog(@"[ParityAssert] idx=%u frame=%u pixel=(%u,%u) depth=%u kind=%u reason=0x%02x "
                          "tRange=[%.8f, %.8f] "
                          "hw(hit=%u t=%.8f bary=(%.8f %.8f) mat=%u mesh=%u prim=%u front=%u n=(%.8f %.8f %.8f) sn=(%.8f %.8f %.8f)) "
                          "sw(hit=%u t=%.8f bary=(%.8f %.8f) mat=%u mesh=%u prim=%u front=%u n=(%.8f %.8f %.8f) sn=(%.8f %.8f %.8f))",
                          i,
                          entry.frameIndex,
                          entry.pixelX,
                          entry.pixelY,
                          entry.depth,
                          entry.probeKind,
                          entry.reasonMask,
                          entry.tMin,
                          entry.tMax,
                          entry.hwHit,
                          entry.hwT,
                          entry.hwBarycentric.x,
                          entry.hwBarycentric.y,
                          entry.hwMaterialIndex,
                          entry.hwMeshIndex,
                          entry.hwPrimitiveIndex,
                          entry.hwFrontFace,
                          entry.hwNormal.x,
                          entry.hwNormal.y,
                          entry.hwNormal.z,
                          entry.hwShadingNormal.x,
                          entry.hwShadingNormal.y,
                          entry.hwShadingNormal.z,
                          entry.swHit,
                          entry.swT,
                          entry.swBarycentric.x,
                          entry.swBarycentric.y,
                          entry.swMaterialIndex,
                          entry.swMeshIndex,
                          entry.swPrimitiveIndex,
                          entry.swFrontFace,
                          entry.swNormal.x,
                          entry.swNormal.y,
                          entry.swNormal.z,
                          entry.swShadingNormal.x,
                          entry.swShadingNormal.y,
                          entry.swShadingNormal.z);
                }
                m_lastParityLogCount = parityEntryCount;
            } else if (parityEntryCount == 0) {
                m_lastParityLogCount = 0;
            }
        } else {
            m_lastDebugLogCount = 0;
            m_lastParityLogCount = 0;
        }
#else
        (void)debugBuffer;
        m_lastDebugLogCount = 0;
        m_lastParityLogCount = 0;
#endif
    } else {
        m_lastDebugLogCount = 0;
        m_lastParityLogCount = 0;
    }
    m_performanceStats.debugPathEntryCount = debugEntryCount;
    m_performanceStats.debugPathMaxEntries = debugMaxEntries;
    m_performanceStats.parityEntryCount = parityEntryCount;
    m_performanceStats.parityMaxEntries = parityMaxEntries;
    if (debugBuffer) {
#if PT_DEBUG_TOOLS
        const auto* debugData =
            reinterpret_cast<const PathtraceDebugBuffer*>([debugBuffer contents]);
        if (debugData) {
            m_performanceStats.parityChecksPerformed = debugData->parityChecksPerformed;
            m_performanceStats.parityChecksInMedium = debugData->parityChecksInMedium;
        } else {
            m_performanceStats.parityChecksPerformed = 0;
            m_performanceStats.parityChecksInMedium = 0;
        }
#else
        m_performanceStats.parityChecksPerformed = 0;
        m_performanceStats.parityChecksInMedium = 0;
#endif
    } else {
        m_performanceStats.parityChecksPerformed = 0;
        m_performanceStats.parityChecksInMedium = 0;
    }

    if (parityEntryCount > 0 && debugBuffer) {
#if PT_DEBUG_TOOLS
        const auto* debugData =
            reinterpret_cast<const PathtraceDebugBuffer*>([debugBuffer contents]);
        const auto& entry = debugData->parityEntries[parityEntryCount - 1u];
        m_performanceStats.parityLastReasonMask = entry.reasonMask;
        m_performanceStats.parityLastPixelX = entry.pixelX;
        m_performanceStats.parityLastPixelY = entry.pixelY;
        m_performanceStats.parityLastDepth = entry.depth;
        m_performanceStats.parityLastHwHit = entry.hwHit;
        m_performanceStats.parityLastSwHit = entry.swHit;
        m_performanceStats.parityLastHwFrontFace = entry.hwFrontFace;
        m_performanceStats.parityLastSwFrontFace = entry.swFrontFace;
        m_performanceStats.parityLastHwMaterialIndex = entry.hwMaterialIndex;
        m_performanceStats.parityLastSwMaterialIndex = entry.swMaterialIndex;
        m_performanceStats.parityLastHwMeshIndex = entry.hwMeshIndex;
        m_performanceStats.parityLastSwMeshIndex = entry.swMeshIndex;
        m_performanceStats.parityLastHwPrimitiveIndex = entry.hwPrimitiveIndex;
        m_performanceStats.parityLastSwPrimitiveIndex = entry.swPrimitiveIndex;
        m_performanceStats.parityLastHwT = entry.hwT;
        m_performanceStats.parityLastSwT = entry.swT;
#else
        (void)debugBuffer;
#endif
    } else {
        m_performanceStats.parityLastReasonMask = 0;
        m_performanceStats.parityLastPixelX = 0;
        m_performanceStats.parityLastPixelY = 0;
        m_performanceStats.parityLastDepth = 0;
        m_performanceStats.parityLastHwHit = 0;
        m_performanceStats.parityLastSwHit = 0;
        m_performanceStats.parityLastHwFrontFace = 0;
        m_performanceStats.parityLastSwFrontFace = 0;
        m_performanceStats.parityLastHwMaterialIndex = 0;
        m_performanceStats.parityLastSwMaterialIndex = 0;
        m_performanceStats.parityLastHwMeshIndex = 0;
        m_performanceStats.parityLastSwMeshIndex = 0;
        m_performanceStats.parityLastHwPrimitiveIndex = 0;
        m_performanceStats.parityLastSwPrimitiveIndex = 0;
        m_performanceStats.parityLastHwT = 0.0f;
        m_performanceStats.parityLastSwT = 0.0f;
    }

    const uint32_t previousSampleCount = m_previousSampleCount;
    m_previousSampleCount = finalSampleCount;
    uint32_t completedSamples = 0;
    if (finalSampleCount >= previousSampleCount) {
        completedSamples = finalSampleCount - previousSampleCount;
    } else {
        completedSamples = finalSampleCount;
    }

    if (m_lastFrameTimeMs > 0.0) {
        const double seconds = m_lastFrameTimeMs / 1000.0;
        m_performanceStats.samplesPerMinute =
            (seconds > 0.0 && completedSamples > 0)
                ? (static_cast<double>(completedSamples) / seconds) * 60.0
                : 0.0;
    } else {
        m_performanceStats.samplesPerMinute = 0.0;
    }

    const auto& sceneResources = activeSceneResources();
    m_performanceStats.sampleCount = finalSampleCount;
    m_performanceStats.sphereCount = sceneResources.sphereCount();
    m_performanceStats.triangleCount = sceneResources.triangleCount();

    const auto& provider = sceneResources.intersectionProvider();
    m_performanceStats.bvhNodeCount = provider.software.nodeCount;
    m_performanceStats.bvhPrimitiveCount = provider.software.primitiveCount;
    m_performanceStats.intersectionMode = static_cast<uint32_t>(provider.mode);
    m_performanceStats.hardwareRaytracingAvailable = sceneResources.supportsRaytracing();
    m_performanceStats.hardwareRaytracingActive =
        provider.mode == PathTracerShaderTypes::IntersectionMode::HardwareRayTracing;

    m_performanceStats.renderWidth =
        static_cast<uint32_t>(std::max<CGFloat>(renderSize.width, 0.0f));
    m_performanceStats.renderHeight =
        static_cast<uint32_t>(std::max<CGFloat>(renderSize.height, 0.0f));

    if (m_verboseTiming && !m_firstStatsTimingLogged) {
        double statsMs = (CFAbsoluteTimeGetCurrent() - statsStart) * 1000.0;
        NSLog(@"[Timing] StatsReadbackMs=%.2f", statsMs);
        m_firstStatsTimingLogged = true;
    }

    const CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
    recordInteractiveStatsSample(now);
    logInteractiveStatsIfNeeded(now);
}

const char* MetalRenderer::Impl::executionModeLabel(uint32_t mode) {
    switch (static_cast<PathTracer::RenderSettings::ExecutionMode>(mode)) {
        case PathTracer::RenderSettings::ExecutionMode::Megakernel:
            return "Megakernel";
        case PathTracer::RenderSettings::ExecutionMode::Wavefront:
            return "Wavefront";
    }
    return "Unknown";
}

const char* MetalRenderer::Impl::intersectionModeLabel(uint32_t mode) {
    switch (static_cast<PathTracerShaderTypes::IntersectionMode>(mode)) {
        case PathTracerShaderTypes::IntersectionMode::SoftwareBVH:
            return "Metal-SWRT";
        case PathTracerShaderTypes::IntersectionMode::HardwareRayTracing:
            return "Metal-HWRT";
    }
    return "Metal-Unknown";
}

const char* MetalRenderer::Impl::wavefrontPolicyLabel(uint32_t policy) {
    switch (static_cast<PathTracer::RenderSettings::WavefrontSchedulingPolicy>(policy)) {
        case PathTracer::RenderSettings::WavefrontSchedulingPolicy::Preview:
            return "Preview";
        case PathTracer::RenderSettings::WavefrontSchedulingPolicy::Final:
            return "Final";
        case PathTracer::RenderSettings::WavefrontSchedulingPolicy::Offline:
            return "Offline";
        case PathTracer::RenderSettings::WavefrontSchedulingPolicy::Research:
            return "Research";
    }
    return "Unknown";
}

const char* MetalRenderer::Impl::denoiserStateLabel() const {
    if (m_settings.denoiseEnabled && m_settings.svgfDenoiseEnabled) {
        return "OIDN+SVGF";
    }
    if (m_settings.denoiseEnabled) {
        return "OIDN";
    }
    if (m_settings.svgfDenoiseEnabled) {
        return "SVGF";
    }
    return "off";
}

std::string MetalRenderer::Impl::restirStateLabel() const {
    std::ostringstream out;
    const bool restirDi =
        m_settings.directLightMode == PathTracer::RenderSettings::DirectLightMode::RestirDi ||
        m_settings.directLightMode == PathTracer::RenderSettings::DirectLightMode::RestirDiRegirHybrid;
    out << "di=" << (restirDi ? "on" : "off");
    if (m_settings.directLightMode == PathTracer::RenderSettings::DirectLightMode::RestirDiRegirHybrid) {
        out << "+regir";
    }
    out << ",restir_di_path=" << m_renderLoop.restirDiPathStatus();
    out << ",explicitDIRequested=" << (InteractiveExplicitRestirDiEnabled() ? "on" : "off");
    out << ",gi="
        << (m_settings.restirGiMode == PathTracer::RenderSettings::RestirGiMode::Off ? "off" : "on");
    out << ",pt="
        << (m_settings.restirPtMode == PathTracer::RenderSettings::RestirPtMode::Off ? "off" : "on");
    return out.str();
}

std::string MetalRenderer::Impl::interactiveStatsSegmentKey(
    const std::string& scene,
    const std::string& backend,
    const std::string& execution,
    const std::string& wavefrontPolicy,
    const std::string& restir,
    const std::string& denoiser,
    const std::string& viewportPreset,
    const std::string& viewportMaturity,
    bool viewportPresetOverridden) const {
    std::ostringstream key;
    key << scene
        << "|res=" << m_performanceStats.renderWidth << "x" << m_performanceStats.renderHeight
        << "|scale=" << std::fixed << std::setprecision(3) << m_performanceStats.renderScale
        << "|viewportPreset=" << viewportPreset
        << "|viewportMaturity=" << viewportMaturity
        << "|viewportOverride=" << (viewportPresetOverridden ? "custom" : "no")
        << "|backend=" << backend
        << "|execution=" << execution
        << "|wavefront=" << wavefrontPolicy
        << "|compaction=" << (m_performanceStats.wavefrontCompactionEnabled ? "on" : "off")
        << "|restir=" << restir
        << "|denoiser=" << denoiser
        << "|samplesPerFrame=" << m_performanceStats.activeSamplesPerFrame;
    return key.str();
}

void MetalRenderer::Impl::resetInteractiveStatsWindow(CFAbsoluteTime now) {
    m_interactiveStatsWindowStartTime = now;
    m_lastInteractiveStatsSummaryTime = now;
    m_interactiveStatsWindowStartSample = m_performanceStats.sampleCount;
    m_interactiveStatsWindowSceneId = m_activeSceneId;
    m_interactiveStatsWindowFrameTimes.clear();
    m_interactiveStatsWindowGpuTimes.clear();
    m_interactiveStatsWindowRays = 0;
    m_interactiveStatsWindowRaySeconds = 0.0;
    m_interactiveStatsWindowSamples = 0;
}

// The texture budget line of the panel (O85): the budget's loaded bytes, the budget, and the maps it skipped. Runs on
// the main thread right before buildUI, so it never races syncEnvironmentMap or a scene switch, and the panel always
// shows the scene that is active now (not the scene of the last completed path trace frame).
void MetalRenderer::Impl::refreshTextureBudgetStats() {
    // A load queued behind a cancelled worker counts as loading too: the stage is Idle until the worker posts its
    // completion and the queued load starts (O95).
    m_performanceStats.textureSceneLoading = m_sceneLoadStage == SceneLoadStage::LoadScene ||
                                             m_sceneLoadStage == SceneLoadStage::Activate ||
                                             m_queuedSceneLoad.has_value();
    const auto& sceneResources = activeSceneResources();
    m_performanceStats.textureLoadedBytes = sceneResources.textureBytesLoaded();
    m_performanceStats.textureBudgetBytes = sceneResources.textureLoadPolicy().maxTextureBytes;
    uint64_t budgetSkippedMaps = 0u;
    for (size_t slot = 0; slot < PathTracer::kMaterialTextureSemanticSlots; ++slot) {
        budgetSkippedMaps += sceneResources.textureBudgetSkippedCount(
            static_cast<PathTracer::MaterialTextureSemantic>(slot));
    }
    m_performanceStats.textureBudgetSkippedMaps = budgetSkippedMaps;
    m_performanceStats.textureBudgetSkippedBytes = sceneResources.textureBudgetSkippedBytes();
}

void MetalRenderer::Impl::recordInteractiveStatsSample(CFAbsoluteTime now) {
    if (m_options.headless || !InteractiveStatsEnabled()) {
        return;
    }

    if (m_interactiveStatsSessionStartTime <= 0.0) {
        m_interactiveStatsSessionStartTime = now;
        m_interactiveStatsStartedAt = CurrentLocalTimestampString();
    }
    m_interactiveStatsSessionEndTime = now;

    if (m_interactiveStatsWindowStartTime <= 0.0 ||
        m_interactiveStatsWindowSceneId != m_activeSceneId ||
        m_performanceStats.sampleCount < m_interactiveStatsWindowStartSample) {
        resetInteractiveStatsWindow(now);
    }

    const std::string scene = m_activeSceneId.empty() ? "procedural" : m_activeSceneId;
    const std::string restir = restirStateLabel();
    const std::string backend = intersectionModeLabel(m_performanceStats.intersectionMode);
    const std::string execution = executionModeLabel(m_performanceStats.renderExecutionMode);
    const std::string wavefrontPolicy =
        wavefrontPolicyLabel(m_performanceStats.wavefrontSchedulingPolicy);
    const std::string denoiser = denoiserStateLabel();
    const std::string viewportPreset =
        ViewportQualityPresetName(m_settings.viewportQualityPreset);
    const std::string viewportMaturity =
        ViewportQualityPresetMaturity(m_settings.viewportQualityPreset);
    const std::string segmentKey =
        interactiveStatsSegmentKey(scene,
                                   backend,
                                   execution,
                                   wavefrontPolicy,
                                   restir,
                                   denoiser,
                                   viewportPreset,
                                   viewportMaturity,
                                   m_settings.viewportQualityPresetOverridden);
    const bool rayCountersAvailable = m_performanceStats.tracedRayCount > 0u;
    const bool gpuTimingAvailable = m_performanceStats.gpuTimeMs > 0.0;
    const double pathGpuSeconds = gpuTimingAvailable ? (m_performanceStats.gpuTimeMs / 1000.0) : 0.0;
    const double appSppPerSecond = m_performanceStats.samplesPerMinute / 60.0;
    const double pathSppPerSecond =
        pathGpuSeconds > 0.0
            ? static_cast<double>(std::max<uint32_t>(m_performanceStats.activeSamplesPerFrame, 1u)) /
                  pathGpuSeconds
            : 0.0;
    const double raysPerSecond =
        (rayCountersAvailable && pathGpuSeconds > 0.0)
            ? static_cast<double>(m_performanceStats.tracedRayCount) / pathGpuSeconds
            : 0.0;
    const uint32_t sampleDelta =
        (m_performanceStats.sampleCount >= m_interactiveStatsWindowStartSample)
            ? (m_performanceStats.sampleCount - m_interactiveStatsWindowStartSample)
            : 0u;

    m_interactiveStatsWindowFrameTimes.push_back(m_performanceStats.frameTimeMs);
    if (gpuTimingAvailable) {
        m_interactiveStatsWindowGpuTimes.push_back(m_performanceStats.gpuTimeMs);
    }
    if (rayCountersAvailable && pathGpuSeconds > 0.0) {
        m_interactiveStatsWindowRays += m_performanceStats.tracedRayCount;
        m_interactiveStatsWindowRaySeconds += pathGpuSeconds;
    }
    m_interactiveStatsWindowSamples = sampleDelta;

    auto [it, inserted] = m_interactiveStatsBySegment.try_emplace(segmentKey);
    InteractiveStatsAggregate& aggregate = it->second;
    if (inserted) {
        aggregate.scene = scene;
        m_interactiveStatsSegmentOrder.push_back(segmentKey);
    }
    aggregate.frameCount += 1u;
    aggregate.lastRenderWidth = m_performanceStats.renderWidth;
    aggregate.lastRenderHeight = m_performanceStats.renderHeight;
    aggregate.lastRenderScale = m_performanceStats.renderScale;
    aggregate.lastSamplesPerFrame = m_performanceStats.activeSamplesPerFrame;
    aggregate.lastTriangleCount = m_performanceStats.triangleCount;
    aggregate.lastBackend = backend;
    aggregate.lastExecution = execution;
    aggregate.lastWavefrontPolicy = wavefrontPolicy;
    aggregate.lastWavefrontCompactionEnabled = m_performanceStats.wavefrontCompactionEnabled;
    aggregate.lastRestir = restir;
    aggregate.lastDenoiser = denoiser;
    aggregate.lastViewportPreset = viewportPreset;
    aggregate.lastViewportPresetMaturity = viewportMaturity;
    aggregate.lastViewportPresetOverridden = m_settings.viewportQualityPresetOverridden;
    aggregate.sumAppFrameMs += m_performanceStats.frameTimeMs;
    aggregate.sumCpuEncodeMs += m_performanceStats.cpuEncodeMs;
    aggregate.sumDrawableWaitMs += m_performanceStats.drawableWaitMs;
    aggregate.sumAppSppPerSec += appSppPerSecond;
    aggregate.minAppFrameMs = std::min(aggregate.minAppFrameMs, m_performanceStats.frameTimeMs);
    aggregate.maxAppFrameMs = std::max(aggregate.maxAppFrameMs, m_performanceStats.frameTimeMs);
    aggregate.appFrameTimesMs.push_back(m_performanceStats.frameTimeMs);
    if (aggregate.hasLastSampleCount) {
        if (m_performanceStats.sampleCount >= aggregate.lastSampleCount) {
            aggregate.samplesAccumulated +=
                static_cast<uint64_t>(m_performanceStats.sampleCount - aggregate.lastSampleCount);
        }
    }
    aggregate.lastSampleCount = m_performanceStats.sampleCount;
    aggregate.hasLastSampleCount = true;
    if (gpuTimingAvailable) {
        aggregate.gpuTimedFrameCount += 1u;
        aggregate.sumPathGpuMs += m_performanceStats.gpuTimeMs;
        aggregate.sumPathSppPerSec += pathSppPerSecond;
        aggregate.minPathGpuMs = std::min(aggregate.minPathGpuMs, m_performanceStats.gpuTimeMs);
        aggregate.maxPathGpuMs = std::max(aggregate.maxPathGpuMs, m_performanceStats.gpuTimeMs);
        aggregate.pathGpuTimesMs.push_back(m_performanceStats.gpuTimeMs);
    }
    if (rayCountersAvailable && pathGpuSeconds > 0.0) {
        aggregate.rayTimedFrameCount += 1u;
        aggregate.sumRaysPerSec += raysPerSecond;
        aggregate.sumRaysThisFrame += m_performanceStats.tracedRayCount;
    }
}

void MetalRenderer::Impl::logInteractiveStatsIfNeeded(CFAbsoluteTime now) {
    if (m_options.headless || !InteractiveStatsEnabled()) {
        return;
    }

    const double interval = InteractiveStatsIntervalSeconds();
    if (m_lastInteractiveStatsLogTime > 0.0 &&
        (now - m_lastInteractiveStatsLogTime) < interval) {
        return;
    }

    const double appFps =
        m_performanceStats.frameTimeMs > 0.0 ? 1000.0 / m_performanceStats.frameTimeMs : 0.0;
    const double appSppPerSecond = m_performanceStats.samplesPerMinute / 60.0;
    const bool rayCountersAvailable = m_performanceStats.tracedRayCount > 0u;
    const bool gpuTimingAvailable = m_performanceStats.gpuTimeMs > 0.0;
    const double pathGpuSeconds = gpuTimingAvailable ? (m_performanceStats.gpuTimeMs / 1000.0) : 0.0;
    const double pathSppPerSecond =
        pathGpuSeconds > 0.0
            ? static_cast<double>(std::max<uint32_t>(m_performanceStats.activeSamplesPerFrame, 1u)) /
                  pathGpuSeconds
            : 0.0;
    const double raysPerSecond =
        (rayCountersAvailable && pathGpuSeconds > 0.0)
            ? static_cast<double>(m_performanceStats.tracedRayCount) / pathGpuSeconds
            : 0.0;
    const std::string scene = m_activeSceneId.empty() ? "procedural" : m_activeSceneId;
    const std::string restir = restirStateLabel();
    const std::string viewportPreset =
        ViewportQualityPresetName(m_settings.viewportQualityPreset);
    const std::string viewportMaturity =
        ViewportQualityPresetMaturity(m_settings.viewportQualityPreset);

    std::cout << std::fixed << std::setprecision(3)
              << "[InteractiveStats]"
              << " scene=\"" << scene << "\""
              << " resolution=" << m_performanceStats.renderWidth << "x" << m_performanceStats.renderHeight
              << " scale=" << std::setprecision(2) << m_performanceStats.renderScale
              << " viewportPreset=" << viewportPreset
              << " viewportMaturity=" << viewportMaturity
              << " viewportOverride=" << (m_settings.viewportQualityPresetOverridden ? "custom" : "no")
              << " backend=" << intersectionModeLabel(m_performanceStats.intersectionMode)
              << " execution=" << executionModeLabel(m_performanceStats.renderExecutionMode)
              << " wavefrontPolicy=" << wavefrontPolicyLabel(m_performanceStats.wavefrontSchedulingPolicy)
              << " wavefrontCompaction=" << (m_performanceStats.wavefrontCompactionEnabled ? "on" : "off")
              << " restir=\"" << restir << "\""
              << " appFrameMs=" << std::setprecision(3) << m_performanceStats.frameTimeMs
              << " appFps=" << std::setprecision(1) << appFps
              << " spp=" << m_performanceStats.sampleCount
              << " samplesPerFrame=" << m_performanceStats.activeSamplesPerFrame
              << " appSppPerMin=" << std::setprecision(1) << m_performanceStats.samplesPerMinute
              << " appSppPerSec=" << std::setprecision(1) << appSppPerSecond
              << " pathSppPerSec=";
    if (gpuTimingAvailable) {
        std::cout << std::setprecision(1) << pathSppPerSecond;
    } else {
        std::cout << "unavailable";
    }
    std::cout
              << " triangles=" << m_performanceStats.triangleCount
              << " pathGpuMs=";
    if (gpuTimingAvailable) {
        std::cout << std::setprecision(3) << m_performanceStats.gpuTimeMs;
    } else {
        std::cout << "unavailable";
    }
    std::cout << " cpuEncodeMs=" << std::setprecision(3) << m_performanceStats.cpuEncodeMs
              << " drawableWaitMs=" << m_performanceStats.drawableWaitMs
              << " raysThisFrame=";
    if (rayCountersAvailable) {
        std::cout << m_performanceStats.tracedRayCount
                  << " raysPerSec=" << static_cast<uint64_t>(raysPerSecond + 0.5);
    } else {
        std::cout << "unavailable raysPerSec=unavailable";
    }
    std::cout << " denoiser=" << denoiserStateLabel() << std::endl;

    m_lastInteractiveStatsLogTime = now;

    const double summaryInterval = InteractiveStatsSummaryIntervalSeconds();
    if (summaryInterval <= 0.0 ||
        (now - m_lastInteractiveStatsSummaryTime) < summaryInterval ||
        m_interactiveStatsWindowFrameTimes.empty()) {
        return;
    }

    std::vector<double> sortedFrameTimes = m_interactiveStatsWindowFrameTimes;
    std::sort(sortedFrameTimes.begin(), sortedFrameTimes.end());
    const double meanFrameMs =
        std::accumulate(sortedFrameTimes.begin(), sortedFrameTimes.end(), 0.0) /
        static_cast<double>(sortedFrameTimes.size());
    double meanPathGpuMs = 0.0;
    if (!m_interactiveStatsWindowGpuTimes.empty()) {
        meanPathGpuMs =
            std::accumulate(m_interactiveStatsWindowGpuTimes.begin(),
                            m_interactiveStatsWindowGpuTimes.end(),
                            0.0) /
            static_cast<double>(m_interactiveStatsWindowGpuTimes.size());
    }
    const auto percentile = [&sortedFrameTimes](double p) -> double {
        if (sortedFrameTimes.empty()) {
            return 0.0;
        }
        const double pos = std::clamp(p, 0.0, 1.0) *
                           static_cast<double>(sortedFrameTimes.size() - 1u);
        const size_t index = static_cast<size_t>(std::llround(pos));
        return sortedFrameTimes[std::min(index, sortedFrameTimes.size() - 1u)];
    };
    const double windowSeconds = std::max(now - m_interactiveStatsWindowStartTime, 1.0e-6);
    const double meanRaysPerSecond =
        m_interactiveStatsWindowRaySeconds > 0.0
            ? static_cast<double>(m_interactiveStatsWindowRays) / m_interactiveStatsWindowRaySeconds
            : 0.0;

    std::cout << std::fixed << std::setprecision(3)
              << "[InteractiveStatsSummary]"
              << " scene=\"" << scene << "\""
              << " windowSec=" << windowSeconds
              << " frames=" << sortedFrameTimes.size()
              << " meanAppFrameMs=" << meanFrameMs
              << " medianAppFrameMs=" << percentile(0.5)
              << " p95AppFrameMs=" << percentile(0.95)
              << " meanPathGpuMs=";
    if (!m_interactiveStatsWindowGpuTimes.empty()) {
        std::cout << meanPathGpuMs;
    } else {
        std::cout << "unavailable";
    }
    std::cout << " samplesAccumulated=" << m_interactiveStatsWindowSamples
              << " meanRaysPerSec=";
    if (m_interactiveStatsWindowRays > 0u && m_interactiveStatsWindowRaySeconds > 0.0) {
        std::cout << static_cast<uint64_t>(meanRaysPerSecond + 0.5);
    } else {
        std::cout << "unavailable";
    }
    std::cout << std::endl;

    resetInteractiveStatsWindow(now);
}

void MetalRenderer::Impl::writeInteractiveStatsJson() {
    if (m_options.headless ||
        !InteractiveStatsEnabled() ||
        m_interactiveStatsJsonWritten ||
        m_interactiveStatsBySegment.empty()) {
        return;
    }
    m_interactiveStatsJsonWritten = true;
    m_interactiveStatsEndedAt = CurrentLocalTimestampString();

    const std::string outputPathString = InteractiveStatsJsonPath();
    if (outputPathString.empty()) {
        NSLog(@"[InteractiveStats] JSON path is empty; set PT_INTERACTIVE_STATS_JSON or use default benchmarks path");
        return;
    }

    namespace fs = std::filesystem;
    const fs::path outputPath(outputPathString);
    std::error_code ec;
    if (outputPath.has_parent_path()) {
        fs::create_directories(outputPath.parent_path(), ec);
        if (ec) {
            NSLog(@"[InteractiveStats] failed to create JSON directory '%s': %s",
                  outputPath.parent_path().string().c_str(),
                  ec.message().c_str());
            return;
        }
    }

    std::ofstream out(outputPath);
    if (!out) {
        NSLog(@"[InteractiveStats] failed to open JSON output '%s'", outputPath.string().c_str());
        return;
    }

    auto percentileOf = [](std::vector<double> values, double p) -> double {
        if (values.empty()) {
            return 0.0;
        }
        std::sort(values.begin(), values.end());
        const double pos = std::clamp(p, 0.0, 1.0) * static_cast<double>(values.size() - 1u);
        const size_t index = static_cast<size_t>(std::llround(pos));
        return values[std::min(index, values.size() - 1u)];
    };
    auto finiteOrZero = [](double value) -> double {
        return std::isfinite(value) ? value : 0.0;
    };
    const double sessionSeconds =
        (m_interactiveStatsSessionStartTime > 0.0 && m_interactiveStatsSessionEndTime > 0.0)
            ? std::max(m_interactiveStatsSessionEndTime - m_interactiveStatsSessionStartTime, 0.0)
            : 0.0;
    std::string deviceName;
    if (id<MTLDevice> device = m_context.device()) {
        deviceName = device.name ? std::string([device.name UTF8String]) : std::string();
    }

    std::vector<std::string> arguments;
    for (NSString* arg in [[NSProcessInfo processInfo] arguments]) {
        arguments.emplace_back(arg ? [arg UTF8String] : "");
    }
    const NSDictionary<NSString*, NSString*>* environment =
        [[NSProcessInfo processInfo] environment];
    const std::array<const char*, 6> trackedEnvNames = {
        "PT_INTERACTIVE_STATS",
        "PT_INTERACTIVE_STATS_INTERVAL",
        "PT_INTERACTIVE_STATS_SUMMARY_INTERVAL",
        "PT_INTERACTIVE_STATS_JSON",
        "PT_HWRT_BUILD_POLICY",
        "PT_ENABLE_INTERACTIVE_EXPLICIT_RESTIR_DI",
    };

    std::vector<std::string> sceneOrder;
    std::unordered_map<std::string, std::vector<std::string>> segmentKeysByScene;
    for (const std::string& segmentKey : m_interactiveStatsSegmentOrder) {
        const auto found = m_interactiveStatsBySegment.find(segmentKey);
        if (found == m_interactiveStatsBySegment.end()) {
            continue;
        }
        const std::string& sceneName = found->second.scene;
        auto [sceneIt, inserted] = segmentKeysByScene.try_emplace(sceneName);
        if (inserted) {
            sceneOrder.push_back(sceneName);
        }
        sceneIt->second.push_back(segmentKey);
    }

    out << std::fixed << std::setprecision(6);
    out << "{\n";
    out << "  \"schema\": \"metal-pathtracer.interactiveStats.v2\",\n";
    out << "  \"startedAt\": \"" << JsonEscape(m_interactiveStatsStartedAt) << "\",\n";
    out << "  \"endedAt\": \"" << JsonEscape(m_interactiveStatsEndedAt) << "\",\n";
    out << "  \"sessionSeconds\": " << sessionSeconds << ",\n";
    out << "  \"statsIntervalSeconds\": " << InteractiveStatsIntervalSeconds() << ",\n";
    out << "  \"summaryIntervalSeconds\": " << InteractiveStatsSummaryIntervalSeconds() << ",\n";
    out << "  \"source\": \"interactive-gui\",\n";
    out << "  \"gitCommit\": \"" << JsonEscape(PATH_TRACER_GIT_HASH) << "\",\n";
    out << "  \"deviceName\": \"" << JsonEscape(deviceName) << "\",\n";
    out << "  \"launch\": {\n";
    out << "    \"arguments\": [";
    for (size_t i = 0; i < arguments.size(); ++i) {
        if (i > 0) {
            out << ", ";
        }
        out << "\"" << JsonEscape(arguments[i]) << "\"";
    }
    out << "],\n";
    out << "    \"environment\": {";
    bool firstEnv = true;
    for (const char* envName : trackedEnvNames) {
        NSString* key = [NSString stringWithUTF8String:envName];
        NSString* value = [environment objectForKey:key];
        if (!value) {
            continue;
        }
        if (!firstEnv) {
            out << ", ";
        }
        firstEnv = false;
        out << "\"" << JsonEscape(envName) << "\": "
            << "\"" << JsonEscape([value UTF8String]) << "\"";
    }
    out << "}\n";
    out << "  },\n";
    out << "  \"scenes\": [\n";

    bool firstScene = true;
    for (const std::string& sceneName : sceneOrder) {
        const auto segmentListIt = segmentKeysByScene.find(sceneName);
        if (segmentListIt == segmentKeysByScene.end()) {
            continue;
        }
        if (!firstScene) {
            out << ",\n";
        }
        firstScene = false;
        out << "    {\n";
        out << "      \"scene\": \"" << JsonEscape(sceneName) << "\",\n";
        out << "      \"segments\": [\n";

        bool firstSegment = true;
        for (const std::string& segmentKey : segmentListIt->second) {
            const auto found = m_interactiveStatsBySegment.find(segmentKey);
            if (found == m_interactiveStatsBySegment.end()) {
                continue;
            }
            const InteractiveStatsAggregate& a = found->second;
            if (!firstSegment) {
                out << ",\n";
            }
            firstSegment = false;

            const double frameCount = static_cast<double>(std::max<uint64_t>(a.frameCount, 1u));
            const double gpuFrameCount = static_cast<double>(std::max<uint64_t>(a.gpuTimedFrameCount, 1u));
            const double rayFrameCount = static_cast<double>(std::max<uint64_t>(a.rayTimedFrameCount, 1u));
            const double meanAppFrameMs = a.sumAppFrameMs / frameCount;
            const double meanPathGpuMs =
                a.gpuTimedFrameCount > 0u ? (a.sumPathGpuMs / gpuFrameCount) : 0.0;
            const double meanCpuEncodeMs = a.sumCpuEncodeMs / frameCount;
            const double meanDrawableWaitMs = a.sumDrawableWaitMs / frameCount;
            const double meanAppSppPerSec = a.sumAppSppPerSec / frameCount;
            const double meanPathSppPerSec =
                a.gpuTimedFrameCount > 0u ? (a.sumPathSppPerSec / gpuFrameCount) : 0.0;
            const double meanRaysPerSec =
                a.rayTimedFrameCount > 0u ? (a.sumRaysPerSec / rayFrameCount) : 0.0;
            const double meanRaysThisFrame =
                a.rayTimedFrameCount > 0u
                    ? static_cast<double>(a.sumRaysThisFrame) / rayFrameCount
                    : 0.0;

            out << "        {\n";
            out << "          \"config\": {\n";
            out << "            \"resolution\": {\"width\": " << a.lastRenderWidth
                << ", \"height\": " << a.lastRenderHeight << "},\n";
            out << "            \"renderScale\": " << a.lastRenderScale << ",\n";
            out << "            \"samplesPerFrame\": " << a.lastSamplesPerFrame << ",\n";
            out << "            \"triangleCount\": " << a.lastTriangleCount << ",\n";
            out << "            \"viewportPreset\": \"" << JsonEscape(a.lastViewportPreset) << "\",\n";
            out << "            \"viewportPresetMaturity\": \""
                << JsonEscape(a.lastViewportPresetMaturity) << "\",\n";
            out << "            \"viewportPresetOverride\": \""
                << (a.lastViewportPresetOverridden ? "custom" : "no") << "\",\n";
            out << "            \"backend\": \"" << JsonEscape(a.lastBackend) << "\",\n";
            out << "            \"execution\": \"" << JsonEscape(a.lastExecution) << "\",\n";
            out << "            \"wavefrontPolicy\": \"" << JsonEscape(a.lastWavefrontPolicy) << "\",\n";
            out << "            \"wavefrontCompaction\": \""
                << (a.lastWavefrontCompactionEnabled ? "on" : "off") << "\",\n";
            out << "            \"restir\": \"" << JsonEscape(a.lastRestir) << "\",\n";
            out << "            \"denoiser\": \"" << JsonEscape(a.lastDenoiser) << "\"\n";
            out << "          },\n";
            out << "          \"stats\": {\n";
            out << "            \"frameCount\": " << a.frameCount << ",\n";
            out << "            \"gpuTimedFrameCount\": " << a.gpuTimedFrameCount << ",\n";
            out << "            \"rayTimedFrameCount\": " << a.rayTimedFrameCount << ",\n";
            out << "            \"samplesAccumulated\": " << a.samplesAccumulated << ",\n";
            out << "            \"appFrameMs\": {\n";
            out << "              \"mean\": " << finiteOrZero(meanAppFrameMs) << ",\n";
            out << "              \"median\": " << percentileOf(a.appFrameTimesMs, 0.5) << ",\n";
            out << "              \"p95\": " << percentileOf(a.appFrameTimesMs, 0.95) << ",\n";
            out << "              \"min\": " << finiteOrZero(a.minAppFrameMs) << ",\n";
            out << "              \"max\": " << finiteOrZero(a.maxAppFrameMs) << "\n";
            out << "            },\n";
            out << "            \"pathGpuMs\": {\n";
            out << "              \"available\": " << (a.gpuTimedFrameCount > 0u ? "true" : "false") << ",\n";
            out << "              \"mean\": " << finiteOrZero(meanPathGpuMs) << ",\n";
            out << "              \"median\": " << percentileOf(a.pathGpuTimesMs, 0.5) << ",\n";
            out << "              \"p95\": " << percentileOf(a.pathGpuTimesMs, 0.95) << ",\n";
            out << "              \"min\": " << finiteOrZero(a.minPathGpuMs) << ",\n";
            out << "              \"max\": " << finiteOrZero(a.maxPathGpuMs) << "\n";
            out << "            },\n";
            out << "            \"meanCpuEncodeMs\": " << finiteOrZero(meanCpuEncodeMs) << ",\n";
            out << "            \"meanDrawableWaitMs\": " << finiteOrZero(meanDrawableWaitMs) << ",\n";
            out << "            \"meanAppSppPerSec\": " << finiteOrZero(meanAppSppPerSec) << ",\n";
            out << "            \"meanPathSppPerSec\": " << finiteOrZero(meanPathSppPerSec) << ",\n";
            out << "            \"meanRaysThisFrame\": " << finiteOrZero(meanRaysThisFrame) << ",\n";
            out << "            \"meanRaysPerSec\": " << finiteOrZero(meanRaysPerSec) << "\n";
            out << "          }\n";
            out << "        }";
        }
        out << "\n";
        out << "      ]\n";
        out << "    }";
    }
    out << "\n";
    out << "  ]\n";
    out << "}\n";
    out.close();

    if (!out) {
        NSLog(@"[InteractiveStats] failed while writing JSON output '%s'", outputPath.string().c_str());
        return;
    }
    std::cout << "[InteractiveStats] wrote session JSON to "
              << outputPath.string()
              << std::endl;
}

void MetalRenderer::Impl::handleCameraInput() {
#if HAS_IMGUI
    if (m_options.headless) {
        return;
    }

    ImGuiIO& io = ImGui::GetIO();
    const CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
    const bool suppressionActive = now < m_cameraInputSuppressionDeadline;
    const bool pointerInsideView = isMouseInsideRenderView();

    if (suppressionActive) {
        m_cameraOrbitActive = false;
        m_cameraZoomActive = false;
        io.MouseDelta = ImVec2(0.0f, 0.0f);
        return;
    }

    if (!pointerInsideView) {
        m_cameraOrbitActive = false;
        m_cameraZoomActive = false;
        m_firstPersonLookActive = false;
    }

    if (!pointerInsideView) {
        io.MouseDelta = ImVec2(0.0f, 0.0f);
        return;
    }

    m_cameraInputSuppressionDeadline = 0.0;

    if (m_settings.cameraControlMode == RenderSettings::CameraControlMode::FirstPerson) {
        constexpr float kLookSpeed = 0.0035f;
        constexpr float kKeyboardLookSpeed = 1.75f;
        constexpr float kWheelDollyScale = 0.75f;
        bool cameraChanged = false;
        const bool keyboardAvailable = !io.WantCaptureKeyboard && !io.WantCaptureMouse;

        if (io.WantCaptureMouse || !io.MouseDown[0]) {
            m_firstPersonLookActive = false;
        } else if (io.MouseClicked[0]) {
            m_firstPersonLookActive = pointerInsideView;
            io.MouseDelta = ImVec2(0.0f, 0.0f);
        } else if (m_firstPersonLookActive) {
            const float dx = io.MouseDelta.x;
            const float dy = io.MouseDelta.y;
            if (dx != 0.0f || dy != 0.0f) {
                m_settings.cameraYaw -= dx * kLookSpeed;
                m_settings.cameraPitch -= dy * kLookSpeed;
                m_settings.cameraYaw = WrapRadians(m_settings.cameraYaw);
                m_settings.cameraPitch = std::clamp(m_settings.cameraPitch,
                                                    -kCameraPitchLimitRadians,
                                                    kCameraPitchLimitRadians);
                cameraChanged = true;
            }
        }

        const simd::float3 viewForward =
            SafeNormalize(CameraForwardFromYawPitch(m_settings.cameraYaw, m_settings.cameraPitch),
                          simd_make_float3(0.0f, 0.0f, -1.0f));
        const simd::float3 moveForward =
            SafeNormalize(simd_make_float3(viewForward.x, 0.0f, viewForward.z),
                          simd_make_float3(-1.0f, 0.0f, 0.0f));
        const simd::float3 up = simd_make_float3(0.0f, 1.0f, 0.0f);

        simd::float3 movement = simd_make_float3(0.0f, 0.0f, 0.0f);
        float verticalInput = 0.0f;
        float speed = std::max(m_settings.firstPersonMoveSpeed, 0.01f);
        if (ImGui::IsKeyDown(ImGuiKey_LeftShift) || ImGui::IsKeyDown(ImGuiKey_RightShift)) {
            speed *= 4.0f;
        }
        if (ImGui::IsKeyDown(ImGuiKey_LeftCtrl) || ImGui::IsKeyDown(ImGuiKey_RightCtrl)) {
            speed *= 0.25f;
        }
        const float dt = std::clamp(io.DeltaTime, 1.0f / 240.0f, 0.25f);
        if (keyboardAvailable) {
            float yawInput = 0.0f;
            if (ImGui::IsKeyDown(ImGuiKey_A)) yawInput -= 1.0f;
            if (ImGui::IsKeyDown(ImGuiKey_D)) yawInput += 1.0f;
            if (yawInput != 0.0f) {
                m_settings.cameraYaw = WrapRadians(m_settings.cameraYaw +
                                                   yawInput * kKeyboardLookSpeed * dt);
                cameraChanged = true;
            }
            if (ImGui::IsKeyDown(ImGuiKey_W)) movement += moveForward;
            if (ImGui::IsKeyDown(ImGuiKey_S)) movement -= moveForward;
            if (ImGui::IsKeyDown(ImGuiKey_Q)) verticalInput += 1.0f;
            if (ImGui::IsKeyDown(ImGuiKey_E)) verticalInput -= 1.0f;
        }
        if (!io.WantCaptureMouse && io.MouseWheel != 0.0f) {
            cameraChanged |=
                moveFirstPersonCamera(viewForward * (io.MouseWheel * speed * kWheelDollyScale));
        }

        simd::float3 desiredVelocity = simd_make_float3(0.0f, 0.0f, 0.0f);
        const float moveLenSq = simd::dot(movement, movement);
        if (moveLenSq > 1.0e-12f && std::isfinite(moveLenSq)) {
            movement /= std::sqrt(moveLenSq);
            desiredVelocity = movement * speed;
        }

        const bool manualVerticalActive = std::fabs(verticalInput) > 1.0e-4f;
        if (manualVerticalActive) {
            cameraChanged |= moveFirstPersonVertical(up * (verticalInput * speed * dt));
        }

        constexpr float kMoveResponseHz = 14.0f;
        const float velocityAlpha =
            std::clamp(1.0f - std::exp(-dt * kMoveResponseHz), 0.0f, 1.0f);
        m_firstPersonVelocity += (desiredVelocity - m_firstPersonVelocity) * velocityAlpha;

        const float velocityLenSq = simd::dot(m_firstPersonVelocity, m_firstPersonVelocity);
        if (velocityLenSq > 1.0e-8f && std::isfinite(velocityLenSq)) {
            const bool snapToWalkableGround = !manualVerticalActive;
            cameraChanged |= moveFirstPersonCamera(m_firstPersonVelocity * dt,
                                                   snapToWalkableGround);
        } else {
            m_firstPersonVelocity = simd_make_float3(0.0f, 0.0f, 0.0f);
        }

        if (simd::dot(desiredVelocity, desiredVelocity) <= 1.0e-12f &&
            simd::dot(m_firstPersonVelocity, m_firstPersonVelocity) < 1.0e-4f) {
            m_firstPersonVelocity = simd_make_float3(0.0f, 0.0f, 0.0f);
        }

        if (cameraChanged) {
            m_lastCameraInteractionTime = now;
            m_smoothYaw = m_settings.cameraYaw;
            m_smoothPitch = m_settings.cameraPitch;
            m_cameraSmoothingInitialized = true;
        }
        io.MouseDelta = ImVec2(0.0f, 0.0f);
        return;
    }

    if (io.WantCaptureMouse) {
        return;
    }

    if (!io.MouseDown[0]) {
        m_cameraOrbitActive = false;
    } else if (io.MouseClicked[0]) {
        m_cameraOrbitActive = pointerInsideView;
    }

    if (!io.MouseDown[1]) {
        m_cameraZoomActive = false;
    } else if (io.MouseClicked[1]) {
        m_cameraZoomActive = pointerInsideView;
    }

    if (!m_cameraOrbitActive && !m_cameraZoomActive) {
        if (io.MouseWheel != 0.0f) {
            constexpr float kWheelZoomSpeed = 0.12f;
            constexpr float kMinDistance = 0.5f;
            constexpr float kMaxDistance = 2000.0f;
            const float factor = std::exp(-io.MouseWheel * kWheelZoomSpeed);
            m_settings.cameraDistance = std::clamp(m_settings.cameraDistance * factor,
                                                   kMinDistance,
                                                   kMaxDistance);
            m_lastCameraInteractionTime = now;
        }
        io.MouseDelta = ImVec2(0.0f, 0.0f);
        return;
    }

    const float rotateSpeed = 0.005f;
    const float zoomSpeed = 0.01f;
    constexpr float kMinPitch = -kCameraPitchLimitRadians;
    constexpr float kMaxPitch = kCameraPitchLimitRadians;
    constexpr float kMinDistance = 0.5f;
    constexpr float kMaxDistance = 2000.0f;

    bool cameraChanged = false;

    if (io.MouseWheel != 0.0f) {
        constexpr float kWheelZoomSpeed = 0.12f;
        const float factor = std::exp(-io.MouseWheel * kWheelZoomSpeed);
        m_settings.cameraDistance = std::clamp(m_settings.cameraDistance * factor,
                                               kMinDistance,
                                               kMaxDistance);
        cameraChanged = true;
    }

    if (m_cameraOrbitActive) {
        const float dx = io.MouseDelta.x;
        const float dy = io.MouseDelta.y;
        if (dx != 0.0f || dy != 0.0f) {
            m_settings.cameraYaw -= dx * rotateSpeed;
            m_settings.cameraPitch -= dy * rotateSpeed;

            m_settings.cameraYaw = WrapRadians(m_settings.cameraYaw);

            m_settings.cameraPitch = std::clamp(m_settings.cameraPitch, kMinPitch, kMaxPitch);
            cameraChanged = true;
        }
    }

    if (m_cameraZoomActive) {
        const float dy = io.MouseDelta.y;
        if (dy != 0.0f) {
            const float factor = std::exp(dy * zoomSpeed);
            m_settings.cameraDistance = std::clamp(m_settings.cameraDistance * factor,
                                                   kMinDistance,
                                                   kMaxDistance);
            cameraChanged = true;
        }
    }

    if (cameraChanged) {
        m_lastCameraInteractionTime = now;
    }
#else
    (void)this;
#endif
}

void MetalRenderer::Impl::rebuildCameraCollisionCacheIfNeeded() {
    const PathTracer::SceneResources& resources = activeSceneResources();
    const auto& meshes = resources.meshes();
    if (m_cameraCollisionSource == &resources &&
        m_cameraCollisionMeshCount == meshes.size()) {
        return;
    }

    m_cameraCollisionSource = &resources;
    m_cameraCollisionMeshCount = meshes.size();
    m_cameraCollisionMeshes.clear();
    m_cameraCollisionMeshes.reserve(meshes.size());
    m_cameraCollisionTriangles.clear();
    m_cameraCollisionBvh = {};

    size_t totalTriangleCount = 0;
    for (const auto& mesh : meshes) {
        totalTriangleCount += mesh.indices.size() / 3u;
    }
    m_cameraCollisionTriangles.reserve(totalTriangleCount);

    for (const auto& mesh : meshes) {
        if (mesh.vertices.empty() || mesh.indices.size() < 3) {
            continue;
        }
        simd::float3 bmin{std::numeric_limits<float>::max(),
                          std::numeric_limits<float>::max(),
                          std::numeric_limits<float>::max()};
        simd::float3 bmax{-std::numeric_limits<float>::max(),
                          -std::numeric_limits<float>::max(),
                          -std::numeric_limits<float>::max()};
        for (const auto& vertex : mesh.vertices) {
            bmin = simd::min(bmin, vertex.position);
            bmax = simd::max(bmax, vertex.position);
        }
        CameraCollisionMesh entry{};
        entry.mesh = &mesh;
        entry.localBoundsMin = bmin;
        entry.localBoundsMax = bmax;
        m_cameraCollisionMeshes.push_back(entry);

        const uint32_t triangleCount = static_cast<uint32_t>(mesh.indices.size() / 3u);
        for (uint32_t tri = 0; tri < triangleCount; ++tri) {
            const uint32_t base = tri * 3u;
            const uint32_t i0 = mesh.indices[base + 0u];
            const uint32_t i1 = mesh.indices[base + 1u];
            const uint32_t i2 = mesh.indices[base + 2u];
            if (i0 >= mesh.vertices.size() ||
                i1 >= mesh.vertices.size() ||
                i2 >= mesh.vertices.size()) {
                continue;
            }
            PathTracerShaderTypes::TriangleData collisionTri{};
            collisionTri.v0 = simd_mul(mesh.localToWorld,
                                       simd_make_float4(mesh.vertices[i0].position, 1.0f));
            collisionTri.v1 = simd_mul(mesh.localToWorld,
                                       simd_make_float4(mesh.vertices[i1].position, 1.0f));
            collisionTri.v2 = simd_mul(mesh.localToWorld,
                                       simd_make_float4(mesh.vertices[i2].position, 1.0f));
            m_cameraCollisionTriangles.push_back(collisionTri);
        }
    }

    if (!m_cameraCollisionTriangles.empty()) {
        PathTracer::BvhBuildInput input{};
        input.triangles = m_cameraCollisionTriangles.data();
        input.triangleCount = static_cast<uint32_t>(m_cameraCollisionTriangles.size());
        PathTracer::BvhBuilder builder(8);
        m_cameraCollisionBvh = builder.build(input);
    }
}

bool MetalRenderer::Impl::traceCameraCollision(const simd::float3& origin,
                                               const simd::float3& direction,
                                               float maxDistance,
                                               float& outDistance,
                                               simd::float3& outNormal) const {
    if (!(maxDistance > 0.0f) || !std::isfinite(maxDistance)) {
        return false;
    }

    bool hit = false;
    float closest = maxDistance;
    simd::float3 closestNormal = simd_make_float3(0.0f, 1.0f, 0.0f);
    if (m_cameraCollisionBvh.nodes.empty() ||
        m_cameraCollisionBvh.primitiveIndices.empty() ||
        m_cameraCollisionTriangles.empty()) {
        return false;
    }

    std::array<uint32_t, 96> stack{};
    uint32_t stackSize = 0;
    stack[stackSize++] = 0u;
    while (stackSize > 0) {
        const uint32_t nodeIndex = stack[--stackSize];
        if (nodeIndex >= m_cameraCollisionBvh.nodes.size()) {
            continue;
        }
        const PathTracerShaderTypes::BvhNode& node = m_cameraCollisionBvh.nodes[nodeIndex];
        if (!IntersectAabb(origin,
                           direction,
                           simd_make_float3(node.boundsMin),
                           simd_make_float3(node.boundsMax),
                           closest)) {
            continue;
        }

        constexpr uint32_t kInvalidIndex = std::numeric_limits<uint32_t>::max();
        if (node.leftChild == kInvalidIndex && node.rightChild == kInvalidIndex) {
            for (uint32_t i = 0; i < node.primitiveCount; ++i) {
                const uint32_t primOffset = node.primitiveOffset + i;
                if (primOffset >= m_cameraCollisionBvh.primitiveIndices.size()) {
                    continue;
                }
                const uint32_t triIndex = m_cameraCollisionBvh.primitiveIndices[primOffset];
                if (triIndex >= m_cameraCollisionTriangles.size()) {
                    continue;
                }
                const PathTracerShaderTypes::TriangleData& tri = m_cameraCollisionTriangles[triIndex];
                float t = closest;
                simd::float3 normal{};
                if (IntersectTriangle(origin,
                                      direction,
                                      simd_make_float3(tri.v0),
                                      simd_make_float3(tri.v1),
                                      simd_make_float3(tri.v2),
                                      closest,
                                      t,
                                      normal)) {
                    closest = t;
                    closestNormal = normal;
                    hit = true;
                }
            }
        } else {
            if (node.leftChild != kInvalidIndex && stackSize < stack.size()) {
                stack[stackSize++] = node.leftChild;
            }
            if (node.rightChild != kInvalidIndex && stackSize < stack.size()) {
                stack[stackSize++] = node.rightChild;
            }
        }
    }

    if (!hit) {
        return false;
    }
    outDistance = closest;
    outNormal = closestNormal;
    return true;
}

bool MetalRenderer::Impl::moveFirstPersonCamera(const simd::float3& displacement,
                                                bool snapToWalkableGround) {
    constexpr float kCameraRadius = 0.20f;
    constexpr float kSkin = 0.03f;
    constexpr float kMaxStepUp = 0.45f;
    constexpr float kMaxStepDown = 0.75f;
    constexpr float kMinWalkableNormalY = 0.45f;
    constexpr float kMinEyeHeight = 0.7f;
    constexpr float kMaxEyeHeight = 2.2f;
    const float distanceSq = simd::dot(displacement, displacement);
    if (!(distanceSq > 1.0e-12f) || !std::isfinite(distanceSq)) {
        return false;
    }

    rebuildCameraCollisionCacheIfNeeded();
    const float distance = std::sqrt(distanceSq);
    const simd::float3 direction = displacement / distance;
    const simd::float3 origin = m_settings.firstPersonCameraPosition;
    float allowedDistance = distance;
    simd::float3 hitNormal = simd_make_float3(0.0f, 1.0f, 0.0f);
    bool blocked = false;

    auto testSweepRay = [&](const simd::float3& rayOrigin, float clearance) {
        float hitDistance = distance + clearance + kSkin;
        simd::float3 normal{};
        if (!traceCameraCollision(rayOrigin,
                                  direction,
                                  distance + clearance + kSkin,
                                  hitDistance,
                                  normal)) {
            return;
        }
        allowedDistance = std::min(allowedDistance,
                                   std::max(hitDistance - clearance - kSkin, 0.0f));
        hitNormal = normal;
        blocked = true;
    };

    testSweepRay(origin, kCameraRadius);

    const simd::float3 worldUp = simd_make_float3(0.0f, 1.0f, 0.0f);
    simd::float3 side = SafeNormalize(simd::cross(direction, worldUp),
                                      simd_make_float3(1.0f, 0.0f, 0.0f));
    simd::float3 up = SafeNormalize(simd::cross(side, direction), worldUp);
    testSweepRay(origin + side * kCameraRadius, 0.0f);
    testSweepRay(origin - side * kCameraRadius, 0.0f);
    testSweepRay(origin + up * kCameraRadius, 0.0f);
    testSweepRay(origin - up * kCameraRadius, 0.0f);

    bool moved = false;
    if (blocked) {
        const float appliedDistance = std::min(allowedDistance, distance);
        m_settings.firstPersonCameraPosition += direction * appliedDistance;
        moved = appliedDistance > 1.0e-5f;
        const float intoWall = simd::dot(m_firstPersonVelocity, hitNormal);
        if (intoWall < 0.0f) {
            m_firstPersonVelocity -= hitNormal * intoWall;
        }
    } else {
        m_settings.firstPersonCameraPosition += displacement;
        moved = true;
    }

    if (snapToWalkableGround && moved) {
        float floorDistance = 0.0f;
        simd::float3 floorNormal{};
        const simd::float3 down = simd_make_float3(0.0f, -1.0f, 0.0f);
        if (!m_firstPersonEyeHeightInitialized &&
            traceCameraCollision(m_settings.firstPersonCameraPosition,
                                 down,
                                 3.0f,
                                 floorDistance,
                                 floorNormal) &&
            floorDistance >= kMinEyeHeight &&
            floorDistance <= kMaxEyeHeight &&
            floorNormal.y >= kMinWalkableNormalY) {
            m_firstPersonEyeHeight = floorDistance;
            m_firstPersonEyeHeightInitialized = true;
        }

        if (m_firstPersonEyeHeightInitialized &&
            traceCameraCollision(m_settings.firstPersonCameraPosition,
                                 down,
                                 m_firstPersonEyeHeight + kMaxStepDown,
                                 floorDistance,
                                 floorNormal) &&
            floorNormal.y >= kMinWalkableNormalY) {
            const float verticalCorrection = m_firstPersonEyeHeight - floorDistance;
            if (verticalCorrection <= kMaxStepUp &&
                verticalCorrection >= -kMaxStepDown) {
                const float maxSnapThisMove =
                    std::clamp(distance * 1.25f, 0.02f, 0.08f);
                const float clampedCorrection =
                    std::clamp(verticalCorrection, -maxSnapThisMove, maxSnapThisMove);
                m_settings.firstPersonCameraPosition.y += clampedCorrection;
                moved = moved || std::fabs(clampedCorrection) > 1.0e-5f;
            }
        }
    }

    return moved;
}

bool MetalRenderer::Impl::moveFirstPersonVertical(const simd::float3& displacement) {
    const float dy = displacement.y;
    if (std::fabs(dy) <= 1.0e-6f || !std::isfinite(dy)) {
        return false;
    }

    m_settings.firstPersonCameraPosition.y += dy;
    m_firstPersonVelocity.y = 0.0f;
    m_firstPersonEyeHeightInitialized = false;
    return true;
}

void MetalRenderer::Impl::syncCameraSmoothingToTarget() {
    if (!m_options.headless) {
        MakeExplicitCameraOrbitable(m_settings);
    }
    m_settings.cameraYaw = WrapRadians(m_settings.cameraYaw);
    m_settings.cameraPitch = std::clamp(m_settings.cameraPitch,
                                        -kCameraPitchLimitRadians,
                                        kCameraPitchLimitRadians);
    m_smoothYaw = m_settings.cameraYaw;
    m_smoothPitch = m_settings.cameraPitch;
    m_cameraSmoothingInitialized = true;
}

void MetalRenderer::Impl::updateCameraSmoothing(float deltaSeconds) {
    if (!m_cameraSmoothingInitialized) {
        syncCameraSmoothingToTarget();
        return;
    }

    if (!std::isfinite(deltaSeconds) || deltaSeconds <= 0.0f) {
        deltaSeconds = 1.0f / 60.0f;
    }
    deltaSeconds = std::clamp(deltaSeconds, 1.0f / 240.0f, 0.25f);

    const float alpha = std::clamp(1.0f - std::exp(-deltaSeconds * kCameraSmoothingCutoffHz),
                                   0.0f,
                                   1.0f);

    float yawTarget = WrapRadians(m_settings.cameraYaw);
    float yawDelta = ShortestAngleDelta(yawTarget, m_smoothYaw);
    m_smoothYaw = WrapRadians(m_smoothYaw + yawDelta * alpha);

    float pitchTarget = std::clamp(m_settings.cameraPitch,
                                   -kCameraPitchLimitRadians,
                                   kCameraPitchLimitRadians);
    m_settings.cameraPitch = pitchTarget;
    m_smoothPitch += (pitchTarget - m_smoothPitch) * alpha;
    m_smoothPitch = std::clamp(m_smoothPitch,
                               -kCameraPitchLimitRadians,
                               kCameraPitchLimitRadians);
}
uint32_t MetalRenderer::Impl::addMaterial(const simd::float3& baseColor,
                                          float roughness,
                                          MaterialType type,
                                          float indexOfRefraction,
                                          const simd::float3& conductorEta,
                                          const simd::float3& conductorK,
                                          bool hasConductorParameters) {
    return m_sceneResources.addMaterial(baseColor,
                                        roughness,
                                        type,
                                        indexOfRefraction,
                                        simd_make_float3(0.0f, 0.0f, 0.0f),
                                        /*emissionUsesEnvironment=*/false,
                                        conductorEta,
                                        conductorK,
                                        hasConductorParameters,
                                        /*coatRoughness=*/0.0f,
                                        /*coatThickness=*/0.0f,
                                        simd_make_float3(1.0f, 1.0f, 1.0f),
                                        simd_make_float3(0.0f, 0.0f, 0.0f),
                                        /*coatIndexOfRefraction=*/1.5f,
                                        simd_make_float3(0.0f, 0.0f, 0.0f),
                                        simd_make_float3(0.0f, 0.0f, 0.0f),
                                        simd_make_float3(0.0f, 0.0f, 0.0f),
                                        /*sssMeanFreePath=*/0.0f,
                                        /*sssAnisotropy=*/0.0f,
                                        /*sssMethod=*/0u,
                                        /*sssCoatEnabled=*/false,
                                        /*sssSigmaOverride=*/false,
                                        /*carpaintBaseMetallic=*/0.0f,
                                        /*carpaintBaseRoughness=*/0.0f,
                                        /*carpaintFlakeSampleWeight=*/0.0f,
                                        /*carpaintFlakeRoughness=*/0.0f,
                                        /*carpaintFlakeAnisotropy=*/0.0f,
                                        /*carpaintFlakeNormalStrength=*/0.0f,
                                        /*carpaintFlakeScale=*/1.0f,
                                        /*carpaintFlakeReflectanceScale=*/1.0f,
                                        simd_make_float3(0.0f, 0.0f, 0.0f),
                                        simd_make_float3(0.0f, 0.0f, 0.0f),
                                        /*carpaintHasBaseConductor=*/false,
                                        simd_make_float3(1.0f, 1.0f, 1.0f));
}

void MetalRenderer::Impl::addSphere(const simd::float3& center, float radius, uint32_t materialIndex) {
    m_sceneResources.addSphere(center, radius, materialIndex);
}

PathTracer::SceneResources& MetalRenderer::Impl::activeSceneResources() {
    if (m_externalSceneResources) {
        return *m_externalSceneResources;
    }
    if (m_loadedSceneResources) {
        return *m_loadedSceneResources;
    }
    return m_sceneResources;
}

const PathTracer::SceneResources& MetalRenderer::Impl::activeSceneResources() const {
    if (m_externalSceneResources) {
        return *m_externalSceneResources;
    }
    if (m_loadedSceneResources) {
        return *m_loadedSceneResources;
    }
    return m_sceneResources;
}

void MetalRenderer::Impl::cancelPendingSceneLoad() {
    if (m_sceneLoadGeneration) {
        m_sceneLoadGeneration->fetch_add(1u, std::memory_order_acq_rel);
    }
    m_queuedSceneLoad.reset();
    m_pendingSceneLoadResult.reset();
    m_sceneLoadExclusiveActive = false;
    m_sceneSwapDrainCommandBuffer = nil;
    m_sceneSwapDrainStartTime = 0.0;
    m_sceneSwapDrainWarningLogged = false;
    m_sceneLoadStage = SceneLoadStage::Idle;
}

bool MetalRenderer::Impl::sceneLoadUiOnlyInProgress() const {
    if (m_options.headless) {
        return false;
    }
    if (m_sceneLoadStage == SceneLoadStage::Activate) {
        return true;
    }
    return m_sceneLoadExclusiveActive && m_sceneLoadStage == SceneLoadStage::LoadScene;
}

bool MetalRenderer::Impl::shouldUseExclusiveSceneSwitch(const std::string& scenePath,
                                                        const std::string& activeSceneId,
                                                        const RenderSettings& startingSettings,
                                                        std::string* reason) const {
    if (m_options.headless) {
        return false;
    }

    const auto& active = activeSceneResources();
    const auto activeReport = active.sceneMemoryReport();
    const bool hasActiveScene =
        !m_activeSceneId.empty() &&
        (activeReport.triangleCount > 0u ||
         activeReport.meshCount > 0u ||
         activeReport.textureCount > 0u ||
         activeReport.totalEstimatedMemoryBytes > 0u);

    if (hasActiveScene) {
        if (reason) {
            std::ostringstream out;
            out << "scene switch is an explicit memory-release point"
                << " active='" << m_activeSceneId << "'"
                << " estimated=" << FormatMiB(activeReport.totalEstimatedMemoryBytes)
                << " geometry=" << FormatMiB(activeReport.geometryMemoryBytes)
                << " textures=" << FormatMiB(activeReport.textureAllocatedMemoryBytes)
                << " triangles=" << activeReport.triangleCount;
            *reason = out.str();
        }
        return true;
    }

    const SceneSwitchPreflight incoming =
        AnalyzeSceneSwitchPreflight(scenePath, activeSceneId, m_sceneManager.sceneDirectory());

    const bool activeLargeByReport =
        activeReport.totalEstimatedMemoryBytes >= kExclusiveActiveSceneBytes ||
        activeReport.geometryMemoryBytes >= kExclusiveActiveGeometryBytes ||
        activeReport.textureAllocatedMemoryBytes >= kExclusiveActiveTextureBytes ||
        activeReport.triangleCount >= kExclusiveActiveTriangleCount;
    const bool activeLargeByName = SceneNameLooksLarge(m_activeSceneId, m_activeSceneId);
    if (hasActiveScene && (activeLargeByReport || activeLargeByName)) {
        if (reason) {
            std::ostringstream out;
            out << "active scene is large"
                << " id='" << m_activeSceneId << "'"
                << " estimated=" << FormatMiB(activeReport.totalEstimatedMemoryBytes)
                << " geometry=" << FormatMiB(activeReport.geometryMemoryBytes)
                << " textures=" << FormatMiB(activeReport.textureAllocatedMemoryBytes)
                << " triangles=" << activeReport.triangleCount;
            *reason = out.str();
        }
        return true;
    }

    if (incoming.metadataExclusive ||
        (incoming.metadataLarge && incoming.referencedAssetBytes >= kExclusiveIncomingAssetBytes)) {
        if (reason) {
            std::ostringstream out;
            out << "incoming scene metadata requests exclusive/large load"
                << " referencedAssets=" << FormatMiB(incoming.referencedAssetBytes);
            *reason = out.str();
        }
        return true;
    }

    uint64_t recommendedWorkingSet = activeReport.recommendedMaxWorkingSetSizeBytes;
    if (recommendedWorkingSet == 0u) {
        recommendedWorkingSet = DeviceRecommendedWorkingSetBytes(m_context.device());
    }
    const uint64_t workingSetLimit = InteractiveWorkingSetLimitBytes(recommendedWorkingSet);
    const uint64_t currentAllocated = CurrentAllocatedSizeBytes(m_context.device());
    const uint64_t activeResidentEstimate =
        std::max(activeReport.totalEstimatedMemoryBytes, currentAllocated);
    const uint64_t incomingProxyBytes = incoming.referencedAssetBytes;
    const uint64_t projectedOverlap = SaturatingAdd(activeResidentEstimate, incomingProxyBytes);

    if (hasActiveScene &&
        workingSetLimit > 0u &&
        activeResidentEstimate > workingSetLimit) {
        if (reason) {
            std::ostringstream out;
            out << "active Metal residency already exceeds interactive working-set limit"
                << " active=" << FormatMiB(activeResidentEstimate)
                << " activeEstimated=" << FormatMiB(activeReport.totalEstimatedMemoryBytes)
                << " currentAllocated=" << FormatMiB(currentAllocated)
                << " limit=" << FormatMiB(workingSetLimit);
            *reason = out.str();
        }
        return true;
    }

    if (hasActiveScene &&
        incomingProxyBytes >= kExclusiveIncomingAssetBytes &&
        (InteractiveTransportHeavySceneSwitch(startingSettings) ||
         activeResidentEstimate >= kExclusiveActiveSceneBytes)) {
        if (reason) {
            std::ostringstream out;
            out << "heavy incoming scene requires exclusive load while interactive "
                   "transport/explicit resources are resident"
                << " activeResident=" << FormatMiB(activeResidentEstimate)
                << " activeEstimated=" << FormatMiB(activeReport.totalEstimatedMemoryBytes)
                << " currentAllocated=" << FormatMiB(currentAllocated)
                << " incomingProxy=" << FormatMiB(incomingProxyBytes);
            *reason = out.str();
        }
        return true;
    }

    if (hasActiveScene &&
        workingSetLimit > 0u &&
        incomingProxyBytes >= kExclusiveIncomingAssetBytes &&
        projectedOverlap > workingSetLimit) {
        if (reason) {
            std::ostringstream out;
            out << "projected overlap exceeds interactive working-set limit"
                << " active=" << FormatMiB(activeResidentEstimate)
                << " incomingProxy=" << FormatMiB(incomingProxyBytes)
                << " limit=" << FormatMiB(workingSetLimit);
            *reason = out.str();
        }
        return true;
    }

    if (hasActiveScene &&
        incoming.knownLargeName &&
        incomingProxyBytes >= kExclusiveIncomingAssetBytes &&
        activeReport.totalEstimatedMemoryBytes >= (kExclusiveActiveSceneBytes / 2u)) {
        if (reason) {
            std::ostringstream out;
            out << "large incoming scene while active scene has nontrivial residency"
                << " activeEstimated=" << FormatMiB(activeReport.totalEstimatedMemoryBytes)
                << " incomingProxy=" << FormatMiB(incomingProxyBytes);
            *reason = out.str();
        }
        return true;
    }

    if (reason) {
        std::ostringstream out;
        out << "async load allowed"
            << " active=" << FormatMiB(activeResidentEstimate)
            << " incomingProxy=" << FormatMiB(incomingProxyBytes)
            << " meshes=" << incoming.meshReferenceCount;
        *reason = out.str();
    }
    return false;
}

void MetalRenderer::Impl::releaseActiveSceneForExclusiveLoad(const std::string& nextSceneId) {
    if (m_options.headless || m_sceneLoadExclusiveActive) {
        return;
    }

    NSLog(@"[SceneLoad] exclusive load for '%s': releasing active scene '%s'",
          nextSceneId.c_str(),
          m_activeSceneId.empty() ? "<none>" : m_activeSceneId.c_str());

    // Waits for the GPU and for the path trace frame's stats readback, which reads the scene released below. The flag
    // is false after the wait; it is no longer forced to false while a handler may still be reading.
    waitForFramesInFlightBeforeSceneRelease("exclusive scene load");
    m_interactiveUiFrameInFlight.store(false, std::memory_order_release);

    m_denoiser.releaseMetalStagingBuffers();
    m_externalSceneResources = nullptr;
    if (m_loadedSceneResources) {
        m_loadedSceneResources->clear();
        m_loadedSceneResources.reset();
    }
    m_sceneResources.clear();
    m_cameraCollisionSource = nullptr;
    m_cameraCollisionMeshes.clear();
    m_cameraCollisionTriangles.clear();
    m_cameraCollisionBvh = PathTracer::BvhBuildOutput{};
    resetFirstPersonMotion();
    m_lastPathFrameGpuMs.store(0.0, std::memory_order_relaxed);
    resetAccumulation();
    if (id<MTLCommandQueue> queue = m_context.commandQueue()) {
        id<MTLCommandBuffer> drain = [queue commandBuffer];
        if (drain) {
            drain.label = @"Exclusive Scene Release Drain";
            [drain commit];
            [drain waitUntilCompleted];
        }
    }
    m_sceneLoadExclusiveActive = true;
}

bool MetalRenderer::Impl::queueSceneLoadFromResolvedPath(const std::string& scenePath,
                                                         const std::string& activeSceneId,
                                                         const RenderSettings& startingSettings) {
    if (scenePath.empty()) {
        return false;
    }

    if (m_sceneLoadStage != SceneLoadStage::Idle) {
        NSLog(@"[SceneLoad] cancelling staged load in favor of '%s'", activeSceneId.c_str());
        cancelPendingSceneLoad();
    }

    std::string exclusiveReason;
    const bool exclusiveLoad =
        shouldUseExclusiveSceneSwitch(scenePath, activeSceneId, startingSettings, &exclusiveReason);
    if (exclusiveLoad) {
        NSLog(@"[SceneLoad] exclusive switch selected for '%s': %s",
              activeSceneId.c_str(),
              exclusiveReason.c_str());
        releaseActiveSceneForExclusiveLoad(activeSceneId);
    } else if (!exclusiveReason.empty()) {
        NSLog(@"[SceneLoad] async switch selected for '%s': %s",
              activeSceneId.c_str(),
              exclusiveReason.c_str());
    }

    if (SceneLoadDiagnosticsEnabled()) {
        const auto& active = activeSceneResources();
        const MeshAggregateStats activeMeshStats = CollectMeshAggregateStats(active);
        const GpuBufferSummary activeBuffers = CollectGpuBufferSummary(active);
        const auto activeReport = active.sceneMemoryReport();
        const uint64_t allocatedBytes = CurrentAllocatedSizeBytes(m_context.device());
        NSLog(@"[SceneDiag] queueLoad id='%s' path='%s' route=worker-sync-parser "
              "active{materials=%u meshes=%u vertices=%llu indices=%llu triangles=%u "
              "coreBuffers=%u meshBuffers=%u coreMiB=%.2f meshMiB=%.2f geomMiB=%.2f texMiB=%.2f asMiB=%.2f} "
              "metalAllocatedMiB=%.2f",
              activeSceneId.c_str(),
              scenePath.c_str(),
              active.materialCount(),
              activeMeshStats.meshCount,
              static_cast<unsigned long long>(activeMeshStats.vertexCount),
              static_cast<unsigned long long>(activeMeshStats.indexCount),
              active.triangleCount(),
              activeBuffers.coreCount,
              activeBuffers.meshCount,
              BytesToMiB(activeBuffers.coreBytes),
              BytesToMiB(activeBuffers.meshBytes),
              BytesToMiB(activeReport.geometryMemoryBytes),
              BytesToMiB(activeReport.textureAllocatedMemoryBytes),
              BytesToMiB(activeReport.blasMemoryBytes + activeReport.tlasMemoryBytes + activeReport.scratchMemoryBytes),
              BytesToMiB(allocatedBytes));
    }

    m_queuedSceneLoad = SceneLoadRequest{scenePath, activeSceneId, startingSettings, exclusiveLoad};
    startQueuedSceneLoadIfPossible();
    return true;
}

void MetalRenderer::Impl::startQueuedSceneLoadIfPossible() {
    if (m_shutdown ||
        m_sceneLoadWorkerActive ||
        m_sceneLoadStage != SceneLoadStage::Idle ||
        !m_queuedSceneLoad.has_value()) {
        return;
    }

    const SceneLoadRequest request = *m_queuedSceneLoad;
    const uint64_t generation =
        m_sceneLoadGeneration ? (m_sceneLoadGeneration->fetch_add(1u, std::memory_order_acq_rel) + 1u) : 1u;
    m_pendingSceneLoadResult.reset();
    m_sceneSwapDrainCommandBuffer = nil;
    m_sceneSwapDrainStartTime = 0.0;
    m_sceneSwapDrainWarningLogged = false;
    m_sceneLoadStage = SceneLoadStage::LoadScene;
    m_sceneLoadWorkerActive = true;
    flushFrameGapSummary("a scene load started");
    launchSceneLoadWorker(request, generation);

    NSLog(@"[SceneLoad] staged load id='%s' path='%s' exclusive=%d",
          request.activeSceneId.c_str(),
          request.scenePath.c_str(),
          request.exclusive ? 1 : 0);
    if (SceneLoadDiagnosticsEnabled()) {
        NSLog(@"[SceneDiag] loadPath id='%s' parser=SceneManager.sync workerThread=1 activation=mainThread",
              request.activeSceneId.c_str());
    }
}

void MetalRenderer::Impl::launchSceneLoadWorker(SceneLoadRequest request, uint64_t generation) {
    std::weak_ptr<Impl> weakSelf = shared_from_this();
    id<MTLDevice> device = m_context.device();
    const bool supportsRaytracing = m_context.supportsRaytracing();
    const bool forceSoftwareRayTracing = m_options.enableSoftwareRayTracing;
    const std::string sceneDirectory = m_sceneManager.sceneDirectory();
    std::shared_ptr<std::atomic<uint64_t>> generationToken = m_sceneLoadGeneration;

    dispatch_queue_t workerQueue = m_sceneLoadWorkerQueue
        ? m_sceneLoadWorkerQueue
        : dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_async(workerQueue, ^{
        auto completion = std::make_shared<SceneLoadCompleted>();
        completion->activeSceneId = request.activeSceneId;
        completion->settings = request.startingSettings;
        completion->success = false;
        completion->exclusive = request.exclusive;

        auto isCancelled = [&]() -> bool {
            return generationToken &&
                   generationToken->load(std::memory_order_acquire) != generation;
        };
        // Every exit posts the completion to the main thread, a cancelled one too: the handler clears
        // m_sceneLoadWorkerActive and starts the load queued behind this one. A cancelled worker that returned
        // without posting left the flag set, so the queued scene never loaded.
        auto postCompletion = [weakSelf, generation, completion]() {
            dispatch_async(dispatch_get_main_queue(), ^{
                if (auto self = weakSelf.lock()) {
                    self->handleSceneLoadWorkerCompletion(generation, completion);
                }
            });
        };
        auto finishCancelled = [&]() {
            completion->resources.reset();  // a cancelled load's resources are released here, off the main thread
            postCompletion();
        };

        if (isCancelled()) {
            finishCancelled();
            return;
        }

        // Since the window loads mip chains (O81), a load with no command queue would leave mip levels that nothing
        // writes, so a nil queue stops the load with an error, as a missing device does (#346 review finding 5).
        id<MTLCommandQueue> loadQueue = device ? [device newCommandQueue] : nil;
        if (!device) {
            completion->errorMessage = "Metal device unavailable";
        } else if (!loadQueue) {
            completion->errorMessage = "Metal could not create the scene load command queue";
        } else {
            completion->resources = std::make_unique<PathTracer::SceneResources>();
            loadQueue.label = @"Scene Load Queue";
            completion->resources->initialize(device, loadQueue, supportsRaytracing);
            const PathTracer::TextureLoadPolicy interactiveTexturePolicy =
                MakeInteractiveTextureLoadPolicy(device);
            completion->resources->setTextureLoadPolicy(interactiveTexturePolicy);
            NSLog(@"[SceneLoad] interactive texture policy: full size with mip chains, as headless; budget "
                  @"maxTextureBytes=%.2f MiB (past it, normal and occlusion maps are skipped)",
                  BytesToMiB(interactiveTexturePolicy.maxTextureBytes));

            SceneManager workerSceneManager(sceneDirectory);
            RenderSettings loadedSettings = request.startingSettings;
            std::string loadError;
            if (!workerSceneManager.loadSceneFromPath(request.scenePath,
                                                      *completion->resources,
                                                      loadedSettings,
                                                      &loadError)) {
                completion->errorMessage =
                    loadError.empty() ? "Failed to load scene" : loadError;
            } else if (isCancelled()) {
                finishCancelled();
                return;
            } else {
                const auto& textureInventory = completion->resources->textureInventory();
                const PathTracer::TextureLoadPolicy texturePolicy =
                    completion->resources->textureLoadPolicy();
                NSLog(@"[TexturePolicy] interactive summary id='%s' loaded=%zu skipped=%llu "
                      "footprintMipChains=%llu "
                      "policy=%s pilotMode=%s maxTextureBytes=%.2f MiB loadedTextureBytes=%.2f MiB",
                      request.activeSceneId.c_str(),
                      textureInventory.size(),
                      static_cast<unsigned long long>(completion->resources->texturePolicySkippedCount()),
                      static_cast<unsigned long long>(completion->resources->footprintMipChainCount()),
                      TextureBudgetPolicyLabel(texturePolicy.policy),
                      PilotModeLabel(texturePolicy.pilotMode),
                      BytesToMiB(texturePolicy.maxTextureBytes),
                      BytesToMiB(completion->resources->estimatedTextureMemoryBytes()));
                NSLog(@"[TexturePolicy] interactive budget skips id='%s' %s",
                      request.activeSceneId.c_str(),
                      completion->resources->textureBudgetSkipSummary().c_str());
                if (SceneLoadDiagnosticsEnabled()) {
                    const MeshAggregateStats parsedMeshStats = CollectMeshAggregateStats(*completion->resources);
                    NSLog(@"[SceneDiag] workerParseComplete id='%s' path='%s' materials=%u meshes=%u vertices=%llu indices=%llu triangles=%u",
                          request.activeSceneId.c_str(),
                          request.scenePath.c_str(),
                          completion->resources->materialCount(),
                          parsedMeshStats.meshCount,
                          static_cast<unsigned long long>(parsedMeshStats.vertexCount),
                          static_cast<unsigned long long>(parsedMeshStats.indexCount),
                          completion->resources->triangleCount());
                }
                if (forceSoftwareRayTracing) {
                    loadedSettings.enableSoftwareRayTracing = true;
                }
                PreserveViewportQualityAfterInteractiveSceneLoad(loadedSettings, request.startingSettings);
                loadedSettings.renderScale = ClampRenderScale(loadedSettings.renderScale);
                completion->resources->setSoftwareRayTracingOverride(loadedSettings.enableSoftwareRayTracing);

                using BackgroundMode = RenderSettings::BackgroundMode;
                if (loadedSettings.backgroundMode == BackgroundMode::Environment &&
                    !loadedSettings.environmentMapPath.empty()) {
                    EnvGpuHandles handles;
                    if (!completion->resources->reloadEnvironmentIfNeeded(loadedSettings.environmentMapPath,
                                                                          &handles,
                                                                          loadedSettings.environmentSunClamp)) {
                        completion->resources->clearEnvironmentMap();
                        loadedSettings.backgroundMode = BackgroundMode::Gradient;
                        loadedSettings.environmentMapPath.clear();
                    }
                    loadedSettings.environmentMapDirty = false;
                } else {
                    completion->resources->clearEnvironmentMap();
                    loadedSettings.environmentMapPath.clear();
                    loadedSettings.environmentMapDirty = false;
                }

                if (isCancelled()) {
                    finishCancelled();
                    return;
                }

                PathTracer::SceneAccelBuildStats prebuildAccelEstimate =
                    completion->resources->estimateAccelerationStructureBuildStats();
                auto prebuildMemoryReport = completion->resources->sceneMemoryReport();
                const uint64_t recommendedWorkingSet =
                    prebuildMemoryReport.recommendedMaxWorkingSetSizeBytes;
                const uint64_t workingSetLimit =
                    InteractiveWorkingSetLimitBytes(recommendedWorkingSet);
                auto projectedResidentWorkingSet = [&]() -> uint64_t {
                    uint64_t projected = CurrentAllocatedSizeBytes(device);
                    if (projected == 0u) {
                        projected = SaturatingAdd(prebuildMemoryReport.geometryMemoryBytes,
                                                  prebuildMemoryReport.textureAllocatedMemoryBytes);
                    }
                    projected = SaturatingAdd(projected, prebuildAccelEstimate.blasMemoryBytes);
                    projected = SaturatingAdd(projected, prebuildAccelEstimate.tlasMemoryBytes);
                    projected = SaturatingAdd(projected, prebuildAccelEstimate.scratchMemoryBytes);
                    return projected;
                };
                uint64_t projectedWorkingSet = projectedResidentWorkingSet();
                if (workingSetLimit > 0u && projectedWorkingSet > workingSetLimit) {
                    const bool prebuildHardwareRt = completion->resources->hardwareRaytracingEnabled();
                    NSLog(@"[SceneLoad] projected %s working set exceeds interactive soft limit; "
                          "continuing requested build "
                          "(projected=%.2f MiB softLimit=%.2f MiB recommendedMaxWorkingSetSize=%.2f MiB)",
                          prebuildHardwareRt ? "hardware RT" : "software BVH",
                          BytesToMiB(projectedWorkingSet),
                          BytesToMiB(workingSetLimit),
                          BytesToMiB(recommendedWorkingSet));
                }

                if (completion->resources && SceneLoadDiagnosticsEnabled()) {
                    const MeshAggregateStats uploadMeshStats = CollectMeshAggregateStats(*completion->resources);
                    NSLog(@"[SceneDiag] workerRebuildBegin id='%s' materials=%u meshes=%u vertices=%llu indices=%llu triangles=%u",
                          request.activeSceneId.c_str(),
                          completion->resources->materialCount(),
                          uploadMeshStats.meshCount,
                          static_cast<unsigned long long>(uploadMeshStats.vertexCount),
                          static_cast<unsigned long long>(uploadMeshStats.indexCount),
                          completion->resources->triangleCount());
                }
                if (completion->resources) {
                    completion->resources->rebuildAccelerationStructures();
                }
                if (isCancelled()) {
                    finishCancelled();
                    return;
                }
                if (completion->resources && SceneLoadDiagnosticsEnabled()) {
                    const auto report = completion->resources->sceneMemoryReport();
                    const auto accelStats = completion->resources->accelerationBuildStats();
                    const GpuBufferSummary gpuSummary = CollectGpuBufferSummary(*completion->resources);
                    NSLog(@"[SceneDiag] workerRebuildDone id='%s' dirty=%d mode=%s coreBuffers=%u meshBuffers=%u "
                          "coreMiB=%.2f meshMiB=%.2f geomMiB=%.2f texMiB=%.2f blasMiB=%.2f tlasMiB=%.2f scratchMiB=%.2f "
                          "blasCount=%u tlasInstances=%u primitives=%u",
                          request.activeSceneId.c_str(),
                          completion->resources->isDirty() ? 1 : 0,
                          (completion->resources->intersectionProvider().mode ==
                           PathTracerShaderTypes::IntersectionMode::HardwareRayTracing)
                              ? "hardware"
                              : "software",
                          gpuSummary.coreCount,
                          gpuSummary.meshCount,
                          BytesToMiB(gpuSummary.coreBytes),
                          BytesToMiB(gpuSummary.meshBytes),
                          BytesToMiB(report.geometryMemoryBytes),
                          BytesToMiB(report.textureAllocatedMemoryBytes),
                          BytesToMiB(accelStats.blasAllocatedMemoryBytes),
                          BytesToMiB(accelStats.tlasAllocatedMemoryBytes),
                          BytesToMiB(accelStats.retainedScratchMemoryBytes),
                          accelStats.blasCount,
                          accelStats.instanceCount,
                          accelStats.primitiveCount);
                }
                if (!completion->resources) {
                    // Error already recorded by an earlier load/build stage.
                } else if (completion->resources->isDirty()) {
                    completion->errorMessage = "Failed to build scene acceleration structures";
                    completion->resources.reset();
                } else {
                    auto memoryReport = completion->resources->sceneMemoryReport();
                    const uint64_t postBuildRecommendedWorkingSet = memoryReport.recommendedMaxWorkingSetSizeBytes;
                    uint64_t allocatedWorkingSet = CurrentAllocatedSizeBytes(device);
                    const uint64_t postBuildLimit =
                        InteractiveWorkingSetLimitBytes(postBuildRecommendedWorkingSet);
                    const bool overRecommended =
                        (postBuildRecommendedWorkingSet > 0u) && (allocatedWorkingSet > postBuildRecommendedWorkingSet);
                    bool builtHardwareRt =
                        completion->resources->intersectionProvider().mode ==
                        PathTracerShaderTypes::IntersectionMode::HardwareRayTracing;

                    if (overRecommended && builtHardwareRt && !forceSoftwareRayTracing) {
                        NSLog(@"[SceneLoad] retrying in software BVH due to memory pressure "
                              "(currentAllocatedSize=%.2f MiB recommendedMaxWorkingSetSize=%.2f MiB)",
                              BytesToMiB(allocatedWorkingSet),
                              BytesToMiB(postBuildRecommendedWorkingSet));
                        completion->resources->setSoftwareRayTracingOverride(true);
                        completion->resources->rebuildAccelerationStructures();
                        if (completion->resources->isDirty()) {
                            completion->errorMessage =
                                "Hardware RT exceeded memory budget and software BVH fallback failed";
                            completion->resources.reset();
                        } else {
                            loadedSettings.enableSoftwareRayTracing = true;
                            memoryReport = completion->resources->sceneMemoryReport();
                            allocatedWorkingSet = CurrentAllocatedSizeBytes(device);
                            builtHardwareRt =
                                completion->resources->intersectionProvider().mode ==
                                PathTracerShaderTypes::IntersectionMode::HardwareRayTracing;
                        }
                    }

                    if (completion->resources &&
                        postBuildLimit > 0u &&
                        allocatedWorkingSet > postBuildLimit) {
                        NSLog(@"[SceneLoad] warning: scene exceeds interactive soft memory limit after AS build "
                              "(currentAllocatedSize=%.2f MiB softLimit=%.2f MiB recommendedMaxWorkingSetSize=%.2f MiB "
                              "estimatedSceneWorkingSet=%.2f MiB mode=%s)",
                              BytesToMiB(allocatedWorkingSet),
                              BytesToMiB(postBuildLimit),
                              BytesToMiB(postBuildRecommendedWorkingSet),
                              BytesToMiB(memoryReport.totalEstimatedMemoryBytes),
                              builtHardwareRt ? "hardware" : "software");
                    }

                    if (completion->resources) {
                        completion->settings = loadedSettings;
                        completion->success = true;
                    }
                }
            }
        }

        postCompletion();
    });
}

void MetalRenderer::Impl::handleSceneLoadWorkerCompletion(
    uint64_t generation,
    std::shared_ptr<SceneLoadCompleted> completion) {
    if (m_shutdown || !completion || !m_sceneLoadGeneration) {
        return;
    }
    m_sceneLoadWorkerActive = false;
    if (m_sceneLoadGeneration->load(std::memory_order_acquire) != generation) {
        NSLog(@"[SceneLoad] cancelled load id='%s' ended; %s",
              completion->activeSceneId.c_str(),
              m_queuedSceneLoad.has_value() ? "starting the queued load" : "no load queued");
        if (m_sceneLoadStage == SceneLoadStage::LoadScene) {
            m_sceneLoadStage = SceneLoadStage::Idle;
        }
        startQueuedSceneLoadIfPossible();
        return;
    }

    SceneLoadCompleted pending{};
    pending.success = completion->success;
    pending.settings = completion->settings;
    pending.activeSceneId = completion->activeSceneId;
    pending.errorMessage = completion->errorMessage;
    pending.exclusive = completion->exclusive;
    pending.resources = std::move(completion->resources);
    m_pendingSceneLoadResult = std::move(pending);
    m_sceneLoadStage = completion->success ? SceneLoadStage::Activate : SceneLoadStage::Failed;

    if (completion->success) {
        NSLog(@"[SceneLoad] worker complete id='%s'", completion->activeSceneId.c_str());
    } else {
        NSLog(@"[SceneLoad] worker failed id='%s': %s",
              completion->activeSceneId.c_str(),
              completion->errorMessage.empty() ? "unknown error" : completion->errorMessage.c_str());
    }
    startQueuedSceneLoadIfPossible();
}

void MetalRenderer::Impl::serviceSceneLoadState(bool allowGpuWork) {
    startQueuedSceneLoadIfPossible();
    if (m_sceneLoadStage == SceneLoadStage::Idle) {
        return;
    }

    if (m_sceneLoadStage == SceneLoadStage::LoadScene) {
        return;
    }

    if (!m_pendingSceneLoadResult.has_value()) {
        if (m_sceneLoadStage == SceneLoadStage::Failed) {
            m_sceneLoadStage = SceneLoadStage::Idle;
            m_queuedSceneLoad.reset();
        }
        return;
    }

    SceneLoadCompleted& pending = *m_pendingSceneLoadResult;
    switch (m_sceneLoadStage) {
        case SceneLoadStage::Activate: {
            if (!allowGpuWork) {
                break;
            }

            if (!m_sceneSwapDrainCommandBuffer) {
                NSLog(@"[SceneLoad] stage=Activate id='%s'", pending.activeSceneId.c_str());
                if (id<MTLCommandQueue> queue = m_context.commandQueue()) {
                    id<MTLCommandBuffer> drain = [queue commandBuffer];
                    if (!drain) {
                        pending.errorMessage = "Failed to allocate scene swap drain command buffer";
                        m_sceneLoadStage = SceneLoadStage::Failed;
                        break;
                    }
                    drain.label = @"Scene Swap Drain";
                    [drain commit];
                    m_sceneSwapDrainCommandBuffer = drain;
                    m_sceneSwapDrainStartTime = CFAbsoluteTimeGetCurrent();
                    m_sceneSwapDrainWarningLogged = false;
                }
            }

            if (m_sceneSwapDrainCommandBuffer) {
                const MTLCommandBufferStatus status = m_sceneSwapDrainCommandBuffer.status;
                if (status == MTLCommandBufferStatusError) {
                    pending.errorMessage = "Scene swap drain command buffer failed";
                    m_sceneLoadStage = SceneLoadStage::Failed;
                    break;
                }
                if (status != MTLCommandBufferStatusCompleted) {
                    if (!m_sceneSwapDrainWarningLogged && m_sceneSwapDrainStartTime > 0.0) {
                        const double elapsedMs =
                            (CFAbsoluteTimeGetCurrent() - m_sceneSwapDrainStartTime) * 1000.0;
                        if (elapsedMs >= 2000.0) {
                            m_sceneSwapDrainWarningLogged = true;
                            NSLog(@"[SceneLoad] waiting for scene swap drain %.0fms", elapsedMs);
                        }
                    }
                    break;
                }
            }

            // The drain proves the GPU is done with the outgoing scene, but the path trace frame's completed handler
            // may still read it for the stats. Frames are UI-only in this stage, so no new path frame starts: poll
            // again at the next frame until the handler has cleared the flag. Window only; headless never sets it.
            if (pathTraceFrameInFlight()) {
                if (!m_sceneSwapDrainWarningLogged && m_sceneSwapDrainStartTime > 0.0) {
                    const double elapsedMs = (CFAbsoluteTimeGetCurrent() - m_sceneSwapDrainStartTime) * 1000.0;
                    if (elapsedMs >= 2000.0) {
                        m_sceneSwapDrainWarningLogged = true;
                        NSLog(@"[SceneLoad] waiting for the path trace frame's completed handler %.0fms", elapsedMs);
                    }
                }
                break;
            }

            if (SceneLoadDiagnosticsEnabled()) {
                const auto& outgoing = activeSceneResources();
                const MeshAggregateStats outgoingMeshStats = CollectMeshAggregateStats(outgoing);
                const GpuBufferSummary outgoingBuffers = CollectGpuBufferSummary(outgoing);
                const auto outgoingReport = outgoing.sceneMemoryReport();
                const uint64_t allocatedBeforeSwap = CurrentAllocatedSizeBytes(m_context.device());
                NSLog(@"[SceneDiag] activateSwap outgoing id='%s' materials=%u meshes=%u vertices=%llu indices=%llu triangles=%u "
                      "coreBuffers=%u meshBuffers=%u coreMiB=%.2f meshMiB=%.2f geomMiB=%.2f texMiB=%.2f asMiB=%.2f "
                      "metalAllocatedMiB=%.2f",
                      m_activeSceneId.c_str(),
                      outgoing.materialCount(),
                      outgoingMeshStats.meshCount,
                      static_cast<unsigned long long>(outgoingMeshStats.vertexCount),
                      static_cast<unsigned long long>(outgoingMeshStats.indexCount),
                      outgoing.triangleCount(),
                      outgoingBuffers.coreCount,
                      outgoingBuffers.meshCount,
                      BytesToMiB(outgoingBuffers.coreBytes),
                      BytesToMiB(outgoingBuffers.meshBytes),
                      BytesToMiB(outgoingReport.geometryMemoryBytes),
                      BytesToMiB(outgoingReport.textureAllocatedMemoryBytes),
                      BytesToMiB(outgoingReport.blasMemoryBytes + outgoingReport.tlasMemoryBytes +
                                 outgoingReport.scratchMemoryBytes),
                      BytesToMiB(allocatedBeforeSwap));
            }

            m_externalSceneResources = nullptr;
            if (m_loadedSceneResources) {
                m_loadedSceneResources->clear();
                m_loadedSceneResources.reset();
            } else {
                m_sceneResources.clear();
            }
            m_loadedSceneResources = std::move(pending.resources);
            m_settings = pending.settings;
            applyWindowSpectralFlags(m_settings);
            m_settings.renderScale = ClampRenderScale(m_settings.renderScale);
            resolveSourceFeaturesForActivatedScene(pending.activeSceneId.c_str());
            // After the new scene's resources are active: the refusal resolves their source features.
            refuseUnsupportedSpectral("requested by the --spectral* flags or the scene's spectral tokens");
            keepPresentationLockAfterSceneLoad();
            m_cameraCollisionSource = nullptr;
            resetFirstPersonMotion();
            activeSceneResources().setSoftwareRayTracingOverride(m_settings.enableSoftwareRayTracing);
            applyBackgroundSettings();
            syncCameraSmoothingToTarget();
            m_activeSceneId = pending.activeSceneId;
            resetAccumulation();
            m_queuedSceneLoad.reset();
            m_pendingSceneLoadResult.reset();
            m_sceneSwapDrainCommandBuffer = nil;
            m_sceneSwapDrainStartTime = 0.0;
            m_sceneSwapDrainWarningLogged = false;
            m_sceneLoadExclusiveActive = false;
            m_sceneLoadStage = SceneLoadStage::Idle;
            NSLog(@"[SceneLoad] activated scene '%s'", m_activeSceneId.c_str());
            LogViewportMaxDepth(m_settings, m_activeSceneId);
            m_lastPathFrameGpuMs.store(0.0, std::memory_order_relaxed);
            m_frameGapSceneLoadTime = CFAbsoluteTimeGetCurrent();
            PathTracer::FrameGapEvents::record("activated scene '%s'", m_activeSceneId.c_str());
            for (const std::string& line :
                 PathTracer::SubsurfaceNotScatteringDiagnostics(activeSceneResources(), m_settings)) {
                NSLog(@"[SSS] %s", line.c_str());
            }
            for (const std::string& line : PathTracer::SubsurfaceWalkRouletteDiagnostics(m_settings)) {
                NSLog(@"[SSS] %s", line.c_str());
            }
            if (SceneLoadDiagnosticsEnabled()) {
                const auto& active = activeSceneResources();
                const MeshAggregateStats activeMeshStats = CollectMeshAggregateStats(active);
                const GpuBufferSummary activeBuffers = CollectGpuBufferSummary(active);
                const auto activeReport = active.sceneMemoryReport();
                const auto accelStats = active.accelerationBuildStats();
                const uint64_t allocatedAfterSwap = CurrentAllocatedSizeBytes(m_context.device());
                NSLog(@"[SceneDiag] activateSwap complete id='%s' materials=%u meshes=%u vertices=%llu indices=%llu triangles=%u "
                      "coreBuffers=%u meshBuffers=%u coreMiB=%.2f meshMiB=%.2f geomMiB=%.2f texMiB=%.2f "
                      "blasCount=%u tlasInstances=%u asMiB=%.2f metalAllocatedMiB=%.2f",
                      m_activeSceneId.c_str(),
                      active.materialCount(),
                      activeMeshStats.meshCount,
                      static_cast<unsigned long long>(activeMeshStats.vertexCount),
                      static_cast<unsigned long long>(activeMeshStats.indexCount),
                      active.triangleCount(),
                      activeBuffers.coreCount,
                      activeBuffers.meshCount,
                      BytesToMiB(activeBuffers.coreBytes),
                      BytesToMiB(activeBuffers.meshBytes),
                      BytesToMiB(activeReport.geometryMemoryBytes),
                      BytesToMiB(activeReport.textureAllocatedMemoryBytes),
                      accelStats.blasCount,
                      accelStats.instanceCount,
                      BytesToMiB(activeReport.blasMemoryBytes + activeReport.tlasMemoryBytes +
                                 activeReport.scratchMemoryBytes),
                      BytesToMiB(allocatedAfterSwap));
            }
            break;
        }
        case SceneLoadStage::Failed:
            NSLog(@"[SceneLoad] failed id='%s': %s",
                  pending.activeSceneId.c_str(),
                  pending.errorMessage.empty() ? "unknown error" : pending.errorMessage.c_str());
            m_queuedSceneLoad.reset();
            m_pendingSceneLoadResult.reset();
            m_sceneSwapDrainCommandBuffer = nil;
            m_sceneSwapDrainStartTime = 0.0;
            m_sceneSwapDrainWarningLogged = false;
            m_sceneLoadExclusiveActive = false;
            m_sceneLoadStage = SceneLoadStage::Idle;
            break;
        case SceneLoadStage::LoadScene:
        case SceneLoadStage::Idle:
        default:
            break;
    }
}

void MetalRenderer::Impl::applyBackgroundSettings() {
    using BackgroundMode = RenderSettings::BackgroundMode;
    auto& sceneResources = activeSceneResources();
    switch (m_settings.backgroundMode) {
        case BackgroundMode::Gradient:
            sceneResources.clearEnvironmentMap();
            m_settings.environmentMapPath.clear();
            m_settings.environmentMapDirty = false;
            break;
        case BackgroundMode::Solid:
            sceneResources.clearEnvironmentMap();
            m_settings.environmentMapPath.clear();
            m_settings.environmentMapDirty = false;
            break;
        case BackgroundMode::Environment: {
            bool envChanged = false;
            if (!syncEnvironmentMap(&envChanged)) {
                if (!m_settings.environmentMapPath.empty()) {
                    NSLog(@"Failed to load environment map: %s", m_settings.environmentMapPath.c_str());
                }
                sceneResources.clearEnvironmentMap();
                m_settings.backgroundMode = BackgroundMode::Gradient;
                m_settings.environmentMapPath.clear();
            } else if (envChanged) {
                resetAccumulation();
            }
            break;
        }
    }
}

bool MetalRenderer::Impl::syncEnvironmentMap(bool* outChanged) {
    using BackgroundMode = RenderSettings::BackgroundMode;
    bool changed = false;
    auto& sceneResources = activeSceneResources();
    const bool wantsEnvironment =
        (m_settings.backgroundMode == BackgroundMode::Environment) &&
        !m_settings.environmentMapPath.empty();

    if (!wantsEnvironment) {
        const bool hadEnvironment = !sceneResources.environmentPath().empty();
        if (hadEnvironment) {
            sceneResources.clearEnvironmentMap();
            changed = true;
        }
        if (m_settings.backgroundMode != BackgroundMode::Environment) {
            m_settings.environmentMapPath.clear();
        }
        m_settings.environmentMapDirty = false;
        if (outChanged) {
            *outChanged = changed;
        }
        return true;
    }

    const std::string currentPath = sceneResources.environmentPath();
    if (!m_settings.environmentMapDirty &&
        !currentPath.empty() &&
        currentPath == m_settings.environmentMapPath &&
        sceneResources.environmentSunClamp() == m_settings.environmentSunClamp) {
        if (outChanged) {
            *outChanged = false;
        }
        return true;
    }

    m_settings.environmentMapDirty = false;
    EnvGpuHandles handles;
    if (!sceneResources.reloadEnvironmentIfNeeded(m_settings.environmentMapPath,
                                                  &handles,
                                                  m_settings.environmentSunClamp)) {
        if (!currentPath.empty()) {
            m_settings.environmentMapPath = currentPath;
        } else {
            m_settings.environmentMapPath.clear();
        }
        return false;
    }

    changed = (currentPath != sceneResources.environmentPath());
    if (outChanged) {
        *outChanged = changed;
    }
    return true;
}

void MetalRenderer::Impl::syncRadiometricBaseline() {
    m_radiometricBaseline = m_settings;
    m_hasRadiometricBaseline = true;
}

void MetalRenderer::Impl::evaluateAccumulationState() {
    if (!m_hasRadiometricBaseline) {
        syncRadiometricBaseline();
        return;
    }
    if (m_accumDirty) {
        return;
    }
    const auto change = PathTracer::DetectRadiometricChange(m_radiometricBaseline, m_settings);
    if (change.changed) {
        m_accumDirty = true;
        m_accumDirtyReason = change.reason ? change.reason : "RADIOMETRIC";
    }
}

void MetalRenderer::Impl::serviceAccumulationReset() {
    if (!m_hasRadiometricBaseline) {
        syncRadiometricBaseline();
    }
    if (!m_accumDirty && !m_deferredAccumulationReset) {
        return;
    }
    if (pathTraceFrameInFlight()) {
        m_deferredAccumulationReset = true;
        return;
    }
    const char* reason = m_accumDirtyReason.empty() ? "RADIOMETRIC" : m_accumDirtyReason.c_str();
    NSLog(@"[I] ResetAccum(%s)", reason);
    resetAccumulation();
    m_accumDirty = false;
    m_accumDirtyReason.clear();
    syncRadiometricBaseline();
}

bool MetalRenderer::Impl::pathTraceFrameInFlight() const {
    return !m_options.headless && m_pathTraceFrameInFlight.load(std::memory_order_acquire);
}

void MetalRenderer::Impl::setupDefaultScene() {
    m_sceneResources.setSoftwareRayTracingOverride(m_settings.enableSoftwareRayTracing);

    std::string sceneError;
    if (!m_sceneManager.refresh(&sceneError) && !sceneError.empty()) {
        NSLog(@"SceneManager refresh failed: %s", sceneError.c_str());
    }
    const auto& available = m_sceneManager.scenes();

    std::string targetIdentifier;
    if (!m_options.initialScene.empty()) {
        targetIdentifier = m_options.initialScene;
    } else if (!available.empty()) {
        targetIdentifier = available.front().identifier;
    }

    if (m_options.initialScene.empty() && !available.empty()) {
        RenderSettings updatedSettings = m_settings;
        const RenderSettings cameraDefaults{};
        updatedSettings.cameraControlMode = cameraDefaults.cameraControlMode;
        updatedSettings.cameraTarget = cameraDefaults.cameraTarget;
        updatedSettings.cameraDistance = cameraDefaults.cameraDistance;
        updatedSettings.cameraYaw = cameraDefaults.cameraYaw;
        updatedSettings.cameraPitch = cameraDefaults.cameraPitch;
        updatedSettings.firstPersonCameraPosition = cameraDefaults.firstPersonCameraPosition;
        updatedSettings.firstPersonMoveSpeed = cameraDefaults.firstPersonMoveSpeed;
        updatedSettings.cameraVerticalFov = cameraDefaults.cameraVerticalFov;
        updatedSettings.cameraDefocusAngle = cameraDefaults.cameraDefocusAngle;
        updatedSettings.cameraFocusDistance = cameraDefaults.cameraFocusDistance;

        sceneError.clear();
        if (m_sceneManager.loadScene(targetIdentifier, m_sceneResources, updatedSettings, &sceneError)) {
            if (m_options.enableSoftwareRayTracing) {
                updatedSettings.enableSoftwareRayTracing = true;
            }
            PreserveViewportQualityAfterInteractiveSceneLoad(updatedSettings, m_settings);
            m_settings = updatedSettings;
            applyWindowSpectralFlags(m_settings);
            refuseUnsupportedSpectral("requested by the --spectral* flags or the scene's spectral tokens");
            m_settings.renderScale = ClampRenderScale(m_settings.renderScale);
            m_sceneResources.setSoftwareRayTracingOverride(m_settings.enableSoftwareRayTracing);
            applyBackgroundSettings();
            m_sceneResources.rebuildAccelerationStructures();
            m_activeSceneId = targetIdentifier;
            LogViewportMaxDepth(m_settings, m_activeSceneId);
            syncCameraSmoothingToTarget();
            return;
        }
        if (!sceneError.empty()) {
            NSLog(@"Failed to load default scene '%s': %s", targetIdentifier.c_str(), sceneError.c_str());
        }
    }

    if (!targetIdentifier.empty()) {
        namespace fs = std::filesystem;
        bool loadFromPath = false;
        fs::path candidate(targetIdentifier);
        if (candidate.is_absolute() || candidate.has_parent_path() || candidate.extension() == ".scene") {
            loadFromPath = true;
        } else {
            std::error_code probeEc;
            if (fs::exists(candidate, probeEc)) {
                loadFromPath = true;
            }
        }

        if (loadFromPath) {
            std::string resolvedScenePath = targetIdentifier;
            std::error_code scenePathEc;
            if (!candidate.is_absolute() && !std::filesystem::exists(candidate, scenePathEc)) {
                scenePathEc.clear();
                const std::filesystem::path sceneDirectory(m_sceneManager.sceneDirectory());
                const std::filesystem::path byFilename = sceneDirectory / candidate.filename();
                if (!sceneDirectory.empty() && std::filesystem::exists(byFilename, scenePathEc)) {
                    resolvedScenePath = byFilename.string();
                } else {
                    scenePathEc.clear();
                    const std::filesystem::path underSceneDirectory = sceneDirectory / candidate;
                    if (!sceneDirectory.empty() && std::filesystem::exists(underSceneDirectory, scenePathEc)) {
                        resolvedScenePath = underSceneDirectory.string();
                    }
                }
            }

            RenderSettings updatedSettings = m_settings;
            const RenderSettings cameraDefaults{};
            updatedSettings.cameraControlMode = cameraDefaults.cameraControlMode;
            updatedSettings.cameraTarget = cameraDefaults.cameraTarget;
            updatedSettings.cameraDistance = cameraDefaults.cameraDistance;
            updatedSettings.cameraYaw = cameraDefaults.cameraYaw;
            updatedSettings.cameraPitch = cameraDefaults.cameraPitch;
            updatedSettings.firstPersonCameraPosition = cameraDefaults.firstPersonCameraPosition;
            updatedSettings.firstPersonMoveSpeed = cameraDefaults.firstPersonMoveSpeed;
            updatedSettings.cameraVerticalFov = cameraDefaults.cameraVerticalFov;
            updatedSettings.cameraDefocusAngle = cameraDefaults.cameraDefocusAngle;
            updatedSettings.cameraFocusDistance = cameraDefaults.cameraFocusDistance;

            const std::string activeSceneId = std::filesystem::path(resolvedScenePath).stem().string();
            if (queueSceneLoadFromResolvedPath(resolvedScenePath, activeSceneId, updatedSettings)) {
                return;
            }
        } else {
            sceneError.clear();
            const auto& scenes = m_sceneManager.scenes();
            for (const auto& info : scenes) {
                if (info.identifier == targetIdentifier) {
                    RenderSettings updatedSettings = m_settings;
                    const RenderSettings cameraDefaults{};
                    updatedSettings.cameraControlMode = cameraDefaults.cameraControlMode;
                    updatedSettings.cameraTarget = cameraDefaults.cameraTarget;
                    updatedSettings.cameraDistance = cameraDefaults.cameraDistance;
                    updatedSettings.cameraYaw = cameraDefaults.cameraYaw;
                    updatedSettings.cameraPitch = cameraDefaults.cameraPitch;
                    updatedSettings.firstPersonCameraPosition = cameraDefaults.firstPersonCameraPosition;
                    updatedSettings.firstPersonMoveSpeed = cameraDefaults.firstPersonMoveSpeed;
                    updatedSettings.cameraVerticalFov = cameraDefaults.cameraVerticalFov;
                    updatedSettings.cameraDefocusAngle = cameraDefaults.cameraDefocusAngle;
                    updatedSettings.cameraFocusDistance = cameraDefaults.cameraFocusDistance;
                    if (queueSceneLoadFromResolvedPath(info.filePath, info.identifier, updatedSettings)) {
                        return;
                    }
                    break;
                }
            }
        }
    }

    // No scene loaded: the procedural scene, with the window's spectral flags as after a load. The refusal runs once
    // the procedural scene is built, because it reads the active scene's materials.
    applyWindowSpectralFlags(m_settings);
    buildProceduralScene();
    refuseUnsupportedSpectral("requested by the --spectral* flags");
    LogViewportMaxDepth(m_settings, "procedural");
}

void MetalRenderer::Impl::waitForFramesInFlightBeforeSceneRelease(const char* reason) {
    if (m_options.headless) {
        return;  // Headless waits for each command buffer when it commits it.
    }
    NSString* tag = m_shutdown ? @"Quit" : @"SceneSwitch";
    if (m_shutdown) {
        NSLog(@"[Quit] %s: waiting for frames in flight", reason);
    }
    bool warned = false;
    const CFAbsoluteTime waitStart = CFAbsoluteTimeGetCurrent();
    // The queue runs its command buffers in order: when this empty one completes, the GPU is done with the scene.
    if (id<MTLCommandQueue> queue = m_context.commandQueue()) {
        id<MTLCommandBuffer> drain = [queue commandBuffer];
        if (drain) {
            drain.label = @"Scene Release Drain";
            [drain commit];
            // A slow path handler can hold the drain itself. Warn once, then keep waiting safely.
            while (m_shutdown) {
                const MTLCommandBufferStatus status = drain.status;
                if (status == MTLCommandBufferStatusCompleted || status == MTLCommandBufferStatusError) {
                    break;
                }
                const double waitedMs = (CFAbsoluteTimeGetCurrent() - waitStart) * 1000.0;
                if (waitedMs >= 2000.0) {
                    NSLog(@"[Quit] %s: still waiting for the queue drain after %.0f ms", reason, waitedMs);
                    warned = true;
                    break;
                }
                [NSThread sleepForTimeInterval:0.001];
            }
            [drain waitUntilCompleted];
        } else {
            NSLog(@"[%@] %s: no drain command buffer; waiting for the path trace frame's handler only",
                  tag, reason);
        }
    }
    // Metal can still be running the completed handler of the last path trace frame. The handler reads the active
    // scene (updatePerformanceStats) and clears the flag only after that read, so wait for the flag too. Every frame
    // that sets the flag commits its command buffer, and Metal runs the handler of a failed command buffer as well.
    while (m_pathTraceFrameInFlight.load(std::memory_order_acquire)) {
        const double waitedMs = (CFAbsoluteTimeGetCurrent() - waitStart) * 1000.0;
        if (!warned && waitedMs >= 2000.0) {
            warned = true;
            NSLog(@"[%@] %s: still waiting for the path trace frame in flight after %.0f ms", tag, reason, waitedMs);
        }
        [NSThread sleepForTimeInterval:0.0005];
    }
    NSLog(@"[%@] %s: frames in flight finished after %.1f ms",
          tag, reason,
          (CFAbsoluteTimeGetCurrent() - waitStart) * 1000.0);
}

void MetalRenderer::Impl::switchToProceduralScene() {
    flushFrameGapSummary("a switch to the procedural scene started");
    cancelPendingSceneLoad();
    // The path trace frame's completed handler reads the active scene on Metal's completion thread. Destroy or
    // rebuild the scene only after that read, as the staged and the exclusive scene loads do.
    waitForFramesInFlightBeforeSceneRelease("procedural scene switch");
    m_loadedSceneResources.reset();
    m_externalSceneResources = nullptr;

    // The procedural scene has no tokens. It gets the defaults that a scene load gives a scene without the tokens
    // ResetPerSceneRenderSettings covers, and it keeps the viewport's own settings as a load does. The renderer tokens
    // that function does not reset (exposure, tonemap, MNEE and others; see SceneManager.h) carry over, as on every
    // scene switch.
    RenderSettings next = m_settings;
    ResetPerSceneRenderSettings(next);
    // It always starts from the canonical orbit pose (a scene load reads these from the scene's camera tokens).
    const RenderSettings cameraDefaults{};
    next.cameraTarget = cameraDefaults.cameraTarget;
    next.cameraDistance = cameraDefaults.cameraDistance;
    next.cameraYaw = cameraDefaults.cameraYaw;
    next.cameraPitch = cameraDefaults.cameraPitch;
    if (m_options.enableSoftwareRayTracing) {
        next.enableSoftwareRayTracing = true;
    }
    PreserveViewportQualityAfterInteractiveSceneLoad(next, m_settings);
    m_settings = next;
    LogViewportMaxDepth(m_settings, "procedural");
    applyWindowSpectralFlags(m_settings);
    m_settings.renderScale = ClampRenderScale(m_settings.renderScale);
    keepPresentationLockAfterSceneLoad();
    resetFirstPersonMotion();
    buildProceduralScene();
    resolveSourceFeaturesForActivatedScene("procedural");
    // After the procedural scene replaced the previous one: the refusal reads the active scene's materials.
    refuseUnsupportedSpectral("requested by the --spectral* flags");
    m_lastPathFrameGpuMs.store(0.0, std::memory_order_relaxed);
    resetAccumulation();
}

void MetalRenderer::Impl::buildProceduralScene() {
    m_settings.backgroundMode = RenderSettings::BackgroundMode::Gradient;
    m_settings.backgroundColor = simd_make_float3(0.0f, 0.0f, 0.0f);
    m_settings.environmentMapPath.clear();
    m_settings.environmentRotation = 0.0f;
    m_settings.environmentIntensity = 1.0f;
    m_settings.environmentBackgroundScale = 1.0f;
    m_sceneResources.clearEnvironmentMap();

    m_sceneResources.clear();
    m_sceneResources.setSoftwareRayTracingOverride(m_settings.enableSoftwareRayTracing);

    struct ReservedSphere {
        simd::float3 center;
        float radius;
    };

    std::vector<ReservedSphere> placedSpheres;
    placedSpheres.reserve(kMaxSpheres);

    auto addSceneSphere = [&](const simd::float3& center, float radius, uint32_t materialIndex) {
        addSphere(center, radius, materialIndex);
        placedSpheres.push_back(ReservedSphere{center, radius});
    };

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    auto randomFloat = [&]() { return dist(rng); };
    auto randomFloatRange = [&](float min, float max) {
        return min + (max - min) * randomFloat();
    };
    auto randomColor = [&]() -> simd::float3 {
        return simd_make_float3(randomFloat(), randomFloat(), randomFloat());
    };
    auto randomColorRange = [&](float min, float max) -> simd::float3 {
        return simd_make_float3(randomFloatRange(min, max),
                                randomFloatRange(min, max),
                                randomFloatRange(min, max));
    };

    uint32_t groundMaterial =
        addMaterial(simd_make_float3(0.5f, 0.5f, 0.5f), 0.0f, MaterialType::Lambertian, 1.0f);
    addSceneSphere(simd_make_float3(0.0f, -1000.0f, 0.0f), 1000.0f, groundMaterial);

    const std::array<ReservedSphere, 3> reservedLargeSpheres = {{
        {simd_make_float3(0.0f, 1.0f, 0.0f), 1.0f},
        {simd_make_float3(-4.0f, 1.0f, 0.0f), 1.0f},
        {simd_make_float3(4.0f, 1.0f, 0.0f), 1.0f},
    }};

    auto intersectsExisting = [&](const simd::float3& center, float radius) {
        constexpr float kSeparationEpsilon = 1e-3f;
        for (const auto& placed : placedSpheres) {
            if (placed.radius > 900.0f) {
                continue;  // skip ground
            }
            if (simd::length(center - placed.center) <
                radius + placed.radius + kSeparationEpsilon) {
                return true;
            }
        }
        for (const auto& reserved : reservedLargeSpheres) {
            if (simd::length(center - reserved.center) <
                radius + reserved.radius + kSeparationEpsilon) {
                return true;
            }
        }
        return false;
    };

    const uint32_t sharedGlassMaterial =
        addMaterial(simd_make_float3(1.0f, 1.0f, 1.0f), 0.0f, MaterialType::Dielectric, 1.50f);

    for (int a = -11; a < 11; ++a) {
        for (int b = -11; b < 11; ++b) {
            if (m_sceneResources.sphereCount() >= kMaxSpheres - 3 ||
                m_sceneResources.materialCount() >= kMaxMaterials - 3) {
                break;
            }

            simd::float3 center = simd_make_float3(static_cast<float>(a) + 0.9f * randomFloat(),
                                                   0.2f,
                                                   static_cast<float>(b) + 0.9f * randomFloat());

            constexpr float smallRadius = 0.2f;
            if (intersectsExisting(center, smallRadius)) {
                continue;
            }

            float normalizedZ = std::clamp((center.z + 11.0f) / 22.0f, 0.0f, 1.0f);
            constexpr float kNearOccupancy = 0.9f;
            constexpr float kFarOccupancy = 0.6f;
            float occupancyProbability =
                kNearOccupancy - (kNearOccupancy - kFarOccupancy) * normalizedZ;
            if (randomFloat() > occupancyProbability) {
                continue;
            }

            float chooseMaterial = randomFloat();
            uint32_t materialIndex = 0;

            if (chooseMaterial < 0.8f) {
                simd::float3 albedo = randomColor() * randomColor();
                materialIndex = addMaterial(albedo, 0.0f, MaterialType::Lambertian, 1.0f);
            } else if (chooseMaterial < 0.95f) {
                simd::float3 albedo = randomColorRange(0.5f, 1.0f);
                float roughness = randomFloatRange(0.0f, 0.5f);
                materialIndex = addMaterial(albedo, roughness, MaterialType::Metal, 1.0f);
            } else {
                materialIndex = sharedGlassMaterial;
            }

            addSceneSphere(center, smallRadius, materialIndex);
        }
    }

    uint32_t bigGlass = sharedGlassMaterial;
    uint32_t bigLambertian =
        addMaterial(simd_make_float3(0.4f, 0.2f, 0.1f), 0.0f, MaterialType::Lambertian, 1.0f);
    uint32_t bigMetal =
        addMaterial(simd_make_float3(0.7f, 0.6f, 0.5f), 0.0f, MaterialType::Metal, 1.0f);

    addSceneSphere(simd_make_float3(0.0f, 1.0f, 0.0f), 1.0f, bigGlass);
    addSceneSphere(simd_make_float3(-4.0f, 1.0f, 0.0f), 1.0f, bigLambertian);
    addSceneSphere(simd_make_float3(4.0f, 1.0f, 0.0f), 1.0f, bigMetal);

    m_sceneResources.setSoftwareRayTracingOverride(m_settings.enableSoftwareRayTracing);
    m_sceneResources.rebuildAccelerationStructures();
    m_activeSceneId.clear();
    m_cameraCollisionSource = nullptr;
    resetFirstPersonMotion();
    syncCameraSmoothingToTarget();
}

void MetalRenderer::Impl::resetAccumulation() {
    if (pathTraceFrameInFlight()) {
        m_accumDirty = true;
        m_deferredAccumulationReset = true;
        if (m_accumDirtyReason.empty()) {
            m_accumDirtyReason = "GPU_FRAME_IN_FLIGHT";
        }
        return;
    }
    m_frameGapResetTime = CFAbsoluteTimeGetCurrent();

    m_performanceStats.samplesPerMinute = 0.0;
    m_performanceStats.avgNodesVisited = 0.0;
    m_performanceStats.avgLeafPrimTests = 0.0;
    m_performanceStats.shadowRayEarlyExitPct = 0.0;
    m_performanceStats.bothChildrenVisitedPct = 0.0;
    m_performanceStats.gpuTimeMs = 0.0;
    m_performanceStats.cpuEncodeMs = 0.0;
    m_performanceStats.drawableWaitMs = 0.0;
    m_performanceStats.gpuBucketTimingAvailable = false;
    m_performanceStats.gpuBucketIntersectMs = 0.0;
    m_performanceStats.gpuBucketShadeMs = 0.0;
    m_performanceStats.gpuBucketShadowQueueMs = 0.0;
    m_performanceStats.gpuBucketFusedIntegrateMs = 0.0;
    m_performanceStats.gpuBucketPresentationMs = 0.0;
    m_performanceStats.currentAllocatedBytes = 0;
    m_performanceStats.recommendedMaxWorkingSetBytes = 0;
    m_performanceStats.sampleCount = 0;
    m_performanceStats.sampleCount = 0;
    m_performanceStats.totalComputeDispatchCount = 0;
    m_performanceStats.integrationDispatchCount = 0;
    m_performanceStats.presentationDispatchCount = 0;
    m_performanceStats.wavefrontResetDispatchCount = 0;
    m_performanceStats.wavefrontGenerateDispatchCount = 0;
    m_performanceStats.wavefrontBuildDispatchArgsDispatchCount = 0;
    m_performanceStats.wavefrontCompactQueueDispatchCount = 0;
    m_performanceStats.wavefrontPrepareDispatchCount = 0;
    m_performanceStats.wavefrontIntersectDispatchCount = 0;
    m_performanceStats.wavefrontShadeDispatchCount = 0;
    m_performanceStats.wavefrontShadowDispatchCount = 0;
    m_performanceStats.wavefrontSwapDispatchCount = 0;
    m_performanceStats.wavefrontAccumulateDispatchCount = 0;
    m_performanceStats.primaryRayCount = 0;
    m_performanceStats.shadowRayCount = 0;
    m_performanceStats.pathSegmentCount = 0;
    m_performanceStats.tracedRayCount = 0;
    m_performanceStats.restirGiCandidateCount = 0;
    m_performanceStats.restirGiReservoirUpdateCount = 0;
    m_performanceStats.restirGiAcceptCount = 0;
    m_performanceStats.restirGiRejectCount = 0;
    m_performanceStats.restirGiFallbackCount = 0;
    m_performanceStats.pathGuidingCandidateCount = 0;
    m_performanceStats.pathGuidingUsedCount = 0;
    m_performanceStats.pathGuidingFallbackCount = 0;
    m_performanceStats.pathGuidingInvalidCount = 0;
    m_performanceStats.restirPtCandidateCount = 0;
    m_performanceStats.restirPtReservoirUpdateCount = 0;
    m_performanceStats.restirPtRejectedInvalidCount = 0;
    m_performanceStats.restirPtRejectedUnsupportedCount = 0;
    m_performanceStats.restirPtDebugRecordCount = 0;
    m_performanceStats.restirPtReuseCandidateCount = 0;
    m_performanceStats.restirPtReuseAppliedCount = 0;
    m_performanceStats.restirPtReuseRejectedInvalidCount = 0;
    m_performanceStats.restirPtReuseFallbackCount = 0;
    m_performanceStats.restirPtEnhancedCandidateCount = 0;
    m_performanceStats.restirPtEnhancedInitialSelectedCount = 0;
    m_performanceStats.restirPtEnhancedTemporalAcceptedCount = 0;
    m_performanceStats.restirPtEnhancedTemporalRejectedCount = 0;
    m_performanceStats.restirPtEnhancedSpatialAcceptedCount = 0;
    m_performanceStats.restirPtEnhancedSpatialRejectedCount = 0;
    m_performanceStats.restirPtEnhancedInvalidShiftGeometryCount = 0;
    m_performanceStats.restirPtEnhancedInvalidShiftMaterialCount = 0;
    m_performanceStats.restirPtEnhancedInvalidShiftPdfCount = 0;
    m_performanceStats.restirPtEnhancedInvalidShiftVisibilityCount = 0;
    m_performanceStats.restirPtEnhancedInvalidShiftInvertibilityCount = 0;
    m_performanceStats.restirPtEnhancedInvalidShiftUnsupportedCount = 0;
    m_performanceStats.restirPtEnhancedDuplicateScoreSum = 0;
    m_performanceStats.restirPtEnhancedBiasedCCapApplicationCount = 0;
    m_performanceStats.restirPtEnhancedVectorWeightUseCount = 0;
    m_performanceStats.restirPtEnhancedReplayCompactionInputCount = 0;
    m_performanceStats.restirPtEnhancedReplayCompactionOutputCount = 0;
    m_performanceStats.restirPtEnhancedFallbackCount = 0;
    m_performanceStats.restirPtEnhancedCanonicalSampleCount = 0;
    for (uint32_t i = 0u; i < PathTracerShaderTypes::kRestirPathReservoirDepthCount; ++i) {
        m_performanceStats.restirPtEnhancedPathLengthHistogram[i] = 0;
        m_performanceStats.restirPtEnhancedReconnectionDepthHistogram[i] = 0;
    }
    m_performanceStats.radianceCacheQueryCount = 0;
    m_performanceStats.radianceCacheHitCount = 0;
    m_performanceStats.radianceCacheMissCount = 0;
    m_performanceStats.radianceCacheTrainCount = 0;
    m_performanceStats.radianceCacheFallbackCount = 0;
    m_performanceStats.radianceCacheInvalidCount = 0;
    m_performanceStats.causticEyeVertexCount = 0;
    m_performanceStats.causticLightVertexCount = 0;
    m_performanceStats.causticConnectionCandidateCount = 0;
    m_performanceStats.causticDeltaChainCount = 0;
    m_performanceStats.causticDebugClassificationCount = 0;
    m_performanceStats.volumeTransmittanceQueryCount = 0;
    m_performanceStats.volumeScatterEventCount = 0;
    m_performanceStats.volumeNeeRayCount = 0;
    m_performanceStats.volumePhaseSampleCount = 0;
    m_performanceStats.volumeMediumBoundaryEventCount = 0;
    m_performanceStats.volumeFallbackCount = 0;
    m_performanceStats.spectralWavelengthSampleCount = 0;
    m_performanceStats.spectralMaterialLookupCount = 0;
    m_performanceStats.spectralDispersionEventCount = 0;
    m_performanceStats.spectralFallbackCount = 0;
    m_performanceStats.wavefrontPrimaryGeneratedCount = 0;
    m_performanceStats.wavefrontIntersectProcessedCount = 0;
    m_performanceStats.wavefrontShadeProcessedCount = 0;
    m_performanceStats.wavefrontShadowProcessedCount = 0;
    m_performanceStats.wavefrontNextRayEnqueueCount = 0;
    m_performanceStats.wavefrontShadowRayEnqueueCount = 0;
    for (uint32_t i = 0u; i < PerformanceStats::kWavefrontQueueMetricCount; ++i) {
        m_performanceStats.wavefrontQueueActiveCounts[i] = 0u;
        m_performanceStats.wavefrontQueuePeakActiveCounts[i] = 0u;
        m_performanceStats.wavefrontQueueCapacities[i] = 0u;
        m_performanceStats.wavefrontQueueOverflowCounts[i] = 0u;
        m_performanceStats.wavefrontQueueOccupancyRatios[i] = 0.0;
        m_performanceStats.wavefrontQueuePeakOccupancyRatios[i] = 0.0;
    }
    m_performanceStats.wavefrontQueueCompactionCostMs = 0.0;

    m_previousSampleCount = 0;

    CGSize targetSize = targetRenderSize();
    {
        PathTracer::RenderPassGraphDesc allocationGraph =
            PathTracer::BuildRenderPassGraph(m_settings,
                                             true,
                                             activeSceneResources().isDirty(),
                                             false,
                                             true);
        m_accumulation.ensureTextures(targetSize, allocationGraph);
    }
    m_accumulation.reset(m_context.commandQueue(), m_pipelines.clear(), nullptr);
    m_renderLoop.resetHistory(HistoryResetReasonForDirtyReason(m_accumDirtyReason),
                              false);
    m_clampEventTotal = 0;
    m_pbrMetricsSnapshot = PbrMetricsSnapshot{};

    m_deferredAccumulationReset = false;
    m_accumDirty = false;
    m_accumDirtyReason.clear();
    syncRadiometricBaseline();
}

void MetalRenderer::Impl::setTonemapMode(uint32_t mode) {
    uint32_t clamped = std::max<uint32_t>(1u, std::min<uint32_t>(mode, 6u));
    m_settings.tonemapMode = clamped;
}

void MetalRenderer::Impl::setPresentationEnabled(bool enabled) {
    if (m_options.headless) {
        return;
    }
    if (m_presentationSettings.enabled == enabled) {
        return;
    }
    m_presentationSettings.enabled = enabled;
    applyPresentationSettings(true);
}

void MetalRenderer::Impl::togglePresentationUIPanels() {
    if (m_options.headless) {
        return;
    }
    if (!m_presentationSettings.enabled) {
        return;
    }
    m_presentationSettings.hideUIPanels = !m_presentationSettings.hideUIPanels;
    applyPresentationSettings(false);
}

bool MetalRenderer::Impl::loadScene(const std::string& identifier) {
    flushFrameGapSummary("a scene load started");
    std::string refreshError;
    if (!m_sceneManager.refresh(&refreshError) && !refreshError.empty()) {
        NSLog(@"SceneManager refresh failed: %s", refreshError.c_str());
    }

    RenderSettings updatedSettings = m_settings;
    {
        // Reset camera to scene defaults on every switch so each scene starts from a known view.
        const RenderSettings cameraDefaults{};
        updatedSettings.cameraControlMode = cameraDefaults.cameraControlMode;
        updatedSettings.cameraTarget = cameraDefaults.cameraTarget;
        updatedSettings.cameraDistance = cameraDefaults.cameraDistance;
        updatedSettings.cameraYaw = cameraDefaults.cameraYaw;
        updatedSettings.cameraPitch = cameraDefaults.cameraPitch;
        updatedSettings.firstPersonCameraPosition = cameraDefaults.firstPersonCameraPosition;
        updatedSettings.firstPersonMoveSpeed = cameraDefaults.firstPersonMoveSpeed;
        updatedSettings.cameraVerticalFov = cameraDefaults.cameraVerticalFov;
        updatedSettings.cameraDefocusAngle = cameraDefaults.cameraDefocusAngle;
        updatedSettings.cameraFocusDistance = cameraDefaults.cameraFocusDistance;
    }
    if (m_options.headless) {
        m_externalSceneResources = nullptr;
        std::string errorMessage;
        if (!m_sceneManager.loadScene(identifier, m_sceneResources, updatedSettings, &errorMessage)) {
            if (!errorMessage.empty()) {
                NSLog(@"Failed to load scene '%s': %s", identifier.c_str(), errorMessage.c_str());
            }
            return false;
        }

        if (m_options.enableSoftwareRayTracing) {
            updatedSettings.enableSoftwareRayTracing = true;
        }
        m_settings = updatedSettings;
        m_settings.renderScale = ClampRenderScale(m_settings.renderScale);
        m_sceneResources.setSoftwareRayTracingOverride(m_settings.enableSoftwareRayTracing);
        applyBackgroundSettings();
        syncCameraSmoothingToTarget();
        m_activeSceneId = identifier;
        resetAccumulation();
        return true;
    }

    const auto& scenes = m_sceneManager.scenes();
    for (const auto& info : scenes) {
        if (info.identifier == identifier) {
            return queueSceneLoadFromResolvedPath(info.filePath, identifier, updatedSettings);
        }
    }

    NSLog(@"Failed to load scene '%s': identifier not found", identifier.c_str());
    return false;
}

bool MetalRenderer::Impl::loadSceneFromPath(const std::string& path) {
    if (path.empty()) {
        NSLog(@"Invalid scene path (empty)");
        return false;
    }

    RenderSettings updatedSettings = m_settings;
    if (m_options.headless) {
        m_externalSceneResources = nullptr;
        std::string errorMessage;
        if (!m_sceneManager.loadSceneFromPath(path, m_sceneResources, updatedSettings, &errorMessage)) {
            if (!errorMessage.empty()) {
                NSLog(@"Failed to load scene from '%s': %s", path.c_str(), errorMessage.c_str());
            }
            return false;
        }

        m_settings = updatedSettings;
        m_settings.renderScale = ClampRenderScale(m_settings.renderScale);
        m_sceneResources.setSoftwareRayTracingOverride(m_settings.enableSoftwareRayTracing);
        applyBackgroundSettings();
        m_sceneResources.rebuildAccelerationStructures();
        m_activeSceneId = path;
        syncCameraSmoothingToTarget();
        resetAccumulation();
        return true;
    }

    return queueSceneLoadFromResolvedPath(path, path, updatedSettings);
}

bool MetalRenderer::Impl::useSceneResources(PathTracer::SceneResources& resources,
                                            const std::string& identifier) {
    // O97: the scene loader refuses a PBR cutout with a source null (shaders/shared/source_features.h). Resources
    // handed in here need not come from that loader, so they are checked again, as Embree checks its scene, before
    // the renderer drops its current scene.
    if (const PathTracerShaderTypes::MaterialData* materials = resources.materialsData()) {
        for (uint32_t i = 0; i < resources.materialCount(); ++i) {
            if (!pt_shared::pbr_cutout_with_source_null(materials[i])) {
                continue;
            }
            const std::string& name = resources.materialName(i);
            NSLog(@"[Scene] Refused scene '%s': material '%s' (index %u) is a PBR %s cutout with %s, and the backends "
                  @"do not handle the alpha holes of this combination alike",
                  identifier.c_str(),
                  name.empty() ? "(unnamed)" : name.c_str(),
                  i,
                  materials[i].pbrExtras.w >= 1.5f ? "BLEND" : "MASK",
                  pt_shared::source_has_opacity(materials[i]) ? "source opacity" : "the thin source model");
            return false;
        }
    }
    cancelPendingSceneLoad();
    m_loadedSceneResources.reset();
    m_externalSceneResources = &resources;
    m_cameraCollisionSource = nullptr;
    resetFirstPersonMotion();
    activeSceneResources().setSoftwareRayTracingOverride(m_settings.enableSoftwareRayTracing);
    applyBackgroundSettings();
    m_activeSceneId = identifier;
    syncCameraSmoothingToTarget();
    resetAccumulation();
    return true;
}

std::vector<std::string> MetalRenderer::Impl::sceneIdentifiers() const {
    const_cast<SceneManager&>(m_sceneManager).refresh(nullptr);
    std::vector<std::string> identifiers;
    const auto& scenes = m_sceneManager.scenes();
    identifiers.reserve(scenes.size());
    for (const auto& info : scenes) {
        identifiers.push_back(info.identifier);
    }
    return identifiers;
}

// A scene became active in the window: a staged load, or the procedural scene from the scene list. sourceFeatures is
// not on the scene-load reset list, so m_settings still holds the previous scene's value, and drawFrame resolves it
// only after the source-pipeline wait. The wait, the loading panel and the background-build priority read it before
// that. So it is set here from the new scene, on a copy resolved as drawFrame resolves it; drawFrame still applies the
// rest of the resolve and logs its diagnostic. A failed source-feature build is cleared here: the next frame builds
// the library again only when this scene uses it, and a scene that does not use it renders without it.
void MetalRenderer::Impl::resolveSourceFeaturesForActivatedScene(const char* sceneLabel) {
    if (m_options.headless) {
        return;
    }
    RenderSettings resolved = m_settings;
    std::string diagnostic;
    PathTracer::ResolveSourceCapabilities(activeSceneResources(), resolved, false, false, diagnostic);
    m_settings.sourceFeatures = resolved.sourceFeatures;
    if (m_sourcePipelinesFailed) {
        m_sourcePipelinesFailed = false;
        NSLog(@"[Pipelines] Scene '%s' activated after a failed source-feature build: %s",
              sceneLabel ? sceneLabel : "",
              m_settings.sourceFeatures ? "it uses the source-feature pipelines; the next frame builds them again"
                                        : "it does not use the source-feature pipelines and renders without them");
    }
}

bool MetalRenderer::Impl::ensureSourcePipelines() {
    if (m_sourcePipelines) {
        return true;
    }
    CFAbsoluteTime buildStart = CFAbsoluteTimeGetCurrent();
    if (m_options.headless) {
        auto pipelines = std::make_unique<PathTracer::Pipelines>();
        pipelines->setVerboseTiming(m_verboseTiming);
        pipelines->setSourceFeatures(true);
        if (!pipelines->initialize(m_context, m_pipelineDisplayFormat)) {
            // ~Pipelines releases nothing (Pipelines.mm is built without ARC, and its destructor makes no Objective-C
            // call): what initialize built before it failed is released here, as the window's failed background build
            // does.
            pipelines->shutdown();
            return false;
        }
        m_sourcePipelines = std::move(pipelines);
        NSLog(@"[Pipelines] Source-feature pipelines built in %.0f ms",
              (CFAbsoluteTimeGetCurrent() - buildStart) * 1000.0);
        return true;
    }
    // The window builds them on a background thread: a cold build took 148 s on the window's thread, and the frame
    // loop stopped for all of it, a scene switch included. Until they are installed, drawFrame shows the UI only.
    if (m_sourcePipelinesBuilding || m_sourcePipelinesFailed) {
        return false;
    }
    m_sourcePipelinesBuilding = true;
    NSLog(@"[Pipelines] Building the source-feature pipelines in the background; the window shows the UI until they "
          @"are ready");
    PathTracer::Pipelines* pipelines = new PathTracer::Pipelines();
    pipelines->setVerboseTiming(m_verboseTiming);
    pipelines->setSourceFeatures(true);
    MTLDeviceHandle device = m_context.device();
    const MTLPixelFormat displayFormat = m_pipelineDisplayFormat;
    std::weak_ptr<Impl> weakSelf = shared_from_this();
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        bool built = false;
        {
            // The window shows no image until these exist. Without the activity, macOS naps a hidden or occluded
            // window and this cold build took 137 s instead of 34 s.
            PathTracer::ScopedUserActivity activity(@"Building the source-feature pipelines");
            PathTracer::FrameGapEvents::BackgroundBuild runningBuild;
            built = pipelines->initialize(device, displayFormat);
        }
        const double buildMs = (CFAbsoluteTimeGetCurrent() - buildStart) * 1000.0;
        PathTracer::FrameGapEvents::record("source-feature pipelines %s in %.0f ms", built ? "built" : "failed",
                                           buildMs);
        dispatch_async(dispatch_get_main_queue(), ^{
            std::unique_ptr<PathTracer::Pipelines> owned(pipelines);
            auto self = weakSelf.lock();
            if (!self || self->m_shutdown) {
                owned->shutdown();
                return;
            }
            self->m_sourcePipelinesBuilding = false;
            if (!built) {
                // A failure that repeats would otherwise restart the whole build on the next frame, forever.
                self->m_sourcePipelinesFailed = true;
                NSLog(@"[Pipelines] Failed to build the source-feature pipelines; no new build starts before the next "
                      @"scene activation. Until then a scene that uses them shows the UI only; other scenes render.");
                owned->shutdown();
                return;
            }
            self->m_sourcePipelines = std::move(owned);
            NSLog(@"[Pipelines] Source-feature pipelines built in the background in %.0f ms", buildMs);
            // Start their lazy variants now: before a background build has started, the first frame would compile a
            // cold wavefront shade variant on this thread. A frame that needs only the default-features shade pipeline
            // waits for that one, so it goes first.
            // A switch during the build can have left the source scene. The activation sets only sourceFeatures in the
            // window's settings (resolveSourceFeaturesForActivatedScene), and the frames that wait for this build
            // return before drawFrame resolves the rest (the execution mode, which picks the first variant here). So
            // the active scene is resolved here, on a copy (drawFrame logs the diagnostic). On a base scene no first
            // variant is chosen: the loop starts in its default order, and is paused while the base library has work.
            RenderSettings active = self->m_settings;
            std::string activeDiagnostic;
            PathTracer::ResolveSourceCapabilities(self->activeSceneResources(), active, false, false,
                                                  activeDiagnostic);
            const bool sourceScene = active.sourceFeatures;
            self->m_sourcePipelines->preferDefaultFeaturesShade(
                sourceScene && active.executionMode == RenderSettings::ExecutionMode::Wavefront &&
                self->wavefrontFrameNeedsOnlyDefaultShade(active, *self->m_sourcePipelines));
            if (sourceScene && active.executionMode == RenderSettings::ExecutionMode::Megakernel) {
                // The first frame waits for the variant it dispatches. With the default order the loop started on
                // another variant at utility QoS, and the frame's request (buildIntegrateVariantFirst) came while it
                // compiled, with no boost (the QoS is chosen when a variant starts). Starting with the frame's variant
                // makes the loop's first pick the preferred one, at the user-initiated QoS.
                self->m_sourcePipelines->buildIntegrateVariantFirst(self->m_renderLoop.megakernelIntegrateVariant(
                    *self->m_sourcePipelines, self->activeSceneResources(), self->m_accumulation, active));
            } else {
                if (!sourceScene) {
                    // No frame uses this library yet. Start the loop paused while the base library has work, as
                    // updateBackgroundBuildPriority would: that guard pauses only between variants, so a loop started
                    // unpaused compiled its first variant beside the base library's (7.3 s, review of #249).
                    self->m_sourcePipelines->setBackgroundBuildPaused(!self->m_pipelines.backgroundBuildComplete());
                }
                self->m_sourcePipelines->buildIntegrateVariantsInBackground(
                    sourceScene && active.executionMode == RenderSettings::ExecutionMode::Wavefront);
            }
        });
    });
    return false;
}

bool MetalRenderer::Impl::wavefrontFrameNeedsOnlyDefaultShade(const RenderSettings& settings,
                                                               const PathTracer::Pipelines& library) {
    // RenderLoop's shade selection: the default-features pipeline serves a frame whose uniforms have every research
    // and debug gate off (the gates come from the settings, and a wavefront frame clears enableMnee:
    // buildWavefrontPathtraceUniforms, O89), and shades only the direct surface when the resolved
    // surface is not shaded (with it, the frame also fetches the general direct-surface pipeline).
    if (WavefrontResolvedShadeRequested(settings) || library.wavefrontShadeDefaultFeaturesFailed()) {
        return false;
    }
    const auto probe = PathTracer::UniformBuilder::buildWavefrontPathtraceUniforms(
        settings, m_accumulation, activeSceneResources(), m_accumulation.currentSize());
    return PathTracer::UniformBuilder::usesOnlyDefaultFeatures(probe);
}

bool MetalRenderer::Impl::wavefrontFrameDefaultShadeMissing() {
    // RenderLoop fetches a default-features shade for a frame whose uniforms have every research and debug gate off:
    // the resolved-surface one (variant 4) when it shades the resolved surface, and the direct-surface one (variant 3)
    // otherwise. Only that variant counts. With the resolved surface requested, a frame whose resolved-surface buffer
    // cannot be allocated fetches no shade: ensureWavefrontResources fails and the frame falls back to the megakernel
    // (review of #290, note 1). A variant that failed to build is not missing: its fetch returns nil without a build.
    // Unlike wavefrontFrameNeedsOnlyDefaultShade, this holds for a frame that shades the resolved surface (review of
    // #278, finding 1).
    const PathTracer::Pipelines& library = activePipelines();
    const bool missing = WavefrontResolvedShadeRequested(m_settings)
                             ? !library.wavefrontShadeResolvedDefaultFeaturesReady() &&
                                   !library.wavefrontShadeResolvedDefaultFeaturesFailed()
                             : !library.wavefrontShadeDefaultFeaturesReady() &&
                                   !library.wavefrontShadeDefaultFeaturesFailed();
    if (!missing) {
        return false;
    }
    const auto probe = PathTracer::UniformBuilder::buildWavefrontPathtraceUniforms(
        m_settings, m_accumulation, activeSceneResources(), m_accumulation.currentSize());
    return PathTracer::UniformBuilder::usesOnlyDefaultFeatures(probe);
}

void MetalRenderer::Impl::applySettings(const RenderSettings& settings, bool resetAccumulationFlag) {
    RenderSettings sanitized = settings;
    sanitized.renderScale = ClampRenderScale(sanitized.renderScale);
    std::string sourceDiagnostic;
    PathTracer::ResolveSourceCapabilities(activeSceneResources(), sanitized, false, false, sourceDiagnostic);
    if (!sourceDiagnostic.empty()) std::cerr << "[Source capabilities] " << sourceDiagnostic << std::endl;
    m_settings = sanitized;
    // Build the source-feature pipelines here (before a headless render timer starts). On failure, headless drawFrame
    // tries again; the window tries again once the next scene is activated, on a frame of a scene that uses them.
    if (m_settings.sourceFeatures) {
        ensureSourcePipelines();
    }
    activeSceneResources().setSoftwareRayTracingOverride(m_settings.enableSoftwareRayTracing);
    applyBackgroundSettings();
    syncCameraSmoothingToTarget();
    if (resetAccumulationFlag) {
        resetAccumulation();
    } else {
        PathTracer::RenderPassGraphDesc allocationGraph =
            PathTracer::BuildRenderPassGraph(m_settings,
                                             m_accumulation.needsClear(),
                                             activeSceneResources().isDirty(),
                                             false,
                                             true);
        m_accumulation.ensureTextures(targetRenderSize(), allocationGraph);
    }
}

bool MetalRenderer::Impl::captureTextureImage(MTLTextureHandle sourceTexture,
                                              std::vector<float>& outLinearRGB,
                                              uint32_t& width,
                                              uint32_t& height,
                                              std::vector<float>* outAlpha,
                                              bool decodeNormal) {
    id<MTLDevice> device = m_context.device();
    id<MTLCommandQueue> queue = m_context.commandQueue();
    if (!sourceTexture || !device || !queue) {
        return false;
    }

    width = static_cast<uint32_t>(sourceTexture.width);
    height = static_cast<uint32_t>(sourceTexture.height);

    MTLTextureDescriptor* descriptor =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                           width:sourceTexture.width
                                                          height:sourceTexture.height
                                                       mipmapped:NO];
    descriptor.storageMode = MTLStorageModeShared;
    descriptor.usage = MTLTextureUsageShaderWrite;

    id<MTLTexture> readable = [device newTextureWithDescriptor:descriptor];
    if (!readable) {
        return false;
    }

    id<MTLCommandBuffer> blitCmd = [queue commandBuffer];
    blitCmd.label = @"Capture Image Blit";
    id<MTLBlitCommandEncoder> blitEncoder = [blitCmd blitCommandEncoder];
    [blitEncoder copyFromTexture:sourceTexture toTexture:readable];
    [blitEncoder endEncoding];
    [blitCmd commit];
    [blitCmd waitUntilCompleted];

    std::vector<float> rgba(static_cast<size_t>(width) * height * 4u);
    MTLRegion region = MTLRegionMake2D(0, 0, width, height);
    [readable getBytes:rgba.data()
           bytesPerRow:static_cast<NSUInteger>(width) * 4u * sizeof(float)
            fromRegion:region
           mipmapLevel:0];

    outLinearRGB.resize(static_cast<size_t>(width) * height * 3u);
    if (outAlpha) {
        outAlpha->resize(static_cast<size_t>(width) * height);
    }

    for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
        float r = rgba[4 * i + 0];
        float g = rgba[4 * i + 1];
        float b = rgba[4 * i + 2];
        if (decodeNormal) {
            r = r * 2.0f - 1.0f;
            g = g * 2.0f - 1.0f;
            b = b * 2.0f - 1.0f;
        }
        outLinearRGB[3 * i + 0] = r;
        outLinearRGB[3 * i + 1] = g;
        outLinearRGB[3 * i + 2] = b;
        if (outAlpha) {
            (*outAlpha)[i] = rgba[4 * i + 3];
        }
    }

    return true;
}

bool MetalRenderer::Impl::captureAverageImage(std::vector<float>& outLinearRGB,
                                              uint32_t& width,
                                              uint32_t& height,
                                              std::vector<float>* outSampleCounts) {
    const bool mlReconstructionActive =
        m_settings.mlBackendMode == PathTracer::RenderSettings::MlBackendMode::ReconstructionTiny &&
        m_renderLoop.mlBackendActive();
    const bool oidnDenoise = m_settings.denoiseEnabled && !m_settings.svgfDenoiseEnabled && !mlReconstructionActive;
    const bool windowShowsDenoisedImage = m_renderLoop.hasDenoisedOutput();
    // A saved image is denoised on the CPU device, as headless runs are, when the window shows OIDN's Metal device
    // output, and when it shows no denoised image yet: after a reset, the window shows the noisy accumulation until
    // the worker's first result is shown.
    if (oidnDenoise && (!windowShowsDenoisedImage || m_denoiser.asyncUsesMetal()) &&
        captureCpuDenoisedImage(outLinearRGB, width, height, outSampleCounts, windowShowsDenoisedImage)) {
        return true;
    }
    id<MTLTexture> sourceTexture = m_accumulation.present();
    if (m_settings.denoiseEnabled || m_settings.svgfDenoiseEnabled || mlReconstructionActive) {
        id<MTLTexture> denoised = windowShowsDenoisedImage ? m_accumulation.denoisedBuffer() : nil;
        if (denoised) {
            sourceTexture = denoised;
        } else if (!oidnDenoise) {
            NSLog(@"[Output] Saved image is not denoised: %s has no denoised image yet at %u spp",
                  m_settings.svgfDenoiseEnabled ? "SVGF" : "the ML reconstruction",
                  m_accumulation.sampleCount());
        }
    }
    return captureTextureImage(sourceTexture, outLinearRGB, width, height, outSampleCounts, false);
}

bool MetalRenderer::Impl::captureCpuDenoisedImage(std::vector<float>& outLinearRGB,
                                                  uint32_t& width,
                                                  uint32_t& height,
                                                  std::vector<float>* outSampleCounts,
                                                  bool windowShowsDenoisedImage) {
    const CFAbsoluteTime captureStart = CFAbsoluteTimeGetCurrent();
    // What is saved if the CPU denoise cannot run: the image the window shows.
    const char* fallback = windowShowsDenoisedImage ? "the window's Metal-denoised image"
                                                    : "the window's image, which is not denoised";
    std::vector<float> rawRGB;
    uint32_t rawWidth = 0;
    uint32_t rawHeight = 0;
    if (!captureRawImage(rawRGB, rawWidth, rawHeight, outSampleCounts) || rawWidth == 0 || rawHeight == 0) {
        NSLog(@"[Denoise] Saved image: could not read the accumulation; saving %s", fallback);
        return false;
    }
    std::vector<float> albedoRGB;
    std::vector<float> normalRGB;
    if (m_settings.denoiseUseAlbedo || m_settings.denoiseUseNormal) {
        uint32_t auxWidth = 0;
        uint32_t auxHeight = 0;
        if (!captureAuxiliaryImages(m_settings.denoiseUseAlbedo ? &albedoRGB : nullptr,
                                    m_settings.denoiseUseNormal ? &normalRGB : nullptr,
                                    auxWidth,
                                    auxHeight) ||
            auxWidth != rawWidth || auxHeight != rawHeight) {
            NSLog(@"[Denoise] Saved image: the albedo/normal guides could not be read; denoising without them");
            albedoRGB.clear();
            normalRGB.clear();
        }
    }
    const PathTracer::DenoiserContext::FilterType filterType = (m_settings.denoiseFilterType == 1)
        ? PathTracer::DenoiserContext::FilterType::RTLightmap
        : PathTracer::DenoiserContext::FilterType::RT;
    std::vector<float> denoisedRGB;
    if (!m_denoiser.denoiseLinearBuffers(rawRGB.data(),
                                         albedoRGB.empty() ? nullptr : albedoRGB.data(),
                                         normalRGB.empty() ? nullptr : normalRGB.data(),
                                         rawWidth,
                                         rawHeight,
                                         denoisedRGB,
                                         filterType,
                                         true)) {
        NSLog(@"[Denoise] Saved image: CPU denoise failed (%s); saving %s", m_denoiser.lastError().c_str(), fallback);
        return false;
    }
    PathTracer::FrameGapEvents::record("saved image denoised on the CPU device in %.0f ms",
                                       (CFAbsoluteTimeGetCurrent() - captureStart) * 1000.0);
    NSLog(@"[Denoise] Saved image denoised on the CPU device at %u spp (%s)",
          m_accumulation.sampleCount(),
          windowShowsDenoisedImage ? "the window shows the Metal device's result"
                                   : "the window shows no denoised image yet after the last reset");
    outLinearRGB = std::move(denoisedRGB);
    width = rawWidth;
    height = rawHeight;
    return true;
}

bool MetalRenderer::Impl::captureRawImage(std::vector<float>& outLinearRGB,
                                          uint32_t& width,
                                          uint32_t& height,
                                          std::vector<float>* outSampleCounts) {
    return captureTextureImage(m_accumulation.present(), outLinearRGB, width, height, outSampleCounts, false);
}

bool MetalRenderer::Impl::captureAuxiliaryImages(std::vector<float>* outAlbedoRGB,
                                                 std::vector<float>* outNormalRGB,
                                                 uint32_t& width,
                                                 uint32_t& height) {
    if (!outAlbedoRGB && !outNormalRGB) {
        return false;
    }
    bool captured = false;
    uint32_t localWidth = 0;
    uint32_t localHeight = 0;
    if (outAlbedoRGB) {
        std::vector<float> dummyAlpha;
        if (!captureTextureImage(m_accumulation.albedoBuffer(),
                                 *outAlbedoRGB,
                                 localWidth,
                                 localHeight,
                                 &dummyAlpha,
                                 false)) {
            outAlbedoRGB->clear();
        } else {
            captured = true;
        }
    }
    if (outNormalRGB) {
        uint32_t normalWidth = 0;
        uint32_t normalHeight = 0;
        std::vector<float> dummyAlpha;
        if (!captureTextureImage(m_accumulation.normalBuffer(),
                                 *outNormalRGB,
                                 normalWidth,
                                 normalHeight,
                                 &dummyAlpha,
                                 false)) {
            outNormalRGB->clear();
        } else {
            if (captured &&
                (normalWidth != localWidth || normalHeight != localHeight)) {
                if (outAlbedoRGB) {
                    outAlbedoRGB->clear();
                }
                outNormalRGB->clear();
                return false;
            }
            localWidth = normalWidth;
            localHeight = normalHeight;
            captured = true;
        }
    }
    width = localWidth;
    height = localHeight;
    return captured;
}

MetalRenderer::RuntimeStatsSnapshot MetalRenderer::Impl::runtimeStatsSnapshot() const {
    RuntimeStatsSnapshot snapshot{};
    snapshot.sampleCount = m_accumulation.sampleCount();
    snapshot.lastCommandBufferCompleted = m_lastCommandBufferCompleted;
    snapshot.frameTimeMs = m_lastFrameTimeMs;
    snapshot.gpuTimeMs = m_performanceStats.gpuTimeMs;
    snapshot.cpuEncodeMs = m_performanceStats.cpuEncodeMs;
    snapshot.drawableWaitMs = m_performanceStats.drawableWaitMs;
    snapshot.gpuBucketTimingAvailable = m_performanceStats.gpuBucketTimingAvailable;
    snapshot.gpuBucketIntersectMs = m_performanceStats.gpuBucketIntersectMs;
    snapshot.gpuBucketShadeMs = m_performanceStats.gpuBucketShadeMs;
    snapshot.gpuBucketShadowQueueMs = m_performanceStats.gpuBucketShadowQueueMs;
    snapshot.gpuBucketFusedIntegrateMs = m_performanceStats.gpuBucketFusedIntegrateMs;
    snapshot.gpuBucketPresentationMs = m_performanceStats.gpuBucketPresentationMs;
    snapshot.hardwareRaytracingActive = m_performanceStats.hardwareRaytracingActive;
    snapshot.hardwareRaytracingAvailable = m_performanceStats.hardwareRaytracingAvailable;
    snapshot.intersectionMode = m_performanceStats.intersectionMode;
    const auto& activeScene = activeSceneResources();
    const auto& accelStats = activeScene.accelerationBuildStats();
    snapshot.hardwareRaytracingFallbackActive =
        activeScene.supportsRaytracing() &&
        !accelStats.usedHardwareRaytracing &&
        (m_settings.enableSoftwareRayTracing || !accelStats.fallbackReason.empty());
    snapshot.hardwareRaytracingFallbackReason =
        !accelStats.fallbackReason.empty()
            ? accelStats.fallbackReason
            : (m_settings.enableSoftwareRayTracing ? "software BVH requested explicitly"
                                                   : std::string());
    snapshot.megakernelIntegratePipeline = m_renderLoop.megakernelIntegratePipeline();
    snapshot.softwareFallbackBvh = activeScene.softwareFallbackBvhStatus();
    snapshot.wavefrontDirectLightFallback = m_renderLoop.wavefrontDirectLightFallback();
    snapshot.wavefrontMegakernelFallback = m_renderLoop.wavefrontMegakernelFallback();
    if (id<MTLDevice> device = m_context.device()) {
        snapshot.deviceName = device.name ? std::string([device.name UTF8String]) : std::string();
        snapshot.deviceRecommendedMaxWorkingSetBytes = DeviceRecommendedWorkingSetBytes(device);
        snapshot.deviceSupportsRaytracing = m_context.supportsRaytracing();
        snapshot.deviceSupportsCounterSampling =
            [device respondsToSelector:@selector(supportsCounterSampling:)] &&
            [device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary];
        snapshot.deviceSupportsArgumentBuffers = true;
        snapshot.deviceSupportsSparseResources = false;
        snapshot.deviceSupportsMetalFX = false;
        snapshot.deviceSupportsMLBackend =
            m_pipelines.mlReconstructionTiny() != nil;
    }
    snapshot.accelerationBuildPolicy = accelStats.buildPolicyLabel;
    snapshot.accelerationBuildPolicyReason = accelStats.buildPolicyReason;
    snapshot.accelerationCompactionPolicy = accelStats.compactionPolicy;
    snapshot.accelerationIdentityStable = accelStats.identityStable;
    snapshot.accelerationIdentityStrategy = accelStats.identityStrategy;
    snapshot.accelerationIntersectionFunctionStrategy =
        accelStats.intersectionFunctionStrategy;
    snapshot.accelerationCustomIntersectionFunctionsSupported =
        accelStats.customIntersectionFunctionsSupported;
    snapshot.accelerationCustomIntersectionFunctionsEnabled =
        accelStats.customIntersectionFunctionsEnabled;
    snapshot.accelerationBlasCompactionRatio = accelStats.blasCompactionRatio;
    snapshot.accelerationTlasCompactionRatio = accelStats.tlasCompactionRatio;
    snapshot.accelerationPrimitiveCount = accelStats.primitiveCount;
    snapshot.accelerationInstanceCount = accelStats.instanceCount;
    snapshot.accelerationBlasCount = accelStats.blasCount;
    const auto& provider = activeScene.intersectionProvider();
    const bool hasMeshIdentityBuffers =
        activeScene.meshInfoBuffer() != nil &&
        activeScene.meshVertexBuffer() != nil &&
        activeScene.meshIndexBuffer() != nil;
    auto traversalDecision = [&](PathTracer::TraversalQueryKind kind,
                                 bool hardwarePipelineAvailable) {
        return PathTracer::SelectTraversalBackend(
            provider,
            PathTracer::TraversalServiceRequest{
                .kind = kind,
                .softwareOverride = m_settings.enableSoftwareRayTracing,
                .hardwarePipelineAvailable = hardwarePipelineAvailable,
                .hardwareTraversalResourceAvailable = provider.hardware.tlas != nil,
                .sceneIdentityBuffersAvailable = hasMeshIdentityBuffers,
                .encoderSupportsHardwareRaytracing = true,
            });
    };
    const bool wavefrontMode =
        m_settings.executionMode == PathTracer::RenderSettings::ExecutionMode::Wavefront;
    const bool primaryPipelineAvailable = wavefrontMode
        ? (m_pipelines.wavefrontIntersectHardware() != nil)
        : m_pipelines.integrateHardwareAvailable();
    const bool continuationPipelineAvailable = primaryPipelineAvailable;
    const bool shadowPipelineAvailable = wavefrontMode
        ? (m_pipelines.wavefrontShadowHardware() != nil)
        : m_pipelines.integrateHardwareAvailable();
    const bool restirPipelineAvailable =
        wavefrontMode ? m_pipelines.wavefrontShadeAvailable()
                      : m_pipelines.integrateHardwareAvailable();
    const bool radianceCachePipelineAvailable = continuationPipelineAvailable;
    const bool debugProbePipelineAvailable = m_pipelines.integrateHardwareAvailable() ||
                                             m_pipelines.wavefrontIntersectHardware() != nil;
    snapshot.accelerationTraversalCoverage =
        JoinTraversalCoverage({
            TraversalCoverageEntry("primary",
                                   traversalDecision(PathTracer::TraversalQueryKind::PrimaryVisibility,
                                                     primaryPipelineAvailable),
                                   wavefrontMode ? "wavefront_intersect" : "megakernel_integrate"),
            TraversalCoverageEntry("continuation",
                                   traversalDecision(PathTracer::TraversalQueryKind::ContinuationRay,
                                                     continuationPipelineAvailable),
                                   wavefrontMode ? "wavefront_intersect" : "megakernel_integrate"),
            TraversalCoverageEntry("shadow",
                                   traversalDecision(PathTracer::TraversalQueryKind::ShadowRay,
                                                     shadowPipelineAvailable),
                                   wavefrontMode ? "wavefront_shadow" : "megakernel_integrate"),
            TraversalCoverageEntry("restir_di_visibility",
                                   traversalDecision(PathTracer::TraversalQueryKind::RestirDiVisibility,
                                                     restirPipelineAvailable),
                                   wavefrontMode ? "wavefront_direct_lighting"
                                                 : "megakernel_integrate"),
            TraversalCoverageEntry("radiance_cache_query",
                                   traversalDecision(PathTracer::TraversalQueryKind::RadianceCacheQuery,
                                                     radianceCachePipelineAvailable),
                                   "prototype_cache_lookup_uses_selected_transport_backend"),
            TraversalCoverageEntry("debug_probe",
                                   traversalDecision(PathTracer::TraversalQueryKind::DebugProbe,
                                                     debugProbePipelineAvailable),
                                   "path_debug_or_parity_probe"),
        });
    snapshot.renderExecutionMode = m_performanceStats.renderExecutionMode;
    snapshot.wavefrontSchedulingPolicy = m_performanceStats.wavefrontSchedulingPolicy;
    snapshot.wavefrontCompactionEnabled = m_performanceStats.wavefrontCompactionEnabled;
    snapshot.currentAllocatedBytes = m_performanceStats.currentAllocatedBytes;
    snapshot.recommendedMaxWorkingSetBytes = m_performanceStats.recommendedMaxWorkingSetBytes;
    snapshot.totalComputeDispatchCount = m_performanceStats.totalComputeDispatchCount;
    snapshot.integrationDispatchCount = m_performanceStats.integrationDispatchCount;
    snapshot.presentationDispatchCount = m_performanceStats.presentationDispatchCount;
    snapshot.wavefrontResetDispatchCount = m_performanceStats.wavefrontResetDispatchCount;
    snapshot.wavefrontGenerateDispatchCount = m_performanceStats.wavefrontGenerateDispatchCount;
    snapshot.wavefrontBuildDispatchArgsDispatchCount =
        m_performanceStats.wavefrontBuildDispatchArgsDispatchCount;
    snapshot.wavefrontCompactQueueDispatchCount =
        m_performanceStats.wavefrontCompactQueueDispatchCount;
    snapshot.wavefrontPrepareDispatchCount = m_performanceStats.wavefrontPrepareDispatchCount;
    snapshot.wavefrontIntersectDispatchCount = m_performanceStats.wavefrontIntersectDispatchCount;
    snapshot.wavefrontShadeDispatchCount = m_performanceStats.wavefrontShadeDispatchCount;
    snapshot.wavefrontShadowDispatchCount = m_performanceStats.wavefrontShadowDispatchCount;
    snapshot.wavefrontSwapDispatchCount = m_performanceStats.wavefrontSwapDispatchCount;
    snapshot.wavefrontAccumulateDispatchCount = m_performanceStats.wavefrontAccumulateDispatchCount;
    snapshot.wavefrontQueueBytesTotal = m_performanceStats.wavefrontQueueBytesTotal;
    snapshot.wavefrontBudgetBytes = m_performanceStats.wavefrontBudgetBytes;
    snapshot.wavefrontBudgetUsagePercent = m_performanceStats.wavefrontBudgetUsagePercent;
    const bool wavefrontExecution =
        m_settings.executionMode == PathTracer::RenderSettings::ExecutionMode::Wavefront;
    const bool guardedShadeIndirect =
        wavefrontExecution &&
        (m_settings.wavefrontShadeIndirectEnabled || WavefrontShadeIndirectEnabled()) &&
        m_settings.volumeTransportMode == PathTracer::RenderSettings::VolumeTransportMode::Off;
    const bool guardedShadeIndirectProbe =
        wavefrontExecution &&
        (m_settings.wavefrontShadeIndirectProbeEnabled || WavefrontShadeIndirectProbeEnabled());
    const bool guardedShadeSurfaceProbe =
        wavefrontExecution &&
        (m_settings.wavefrontShadeSurfaceProbeEnabled || WavefrontShadeSurfaceProbeEnabled());
    const bool guardedShadeMetadataProbe =
        wavefrontExecution &&
        (m_settings.wavefrontShadeMetadataProbeEnabled || WavefrontShadeMetadataProbeEnabled());
    const bool guardedShadeScalarProbe =
        wavefrontExecution &&
        (m_settings.wavefrontShadeScalarProbeEnabled || WavefrontShadeScalarProbeEnabled());
    const bool guardedShadeBsdfProbe =
        wavefrontExecution &&
        (m_settings.wavefrontShadeBsdfProbeEnabled || WavefrontShadeBsdfProbeEnabled());
    const bool guardedShadeClosureProbe =
        wavefrontExecution &&
        (m_settings.wavefrontShadeClosureProbeEnabled || WavefrontShadeClosureProbeEnabled());
    const bool guardedShadowIndirect =
        wavefrontExecution &&
        (m_settings.wavefrontShadowIndirectEnabled || WavefrontShadowIndirectEnabled());
    snapshot.wavefrontIntersectDispatchMode =
        wavefrontExecution ? "active_count_indirect" : "disabled_non_wavefront";
    snapshot.wavefrontShadeDispatchMode =
        guardedShadeIndirect
            ? "split_resolved_surface_active_count_indirect"
            : (wavefrontExecution ? "direct_grid_exact_platform_limited" : "disabled_non_wavefront");
    snapshot.wavefrontShadowDispatchMode =
        guardedShadowIndirect
            ? "guarded_active_count_indexed_indirect"
            : (wavefrontExecution ? "direct_grid_sparse_storage" : "disabled_non_wavefront");
    snapshot.wavefrontQueueStoragePolicySummary =
        wavefrontExecution
            ? "active/path queues physical_compact when compaction is enabled; shadow queue physical_sparse"
            : "metadata_only";
    snapshot.wavefrontM1BridgeStatus =
        guardedShadeIndirect
            ? "M.1 reframed closure diagnostic active: shade is split into active-count indirect surface/material resolution plus active-count indirect resolved continuation by --wavefront-shade-indirect=1 or PT_ENABLE_WAVEFRONT_SHADE_INDIRECT=1; this remains a default-off Code 8 diagnostic and is not original shade active-count closure"
            : (guardedShadowIndirect
                   ? "M.1 reframed closure shadow guard active: compact shadow index sidecar drives guarded active-count indexed shadow dispatch; guarded shadow remains default-off/not promoted and original shade indirect remains diagnostic"
                   : ((guardedShadeIndirectProbe || guardedShadeSurfaceProbe || guardedShadeMetadataProbe || guardedShadeScalarProbe || guardedShadeClosureProbe || guardedShadeBsdfProbe)
                        ? "M.1 reframed closure probe active: non-mutating shade active-count indirect probe is enabled before production direct-grid shade; production shade remains exact direct-grid platform-limited"
                   : (wavefrontExecution
                          ? "Milestone M.1 closed under the 2026-06-07 reframed stage-specific scheduling contract: intersect is active-count indirect, production shade is exact direct-grid platform-limited with residual metrics, default shadow is direct-grid sparse storage, and original shade active-count indirect remains a default-off Code 8 diagnostic"
                          : "wavefront bridge inactive for megakernel execution")));
    snapshot.restirDiPathStatus = m_performanceStats.restirDiPathStatus;
    snapshot.transportMemoryBytesTotal = m_renderLoop.transportMemoryBytesTotal();
    snapshot.transportMemoryBytesPrivate = m_renderLoop.transportMemoryBytesPrivate();
    snapshot.transportMemoryBytesShared = m_renderLoop.transportMemoryBytesShared();
    snapshot.transportMemoryBytesStaging = m_renderLoop.transportMemoryBytesStaging();
    snapshot.transportMemoryRecordCount = m_renderLoop.transportMemoryRecordCount();
    snapshot.transportMemoryAllocatorBackedRecordCount =
        m_renderLoop.transportMemoryAllocatorBackedRecordCount();
    snapshot.transportMemoryFrameGraphBackedRecordCount =
        m_renderLoop.transportMemoryFrameGraphBackedRecordCount();
    snapshot.transportMemoryOwnershipGapRecordCount =
        m_renderLoop.transportMemoryOwnershipGapRecordCount();
    snapshot.transportMemoryInvalidatedRecordCount =
        m_renderLoop.transportMemoryInvalidatedRecordCount();
    const auto& transportMemory = m_renderLoop.transportMemoryRegistry().records();
    snapshot.transportMemoryNames.reserve(transportMemory.size());
    snapshot.transportMemoryKinds.reserve(transportMemory.size());
    snapshot.transportMemoryOwners.reserve(transportMemory.size());
    snapshot.transportMemoryTargetOwners.reserve(transportMemory.size());
    snapshot.transportMemoryStorage.reserve(transportMemory.size());
    snapshot.transportMemoryTargetStorage.reserve(transportMemory.size());
    snapshot.transportMemoryHistory.reserve(transportMemory.size());
    snapshot.transportMemoryDebugReadback.reserve(transportMemory.size());
    snapshot.transportMemoryLastInvalidations.reserve(transportMemory.size());
    snapshot.transportMemoryByteSizeFormulas.reserve(transportMemory.size());
    snapshot.transportMemoryFeatureGates.reserve(transportMemory.size());
    snapshot.transportMemoryMigrationRisks.reserve(transportMemory.size());
    snapshot.transportMemoryBytes.reserve(transportMemory.size());
    snapshot.transportMemoryWidths.reserve(transportMemory.size());
    snapshot.transportMemoryHeights.reserve(transportMemory.size());
    snapshot.transportMemoryDepths.reserve(transportMemory.size());
    snapshot.transportMemoryInvalidationCounts.reserve(transportMemory.size());
    snapshot.transportMemoryHotPath.reserve(transportMemory.size());
    snapshot.transportMemoryTemporaryShared.reserve(transportMemory.size());
    snapshot.transportMemoryFrameGraphOwned.reserve(transportMemory.size());
    snapshot.transportMemoryAllocatorOwned.reserve(transportMemory.size());
    for (const auto& record : transportMemory) {
        snapshot.transportMemoryNames.push_back(record.name);
        snapshot.transportMemoryKinds.push_back(PathTracer::TransportMemoryKindLabel(record.kind));
        snapshot.transportMemoryOwners.push_back(PathTracer::TransportMemoryOwnerLabel(record.owner));
        snapshot.transportMemoryTargetOwners.push_back(
            PathTracer::TransportMemoryOwnerLabel(record.targetOwner));
        snapshot.transportMemoryStorage.push_back(
            PathTracer::TransportMemoryStorageClassLabel(record.storage));
        snapshot.transportMemoryTargetStorage.push_back(
            PathTracer::TransportMemoryStorageClassLabel(record.targetStorage));
        snapshot.transportMemoryHistory.push_back(
            PathTracer::TransportMemoryHistoryPolicyLabel(record.history));
        snapshot.transportMemoryDebugReadback.push_back(
            PathTracer::TransportMemoryDebugReadbackPolicyLabel(record.debug));
        snapshot.transportMemoryLastInvalidations.push_back(
            PathTracer::HistoryResetReasonLabel(record.lastInvalidationReason));
        snapshot.transportMemoryByteSizeFormulas.push_back(record.byteSizeFormula);
        snapshot.transportMemoryFeatureGates.push_back(record.featureGate);
        snapshot.transportMemoryMigrationRisks.push_back(record.migrationRisk);
        snapshot.transportMemoryBytes.push_back(record.bytes);
        snapshot.transportMemoryWidths.push_back(record.width);
        snapshot.transportMemoryHeights.push_back(record.height);
        snapshot.transportMemoryDepths.push_back(record.depthOrCellCount);
        snapshot.transportMemoryInvalidationCounts.push_back(record.invalidationCount);
        snapshot.transportMemoryHotPath.push_back(record.hotPath ? 1u : 0u);
        snapshot.transportMemoryTemporaryShared.push_back(record.temporaryShared ? 1u : 0u);
        snapshot.transportMemoryFrameGraphOwned.push_back(record.frameGraphOwned ? 1u : 0u);
        snapshot.transportMemoryAllocatorOwned.push_back(
            (record.transportMemoryOwned && record.ownedBuffer) ? 1u : 0u);
    }
    const auto& passGraph = m_renderLoop.lastPassGraph();
    const auto& passGraphExecution = m_renderLoop.lastPassGraphExecution();
    snapshot.passGraphVersion = passGraph.version;
    snapshot.passGraphCompiled = passGraphExecution.compiled;
    snapshot.passGraphCompiledExecutablePassCount =
        passGraphExecution.compiledExecutablePassCount;
    snapshot.passGraphCompiledSkippedPassCount =
        passGraphExecution.compiledSkippedPassCount;
    snapshot.passGraphCompiledUsedResourceCount =
        passGraphExecution.compiledUsedResourceCount;
    snapshot.passGraphAliasableTransientResourceCount =
        passGraphExecution.compiledAliasableTransientResourceCount;
    snapshot.passGraphTransientAliasPoolCount =
        passGraphExecution.compiledTransientAliasPoolCount;
    snapshot.passGraphResourceTransitionCount =
        passGraphExecution.compiledResourceTransitionCount;
    snapshot.passGraphRequiredBarrierCount =
        passGraphExecution.compiledRequiredBarrierCount;
    snapshot.passGraphWriteTransitionCount =
        passGraphExecution.compiledWriteTransitionCount;
    snapshot.historyResetReason =
        PathTracer::HistoryResetReasonLabel(m_renderLoop.lastFrameHistoryResetReason());
    snapshot.passGraphCompileWarnings = passGraphExecution.compileWarnings;
    snapshot.passGraphCompileErrors = passGraphExecution.compileErrors;
    snapshot.passGraphExecutedPasses = passGraphExecution.executedPasses;
    snapshot.passGraphSkippedPasses = passGraphExecution.skippedPasses;
    snapshot.passGraphFailedPasses = passGraphExecution.failedPasses;
    snapshot.passGraphTimingAvailable = passGraphExecution.passTimingAvailable;
    snapshot.passGraphTimingNames = passGraphExecution.passTimingNames;
    snapshot.passGraphTimingMs = passGraphExecution.passTimingMs;
    snapshot.passGraphNames.reserve(passGraph.passes.size());
    snapshot.passGraphTypes.reserve(passGraph.passes.size());
    snapshot.passGraphExecutions.reserve(passGraph.passes.size());
    snapshot.passGraphPipelines.reserve(passGraph.passes.size());
    snapshot.passGraphDispatches.reserve(passGraph.passes.size());
    snapshot.passGraphDebugLabels.reserve(passGraph.passes.size());
    snapshot.passGraphTimingLabels.reserve(passGraph.passes.size());
    snapshot.passGraphDebugPolicies.reserve(passGraph.passes.size());
    snapshot.passGraphTimingPolicies.reserve(passGraph.passes.size());
    for (const auto& pass : passGraph.passes) {
        snapshot.passGraphNames.push_back(pass.name);
        snapshot.passGraphTypes.push_back(PathTracer::RenderPassTypeLabel(pass.type));
        snapshot.passGraphExecutions.push_back(PathTracer::RenderPassExecutionLabel(pass.executionId));
        snapshot.passGraphPipelines.push_back(pass.pipelineKey);
        snapshot.passGraphDispatches.push_back(pass.dispatch.dimensions);
        snapshot.passGraphDebugLabels.push_back(pass.debugLabel);
        snapshot.passGraphTimingLabels.push_back(pass.timingLabel);
        snapshot.passGraphDebugPolicies.push_back(PathTracer::DebugCapturePolicyLabel(pass.debugPolicy));
        snapshot.passGraphTimingPolicies.push_back(PathTracer::TimingPolicyLabel(pass.timingPolicy));
        if (pass.executionId == PathTracer::RenderPassExecutionId::MlBackendNoOp ||
            pass.executionId == PathTracer::RenderPassExecutionId::MlBackendReconstructionTiny) {
            ++snapshot.mlBackendPassCount;
        }
    }
    snapshot.mlBackendMode = static_cast<uint32_t>(m_settings.mlBackendMode);
    snapshot.mlBackendRequested =
        m_settings.mlBackendMode != PathTracer::RenderSettings::MlBackendMode::Off;
    snapshot.mlBackendActive = m_renderLoop.mlBackendActive();
    snapshot.mlBackendNativeAccelerationAvailable =
        m_renderLoop.mlBackendNativeAccelerationAvailable();
    snapshot.mlBackendProvider = m_renderLoop.mlBackendProvider();
    snapshot.mlBackendProviderVersion = m_renderLoop.mlBackendProviderVersion();
    snapshot.mlBackendTensorContract = m_renderLoop.mlBackendTensorContract();
    snapshot.mlBackendFallbackReason = m_renderLoop.mlBackendFallbackReason();
    snapshot.mlBackendConfidence = m_renderLoop.mlBackendConfidence();
    snapshot.mlBackendBiasRisk = m_renderLoop.mlBackendBiasRisk();
    snapshot.mlBackendPassCount = m_renderLoop.mlBackendDispatchCount();
    snapshot.mlModelPackagePath = m_settings.mlModelPackagePath;
    const auto& pipelineReport = m_pipelines.compilationReport();
    snapshot.pipelineCompilationAvailable = pipelineReport.available;
    snapshot.pipelineRuntimeSourceCompilation = pipelineReport.runtimeSourceCompilation;
    snapshot.pipelineFunctionConstantsUsed = pipelineReport.functionConstantsUsed;
    snapshot.pipelineMetalBinaryArchiveUsed = pipelineReport.metalBinaryArchiveUsed;
    snapshot.pipelineMetalBinaryArchiveSerialized = pipelineReport.metalBinaryArchiveSerialized;
    snapshot.pipelineHarvestedCompilationReady = pipelineReport.harvestedCompilationReady;
    snapshot.pipelineShaderSourceBytes = pipelineReport.shaderSourceBytes;
    snapshot.pipelineLibraryCompileMs = pipelineReport.libraryCompileMs;
    snapshot.pipelineComputePipelineCount = pipelineReport.computePipelineCount;
    snapshot.pipelineRenderPipelineCount = pipelineReport.renderPipelineCount;
    snapshot.pipelineFailedPipelineCount = pipelineReport.failedPipelineCount;
    snapshot.pipelineCacheStrategy = pipelineReport.cacheStrategy;
    snapshot.pipelineSpecializationStrategy = pipelineReport.specializationStrategy;
    snapshot.pipelineBinaryArchivePath = pipelineReport.binaryArchivePath;
    snapshot.pipelineCompileKeys.reserve(pipelineReport.records.size());
    snapshot.pipelineCompileFunctions.reserve(pipelineReport.records.size());
    snapshot.pipelineCompileStages.reserve(pipelineReport.records.size());
    snapshot.pipelineCompileMs.reserve(pipelineReport.records.size());
    snapshot.pipelineCompileSuccess.reserve(pipelineReport.records.size());
    snapshot.pipelineCompileRayTracingFlags.reserve(pipelineReport.records.size());
    snapshot.pipelineCompileSpecializations.reserve(pipelineReport.records.size());
    for (const auto& record : pipelineReport.records) {
        snapshot.pipelineCompileKeys.push_back(record.key);
        snapshot.pipelineCompileFunctions.push_back(record.functionName);
        snapshot.pipelineCompileStages.push_back(record.stage);
        snapshot.pipelineCompileMs.push_back(record.compileMs);
        snapshot.pipelineCompileSuccess.push_back(record.success ? 1u : 0u);
        snapshot.pipelineCompileRayTracingFlags.push_back(record.rayTracingSupportFlag ? 1u : 0u);
        snapshot.pipelineCompileSpecializations.push_back(record.specialization);
    }
    snapshot.passGraphResourceNames.reserve(passGraph.resources.size());
    snapshot.passGraphResourceLifetimes.reserve(passGraph.resources.size());
    snapshot.passGraphResourceStorage.reserve(passGraph.resources.size());
    snapshot.passGraphResourceTargetStorage.reserve(passGraph.resources.size());
    snapshot.passGraphResourceSizeFormulas.reserve(passGraph.resources.size());
    snapshot.passGraphResourceDebugLabels.reserve(passGraph.resources.size());
    snapshot.passGraphResourceCurrentOwners.reserve(passGraph.resources.size());
    snapshot.passGraphResourceTargetOwners.reserve(passGraph.resources.size());
    snapshot.passGraphResourceFeatureGates.reserve(passGraph.resources.size());
    snapshot.passGraphResourceDebugReadbackPolicies.reserve(passGraph.resources.size());
    snapshot.passGraphResourceClearLoadPolicies.reserve(passGraph.resources.size());
    snapshot.passGraphResourceMigrationRisks.reserve(passGraph.resources.size());
    snapshot.passGraphResourceFirstPasses.reserve(passGraph.resources.size());
    snapshot.passGraphResourceLastPasses.reserve(passGraph.resources.size());
    snapshot.passGraphResourceAliasPools.reserve(passGraph.resources.size());
    snapshot.passGraphResourceUsed.reserve(passGraph.resources.size());
    snapshot.passGraphResourceAliasable.reserve(passGraph.resources.size());
    snapshot.passGraphResourceHotPath.reserve(passGraph.resources.size());
    snapshot.passGraphResourceTemporaryShared.reserve(passGraph.resources.size());
    for (size_t i = 0; i < passGraph.resources.size(); ++i) {
        const auto& resource = passGraph.resources[i];
        snapshot.passGraphResourceNames.push_back(resource.name);
        snapshot.passGraphResourceLifetimes.push_back(PathTracer::ResourceLifetimeLabel(resource.lifetime));
        snapshot.passGraphResourceStorage.push_back(PathTracer::StorageClassLabel(resource.storageClass));
        snapshot.passGraphResourceTargetStorage.push_back(
            PathTracer::StorageClassLabel(resource.targetStorageClass));
        snapshot.passGraphResourceSizeFormulas.push_back(resource.sizeFormula);
        snapshot.passGraphResourceDebugLabels.push_back(resource.debugLabel);
        snapshot.passGraphResourceCurrentOwners.push_back(resource.currentOwner);
        snapshot.passGraphResourceTargetOwners.push_back(resource.targetOwner);
        snapshot.passGraphResourceFeatureGates.push_back(resource.featureGate);
        snapshot.passGraphResourceDebugReadbackPolicies.push_back(resource.debugReadbackPolicy);
        snapshot.passGraphResourceClearLoadPolicies.push_back(resource.clearLoadPolicy);
        snapshot.passGraphResourceMigrationRisks.push_back(resource.migrationRisk);
        snapshot.passGraphResourceHotPath.push_back(resource.hotPath ? 1u : 0u);
        snapshot.passGraphResourceTemporaryShared.push_back(resource.temporaryShared ? 1u : 0u);
        if (i < passGraphExecution.resourcePlans.size()) {
            const auto& plan = passGraphExecution.resourcePlans[i];
            snapshot.passGraphResourceFirstPasses.push_back(plan.firstPassIndex);
            snapshot.passGraphResourceLastPasses.push_back(plan.lastPassIndex);
            snapshot.passGraphResourceAliasPools.push_back(plan.aliasPoolIndex);
            snapshot.passGraphResourceUsed.push_back(plan.used ? 1u : 0u);
            snapshot.passGraphResourceAliasable.push_back(plan.aliasable ? 1u : 0u);
        } else {
            snapshot.passGraphResourceFirstPasses.push_back(-1);
            snapshot.passGraphResourceLastPasses.push_back(-1);
            snapshot.passGraphResourceAliasPools.push_back(-1);
            snapshot.passGraphResourceUsed.push_back(0u);
            snapshot.passGraphResourceAliasable.push_back(0u);
        }
    }
    snapshot.passGraphTransitionPassIndices.reserve(passGraphExecution.resourceTransitions.size());
    snapshot.passGraphTransitionPassNames.reserve(passGraphExecution.resourceTransitions.size());
    snapshot.passGraphTransitionResourceNames.reserve(passGraphExecution.resourceTransitions.size());
    snapshot.passGraphTransitionPreviousAccesses.reserve(passGraphExecution.resourceTransitions.size());
    snapshot.passGraphTransitionAccesses.reserve(passGraphExecution.resourceTransitions.size());
    snapshot.passGraphTransitionFirstUse.reserve(passGraphExecution.resourceTransitions.size());
    snapshot.passGraphTransitionRequiresBarrier.reserve(passGraphExecution.resourceTransitions.size());
    snapshot.passGraphTransitionWritesResource.reserve(passGraphExecution.resourceTransitions.size());
    for (const auto& transition : passGraphExecution.resourceTransitions) {
        snapshot.passGraphTransitionPassIndices.push_back(transition.passIndex);
        snapshot.passGraphTransitionPassNames.push_back(transition.passName);
        snapshot.passGraphTransitionResourceNames.push_back(transition.resourceName);
        snapshot.passGraphTransitionPreviousAccesses.push_back(
            PathTracer::ResourceAccessLabel(transition.previousAccess));
        snapshot.passGraphTransitionAccesses.push_back(
            PathTracer::ResourceAccessLabel(transition.access));
        snapshot.passGraphTransitionFirstUse.push_back(transition.firstUse ? 1u : 0u);
        snapshot.passGraphTransitionRequiresBarrier.push_back(transition.requiresBarrier ? 1u : 0u);
        snapshot.passGraphTransitionWritesResource.push_back(transition.writesResource ? 1u : 0u);
    }

    id<MTLBuffer> statsBuffer = m_renderLoop.statsBuffer();
    if (!statsBuffer || ![statsBuffer contents]) {
        return snapshot;
    }

    const auto* stats = reinterpret_cast<const PathtraceStats*>([statsBuffer contents]);
    static_assert(PathTracerShaderTypes::kSssWalkStatCount == 6u, "sss walk stat layout mismatch");
    snapshot.sssMaxSteps = m_settings.sssMaxSteps;
    snapshot.sssWalkRoulette = m_settings.sssWalkRoulette;
    snapshot.sssWalkRouletteCap = PathTracer::SubsurfaceWalkRouletteCap(m_settings);
    const auto& sssScene = activeSceneResources();
    const uint32_t sssMaterialCount = std::min(sssScene.materialCount(), PathTracerShaderTypes::kMaxMaterials);
    for (uint32_t m = 0u; m < sssMaterialCount; ++m) {
        RuntimeStatsSnapshot::SssWalkMaterialStats entry;
        for (uint32_t i = 0u; i < PathTracerShaderTypes::kSssWalkStatCount; ++i) {
            const auto& counter = stats->sssWalkStats[m * PathTracerShaderTypes::kSssWalkStatCount + i];
            entry.stats[i] = (static_cast<uint64_t>(counter.hi) << 32u) | static_cast<uint64_t>(counter.lo);
            snapshot.sssWalkStats[i] += entry.stats[i];
        }
        if (entry.stats[PathTracerShaderTypes::kSssWalkStatWalks] > 0u) {
            entry.material = sssScene.materialName(m);
            snapshot.sssWalkMaterials.push_back(std::move(entry));
        }
    }
    const uint64_t primaryRayCount = static_cast<uint64_t>(stats->primaryRayCount);
    const uint64_t hardwareRayCount = static_cast<uint64_t>(stats->hardwareRayCount);
    const uint64_t shadowRayCount = static_cast<uint64_t>(stats->shadowRayCount);
    snapshot.primaryRayCount = primaryRayCount;
    snapshot.hardwareRayCount = hardwareRayCount;
    snapshot.pathSegmentCount = primaryRayCount + hardwareRayCount;
    snapshot.shadowRayCount = shadowRayCount;
    snapshot.tracedRayCount = snapshot.pathSegmentCount + shadowRayCount;
    snapshot.wavefrontPrimaryGeneratedCount =
        static_cast<uint64_t>(stats->wavefrontPrimaryGeneratedCount);
    snapshot.wavefrontIntersectProcessedCount =
        static_cast<uint64_t>(stats->wavefrontIntersectProcessedCount);
    snapshot.wavefrontShadeProcessedCount =
        static_cast<uint64_t>(stats->wavefrontShadeProcessedCount);
    snapshot.wavefrontShadowProcessedCount =
        static_cast<uint64_t>(stats->wavefrontShadowProcessedCount);
    snapshot.wavefrontNextRayEnqueueCount =
        static_cast<uint64_t>(stats->wavefrontNextRayEnqueueCount);
    snapshot.wavefrontShadowRayEnqueueCount =
        static_cast<uint64_t>(stats->wavefrontShadowRayEnqueueCount);
    for (uint32_t i = 0u; i < PerformanceStats::kWavefrontQueueMetricCount; ++i) {
        snapshot.wavefrontQueueActiveCounts[i] = m_performanceStats.wavefrontQueueActiveCounts[i];
        snapshot.wavefrontQueuePeakActiveCounts[i] =
            m_performanceStats.wavefrontQueuePeakActiveCounts[i];
        snapshot.wavefrontQueueCapacities[i] = m_performanceStats.wavefrontQueueCapacities[i];
        snapshot.wavefrontQueueOverflowCounts[i] =
            m_performanceStats.wavefrontQueueOverflowCounts[i];
        snapshot.wavefrontQueueOccupancyRatios[i] =
            m_performanceStats.wavefrontQueueOccupancyRatios[i];
        snapshot.wavefrontQueuePeakOccupancyRatios[i] =
            m_performanceStats.wavefrontQueuePeakOccupancyRatios[i];
    }
    snapshot.wavefrontQueueCompactionCostMs = m_performanceStats.wavefrontQueueCompactionCostMs;

    const uint64_t pathCount =
        static_cast<uint64_t>(m_performanceStats.renderWidth) *
        static_cast<uint64_t>(m_performanceStats.renderHeight) *
        static_cast<uint64_t>(snapshot.sampleCount);
    if (pathCount > 0u) {
        snapshot.averageBounceDepth =
            static_cast<double>(snapshot.pathSegmentCount) / static_cast<double>(pathCount);
    }
    snapshot.available = true;
    return snapshot;
}

void MetalRenderer::Impl::handleSaveExrRequest(const std::string& path) {
    if (path.empty()) {
        m_overlay.notifySaveExrResult(false, "Invalid save path");
        NSLog(@"[Output] Save EXR aborted: empty path");
        return;
    }
    // A UI-only wait frame (scene load, pipeline compile) can consume the request after a reset. The accumulation
    // textures then still hold the previous scene or view, so a save would write that image as this one.
    if (m_accumulation.sampleCount() == 0) {
        m_overlay.notifySaveExrResult(false, "Not saved: no samples since the last reset");
        NSLog(@"[Output] Save EXR refused: 0 samples since the last reset (the textures hold the previous image)");
        return;
    }

    const CFAbsoluteTime saveStart = CFAbsoluteTimeGetCurrent();
    std::vector<float> linearRGB;
    std::vector<float> sampleCounts;
    uint32_t width = 0;
    uint32_t height = 0;
    if (!captureAverageImage(linearRGB, width, height, &sampleCounts) || width == 0 || height == 0) {
        m_overlay.notifySaveExrResult(false, "No accumulation data");
        NSLog(@"[Output] Save EXR failed: no accumulation data available");
        return;
    }

    const size_t pixelCount = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (linearRGB.size() != pixelCount * 3ull) {
        m_overlay.notifySaveExrResult(false, "Unexpected buffer size");
        NSLog(@"[Output] Save EXR failed: unexpected RGB buffer size");
        return;
    }

    std::vector<float> rgba(pixelCount * 4ull);
    for (size_t i = 0; i < pixelCount; ++i) {
        rgba[4 * i + 0] = linearRGB[3 * i + 0];
        rgba[4 * i + 1] = linearRGB[3 * i + 1];
        rgba[4 * i + 2] = linearRGB[3 * i + 2];
        // The image is opaque; per-pixel sample counts go in the separate SAMPLES channel.
        rgba[4 * i + 3] = 1.0f;
    }

    const bool hasSamples = !sampleCounts.empty();
    bool success = false;
    namespace fs = std::filesystem;
    fs::path targetPath(path);
    std::error_code dirEc;
    if (!targetPath.has_parent_path()) {
        targetPath = fs::path("renders") / targetPath;
    }
    fs::path parent = targetPath.parent_path();
    if (!parent.empty()) {
        fs::create_directories(parent, dirEc);
    }

    if (hasSamples) {
        success = PathTracer::ImageWriter::WriteEXR_Multilayer(targetPath.string().c_str(),
                                                               rgba.data(),
                                                               static_cast<int>(width),
                                                               static_cast<int>(height),
                                                               sampleCounts.data(),
                                                               "Linear sRGB");
    } else {
        success = PathTracer::ImageWriter::WriteEXR(targetPath.string().c_str(),
                                                    rgba.data(),
                                                    static_cast<int>(width),
                                                    static_cast<int>(height),
                                                    "Linear sRGB");
    }

    PathTracer::FrameGapEvents::record("EXR save %s in %.0f ms", success ? "written" : "failed",
                                       (CFAbsoluteTimeGetCurrent() - saveStart) * 1000.0);
    if (success) {
        NSLog(@"[Output] Saved EXR to %s (%ux%u%s)",
              targetPath.string().c_str(),
              width,
              height,
              hasSamples ? " + SAMPLES" : "");
        std::string status = "Saved " + std::to_string(width) + "x" + std::to_string(height) + " EXR to ";
        status += targetPath.string();
        if (hasSamples) {
            status += " (+SAMPLES)";
        }
        m_overlay.notifySaveExrResult(true, status);
    } else {
        NSLog(@"[Output] Failed to save EXR to %s", targetPath.string().c_str());
        m_overlay.notifySaveExrResult(false, "Failed to save EXR");
    }
}

bool MetalRenderer::Impl::exportToPPM(const char* filepath) {
    if (!filepath) {
        NSLog(@"Invalid filepath for PPM export");
        return false;
    }
    if (m_accumulation.sampleCount() == 0) {
        NSLog(@"PPM export refused: 0 samples since the last reset (the textures hold the previous image)");
        return false;
    }

    std::vector<float> linearRGB;
    uint32_t width = 0;
    uint32_t height = 0;
    if (!captureAverageImage(linearRGB, width, height, nullptr)) {
        NSLog(@"No render data to export");
        return false;
    }

    PathTracer::TonemapSettings tonemap{};
    tonemap.tonemapMode = 1;
    tonemap.acesVariant = 0;
    tonemap.exposure = 0.0f;
    tonemap.reinhardWhitePoint = 1.5f;

    std::string error;
    if (!PathTracer::WriteImage(std::string(filepath), PathTracer::ImageFileFormat::PPM,
                                linearRGB.data(), width, height, tonemap, &error)) {
        if (!error.empty()) {
            NSLog(@"PPM export failed: %s", error.c_str());
        }
        return false;
    }

    NSLog(@"Successfully exported PPM to: %s (%ux%u, %u samples)",
          filepath, width, height, m_accumulation.sampleCount());
    return true;
}

void MetalRenderer::Impl::shutdown() {
    if (m_shutdown) {
        return;
    }
    m_shutdown = true;
    flushFrameGapSummary("shutdown");
    cancelPendingSceneLoad();
    m_sceneLoadWorkerActive = false;

    if (m_backingChangeObserver) {
        [[NSNotificationCenter defaultCenter] removeObserver:m_backingChangeObserver];
        m_backingChangeObserver = nil;
        m_context.setBackingChangeObserver(nil);
    }
    if (m_windowResizeObserver) {
        [[NSNotificationCenter defaultCenter] removeObserver:m_windowResizeObserver];
        m_windowResizeObserver = nil;
    }
    if (m_windowMoveObserver) {
        [[NSNotificationCenter defaultCenter] removeObserver:m_windowMoveObserver];
        m_windowMoveObserver = nil;
    }
    if (m_windowWillMoveObserver) {
        [[NSNotificationCenter defaultCenter] removeObserver:m_windowWillMoveObserver];
        m_windowWillMoveObserver = nil;
    }

    // The last path frame can still read stats and the active scene after the GPU drains. In ~Impl, weakSelf
    // can no longer lock to read them or clear the flag, and the last owner may be the handler itself.
    // Keep the bounded drain in that case to avoid waiting on the completion thread from inside a handler.
    // Headless also takes the bounded drain, as it did before the quit wait.
    const bool awaitLastPathFrame = !m_options.headless && !weak_from_this().expired();
    if (!m_options.headless && !awaitLastPathFrame) {
        NSLog(@"[Shutdown] window renderer shut down from ~Impl: the drain waits up to 500 ms for the GPU, and the last path frame's completion handler is not awaited");
    }
    if (awaitLastPathFrame) {
        waitForFramesInFlightBeforeSceneRelease("renderer shutdown");
    } else if (auto queue = m_context.commandQueue()) {
        id<MTLCommandBuffer> drain = [queue commandBuffer];
        if (drain) {
            drain.label = @"Renderer Shutdown Drain";
            [drain commit];

            const double waitStart = CFAbsoluteTimeGetCurrent();
            while (true) {
                const MTLCommandBufferStatus status = drain.status;
                if (status == MTLCommandBufferStatusCompleted ||
                    status == MTLCommandBufferStatusError) {
                    break;
                }
                const double elapsedMs = (CFAbsoluteTimeGetCurrent() - waitStart) * 1000.0;
                if (elapsedMs > 500.0) {
                    NSLog(@"[Shutdown] skipping drain wait after %.0fms (status=%ld)",
                          elapsedMs,
                          static_cast<long>(status));
                    break;
                }
                [NSThread sleepForTimeInterval:0.001];
            }
        }
    }

    writeInteractiveStatsJson();

    if (m_sourcePipelines) {
        m_sourcePipelines->shutdown();
        m_sourcePipelines.reset();
    }
    m_pipelines.shutdown();
#if HAS_IMGUI
    if (m_overlayInitialized) {
        m_overlay.shutdown();
        m_overlayInitialized = false;
    }
#endif

    // Joins the OIDN worker thread (cancelling a running denoise) before the Metal objects go away.
    m_denoiser.shutdown();
    m_renderLoop.shutdown();
    m_loadedSceneResources.reset();
    m_sceneResources.clear();
    m_accumulation.teardown();
    m_sceneLoadWorkerQueue = nullptr;

    m_context.shutdown();
}

MetalRenderer::Impl::~Impl() {
    shutdown();
}

MetalRenderer::MetalRenderer() : m_impl(std::make_shared<Impl>()) {}
MetalRenderer::~MetalRenderer() = default;

bool MetalRenderer::init(void* windowHandle, const MetalRendererOptions& options) {
    // Headless mode doesn't require a window
    if (!options.headless && !windowHandle) {
        return false;
    }

    NSWindow* window = nullptr;
    if (windowHandle) {
        window = (__bridge NSWindow*)windowHandle;
        ConfigureCenteredWindowTitle(window, options.windowTitle);
    }
    return m_impl->initialize(window, options);
}

void MetalRenderer::drawFrame(std::string* budgetError) {
    if (budgetError) {
        budgetError->clear();
    }
    if (m_impl) {
        @autoreleasepool {
            m_impl->drawFrame(budgetError);
        }
    }
}

void MetalRenderer::resize(int width, int height) {
    if (m_impl) {
        m_impl->resize(width, height);
    }
}

void MetalRenderer::resetAccumulation() {
    if (m_impl) {
        m_impl->resetAccumulation();
    }
}

std::string MetalRenderer::liveFeatureGates() {
    return m_impl ? m_impl->liveFeatureGates() : std::string();
}

void MetalRenderer::setTonemapMode(uint32_t mode) {
    if (m_impl) {
        m_impl->setTonemapMode(mode);
    }
}

void MetalRenderer::setPresentationEnabled(bool enabled) {
    if (m_impl) {
        m_impl->setPresentationEnabled(enabled);
    }
}

bool MetalRenderer::isPresentationEnabled() const {
    if (!m_impl) {
        return false;
    }
    return m_impl->presentationEnabled();
}

void MetalRenderer::togglePresentationUIPanels() {
    if (m_impl) {
        m_impl->togglePresentationUIPanels();
    }
}

void MetalRenderer::shutdown() {
    if (m_impl) {
        m_impl->shutdown();
    }
}

bool MetalRenderer::exportToPPM(const char* filepath) {
    if (m_impl) {
        return m_impl->exportToPPM(filepath);
    }
    return false;
}

bool MetalRenderer::loadSceneFromPath(const char* path) {
    if (!m_impl || !path) {
        return false;
    }
    return m_impl->loadSceneFromPath(path);
}

bool MetalRenderer::useSceneResources(PathTracer::SceneResources& resources, const char* identifier) {
    if (!m_impl) {
        return false;
    }
    return m_impl->useSceneResources(resources, identifier ? std::string(identifier) : std::string{});
}

bool MetalRenderer::setScene(const char* identifier) {
    if (!m_impl || !identifier) {
        return false;
    }
    std::string idStr(identifier);
    if (idStr.find('/') != std::string::npos || idStr.find(".scene") != std::string::npos) {
        return m_impl->loadSceneFromPath(idStr);
    }
    return m_impl->loadScene(idStr);
}

std::vector<std::string> MetalRenderer::sceneIdentifiers() const {
    if (!m_impl) {
        return {};
    }
    return m_impl->sceneIdentifiers();
}

PathTracer::RenderSettings MetalRenderer::settings() const {
    if (!m_impl) {
        return PathTracer::RenderSettings{};
    }
    return m_impl->currentSettings();
}

void MetalRenderer::applySettings(const PathTracer::RenderSettings& settings, bool resetAccumulation) {
    if (m_impl) {
        m_impl->applySettings(settings, resetAccumulation);
    }
}

void MetalRenderer::setSamplesPerFrame(uint32_t samples) {
    if (m_impl) {
        m_impl->setSamplesPerFrame(samples);
    }
}

bool MetalRenderer::exportAccumulationState(PathTracer::AccumulationState& state, std::string& error) {
    if (!m_impl) {
        error = "Metal renderer is not initialized";
        return false;
    }
    return m_impl->exportAccumulationState(state, error);
}

void MetalRenderer::setPendingAccumulationImport(PathTracer::AccumulationState state) {
    if (m_impl) {
        m_impl->setPendingAccumulationImport(std::move(state));
    }
}

bool MetalRenderer::importAccumulationStateNow(PathTracer::AccumulationState state, std::string& error) {
    if (!m_impl) {
        error = "Metal renderer is not initialized";
        return false;
    }
    return m_impl->importAccumulationStateNow(std::move(state), error);
}

std::string MetalRenderer::accumulationImportError() const {
    return m_impl ? m_impl->accumulationImportError() : std::string("Metal renderer is not initialized");
}

uint32_t MetalRenderer::sampleCount() const {
    if (!m_impl) {
        return 0;
    }
    return m_impl->sampleCount();
}

bool MetalRenderer::captureAverageImage(std::vector<float>& outLinearRGB,
                                        uint32_t& width,
                                        uint32_t& height,
                                        std::vector<float>* outSampleCounts) {
    if (!m_impl) {
        return false;
    }
    return m_impl->captureAverageImage(outLinearRGB, width, height, outSampleCounts);
}

bool MetalRenderer::captureRawImage(std::vector<float>& outLinearRGB,
                                    uint32_t& width,
                                    uint32_t& height,
                                    std::vector<float>* outSampleCounts) {
    if (!m_impl) {
        return false;
    }
    return m_impl->captureRawImage(outLinearRGB, width, height, outSampleCounts);
}

bool MetalRenderer::captureAuxiliaryImages(std::vector<float>* outAlbedoRGB,
                                           std::vector<float>* outNormalRGB,
                                           uint32_t& width,
                                           uint32_t& height) {
    if (!m_impl) {
        return false;
    }
    return m_impl->captureAuxiliaryImages(outAlbedoRGB, outNormalRGB, width, height);
}

bool MetalRenderer::captureRuntimeStats(RuntimeStatsSnapshot& outStats) const {
    if (!m_impl) {
        outStats = RuntimeStatsSnapshot{};
        return false;
    }
    outStats = m_impl->runtimeStatsSnapshot();
    return outStats.available;
}

bool MetalRenderer::capturePbrMetrics(PbrMetricsSnapshot& outMetrics) const {
    if (!m_impl) {
        outMetrics = PbrMetricsSnapshot{};
        return false;
    }
    outMetrics = m_impl->pbrMetricsSnapshot();
    return outMetrics.available;
}

bool MetalRenderer::Impl::captureMaterialMrDebugDump(HeadlessRenderOutput::MaterialMrDebugDump& outDump) const {
    outDump = HeadlessRenderOutput::MaterialMrDebugDump{};
#if !PT_DEBUG_TOOLS
    return false;
#else
    MTLBufferHandle debugBuffer = m_renderLoop.debugBuffer();
    if (!debugBuffer || !m_settings.enablePathDebug) {
        return false;
    }
    const auto* debugData =
        reinterpret_cast<const PathtraceDebugBuffer*>([debugBuffer contents]);
    if (!debugData) {
        return false;
    }

    const uint32_t debugCount = std::min(debugData->writeIndex, debugData->maxEntries);
    if (debugCount == 0u) {
        return false;
    }

    constexpr uint32_t kDebugEventShadingNormal = 12u;
    constexpr uint32_t kDebugEventTbnBasis0 = 13u;
    constexpr uint32_t kDebugEventTbnBasis1 = 14u;
    constexpr uint32_t kDebugEventTbnBasis2 = 15u;
    constexpr uint32_t kDebugEventTbnBasis3 = 16u;
    constexpr uint32_t kDebugEventBsdfState = 18u;
    constexpr uint32_t kDebugEventBsdfRng = 19u;
    constexpr uint32_t kDebugEventBsdfMaterial0 = 20u;
    constexpr uint32_t kDebugEventBsdfMaterial1 = 21u;
    constexpr uint32_t kDebugEventBsdfMaterial2 = 22u;
    constexpr uint32_t kDebugEventRectNee = 3u;
    constexpr uint32_t kDebugEventEnvNee = 4u;

    bool foundAny = false;
    simd::float3 wo = {0.0f, 0.0f, 0.0f};
    for (uint32_t i = 0; i < debugCount; ++i) {
        const auto& entry = debugData->entries[i];
        if (entry.sampleIndex != 0u || entry.depth != 0u) {
            continue;
        }
        if (entry.eventKind != kDebugEventBsdfMaterial0 &&
            entry.eventKind != kDebugEventBsdfMaterial1 &&
            entry.eventKind != kDebugEventBsdfMaterial2 &&
            entry.eventKind != kDebugEventBsdfState &&
            entry.eventKind != kDebugEventBsdfRng &&
            entry.eventKind != kDebugEventTbnBasis0 &&
            entry.eventKind != kDebugEventTbnBasis1 &&
            entry.eventKind != kDebugEventTbnBasis2 &&
            entry.eventKind != kDebugEventTbnBasis3 &&
            entry.eventKind != kDebugEventShadingNormal &&
            entry.eventKind != kDebugEventRectNee &&
            entry.eventKind != kDebugEventEnvNee) {
            continue;
        }
        if (!foundAny) {
            outDump.available = true;
            outDump.pixelX = entry.pixelX;
            outDump.pixelY = entry.pixelY;
            outDump.sampleIndex = entry.sampleIndex;
            outDump.depth = entry.depth;
            outDump.materialIndex = entry.materialIndex;
            foundAny = true;
        }
        switch (entry.eventKind) {
            case kDebugEventTbnBasis0:
                outDump.geometricNormal = simd_make_float3(entry.aux.x, entry.aux.y, entry.aux.z);
                outDump.uv0 = simd_make_float2(entry.scalars.x, entry.scalars.y);
                break;
            case kDebugEventTbnBasis1:
                outDump.tangent = simd_make_float3(entry.scalars.x, entry.scalars.y, entry.scalars.z);
                outDump.bitangent = simd_make_float3(entry.aux.x, entry.aux.y, entry.aux.z);
                break;
            case kDebugEventTbnBasis2:
                outDump.normalSampleRaw = simd_make_float3(entry.throughput.x, entry.throughput.y, entry.throughput.z);
                outDump.normalSampleTs = simd_make_float3(entry.aux.x, entry.aux.y, entry.aux.z);
                break;
            case kDebugEventTbnBasis3:
                outDump.perturbedNormal = simd_make_float3(entry.aux.x, entry.aux.y, entry.aux.z);
                break;
            case kDebugEventShadingNormal:
                outDump.shadingNormal = simd_make_float3(entry.aux.x, entry.aux.y, entry.aux.z);
                outDump.ndotv = entry.scalars.x != 0.0f ? 0.0f : outDump.ndotv;
                break;
            case kDebugEventBsdfRng:
                wo = simd_make_float3(entry.aux.x, entry.aux.y, entry.aux.z);
                break;
            case kDebugEventBsdfState:
                outDump.sampledOutgoingDirection = simd_make_float3(entry.aux.x, entry.aux.y, entry.aux.z);
                outDump.specularPdf = entry.scalars.y;
                break;
            case kDebugEventBsdfMaterial0:
                outDump.baseColor = simd_make_float3(entry.throughput.x, entry.throughput.y, entry.throughput.z);
                outDump.uv0 = simd_make_float2(entry.scalars.x, entry.scalars.y);
                outDump.metallic = entry.scalars.z;
                outDump.roughness = entry.scalars.w;
                outDump.normalScale = entry.aux.x;
                break;
            case kDebugEventBsdfMaterial1:
                outDump.emissive = simd_make_float3(entry.throughput.x, entry.throughput.y, entry.throughput.z);
                outDump.alpha = entry.scalars.x;
                outDump.alphaCutoff = entry.scalars.y;
                outDump.alphaMode = entry.scalars.z;
                outDump.roughnessInput = entry.scalars.w;
                outDump.f0 = simd_make_float3(entry.aux.x, entry.aux.y, entry.aux.z);
                break;
            case kDebugEventBsdfMaterial2:
                outDump.transmission = entry.throughput.x;
                outDump.metallic = entry.scalars.x;
                outDump.roughnessBeforeNormalVariance = entry.scalars.y;
                outDump.ao = entry.scalars.z;
                outDump.normalScale = entry.scalars.w;
                break;
            case kDebugEventEnvNee:
                outDump.directContribution = simd_make_float3(entry.aux.x, entry.aux.y, entry.aux.z);
                outDump.directContributionKind = 1.0f;
                break;
            case kDebugEventRectNee:
                outDump.directContribution = simd_make_float3(entry.aux.x, entry.aux.y, entry.aux.z);
                outDump.directContributionKind = 2.0f;
                break;
            default:
                break;
        }
    }

    if (!foundAny) {
        outDump = HeadlessRenderOutput::MaterialMrDebugDump{};
        return false;
    }
    if (outDump.shadingNormal.x == 0.0f && outDump.shadingNormal.y == 0.0f && outDump.shadingNormal.z == 0.0f) {
        outDump.shadingNormal = outDump.perturbedNormal;
    }
    outDump.ndotv = std::max(simd::dot(outDump.perturbedNormal, wo), 0.0f);
    outDump.specularWeight = std::clamp(std::max({outDump.f0.x, outDump.f0.y, outDump.f0.z}), 0.05f, 0.95f);
    outDump.diffuseWeight = std::max(1.0f - outDump.specularWeight, 0.0f);
    if (simd::dot(outDump.sampledOutgoingDirection, outDump.sampledOutgoingDirection) > 0.0f) {
        float NoV = std::max(simd::dot(outDump.perturbedNormal, wo), 0.0f);
        float NoL = std::max(simd::dot(outDump.perturbedNormal, outDump.sampledOutgoingDirection), 0.0f);
        simd::float3 wh = simd::normalize(wo + outDump.sampledOutgoingDirection);
        float alpha = std::max(outDump.roughness * outDump.roughness, 1.0e-4f);
        outDump.dTerm = CpuGgxDistribution(alpha, std::max(simd::dot(outDump.perturbedNormal, wh), 0.0f));
        outDump.gTerm = CpuGgxG1(alpha, NoV) * CpuGgxG1(alpha, NoL);
        outDump.fTerm = CpuSchlickFresnel(outDump.f0, std::max(simd::dot(outDump.sampledOutgoingDirection, wh), 0.0f));
        float denom = std::max(4.0f * NoV * NoL, 1.0e-6f);
        outDump.brdfSpecularValue = outDump.fTerm * (outDump.dTerm * outDump.gTerm / denom);
        if (outDump.specularPdf > 0.0f) {
            outDump.finalSpecularContribution = outDump.brdfSpecularValue * (NoL / outDump.specularPdf);
        }
    }
    return true;
#endif
}

bool MetalRenderer::Impl::captureDirectLightAuditDump(HeadlessRenderOutput::DirectLightAuditDump& outDump) const {
    outDump = HeadlessRenderOutput::DirectLightAuditDump{};
#if !PT_DEBUG_TOOLS
    return false;
#else
    MTLBufferHandle debugBuffer = m_renderLoop.debugBuffer();
    if (!debugBuffer || !m_settings.debugDirectLightAudit) {
        return false;
    }
    const auto* debugData =
        reinterpret_cast<const PathtraceDebugBuffer*>([debugBuffer contents]);
    if (!debugData) {
        return false;
    }

    const uint32_t debugCount = std::min(debugData->writeIndex, debugData->maxEntries);
    if (debugCount == 0u) {
        return false;
    }

    constexpr uint32_t kDebugEventShadingNormal = 12u;
    constexpr uint32_t kDebugEventBsdfState = 18u;
    constexpr uint32_t kDebugEventBsdfRng = 19u;
    constexpr uint32_t kDebugEventDirectLightAuditMeta = 26u;
    constexpr uint32_t kDebugEventDirectLightAuditMaterial = 29u;
    constexpr uint32_t kDebugEventDirectLightAuditMaterialExt = 48u;
    constexpr uint32_t kDebugEventDirectLightAuditEval = 27u;
    constexpr uint32_t kDebugEventDirectLightAuditContrib = 28u;
    constexpr uint32_t kDebugEventDirectLightAuditShadowRaw = 30u;
    constexpr uint32_t kDebugEventDirectLightAuditShadowMapped = 31u;
    constexpr uint32_t kDebugEventDirectLightAuditShadowEmbeddedSw = 32u;
    constexpr uint32_t kDebugEventDirectLightAuditShadowBinding = 33u;
    constexpr uint32_t kDebugEventDirectLightAuditShadowReject = 34u;
    constexpr uint32_t kDebugEventRisAuditState = 35u;
    constexpr uint32_t kDebugEventRisAuditWinnerA = 36u;
    constexpr uint32_t kDebugEventRisAuditWinnerB = 37u;
    constexpr uint32_t kDebugEventRisAuditWinnerC = 38u;
    constexpr uint32_t kDebugEventSpatialReuseAudit = 39u;
    constexpr uint32_t kDebugEventSpatialReuseWeights = 40u;
    constexpr uint32_t kDebugEventTemporalReuseAudit = 41u;
    constexpr uint32_t kDebugEventTemporalReuseWeights = 42u;
    constexpr uint32_t kDebugEventWorldReuseAudit = 43u;
    constexpr uint32_t kDebugEventWorldReuseWeights = 44u;
    constexpr uint32_t kDebugEventCacheReuseAudit = 45u;
    constexpr uint32_t kDebugEventCacheReuseWeights = 46u;
    constexpr uint32_t kDebugEventRisAuditRng = 47u;
    constexpr uint32_t kDebugEventRisAuditCandidate = 49u;
    constexpr int32_t kDirectLightAuditKindEmissivePrimitive = 1;
    constexpr uint32_t kAuditEntryKindBit = 0x80000000u;

    auto makeAuditKey = [&](uint32_t index, int32_t mediumEvent) {
        return (mediumEvent == kDirectLightAuditKindEmissivePrimitive)
            ? (kAuditEntryKindBit | index)
            : index;
    };

    struct TempEntry {
        HeadlessRenderOutput::DirectLightAuditEntry value{};
        bool sawEval = false;
        bool sawContrib = false;
    };
    struct TempBsdfEntry {
        HeadlessRenderOutput::DirectLightBsdfAuditEntry value{};
        bool sawRng = false;
        bool sawState = false;
    };
    auto floatBitsToUInt = [](float value) {
        uint32_t bits = 0u;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    };

    std::unordered_map<uint32_t, TempEntry> entries;
    std::unordered_map<uint32_t, TempBsdfEntry> bsdfEntries;
    bool foundAny = false;
    uint32_t selectedSampleIndex = 0u;
    bool foundDepthZeroSample = false;
    for (uint32_t i = 0; i < debugCount; ++i) {
        const auto& entry = debugData->entries[i];
        if (entry.depth == 0u) {
            selectedSampleIndex = foundDepthZeroSample
                ? std::max(selectedSampleIndex, entry.sampleIndex)
                : entry.sampleIndex;
            foundDepthZeroSample = true;
        }
    }

    for (uint32_t i = 0; i < debugCount; ++i) {
        const auto& entry = debugData->entries[i];
        if (entry.sampleIndex != selectedSampleIndex) {
            continue;
        }
        if (entry.eventKind == kDebugEventBsdfRng) {
            auto& dst = bsdfEntries[entry.depth];
            dst.value.depth = entry.depth;
            dst.value.materialIndex = entry.materialIndex;
            dst.value.frontFace = entry.frontFace != 0u;
            dst.value.isDelta = entry.scatterIsDelta != 0u;
            dst.value.shadingNormal = simd_make_float3(entry.throughput.x, entry.throughput.y, entry.throughput.z);
            dst.value.rngBefore = floatBitsToUInt(entry.scalars.x);
            dst.value.rngAfter = floatBitsToUInt(entry.scalars.y);
            dst.value.closureType = static_cast<uint32_t>(entry.scalars.z);
            dst.value.usedRandomWalk = entry.scalars.w > 0.5f;
            dst.value.wo = simd_make_float3(entry.aux.x, entry.aux.y, entry.aux.z);
            dst.sawRng = true;
            if (entry.depth == 0u) {
                outDump.wo = dst.value.wo;
            }
            continue;
        }
        if (entry.eventKind == kDebugEventBsdfState) {
            auto& dst = bsdfEntries[entry.depth];
            dst.value.depth = entry.depth;
            dst.value.materialIndex = entry.materialIndex;
            dst.value.frontFace = entry.frontFace != 0u;
            dst.value.isDelta = entry.scatterIsDelta != 0u;
            dst.value.incidentDirection =
                simd_make_float3(entry.throughput.x, entry.throughput.y, entry.throughput.z);
            dst.value.pdf = entry.scalars.x;
            dst.value.directionalPdf = entry.scalars.y;
            dst.value.lobeType = static_cast<uint32_t>(entry.scalars.z);
            dst.value.sampledDirection = simd_make_float3(entry.aux.x, entry.aux.y, entry.aux.z);
            dst.sawState = true;
            continue;
        }
        switch (entry.eventKind) {
            case kDebugEventDirectLightAuditMeta:
                outDump.available = true;
                outDump.pixelX = entry.pixelX;
                outDump.pixelY = entry.pixelY;
                outDump.sampleIndex = entry.sampleIndex;
                outDump.depth = entry.depth;
                outDump.materialIndex = entry.materialIndex;
                outDump.materialType = static_cast<uint32_t>(entry.scalars.x);
                outDump.primitiveIndex = static_cast<uint32_t>(entry.scalars.y);
                outDump.rawMaterialType = static_cast<uint32_t>(entry.scalars.z);
                outDump.hitPosition = simd_make_float3(entry.throughput.x, entry.throughput.y, entry.throughput.z);
                outDump.shadingNormal = simd_make_float3(entry.aux.x, entry.aux.y, entry.aux.z);
                foundAny = true;
                break;
            case kDebugEventDirectLightAuditMaterial:
                outDump.baseColor = simd_make_float3(entry.throughput.x, entry.throughput.y, entry.throughput.z);
                outDump.roughness = entry.scalars.x;
                outDump.uv0 = simd_make_float2(entry.scalars.y, entry.scalars.z);
                outDump.baseColorLodAvailable = (entry.aux.y > 0.5f);
                outDump.baseColorLod = outDump.baseColorLodAvailable ? entry.scalars.w : 0.0f;
                outDump.baseColorTextureIndex = static_cast<uint32_t>(entry.aux.x);
                if (outDump.baseColorLodAvailable &&
                    outDump.baseColorTextureIndex < m_sceneResources.materialTextureCount()) {
                    if (const PathTracer::MaterialTextureSamplerDesc* samplerDesc =
                            m_sceneResources.materialTextureSamplerDesc(outDump.baseColorTextureIndex)) {
                        // glTF NEAREST (9728) and LINEAR (9729) map to MTLSamplerMipFilterNotMipmapped
                        // in SceneResources::materialSamplerIndexForDesc, so the Metal sampler always
                        // reads level 0 regardless of gradients or explicit LOD.
                        if (samplerDesc->minFilter == 9728 || samplerDesc->minFilter == 9729) {
                            outDump.baseColorLod = 0.0f;
                        }
                    }
                }
                break;
            case kDebugEventDirectLightAuditMaterialExt:
                outDump.pbrParams =
                    simd_make_float4(entry.throughput.x,
                                     entry.throughput.y,
                                     entry.throughput.z,
                                     entry.scalars.x);
                outDump.typeEta =
                    simd_make_float4(static_cast<float>(outDump.rawMaterialType),
                                     entry.scalars.y,
                                     0.0f,
                                     0.0f);
                outDump.pbrExtras =
                    simd_make_float4(entry.aux.x,
                                     entry.aux.y,
                                     entry.scalars.z,
                                     entry.aux.z);
                outDump.diffuseOcclusion = entry.scalars.w;
                break;
            case kDebugEventShadingNormal:
                if (!foundAny) {
                    outDump.pixelX = entry.pixelX;
                    outDump.pixelY = entry.pixelY;
                    outDump.sampleIndex = entry.sampleIndex;
                    outDump.depth = entry.depth;
                    outDump.materialIndex = entry.materialIndex;
                }
                outDump.shadingNormal = simd_make_float3(entry.aux.x, entry.aux.y, entry.aux.z);
                break;
            case kDebugEventDirectLightAuditEval: {
                uint32_t lightIndex = static_cast<uint32_t>(entry.scalars.x);
                const bool isEmissive = entry.mediumEvent == kDirectLightAuditKindEmissivePrimitive;
                auto& dst = entries[makeAuditKey(lightIndex, entry.mediumEvent)];
                dst.value.lightIndex = lightIndex;
                dst.value.rectIndex = isEmissive ? 0xFFFFFFFFu : lightIndex;
                dst.value.distance = entry.scalars.y;
                dst.value.nDotL = entry.scalars.z;
                dst.value.lightDirection = simd_make_float3(entry.throughput.x, entry.throughput.y, entry.throughput.z);
                dst.value.bsdfValue = simd_make_float3(entry.aux.x, entry.aux.y, entry.aux.z);
                dst.sawEval = true;
                break;
            }
            case kDebugEventDirectLightAuditContrib: {
                uint32_t lightIndex = static_cast<uint32_t>(entry.scalars.x);
                const bool isEmissive = entry.mediumEvent == kDirectLightAuditKindEmissivePrimitive;
                auto& dst = entries[makeAuditKey(lightIndex, entry.mediumEvent)];
                dst.value.lightIndex = lightIndex;
                dst.value.rectIndex = isEmissive ? 0xFFFFFFFFu : lightIndex;
                dst.value.visible = entry.scalars.y > 0.5f;
                dst.value.misWeight = entry.scalars.z;
                dst.value.lightPdf = entry.scalars.w;
                dst.value.bsdfPdf = entry.aux.x;
                dst.value.contribution = simd_make_float3(entry.throughput.x, entry.throughput.y, entry.throughput.z);
                dst.value.shadowPath.finalVisible = dst.value.visible;
                dst.sawContrib = true;
                break;
            }
            case kDebugEventDirectLightAuditShadowRaw: {
                uint32_t lightIndex = static_cast<uint32_t>(entry.scalars.x);
                const bool isEmissive = entry.mediumEvent == kDirectLightAuditKindEmissivePrimitive;
                auto& dst = entries[makeAuditKey(lightIndex, entry.mediumEvent)];
                dst.value.lightIndex = lightIndex;
                dst.value.rectIndex = isEmissive ? 0xFFFFFFFFu : lightIndex;
                dst.value.shadowPath.shadowTMin = entry.throughput.x;
                dst.value.shadowPath.shadowTMax = entry.throughput.y;
                dst.value.shadowPath.hwRawDistance = entry.throughput.z;
                dst.value.shadowPath.hwRawResultAvailable = entry.scalars.y > 0.5f;
                dst.value.shadowPath.hwRawResultType = static_cast<uint32_t>(entry.scalars.z);
                dst.value.shadowPath.hwTraceUsed = entry.scalars.w > 0.5f;
                dst.value.shadowPath.hwRawInstanceIndex = static_cast<uint32_t>(entry.aux.x);
                dst.value.shadowPath.hwRawPrimitiveIndex = static_cast<uint32_t>(entry.aux.y);
                dst.value.shadowPath.lightTwoSided = entry.aux.z > 0.5f;
                break;
            }
            case kDebugEventDirectLightAuditShadowMapped: {
                uint32_t lightIndex = static_cast<uint32_t>(entry.scalars.x);
                const bool isEmissive = entry.mediumEvent == kDirectLightAuditKindEmissivePrimitive;
                auto& dst = entries[makeAuditKey(lightIndex, entry.mediumEvent)];
                dst.value.lightIndex = lightIndex;
                dst.value.rectIndex = isEmissive ? 0xFFFFFFFFu : lightIndex;
                dst.value.shadowPath.hwResolvedDistance = entry.throughput.x;
                dst.value.shadowPath.rayOriginEpsilon = entry.throughput.y;
                dst.value.shadowPath.hardwareOcclusionEpsilon = entry.throughput.z;
                dst.value.shadowPath.hwResolvedHit = entry.scalars.y > 0.5f;
                dst.value.shadowPath.hwResolvedMeshIndex = static_cast<uint32_t>(entry.scalars.z);
                dst.value.shadowPath.hwResolvedPrimitiveIndex = static_cast<uint32_t>(entry.scalars.w);
                dst.value.shadowPath.hwResolvedMaterialIndex = static_cast<uint32_t>(entry.aux.x);
                dst.value.shadowPath.hwResolvedPrimitiveType = static_cast<uint32_t>(entry.aux.y);
                dst.value.shadowPath.hwResolvedFrontFace = entry.aux.z > 0.5f;
                break;
            }
            case kDebugEventDirectLightAuditShadowEmbeddedSw: {
                uint32_t lightIndex = static_cast<uint32_t>(entry.scalars.x);
                const bool isEmissive = entry.mediumEvent == kDirectLightAuditKindEmissivePrimitive;
                auto& dst = entries[makeAuditKey(lightIndex, entry.mediumEvent)];
                dst.value.lightIndex = lightIndex;
                dst.value.rectIndex = isEmissive ? 0xFFFFFFFFu : lightIndex;
                dst.value.shadowPath.embeddedSwDistance = entry.throughput.x;
                dst.value.shadowPath.embeddedSwHit = entry.throughput.y > 0.5f;
                dst.value.shadowPath.softwareBvhType = static_cast<uint32_t>(entry.throughput.z);
                dst.value.shadowPath.embeddedSwConsulted = entry.scalars.y > 0.5f;
                dst.value.shadowPath.embeddedSwInstanceIndex = static_cast<uint32_t>(entry.scalars.z);
                dst.value.shadowPath.embeddedSwMeshIndex = static_cast<uint32_t>(entry.scalars.w);
                dst.value.shadowPath.embeddedSwMaterialIndex = static_cast<uint32_t>(entry.aux.x);
                dst.value.shadowPath.embeddedSwPrimitiveIndex = static_cast<uint32_t>(entry.aux.y);
                dst.value.shadowPath.embeddedSwPrimitiveType = static_cast<uint32_t>(entry.aux.z);
                break;
            }
            case kDebugEventDirectLightAuditShadowBinding: {
                uint32_t lightIndex = static_cast<uint32_t>(entry.scalars.x);
                const bool isEmissive = entry.mediumEvent == kDirectLightAuditKindEmissivePrimitive;
                auto& dst = entries[makeAuditKey(lightIndex, entry.mediumEvent)];
                dst.value.lightIndex = lightIndex;
                dst.value.rectIndex = isEmissive ? 0xFFFFFFFFu : lightIndex;
                dst.value.shadowPath.softwareTlasAvailable = entry.scalars.y > 0.5f;
                dst.value.shadowPath.softwareBlasAvailable = entry.scalars.z > 0.5f;
                dst.value.shadowPath.softwareInstanceInfoAvailable = entry.scalars.w > 0.5f;
                dst.value.shadowPath.swBlasRootNodeOffset = static_cast<uint32_t>(entry.throughput.x);
                dst.value.shadowPath.swBlasPrimIndexOffset = static_cast<uint32_t>(entry.throughput.y);
                dst.value.shadowPath.swTriangleBaseOffset = static_cast<uint32_t>(entry.throughput.z);
                dst.value.shadowPath.embeddedSwHitPosition =
                    simd_make_float3(entry.aux.x, entry.aux.y, entry.aux.z);
                break;
            }
            case kDebugEventDirectLightAuditShadowReject: {
                uint32_t lightIndex = static_cast<uint32_t>(entry.scalars.x);
                const bool isEmissive = entry.mediumEvent == kDirectLightAuditKindEmissivePrimitive;
                auto& dst = entries[makeAuditKey(lightIndex, entry.mediumEvent)];
                dst.value.lightIndex = lightIndex;
                dst.value.rectIndex = isEmissive ? 0xFFFFFFFFu : lightIndex;
                dst.value.shadowPath.rejectionMask = static_cast<uint32_t>(entry.throughput.x);
                dst.value.shadowPath.finalVisible = entry.throughput.y > 0.5f;
                dst.value.shadowPath.embeddedSwFrontFace = entry.throughput.z > 0.5f;
                break;
            }
            case kDebugEventRisAuditState:
                outDump.ris.available = true;
                outDump.ris.wSum = entry.throughput.x;
                outDump.ris.W = entry.throughput.y;
                outDump.ris.winnerPdf = entry.throughput.z;
                outDump.ris.winnerPrimitiveIndex = static_cast<uint32_t>(entry.scalars.x);
                outDump.ris.M = static_cast<uint32_t>(entry.scalars.y);
                outDump.ris.valid = entry.scalars.z > 0.5f;
                outDump.ris.visible = entry.scalars.w > 0.5f;
                outDump.ris.winnerDistance = entry.aux.x;
                outDump.ris.winnerNDotL = entry.aux.y;
                outDump.ris.winnerBsdfPdf = entry.aux.z;
                break;
            case kDebugEventRisAuditRng:
                outDump.ris.available = true;
                outDump.ris.rngBefore = floatBitsToUInt(entry.throughput.x);
                outDump.ris.rngAfter = floatBitsToUInt(entry.throughput.y);
                outDump.ris.rngTemporalBefore = floatBitsToUInt(entry.scalars.x);
                outDump.ris.rngTemporalAfter = floatBitsToUInt(entry.scalars.y);
                break;
            case kDebugEventRisAuditCandidate: {
                HeadlessRenderOutput::RisCandidateAuditEntry candidate{};
                candidate.candidateIndex = static_cast<uint32_t>(entry.scalars.x);
                candidate.primitiveIndex = static_cast<uint32_t>(entry.scalars.y);
                candidate.valid = entry.scalars.z > 0.5f;
                candidate.rngBefore = floatBitsToUInt(entry.scalars.w);
                candidate.rngAfter = floatBitsToUInt(entry.aux.x);
                candidate.reservoirM = static_cast<uint32_t>(entry.aux.y);
                candidate.reservoirWSum = entry.aux.z;
                candidate.phat = entry.throughput.x;
                candidate.weight = entry.throughput.y;
                candidate.pdf = entry.throughput.z;
                outDump.risCandidates.push_back(candidate);
                break;
            }
            case kDebugEventRisAuditWinnerA:
                outDump.ris.available = true;
                outDump.ris.winnerPosition =
                    simd_make_float3(entry.throughput.x, entry.throughput.y, entry.throughput.z);
                outDump.ris.winnerBary = simd_make_float2(entry.scalars.x, entry.scalars.y);
                outDump.ris.winnerNormal = simd_make_float3(entry.aux.x, entry.aux.y, entry.aux.z);
                break;
            case kDebugEventRisAuditWinnerB:
                outDump.ris.available = true;
                outDump.ris.winnerEmission =
                    simd_make_float3(entry.throughput.x, entry.throughput.y, entry.throughput.z);
                outDump.ris.winnerBsdfValue = simd_make_float3(entry.aux.x, entry.aux.y, entry.aux.z);
                break;
            case kDebugEventRisAuditWinnerC:
                outDump.ris.available = true;
                outDump.ris.winnerContribution =
                    simd_make_float3(entry.throughput.x, entry.throughput.y, entry.throughput.z);
                break;
            case kDebugEventSpatialReuseAudit:
                outDump.ris.available = true;
                outDump.ris.spatialNeighborTarget = static_cast<uint32_t>(entry.throughput.x);
                outDump.ris.spatialNeighborsConsidered = static_cast<uint32_t>(entry.throughput.y);
                outDump.ris.spatialNeighborsAccepted = static_cast<uint32_t>(entry.throughput.z);
                outDump.ris.spatialRejectedDepth = static_cast<uint32_t>(entry.scalars.x);
                outDump.ris.spatialRejectedNormal = static_cast<uint32_t>(entry.scalars.y);
                outDump.ris.spatialRejectedInvalid = static_cast<uint32_t>(entry.scalars.z);
                outDump.ris.spatialReuseAttempted = entry.scalars.w > 0.5f;
                outDump.ris.spatialWinnerOffsetX = static_cast<int32_t>(entry.aux.x);
                outDump.ris.spatialWinnerOffsetY = static_cast<int32_t>(entry.aux.y);
                break;
            case kDebugEventSpatialReuseWeights:
                outDump.ris.available = true;
                outDump.ris.spatialLastMisWeight = entry.throughput.x;
                outDump.ris.spatialLastMergeWeight = entry.throughput.y;
                break;
            case kDebugEventTemporalReuseAudit:
                outDump.ris.available = true;
                outDump.ris.temporalPreviousAvailable = entry.throughput.x > 0.5f;
                outDump.ris.temporalReuseAccepted = entry.throughput.y > 0.5f;
                outDump.ris.temporalPreviousPrimitiveIndex = static_cast<uint32_t>(entry.throughput.z);
                outDump.ris.temporalRejectedDepth = static_cast<uint32_t>(entry.scalars.x);
                outDump.ris.temporalRejectedNormal = static_cast<uint32_t>(entry.scalars.y);
                outDump.ris.temporalRejectedInvalid = static_cast<uint32_t>(entry.scalars.z);
                outDump.ris.temporalReuseAttempted = entry.scalars.w > 0.5f;
                break;
            case kDebugEventTemporalReuseWeights:
                outDump.ris.available = true;
                outDump.ris.temporalLastMisWeight = entry.throughput.x;
                outDump.ris.temporalLastMergeWeight = entry.throughput.y;
                break;
            case kDebugEventWorldReuseAudit:
                outDump.ris.available = true;
                outDump.ris.worldCandidatesConsidered = static_cast<uint32_t>(entry.throughput.x);
                outDump.ris.worldCandidatesAccepted = static_cast<uint32_t>(entry.throughput.y);
                outDump.ris.worldCellHash = static_cast<uint32_t>(entry.throughput.z);
                outDump.ris.worldRejectedDepth = static_cast<uint32_t>(entry.scalars.x);
                outDump.ris.worldRejectedNormal = static_cast<uint32_t>(entry.scalars.y);
                outDump.ris.worldRejectedInvalid = static_cast<uint32_t>(entry.scalars.z);
                outDump.ris.worldReuseAttempted = entry.scalars.w > 0.5f;
                outDump.ris.worldCellX = static_cast<int32_t>(entry.aux.x);
                outDump.ris.worldCellY = static_cast<int32_t>(entry.aux.y);
                outDump.ris.worldCellZ = static_cast<int32_t>(entry.aux.z);
                break;
            case kDebugEventWorldReuseWeights:
                outDump.ris.available = true;
                outDump.ris.worldLastMisWeight = entry.throughput.x;
                outDump.ris.worldLastMergeWeight = entry.throughput.y;
                outDump.ris.worldRejectedCell = static_cast<uint32_t>(entry.throughput.z);
                outDump.ris.worldCandidatePrimitiveIndex = static_cast<uint32_t>(entry.scalars.x);
                outDump.ris.worldReuseAccepted = entry.scalars.y > 0.5f;
                outDump.ris.worldQueryRadius = static_cast<uint32_t>(entry.scalars.z);
                outDump.ris.worldCandidateTarget = static_cast<uint32_t>(entry.scalars.w);
                break;
            case kDebugEventCacheReuseAudit:
                outDump.ris.available = true;
                outDump.ris.cacheCandidatesConsidered = static_cast<uint32_t>(entry.throughput.x);
                outDump.ris.cacheCandidatesAccepted = static_cast<uint32_t>(entry.throughput.y);
                outDump.ris.cacheCellHash = static_cast<uint32_t>(entry.throughput.z);
                outDump.ris.cacheRejectedDepth = static_cast<uint32_t>(entry.scalars.x);
                outDump.ris.cacheRejectedNormal = static_cast<uint32_t>(entry.scalars.y);
                outDump.ris.cacheRejectedInvalid = static_cast<uint32_t>(entry.scalars.z);
                outDump.ris.cacheReuseAttempted = entry.scalars.w > 0.5f;
                outDump.ris.cacheCellX = static_cast<int32_t>(entry.aux.x);
                outDump.ris.cacheCellY = static_cast<int32_t>(entry.aux.y);
                outDump.ris.cacheCellZ = static_cast<int32_t>(entry.aux.z);
                break;
            case kDebugEventCacheReuseWeights:
                outDump.ris.available = true;
                outDump.ris.cacheLastMisWeight = entry.throughput.x;
                outDump.ris.cacheLastMergeWeight = entry.throughput.y;
                outDump.ris.cacheRejectedCell = static_cast<uint32_t>(entry.throughput.z);
                outDump.ris.cacheCandidatePrimitiveIndex = static_cast<uint32_t>(entry.scalars.x);
                outDump.ris.cacheReuseAccepted = entry.scalars.y > 0.5f;
                outDump.ris.cacheStateAvailable = entry.scalars.z > 0.5f;
                outDump.ris.cacheCandidateTarget = static_cast<uint32_t>(entry.scalars.w);
                outDump.ris.cacheFallbackUsed = entry.aux.x > 0.5f;
                outDump.ris.cacheSourceFrameIndex = static_cast<uint32_t>(entry.aux.y);
                outDump.ris.cacheEntriesAvailable = static_cast<uint32_t>(entry.aux.z);
                break;
            default:
                break;
        }
    }

    if (!foundAny) {
        outDump = HeadlessRenderOutput::DirectLightAuditDump{};
        return false;
    }

    std::vector<uint32_t> orderedBsdfDepths;
    orderedBsdfDepths.reserve(bsdfEntries.size());
    for (const auto& [depth, _] : bsdfEntries) {
        orderedBsdfDepths.push_back(depth);
    }
    std::sort(orderedBsdfDepths.begin(), orderedBsdfDepths.end());
    outDump.bsdfPath.clear();
    outDump.bsdfPath.reserve(orderedBsdfDepths.size());
    for (uint32_t depth : orderedBsdfDepths) {
        const auto& tmp = bsdfEntries[depth];
        if (tmp.sawRng || tmp.sawState) {
            outDump.bsdfPath.push_back(tmp.value);
        }
    }

    std::vector<uint32_t> ordered;
    ordered.reserve(entries.size());
    for (const auto& [lightIndex, _] : entries) {
        ordered.push_back(lightIndex);
    }
    std::sort(ordered.begin(), ordered.end());
    outDump.entries.clear();
    outDump.entries.reserve(ordered.size());
    for (uint32_t lightIndex : ordered) {
        const auto& tmp = entries[lightIndex];
        if (tmp.sawEval || tmp.sawContrib) {
            outDump.entries.push_back(tmp.value);
        }
    }
    return true;
#endif
}

bool MetalRenderer::captureMaterialMrDebugDump(HeadlessRenderOutput::MaterialMrDebugDump& outDump) const {
    if (!m_impl) {
        outDump = HeadlessRenderOutput::MaterialMrDebugDump{};
        return false;
    }
    return m_impl->captureMaterialMrDebugDump(outDump);
}

bool MetalRenderer::captureDirectLightAuditDump(HeadlessRenderOutput::DirectLightAuditDump& outDump) const {
    if (!m_impl) {
        outDump = HeadlessRenderOutput::DirectLightAuditDump{};
        return false;
    }
    return m_impl->captureDirectLightAuditDump(outDump);
}
