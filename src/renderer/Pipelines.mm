#import "renderer/Pipelines.h"
#import "renderer/MetalContext.h"
#import "renderer/FrameGapEvents.h"
#import "renderer/PipelineArchivePrune.h"
#import "renderer/ScopedUserActivity.h"
#import <Foundation/Foundation.h>
#import <CoreFoundation/CoreFoundation.h>
#if __has_include(<objc/message.h>)
#import <objc/message.h>
#endif
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <mutex>
#include <string>
#include <utility>

namespace {

bool EnableRayTracingIfAvailable(MTLComputePipelineDescriptor* descriptor) {
#if __has_include(<objc/message.h>)
    if (!descriptor) {
        return false;
    }
    if ([descriptor respondsToSelector:@selector(setSupportRayTracing:)]) {
        auto setter = reinterpret_cast<void (*)(id, SEL, BOOL)>(objc_msgSend);
        setter(descriptor, @selector(setSupportRayTracing:), YES);
        return true;
    }
    return false;
#else
    (void)descriptor;
    return false;
#endif
}

// Finds a shader source file. `via` names the rule that found it. The order is:
// 1. [NSBundle mainBundle]'s shaders/ directory. For the app, that is Contents/Resources/shaders, which CMake fills. For
//    a bare CLI binary such as PathTracerHeadless, the main bundle is the executable's directory, so this finds the
//    shaders/ copy next to the binary, and that copy wins over the cwd's shaders/.
// 2. shaders/ in the current working directory, reached only when there are no shaders in the bundle or next to a CLI
//    binary.
// 3. shaders/ next to the executable (for a CLI binary, rule 1 has already found it).
NSString* FindShaderPath(NSString* filename, const char** via = nullptr) {
    NSFileManager* fileManager = [NSFileManager defaultManager];
    NSBundle* bundle = [NSBundle mainBundle];

    NSString* bundlePath = [bundle pathForResource:[filename stringByDeletingPathExtension]
                                            ofType:[filename pathExtension]
                                       inDirectory:@"shaders"];
    if (bundlePath && [fileManager fileExistsAtPath:bundlePath]) {
        if (via) *via = "main bundle (the app's Resources, or the directory of a CLI binary)";
        return bundlePath;
    }

    NSString* cwd = [fileManager currentDirectoryPath];
    if (cwd) {
        NSString* candidate = [[cwd stringByAppendingPathComponent:@"shaders"]
                              stringByAppendingPathComponent:filename];
        if ([fileManager fileExistsAtPath:candidate]) {
            if (via) *via = "current working directory";
            return candidate;
        }
    }

    NSString* executableDir = [[[NSBundle mainBundle] executablePath] stringByDeletingLastPathComponent];
    if (executableDir) {
        NSString* candidate = [[executableDir stringByAppendingPathComponent:@"shaders"]
                              stringByAppendingPathComponent:filename];
        if ([fileManager fileExistsAtPath:candidate]) {
            if (via) *via = "executable directory";
            return candidate;
        }
    }

    return nil;
}

std::mutex g_shaderDirectoryMutex;
std::string g_shaderDirectory;  // where LoadShaderSource last read common.metal
bool g_shaderDirectoryLogged = false;

std::string ReadFileToString(NSString* path) {
    if (!path) {
        return {};
    }

    NSError* error = nil;
    NSString* contents = [NSString stringWithContentsOfFile:path
                                                   encoding:NSUTF8StringEncoding
                                                      error:&error];
    if (!contents) {
        if (error) {
            NSLog(@"Failed to read shader %@: %@", path, error);
        }
        return {};
    }

    return std::string([contents UTF8String]);
}

std::pair<bool, std::string> ReadFileToStringWithIncludes(NSString* path,
                                                          NSMutableSet<NSString*>* includeStack) {
    if (!path || !includeStack) {
        return {false, {}};
    }

    NSString* normalizedPath = [path stringByStandardizingPath];
    if ([includeStack containsObject:normalizedPath]) {
        NSLog(@"Shader include cycle detected at %@", normalizedPath);
        return {false, {}};
    }

    NSError* error = nil;
    NSString* contents = [NSString stringWithContentsOfFile:normalizedPath
                                                   encoding:NSUTF8StringEncoding
                                                      error:&error];
    if (!contents) {
        if (error) {
            NSLog(@"Failed to read shader %@: %@", normalizedPath, error);
        }
        return {false, {}};
    }

    [includeStack addObject:normalizedPath];

    NSFileManager* fileManager = [NSFileManager defaultManager];
    NSCharacterSet* whitespace = [NSCharacterSet whitespaceCharacterSet];
    NSString* baseDir = [normalizedPath stringByDeletingLastPathComponent];
    NSArray<NSString*>* lines = [contents componentsSeparatedByString:@"\n"];

    std::string expanded;
    expanded.reserve([contents lengthOfBytesUsingEncoding:NSUTF8StringEncoding]);
    for (NSString* line in lines) {
        NSString* trimmed = [line stringByTrimmingCharactersInSet:whitespace];
        if ([trimmed hasPrefix:@"#include \""]) {
            NSRange firstQuote = [trimmed rangeOfString:@"\""];
            if (firstQuote.location == NSNotFound) {
                NSLog(@"Malformed shader include in %@: %@", normalizedPath, line);
                [includeStack removeObject:normalizedPath];
                return {false, {}};
            }

            NSRange searchRange = NSMakeRange(firstQuote.location + 1u,
                                              trimmed.length - firstQuote.location - 1u);
            NSRange secondQuote = [trimmed rangeOfString:@"\"" options:0 range:searchRange];
            if (secondQuote.location == NSNotFound) {
                NSLog(@"Malformed shader include in %@: %@", normalizedPath, line);
                [includeStack removeObject:normalizedPath];
                return {false, {}};
            }

            NSString* relativePath =
                [trimmed substringWithRange:NSMakeRange(firstQuote.location + 1u,
                                                        secondQuote.location - firstQuote.location - 1u)];
            NSString* includePath =
                [[baseDir stringByAppendingPathComponent:relativePath] stringByStandardizingPath];
            if (![fileManager fileExistsAtPath:includePath]) {
                NSLog(@"Shader include %@ not found from %@", relativePath, normalizedPath);
                [includeStack removeObject:normalizedPath];
                return {false, {}};
            }

            auto included = ReadFileToStringWithIncludes(includePath, includeStack);
            if (!included.first) {
                [includeStack removeObject:normalizedPath];
                return {false, {}};
            }
            expanded.append(included.second);
            if (!expanded.empty() && expanded.back() != '\n') {
                expanded.push_back('\n');
            }
            continue;
        }

        expanded.append([line UTF8String]);
        expanded.push_back('\n');
    }

    [includeStack removeObject:normalizedPath];
    return {true, expanded};
}

std::string LoadShaderSource() {
    const char* commonVia = "";
    NSString* commonPath = FindShaderPath(@"common.metal", &commonVia);
    NSString* pathtracePath = FindShaderPath(@"pathtrace.metal");
    NSString* mneePath = FindShaderPath(@"mnee.metal");
    NSString* displayPath = FindShaderPath(@"display.metal");

    if (!commonPath || !pathtracePath || !mneePath || !displayPath) {
        NSLog(@"Unable to locate shader sources");
        return {};
    }

    {
        NSString* directory = [commonPath stringByDeletingLastPathComponent];
        std::lock_guard<std::mutex> lock(g_shaderDirectoryMutex);
        g_shaderDirectory = directory.UTF8String;
        if (!g_shaderDirectoryLogged) {
            g_shaderDirectoryLogged = true;
            NSLog(@"[Shaders] Reading the shader sources from %@ (found through the %s)", directory, commonVia);
            for (NSString* path : @[ pathtracePath, mneePath, displayPath ]) {
                if (![[path stringByDeletingLastPathComponent] isEqualToString:directory]) {
                    NSLog(@"[Shaders] warning: %@ comes from another directory than common.metal (%@)", path,
                          directory);
                }
            }
        }
    }

    NSMutableSet<NSString*>* includeStack = [NSMutableSet set];
    std::string shaderSource = ReadFileToString(commonPath);
    shaderSource.append("\n");
    auto expandedPathtrace = ReadFileToStringWithIncludes(pathtracePath, includeStack);
    if (!expandedPathtrace.first) {
        return {};
    }
    shaderSource.append(expandedPathtrace.second);
    shaderSource.append("\n");
    shaderSource.append(ReadFileToString(mneePath));
    shaderSource.append("\n");
    shaderSource.append(ReadFileToString(displayPath));

    if (shaderSource.empty()) {
        NSLog(@"Shader source is empty");
        return {};
    }

    return shaderSource;
}

uint64_t HashShaderSource(const std::string& source) {
    uint64_t hash = 1469598103934665603ull;
    for (const char rawC : source) {
        const unsigned char c = static_cast<unsigned char>(rawC);
        hash ^= static_cast<uint64_t>(c);
        hash *= 1099511628211ull;
    }
    return hash;
}

NSString* BinaryArchivePathForSource(const std::string& shaderSource, bool sourceFeatures) {
    NSArray<NSURL*>* cacheUrls =
        [[NSFileManager defaultManager] URLsForDirectory:NSCachesDirectory
                                               inDomains:NSUserDomainMask];
    NSURL* cacheUrl = cacheUrls.count > 0 ? cacheUrls[0] : nil;
    if (!cacheUrl) {
        return nil;
    }
    NSString* directory =
        [[cacheUrl path] stringByAppendingPathComponent:@"MetalPathTracer/PipelineArchives"];
    NSError* createError = nil;
    [[NSFileManager defaultManager] createDirectoryAtPath:directory
                              withIntermediateDirectories:YES
                                               attributes:nil
                                                    error:&createError];
    if (createError) {
        NSLog(@"[PipelineCache] Failed to create archive directory %@: %@", directory, createError);
        return nil;
    }
    NSString* filename =
        [NSString stringWithFormat:@"pathtracer_%016llx%@.metallibarchive",
                                   static_cast<unsigned long long>(HashShaderSource(shaderSource)),
                                   sourceFeatures ? @"_source" : @""];
    return [directory stringByAppendingPathComponent:filename];
}

// Marks this shader version's archives as used now, and once per process deletes the versions that no run used for
// kPipelineArchiveMaxAgeDays (PipelineArchivePrune.h defines "used" and the safety rules). The prune is logged, with
// what it removed and what it kept, also when it removes nothing.
void MaintainPipelineArchives(NSString* archivePath, uint64_t hash) {
    const std::string directory = [[archivePath stringByDeletingLastPathComponent] fileSystemRepresentation];
    const PathTracer::PipelineArchiveMarkResult mark = PathTracer::MarkPipelineArchivesUsed(directory, hash);
    if (mark.openError != 0) {
        NSLog(@"[PipelineCache] Could not read the cache folder %s to mark this build's archives as used (%s); "
              @"another build's run can prune them",
              directory.c_str(), strerror(mark.openError));
    } else if (mark.marked < mark.found) {
        NSLog(@"[PipelineCache] Could not mark %zu of %zu archive files of this build's version %016llx as used (%s); "
              @"another build's run can prune them",
              mark.found - mark.marked, mark.found, static_cast<unsigned long long>(hash), strerror(mark.markError));
    }
    static std::once_flag pruneOnce;
    std::call_once(pruneOnce, [&] {
        const CFAbsoluteTime start = CFAbsoluteTimeGetCurrent();
        const PathTracer::PipelineArchivePruneResult result = PathTracer::PrunePipelineArchives(
            directory, hash, time(nullptr), static_cast<time_t>(PathTracer::kPipelineArchiveMaxAgeDays) * 24 * 3600);
        const double ms = (CFAbsoluteTimeGetCurrent() - start) * 1000.0;
        if (result.openError != 0) {
            NSLog(@"[PipelineCache] Prune: could not read the cache folder %s (%s); nothing removed",
                  directory.c_str(), strerror(result.openError));
            return;
        }
        NSLog(@"[PipelineCache] Prune: removed %zu archive files (%llu bytes, %.1f MB) of shader versions not "
              @"used for %d days (versions: %zu); kept %zu files (%.1f MB), with this build's version %016llx, "
              @"in %s; %.0f ms",
              result.removedFiles, static_cast<unsigned long long>(result.removedBytes),
              static_cast<double>(result.removedBytes) / 1048576.0, PathTracer::kPipelineArchiveMaxAgeDays,
              result.removedFamilies, result.keptFiles, static_cast<double>(result.keptBytes) / 1048576.0,
              static_cast<unsigned long long>(hash), directory.c_str(), ms);
        if (result.failedFiles > 0) {
            NSLog(@"[PipelineCache] Could not remove %zu old archive files; they stay and the next run tries again",
                  result.failedFiles);
        }
        if (result.raceKeptFamilies > 0) {
            NSLog(@"[PipelineCache] Kept %zu old shader versions that another run used during the prune",
                  result.raceKeptFamilies);
        }
    });
}

}  // namespace

namespace PathTracer {

// Test only (Pipelines.h): the software megakernel runs this many samples per frame (0 keeps one), so that its sample
// loop can be checked bit for bit against one dispatch per sample (hardware tracing is not bit-reproducible).
// Headless batches the same number (MetalHeadlessRenderer.mm).
uint32_t TestSoftwareMegakernelSamplesPerFrame() {
    static const uint32_t samples = [] {
        const char* value = std::getenv("PT_TEST_SWRT_SAMPLES_PER_FRAME");
        if (!value || !*value) {
            return 0u;
        }
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(value, &end, 10);
        return end == value ? 0u : static_cast<uint32_t>(parsed);
    }();
    return samples;
}

std::string ResolvedShaderDirectory() {
    std::lock_guard<std::mutex> lock(g_shaderDirectoryMutex);
    return g_shaderDirectory;
}

// The megakernel integrate pipelines (software, hardware, hardware with default features). Each is a cold compile of
// minutes and a run dispatches one of them, or none on the wavefront, so a variant missing from the archives is built
// on first use, into its own archive file (written whole and renamed into place, so parallel runs never overwrite one
// another's variants). A variant already in an archive is created at initialization, as before, without compiling.
// The window builds the missing ones in the background once a frame is on screen. The background build holds its own
// reference to this state, so a reload or a quit during it frees nothing under it. This file is built without ARC.
struct Pipelines::LazyIntegrateState {
    std::mutex mutex;  // serializes builds; a built variant is read through `ready` without it
    id<MTLDevice> device = nil;
    id<MTLLibrary> library = nil;
    id<MTLBinaryArchive> mainArchive = nil;
    std::string archiveBase;  // main archive path without its extension; empty without archives
    bool deviceSupportsRaytracing = false;
    bool verboseTiming = false;
    id<MTLComputePipelineState> pipelines[7] = {nil, nil, nil, nil, nil, nil, nil};
    std::atomic<bool> ready[7] = {false, false, false, false, false, false, false};
    std::atomic<bool> failed[7] = {false, false, false, false, false, false, false};
    std::atomic<bool> cancelled{false};
    std::atomic<bool> backgroundStarted{false};
    std::atomic<bool> wavefrontFirst{false};  // the background build takes the shade pipelines first
    std::atomic<bool> defaultShadeFirst{false};  // ... and of those, the default-features direct-surface one first
    std::atomic<int> preferredIntegrate{-1};  // a window frame waits for this integrate variant: built next
    // Which Pipelines object owns this state, and which library it was built from. The window has two objects (the
    // base one, and the source-feature one for scenes with source features), each with its own library and its own
    // lazy variants under the same labels, and a library build replaces the state; the build logs name both, so two
    // builds under one label can be told apart.
    const char* owner = "base";
    uint32_t libraryGeneration = 0u;
    // Foreground callers blocked on `mutex`. The background build does not start its next variant while one waits:
    // std::mutex is not fair, so a background loop that re-locks at once kept a waiting frame blocked through every
    // variant it had left (103 s on a cold start, measured), not only the one compiling when the frame asked.
    std::mutex waitersMutex;
    std::condition_variable waitersChanged;
    int foregroundWaiters = 0;  // guarded by waitersMutex
    // Set by setBackgroundBuildPaused (guarded by waitersMutex): the loop does not start its next variant while set.
    bool backgroundPaused = false;
    std::mutex recordsMutex;
    std::vector<CompilationRecord> records;

    ~LazyIntegrateState() {
        for (id<MTLComputePipelineState> pipeline : pipelines) {
            [pipeline release];
        }
        [mainArchive release];
        [library release];
        [device release];
    }
};

namespace {

constexpr int kIntegrateSoftware = 0;
constexpr int kIntegrateHardware = 1;
constexpr int kIntegrateHardwareDefaultFeatures = 2;
// The wavefront shade kernel's specializations (direct and resolved surface, function constant 1): the
// default-features ones and the general ones, all built on first use like the integrate variants. A source-feature
// build spent 24 of its 34 s on the two general ones, which a megakernel scene never uses.
constexpr int kWavefrontShadeDefaultFeatures = 3;
constexpr int kWavefrontShadeResolvedDefaultFeatures = 4;
constexpr int kWavefrontShade = 5;
constexpr int kWavefrontShadeResolved = 6;
constexpr int kLazyVariantCount = 7;

// Counts the lazy states created in this process (one per library build of a Pipelines object), for the build logs.
std::atomic<uint32_t> g_lazyLibraryGeneration{0u};

bool LazyVariantNeedsRaytracing(int variant) {
    return variant == kIntegrateHardware || variant == kIntegrateHardwareDefaultFeatures;
}

bool LazyVariantIsShade(int variant) {
    return variant >= kWavefrontShadeDefaultFeatures;
}

bool LazyVariantHasDefaultFeatures(int variant) {
    return variant == kIntegrateHardwareDefaultFeatures || variant == kWavefrontShadeDefaultFeatures ||
           variant == kWavefrontShadeResolvedDefaultFeatures;
}

bool LazyVariantShadesResolvedSurface(int variant) {
    return variant == kWavefrontShadeResolvedDefaultFeatures || variant == kWavefrontShadeResolved;
}

NSString* IntegrateVariantFunction(int variant) {
    return variant == kIntegrateSoftware ? @"pathtraceIntegrateKernel"
         : LazyVariantIsShade(variant) ? @"wavefrontShadeKernel"
                                       : @"pathtraceIntegrateHardwareKernel";
}

NSString* IntegrateVariantLabel(int variant) {
    return variant == kIntegrateSoftware ? @"Path Trace Integrate"
         : variant == kIntegrateHardware ? @"Path Trace Integrate (HW)"
         : variant == kIntegrateHardwareDefaultFeatures ? @"Path Trace Integrate (HW, default features)"
         : variant == kWavefrontShadeDefaultFeatures ? @"Wavefront Shade (default features)"
         : variant == kWavefrontShadeResolvedDefaultFeatures ? @"Wavefront Shade Resolved (default features)"
         : variant == kWavefrontShade ? @"Wavefront Shade"
                                      : @"Wavefront Shade Resolved";
}

}  // namespace

// Builds or loads one variant; the caller holds state.mutex. With archiveHitOnly, only an archive hit creates it
// (initialization); otherwise a miss compiles it into its own archive. A failure is recorded and logged with the
// pipeline error; stopping the run is the caller's.
static bool BuildIntegrateVariantLocked(Pipelines::LazyIntegrateState& state, int variant, bool archiveHitOnly) {
    NSString* label = IntegrateVariantLabel(variant);
    NSString* functionName = IntegrateVariantFunction(variant);
    const bool defaultFeatures = LazyVariantHasDefaultFeatures(variant);
    // Shared shader code reads the default-features function constant (index 2), and Metal only builds pipelines
    // from such functions once specialized: unset, kMegakernelDefaultFeatures is false (shaders/common.metal).
    MTLFunctionConstantValues* constants = [[[MTLFunctionConstantValues alloc] init] autorelease];
    if (defaultFeatures) {
        bool enabled = true;
        [constants setConstantValue:&enabled type:MTLDataTypeBool atIndex:2];
    }
    if (variant == kIntegrateSoftware) {
        // The software kernel's sample loop (index 3): compiled in only when the test switch runs more than one
        // software sample per frame. RenderLoop::encodeIntegration runs one otherwise, and the loop, compiled in,
        // cost that one sample time (O63).
        bool softwareSampleLoop = TestSoftwareMegakernelSamplesPerFrame() > 1u;
        [constants setConstantValue:&softwareSampleLoop type:MTLDataTypeBool atIndex:3];
    }
    if (LazyVariantIsShade(variant)) {
        // The shade kernel's surface source (index 1): resolved by the resolve-surface pass, or resolved inline.
        bool resolvedSurface = LazyVariantShadesResolvedSurface(variant);
        [constants setConstantValue:&resolvedSurface type:MTLDataTypeBool atIndex:1];
    }
    NSError* functionError = nil;
    id<MTLFunction> function = [[state.library newFunctionWithName:functionName
                                                   constantValues:constants
                                                            error:&functionError] autorelease];
    if (!function) {
        if (!archiveHitOnly) {
            NSLog(defaultFeatures || LazyVariantIsShade(variant) || variant == kIntegrateSoftware
                      ? @"Unable to specialize compute function '%@': %@"
                      : @"Unable to find compute function '%@': %@",
                  functionName, functionError);
            // Recorded as a failed build, as a pipeline-creation failure is: the background loop moves on, and a
            // frame that needs this variant stops the run instead of waiting for it.
            state.failed[variant].store(true);
        }
        return false;
    }
    MTLComputePipelineDescriptor* descriptor = [[[MTLComputePipelineDescriptor alloc] init] autorelease];
    const bool rayTracingFlag = EnableRayTracingIfAvailable(descriptor);
    descriptor.computeFunction = function;
    descriptor.label = label;

    NSString* variantPath = state.archiveBase.empty() ? nil
        : [NSString stringWithFormat:@"%s_integrate%d.metallibarchive", state.archiveBase.c_str(), variant];
    const bool archivesSupported = variantPath && [descriptor respondsToSelector:@selector(setBinaryArchives:)] &&
        [state.device respondsToSelector:@selector(newBinaryArchiveWithDescriptor:error:)];
    CFAbsoluteTime start = CFAbsoluteTimeGetCurrent();
    id<MTLComputePipelineState> pipeline = nil;
    NSError* localError = nil;
    bool compiled = false;
    if (archivesSupported) {
        // Its own archive first, then the main one (which held every variant before they were built lazily).
        NSMutableArray* archives = [NSMutableArray array];
        if ([[NSFileManager defaultManager] fileExistsAtPath:variantPath]) {
            MTLBinaryArchiveDescriptor* existing = [[[MTLBinaryArchiveDescriptor alloc] init] autorelease];
            existing.url = [NSURL fileURLWithPath:variantPath];
            id<MTLBinaryArchive> archive = [[state.device newBinaryArchiveWithDescriptor:existing error:nil] autorelease];
            if (archive) {
                [archives addObject:archive];
            }
        }
        if (state.mainArchive) {
            [archives addObject:state.mainArchive];
        }
        if (archives.count > 0) {
            descriptor.binaryArchives = archives;
            pipeline = [state.device newComputePipelineStateWithDescriptor:descriptor
                                                                   options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                                reflection:nil
                                                                     error:nil];
        }
        if (!pipeline && !archiveHitOnly) {
            MTLBinaryArchiveDescriptor* fresh = [[[MTLBinaryArchiveDescriptor alloc] init] autorelease];
            id<MTLBinaryArchive> archive = [[state.device newBinaryArchiveWithDescriptor:fresh error:nil] autorelease];
            if (archive) {
                NSError* addError = nil;
                [archive addComputePipelineFunctionsWithDescriptor:descriptor error:&addError];
                if (addError && state.verboseTiming) {
                    NSLog(@"[PipelineCache] Failed to add compute descriptor %@ to archive: %@", label, addError);
                }
                descriptor.binaryArchives = @[archive];
            }
            pipeline = [state.device newComputePipelineStateWithDescriptor:descriptor
                                                                   options:0
                                                                reflection:nil
                                                                     error:&localError];
            compiled = true;
            if (pipeline && archive) {
                NSString* tmp = [variantPath stringByAppendingFormat:@".%d.tmp", getpid()];
                NSError* serializeError = nil;
                if ([archive serializeToURL:[NSURL fileURLWithPath:tmp] error:&serializeError]) {
                    rename([tmp fileSystemRepresentation], [variantPath fileSystemRepresentation]);
                } else if (state.verboseTiming) {
                    NSLog(@"[PipelineCache] Failed to serialize the %@ archive: %@", label, serializeError);
                }
            }
        }
    } else if (!archiveHitOnly) {
        pipeline = [state.device newComputePipelineStateWithDescriptor:descriptor
                                                               options:0
                                                            reflection:nil
                                                                 error:&localError];
        compiled = true;
    }
    const double ms = (CFAbsoluteTimeGetCurrent() - start) * 1000.0;
    if (!pipeline && archiveHitOnly) {
        return false;  // not in an archive: built on first use
    }
    {
        Pipelines::CompilationRecord record{};
        record.key = std::string([label UTF8String]);
        record.functionName = std::string([functionName UTF8String]);
        record.stage = "compute";
        record.compileMs = ms;
        record.success = pipeline != nil;
        record.rayTracingSupportFlag = rayTracingFlag;
        record.specialization = defaultFeatures ? "function_constant:default_features"
                              : variant == kIntegrateSoftware
                                  ? (TestSoftwareMegakernelSamplesPerFrame() > 1u ? "function_constant:sample_loop_on"
                                                                                 : "function_constant:sample_loop_off")
                              : variant == kWavefrontShade ? "function_constant:direct_surface"
                              : variant == kWavefrontShadeResolved ? "function_constant:resolved_surface"
                              : rayTracingFlag ? "raytracing_descriptor_enabled" : "default_descriptor";
        std::lock_guard<std::mutex> recordsLock(state.recordsMutex);
        state.records.push_back(std::move(record));
    }
    if (state.verboseTiming) {
        NSLog(@"[Timing] ComputePipelineCompileMs %@=%.2f", label, ms);
    }
    if (!pipeline) {
        NSLog(defaultFeatures || LazyVariantIsShade(variant) ? @"Failed to create specialized compute pipeline '%@': %@"
                                                             : @"Failed to create compute pipeline '%@': %@",
              functionName, localError);
        state.failed[variant].store(true);
        return false;
    }
    if (compiled) {
        NSLog(@"[Pipelines] Built %@ on first use in %.0f ms (%s pipelines, library %u)", label, ms, state.owner,
              state.libraryGeneration);
        FrameGapEvents::record("built %s (%s pipelines, library %u) in %.0f ms", [label UTF8String], state.owner,
                               state.libraryGeneration, ms);
    }
    state.pipelines[variant] = pipeline;  // +1 from new..., released with the state
    state.ready[variant].store(true, std::memory_order_release);
    return true;
}

MTLComputePipelineStateHandle Pipelines::integrateVariant(const std::shared_ptr<LazyIntegrateState>& state,
                                                          int variant, bool foreground) {
    if (!state || (LazyVariantNeedsRaytracing(variant) && !state->deviceSupportsRaytracing)) {
        return nil;
    }
    if (state->ready[variant].load(std::memory_order_acquire)) {
        return state->pipelines[variant];
    }
    if (!state->failed[variant].load()) {
        std::unique_lock<std::mutex> lock(state->mutex, std::try_to_lock);
        if (!lock.owns_lock()) {
            if (!foreground) {
                lock.lock();
            } else {
                NSLog(@"[Pipelines] Waiting for %@ (%s pipelines, library %u): another integrate pipeline is "
                      @"compiling",
                      IntegrateVariantLabel(variant), state->owner, state->libraryGeneration);
                const CFAbsoluteTime waitStart = CFAbsoluteTimeGetCurrent();
                {
                    std::lock_guard<std::mutex> waiters(state->waitersMutex);
                    ++state->foregroundWaiters;
                }
                lock.lock();
                {
                    std::lock_guard<std::mutex> waiters(state->waitersMutex);
                    --state->foregroundWaiters;
                }
                state->waitersChanged.notify_all();
                const double waitedSeconds = CFAbsoluteTimeGetCurrent() - waitStart;
                NSLog(@"[Pipelines] Waited %.1f s for %@ (%s pipelines, library %u)", waitedSeconds,
                      IntegrateVariantLabel(variant), state->owner, state->libraryGeneration);
                FrameGapEvents::record("waited %.1f s for %s (%s pipelines, library %u)", waitedSeconds,
                                       [IntegrateVariantLabel(variant) UTF8String], state->owner,
                                       state->libraryGeneration);
            }
        }
        if (!state->ready[variant].load() && !state->failed[variant].load()) {
            BuildIntegrateVariantLocked(*state, variant, /*archiveHitOnly=*/false);
        }
    }
    if (state->ready[variant].load(std::memory_order_acquire)) {
        return state->pipelines[variant];
    }
    if (foreground) {
        // As when this pipeline failed at initialization: the run stops (the error is logged above).
        NSLog(@"[Pipelines] %@ failed to build; stopping.", IntegrateVariantLabel(variant));
        std::exit(EXIT_FAILURE);
    }
    return nil;
}

MTLComputePipelineStateHandle Pipelines::integrate() const {
    return integrateVariant(m_lazyIntegrate, kIntegrateSoftware, true);
}

MTLComputePipelineStateHandle Pipelines::integrateHardware() const {
    return integrateVariant(m_lazyIntegrate, kIntegrateHardware, true);
}

MTLComputePipelineStateHandle Pipelines::integrateHardwareDefaultFeatures() const {
    return integrateVariant(m_lazyIntegrate, kIntegrateHardwareDefaultFeatures, true);
}

// The wavefront shade variants never wait: a variant that is not built yet is built here only when no background build
// has started and no other build holds the lazy-build mutex. Once the GUI's background build has started, it builds
// them: a cold shade variant compiled here took 28 s on the window's thread. Otherwise, or after a failed build, this
// returns nil and the caller keeps the general shade pipeline for that frame.
MTLComputePipelineStateHandle Pipelines::lazyVariantWithoutWaiting(const std::shared_ptr<LazyIntegrateState>& state,
                                                                   int variant) {
    if (!state) {
        return nil;
    }
    if (state->ready[variant].load(std::memory_order_acquire)) {
        return state->pipelines[variant];
    }
    if (state->failed[variant].load() || state->backgroundStarted.load()) {
        return nil;
    }
    std::unique_lock<std::mutex> lock(state->mutex, std::try_to_lock);
    if (!lock.owns_lock()) {
        return nil;
    }
    if (!state->ready[variant].load() && !state->failed[variant].load()) {
        BuildIntegrateVariantLocked(*state, variant, /*archiveHitOnly=*/false);
    }
    return state->ready[variant].load(std::memory_order_acquire) ? state->pipelines[variant] : nil;
}

MTLComputePipelineStateHandle Pipelines::wavefrontShadeDefaultFeatures() const {
    return lazyVariantWithoutWaiting(m_lazyIntegrate, kWavefrontShadeDefaultFeatures);
}

MTLComputePipelineStateHandle Pipelines::wavefrontShadeResolvedDefaultFeatures() const {
    return lazyVariantWithoutWaiting(m_lazyIntegrate, kWavefrontShadeResolvedDefaultFeatures);
}

MTLComputePipelineStateHandle Pipelines::wavefrontShade() const {
    return integrateVariant(m_lazyIntegrate, kWavefrontShade, true);
}

MTLComputePipelineStateHandle Pipelines::wavefrontShadeResolved() const {
    return integrateVariant(m_lazyIntegrate, kWavefrontShadeResolved, true);
}

bool Pipelines::wavefrontShadeDefaultFeaturesReady() const {
    return m_lazyIntegrate && m_lazyIntegrate->ready[kWavefrontShadeDefaultFeatures].load(std::memory_order_acquire);
}

bool Pipelines::wavefrontShadeDefaultFeaturesFailed() const {
    return m_lazyIntegrate && m_lazyIntegrate->failed[kWavefrontShadeDefaultFeatures].load();
}

bool Pipelines::wavefrontShadeResolvedDefaultFeaturesReady() const {
    return m_lazyIntegrate &&
           m_lazyIntegrate->ready[kWavefrontShadeResolvedDefaultFeatures].load(std::memory_order_acquire);
}

bool Pipelines::wavefrontShadeResolvedDefaultFeaturesFailed() const {
    return m_lazyIntegrate && m_lazyIntegrate->failed[kWavefrontShadeResolvedDefaultFeatures].load();
}

void Pipelines::preferDefaultFeaturesShade(bool preferDefault) const {
    if (m_lazyIntegrate) {
        m_lazyIntegrate->defaultShadeFirst.store(preferDefault);
    }
}

bool Pipelines::integrateVariantPending(int variant) const {
    if (!m_lazyIntegrate || variant < kIntegrateSoftware || variant > kIntegrateHardwareDefaultFeatures) {
        return false;
    }
    const LazyIntegrateState& state = *m_lazyIntegrate;
    if (LazyVariantNeedsRaytracing(variant) && !state.deviceSupportsRaytracing) {
        return false;
    }
    return !state.ready[variant].load(std::memory_order_acquire) && !state.failed[variant].load();
}

bool Pipelines::integrateVariantsPending() const {
    for (int variant = kIntegrateSoftware; variant <= kIntegrateHardwareDefaultFeatures; ++variant) {
        if (integrateVariantPending(variant)) {
            return true;
        }
    }
    return false;
}

bool Pipelines::integrateVariantFailed(int variant) const {
    return m_lazyIntegrate && variant >= kIntegrateSoftware && variant <= kIntegrateHardwareDefaultFeatures &&
           m_lazyIntegrate->failed[variant].load();
}

void Pipelines::clearPreferredIntegrate() const {
    if (m_lazyIntegrate) {
        m_lazyIntegrate->preferredIntegrate.store(-1);
    }
}

void Pipelines::buildIntegrateVariantFirst(int variant) const {
    if (!m_lazyIntegrate || variant < kIntegrateSoftware || variant > kIntegrateHardwareDefaultFeatures) {
        return;
    }
    m_lazyIntegrate->preferredIntegrate.store(variant);
    buildIntegrateVariantsInBackground();
}

std::string Pipelines::integrateVariantLabel(int variant) const {
    if (variant < kIntegrateSoftware || variant > kIntegrateHardwareDefaultFeatures) {
        return "integrate pipeline";
    }
    std::string label = [IntegrateVariantLabel(variant) UTF8String];
    if (m_lazyIntegrate) {
        label += " (" + std::string(m_lazyIntegrate->owner) + " pipelines, library " +
                 std::to_string(m_lazyIntegrate->libraryGeneration) + ")";
    }
    return label;
}

bool Pipelines::wavefrontShadeReady(bool resolvedSurface) const {
    return m_lazyIntegrate && m_lazyIntegrate->ready[kWavefrontShade].load(std::memory_order_acquire) &&
           (!resolvedSurface || m_lazyIntegrate->ready[kWavefrontShadeResolved].load(std::memory_order_acquire));
}

bool Pipelines::wavefrontShadeFailed(bool resolvedSurface) const {
    return m_lazyIntegrate && (m_lazyIntegrate->failed[kWavefrontShade].load() ||
                               (resolvedSurface && m_lazyIntegrate->failed[kWavefrontShadeResolved].load()));
}

bool Pipelines::integrateHardwareAvailable() const {
    return m_lazyIntegrate && m_lazyIntegrate->deviceSupportsRaytracing;
}

void Pipelines::buildIntegrateVariantsInBackground(bool wavefrontFirst) const {
    std::shared_ptr<LazyIntegrateState> state = m_lazyIntegrate;
    if (!state) {
        return;
    }
    if (wavefrontFirst) {
        state->wavefrontFirst.store(true);
    }
    if (state->backgroundStarted.exchange(true)) {
        return;
    }
    bool missing = false;
    for (int variant = 0; variant < kLazyVariantCount; ++variant) {
        missing = missing || (!state->ready[variant].load() &&
                              (!LazyVariantNeedsRaytracing(variant) || state->deviceSupportsRaytracing));
    }
    if (!missing) {
        return;
    }
    NSLog(@"[Pipelines] Building the integrate pipelines not built yet in the background (%s pipelines, library %u, "
          @"%s first)",
          state->owner, state->libraryGeneration, state->wavefrontFirst.load() ? "shade" : "integrate");
    bool startsPaused = false;
    {
        std::lock_guard<std::mutex> waiters(state->waitersMutex);
        startsPaused = state->backgroundPaused;
    }
    if (startsPaused) {
        // setBackgroundBuildPaused logs only once the loop has started, so a pause set before it would go unlogged.
        NSLog(@"[Pipelines] Background build starts paused (%s pipelines, library %u): the window's scene uses the "
              @"other library, which still has pipelines to build",
              state->owner, state->libraryGeneration);
    }
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        // The next variant not built yet, in the current order: a wavefront frame waiting for a shade pipeline moves
        // the shade ones first (wavefrontFirst), also after the loop has started, and the default-features one first
        // of those when that frame needs only it (defaultShadeFirst; on bitterli_living_room_3 the general shade
        // took 12.7 s and the default-features one 8.6 s, compiled in that order before).
        // preferredPick says whether the pick is the variant a window frame waits for: the loop compiles it at
        // user-initiated QoS. It comes from the same read of preferredIntegrate as the pick, so a request that changes
        // between the pick and the compile cannot drop the boost of the variant picked for it.
        auto nextVariant = [&state](bool& preferredPick) -> int {
            preferredPick = false;
            // A window frame that waits for an integrate variant (buildIntegrateVariantFirst) has it built next.
            const int preferred = state->preferredIntegrate.load();
            if (preferred >= 0 && !state->ready[preferred].load() && !state->failed[preferred].load() &&
                (!LazyVariantNeedsRaytracing(preferred) || state->deviceSupportsRaytracing)) {
                preferredPick = true;
                return preferred;
            }
            static constexpr int kIntegrateFirst[] = {kIntegrateHardwareDefaultFeatures, kIntegrateHardware,
                                                      kIntegrateSoftware, kWavefrontShadeDefaultFeatures,
                                                      kWavefrontShadeResolvedDefaultFeatures, kWavefrontShade,
                                                      kWavefrontShadeResolved};
            static constexpr int kShadeFirst[] = {kWavefrontShade, kWavefrontShadeDefaultFeatures,
                                                  kWavefrontShadeResolved, kWavefrontShadeResolvedDefaultFeatures,
                                                  kIntegrateHardwareDefaultFeatures, kIntegrateHardware,
                                                  kIntegrateSoftware};
            static constexpr int kDefaultShadeFirst[] = {kWavefrontShadeDefaultFeatures, kWavefrontShade,
                                                         kWavefrontShadeResolved,
                                                         kWavefrontShadeResolvedDefaultFeatures,
                                                         kIntegrateHardwareDefaultFeatures, kIntegrateHardware,
                                                         kIntegrateSoftware};
            const int* order = !state->wavefrontFirst.load()      ? kIntegrateFirst
                             : state->defaultShadeFirst.load() ? kDefaultShadeFirst
                                                               : kShadeFirst;
            for (int i = 0; i < kLazyVariantCount; ++i) {
                const int variant = order[i];
                if (!state->ready[variant].load() && !state->failed[variant].load() &&
                    (!LazyVariantNeedsRaytracing(variant) || state->deviceSupportsRaytracing)) {
                    return variant;
                }
            }
            return -1;
        };
        const CFAbsoluteTime loopStart = CFAbsoluteTimeGetCurrent();
        int attempted = 0;
        bool preferredPick = false;
        for (int variant = nextVariant(preferredPick); variant >= 0; variant = nextVariant(preferredPick)) {
            {
                // A waiting frame takes the mutex before the next variant starts, so it waits for at most the one
                // variant compiling when it asked.
                std::unique_lock<std::mutex> waiters(state->waitersMutex);
                state->waitersChanged.wait(waiters, [&state]() {
                    return state->cancelled.load() || (state->foregroundWaiters == 0 && !state->backgroundPaused);
                });
            }
            if (state->cancelled.load()) {
                NSLog(@"[Pipelines] Background build stopped (%s pipelines, library %u): its library was replaced or "
                      @"shut down",
                      state->owner, state->libraryGeneration);
                return;
            }
            // Pick again after the wait: a pause lasts while the window shows the other library's scene, and the
            // frame that resumes this loop can wait for another variant (preferredIntegrate) or for a shade
            // (wavefrontFirst). The variant picked before the pause would otherwise compile first.
            const int picked = variant;
            variant = nextVariant(preferredPick);
            if (variant < 0) {
                break;
            }
            if (variant != picked) {
                const char* reason =
                    preferredPick ? "a window frame waits for it"
                    : state->failed[picked].load() ? "the build of the variant picked before failed during the wait"
                    : state->ready[picked].load()  ? "the variant picked before was built during the wait"
                    : state->wavefrontFirst.load() ? "the loop's order takes the shade pipelines first"
                                                   : "no frame waits for the variant picked before any more";
                NSLog(@"[Pipelines] Background build picks %s instead of %s after its wait: %s (%s pipelines, "
                      @"library %u)",
                      [IntegrateVariantLabel(variant) UTF8String], [IntegrateVariantLabel(picked) UTF8String], reason,
                      state->owner, state->libraryGeneration);
            }
            // Held only while a variant compiles, not while the loop waits or is paused: a paused loop is not a
            // running build, and it must not keep the system awake or count in the frame-gap report.
            // Without the activity, macOS naps a hidden or occluded window and these compiles ran ~3x slower (a cold
            // HW integrate variant: 68 s instead of 21 s); a switch that needs one waits for it.
            ScopedUserActivity activity(@"Building integrate pipelines in the background");
            FrameGapEvents::BackgroundBuild runningBuild;
            if (preferredPick) {
                // A window frame waits for this variant (buildIntegrateVariantFirst): compile it at the priority of
                // a user-initiated wait, not at this queue's utility one, which the Metal compiler service inherits.
                // At utility the cold software variant took 23-24 s instead of the 15 s it took on the window's thread.
                dispatch_block_t compile =
                    dispatch_block_create_with_qos_class(DISPATCH_BLOCK_ENFORCE_QOS_CLASS, QOS_CLASS_USER_INITIATED, 0, ^{
                        integrateVariant(state, variant, /*foreground=*/false);
                    });
                compile();
                Block_release(compile);
            } else {
                integrateVariant(state, variant, /*foreground=*/false);
            }
            ++attempted;
        }
        NSLog(@"[Pipelines] Background build finished (%s pipelines, library %u): %d variants in %.1f s",
              state->owner, state->libraryGeneration, attempted, CFAbsoluteTimeGetCurrent() - loopStart);
        FrameGapEvents::record("background build finished (%s pipelines, library %u)", state->owner,
                               state->libraryGeneration);
    });
}

void Pipelines::setBackgroundBuildPaused(bool paused) const {
    std::shared_ptr<LazyIntegrateState> state = m_lazyIntegrate;
    if (!state) {
        return;
    }
    {
        std::lock_guard<std::mutex> waiters(state->waitersMutex);
        if (state->backgroundPaused == paused) {
            return;
        }
        state->backgroundPaused = paused;
    }
    state->waitersChanged.notify_all();
    if (state->backgroundStarted.load() && !backgroundBuildComplete()) {
        NSLog(@"[Pipelines] Background build %s (%s pipelines, library %u): %s", paused ? "paused" : "resumed",
              state->owner, state->libraryGeneration,
              paused ? "the window's scene uses the other library, which still has pipelines to build"
                     : "the other library has nothing left to build, or the window's scene uses this one");
    }
}

bool Pipelines::backgroundBuildStarted() const {
    return m_lazyIntegrate && m_lazyIntegrate->backgroundStarted.load();
}

bool Pipelines::backgroundBuildComplete() const {
    std::shared_ptr<LazyIntegrateState> state = m_lazyIntegrate;
    if (!state) {
        return true;
    }
    for (int variant = 0; variant < kLazyVariantCount; ++variant) {
        if (!state->ready[variant].load() && !state->failed[variant].load() &&
            (!LazyVariantNeedsRaytracing(variant) || state->deviceSupportsRaytracing)) {
            return false;
        }
    }
    return true;
}

Pipelines::CompilationReport Pipelines::compilationReport() const {
    CompilationReport report = m_compilationReport;
    if (m_lazyIntegrate) {
        std::lock_guard<std::mutex> lock(m_lazyIntegrate->recordsMutex);
        for (const CompilationRecord& record : m_lazyIntegrate->records) {
            if (record.success) {
                ++report.computePipelineCount;
            } else {
                ++report.failedPipelineCount;
            }
            report.records.push_back(record);
        }
    }
    return report;
}

bool Pipelines::compileShaders(MTLDeviceHandle device) {
    m_device = device;
    if (!m_device) {
        NSLog(@"Pipelines::compileShaders - device is nil");
        return false;
    }

    std::string shaderSource = LoadShaderSource();
    if (shaderSource.empty()) {
        return false;
    }
    m_compilationReport.shaderSourceBytes = shaderSource.size();
    m_binaryArchive = nil;
    m_binaryArchivePath.clear();
    NSString* archivePath = BinaryArchivePathForSource(shaderSource, m_sourceFeatures);
    if (archivePath) {
        MaintainPipelineArchives(archivePath, HashShaderSource(shaderSource));
    }
    if (archivePath && [m_device respondsToSelector:@selector(newBinaryArchiveWithDescriptor:error:)]) {
        MTLBinaryArchiveDescriptor* archiveDescriptor = [[MTLBinaryArchiveDescriptor alloc] init];
        if ([[NSFileManager defaultManager] fileExistsAtPath:archivePath]) {
            archiveDescriptor.url = [NSURL fileURLWithPath:archivePath];
        }
        NSError* archiveError = nil;
        m_binaryArchive = [m_device newBinaryArchiveWithDescriptor:archiveDescriptor
                                                             error:&archiveError];
        [archiveDescriptor release];
        if (m_binaryArchive) {
            m_binaryArchivePath = std::string([archivePath UTF8String]);
            m_compilationReport.metalBinaryArchiveUsed = true;
            m_compilationReport.binaryArchivePath = m_binaryArchivePath;
            m_compilationReport.cacheStrategy =
                "runtime_source_library_with_persistent_metal_binary_archive";
        } else {
            std::string reason = archiveError ? std::string([[archiveError localizedDescription] UTF8String])
                                              : std::string("unknown archive creation failure");
            m_compilationReport.cacheStrategy =
                "runtime_source_library_binary_archive_unavailable:" + reason;
            if (m_verboseTiming) {
                NSLog(@"[PipelineCache] Binary archive unavailable: %@", archiveError);
            }
        }
    } else {
        m_compilationReport.cacheStrategy =
            "runtime_source_library_binary_archive_api_unavailable";
    }

    NSString* sourceNSString = [[NSString alloc] initWithBytes:shaderSource.data()
                                                        length:shaderSource.size()
                                                      encoding:NSUTF8StringEncoding];
    
    NSError* error = nil;
    MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
#if PT_DEBUG_TOOLS
    NSNumber* debugTools = @1;
#else
    NSNumber* debugTools = @0;
#endif
#if PT_MNEE_SWRT_RAYS
    NSNumber* mneeSwrt = @1;
#else
    NSNumber* mneeSwrt = @0;
#endif
#if PT_MNEE_OCCLUSION_PARITY
    NSNumber* mneeParity = @1;
#else
    NSNumber* mneeParity = @0;
#endif
    options.preprocessorMacros = @{
        @"PT_DEBUG_TOOLS": debugTools,
        @"PT_MNEE_SWRT_RAYS": mneeSwrt,
        @"PT_MNEE_OCCLUSION_PARITY": mneeParity,
        @"PT_SOURCE_FEATURES": m_sourceFeatures ? @1 : @0
    };
    CFAbsoluteTime compileStart = CFAbsoluteTimeGetCurrent();
    m_library = [m_device newLibraryWithSource:sourceNSString options:options error:&error];
    m_compilationReport.libraryCompileMs = (CFAbsoluteTimeGetCurrent() - compileStart) * 1000.0;
    // Without ARC both are +1 references. The source string is the whole shader tree (about 4.4 MB); a headless loop
    // that builds a renderer per frame leaked one per renderer.
    [sourceNSString release];
    [options release];
    if (m_verboseTiming) {
        NSLog(@"[Timing] PipelineLibraryCompileMs=%.2f", m_compilationReport.libraryCompileMs);
    }
    if (!m_library) {
        if (error) {
            NSLog(@"Failed to compile shaders: %@", error);
        }
        return false;
    }

    m_compilationReport.available = true;
    return true;
}

bool Pipelines::createComputePipelines() {
    if (!m_library) {
        NSLog(@"Cannot create compute pipelines - library is nil");
        return false;
    }

    auto recordPipeline = ^(NSString* key,
                            NSString* functionName,
                            NSString* stage,
                            double compileMs,
                            bool success,
                            bool rayTracingSupportFlag,
                            NSString* specialization) {
        CompilationRecord record{};
        record.key = key ? std::string([key UTF8String]) : std::string();
        record.functionName = functionName ? std::string([functionName UTF8String]) : std::string();
        record.stage = stage ? std::string([stage UTF8String]) : std::string();
        record.compileMs = compileMs;
        record.success = success;
        record.rayTracingSupportFlag = rayTracingSupportFlag;
        record.specialization =
            specialization ? std::string([specialization UTF8String]) : std::string();
        if (success) {
            if ([stage isEqualToString:@"compute"]) {
                ++m_compilationReport.computePipelineCount;
            } else if ([stage isEqualToString:@"render"]) {
                ++m_compilationReport.renderPipelineCount;
            }
        } else {
            ++m_compilationReport.failedPipelineCount;
        }
        m_compilationReport.records.push_back(std::move(record));
    };

    auto createComputePipeline = ^id<MTLComputePipelineState>(NSString* functionName, NSString* label) {
        // Shared shader code reads the default-features function constant (index 2), and Metal
        // only builds pipelines from such functions once specialized. No values are set, so the
        // constant stays undefined and kMegakernelDefaultFeatures is false (shaders/common.metal).
        MTLFunctionConstantValues* noConstants = [[MTLFunctionConstantValues alloc] init];
        NSError* functionError = nil;
        id<MTLFunction> function = [m_library newFunctionWithName:functionName
                                                   constantValues:noConstants
                                                            error:&functionError];
        [noConstants release];
        if (!function) {
            NSLog(@"Unable to find compute function '%@': %@", functionName, functionError);
            recordPipeline(label, functionName, @"compute", 0.0, false, false, @"function_missing");
            return (id<MTLComputePipelineState>)nil;
        }

        if (!m_materialResourcesArgumentEncoder) {
            if ([function respondsToSelector:@selector(newArgumentEncoderWithBufferIndex:)]) {
                m_materialResourcesArgumentEncoder = [function newArgumentEncoderWithBufferIndex:23];
            }
        }

        MTLComputePipelineDescriptor* descriptor = [[MTLComputePipelineDescriptor alloc] init];
        const bool rayTracingFlag = EnableRayTracingIfAvailable(descriptor);
        descriptor.computeFunction = function;
        descriptor.label = label;
        // Timed from here: adding the descriptor to the archive compiles it, and the pipeline then comes from the
        // archive. Timed from the pipeline call alone, a 12 s compile was logged as 0.03 ms.
        CFAbsoluteTime pipelineStart = CFAbsoluteTimeGetCurrent();
        if (m_binaryArchive &&
            [descriptor respondsToSelector:@selector(setBinaryArchives:)]) {
            descriptor.binaryArchives = @[(id<MTLBinaryArchive>)m_binaryArchive];
            NSError* archiveAddError = nil;
            [(id<MTLBinaryArchive>)m_binaryArchive addComputePipelineFunctionsWithDescriptor:descriptor
                                                                                       error:&archiveAddError];
            if (archiveAddError && m_verboseTiming) {
                NSLog(@"[PipelineCache] Failed to add compute descriptor %@ to archive: %@",
                      label,
                      archiveAddError);
            }
        }

        NSError* localError = nil;
        id<MTLComputePipelineState> pipeline =
            [m_device newComputePipelineStateWithDescriptor:descriptor
                                                    options:0
                                                 reflection:nil
                                                      error:&localError];
        double pipelineMs = (CFAbsoluteTimeGetCurrent() - pipelineStart) * 1000.0;
        // The pipeline holds what it needs; the descriptor also held the archive alive through binaryArchives.
        [descriptor release];
        [function release];
        recordPipeline(label,
                       functionName,
                       @"compute",
                       pipelineMs,
                       pipeline != nil,
                       rayTracingFlag,
                       rayTracingFlag ? @"raytracing_descriptor_enabled"
                                      : @"default_descriptor");
        if (m_verboseTiming) {
            NSLog(@"[Timing] ComputePipelineCompileMs %@=%.2f", label, pipelineMs);
        }
        if (!pipeline && localError) {
            NSLog(@"Failed to create compute pipeline '%@': %@", functionName, localError);
        }
        return pipeline;
    };

    // A compute pipeline with one bool function constant set (wavefront shade surface
    // resolve at index 1, megakernel default features at index 2).
    // The integrate pipelines are built on first use (integrateVariant). The material-resources argument encoder
    // comes from the integrate function, as when that pipeline was built here first.
    {
        MTLFunctionConstantValues* noConstants = [[MTLFunctionConstantValues alloc] init];
        NSError* functionError = nil;
        id<MTLFunction> integrateFunction = [m_library newFunctionWithName:@"pathtraceIntegrateKernel"
                                                            constantValues:noConstants
                                                                     error:&functionError];
        [noConstants release];
        if (!integrateFunction) {
            NSLog(@"Unable to find compute function '%@': %@", @"pathtraceIntegrateKernel", functionError);
            recordPipeline(@"Path Trace Integrate", @"pathtraceIntegrateKernel", @"compute", 0.0, false, false,
                           @"function_missing");
            return false;
        }
        if (!m_materialResourcesArgumentEncoder &&
            [integrateFunction respondsToSelector:@selector(newArgumentEncoderWithBufferIndex:)]) {
            m_materialResourcesArgumentEncoder = [integrateFunction newArgumentEncoderWithBufferIndex:23];
        }
        [integrateFunction release];
    }
    cancelBackgroundBuild();
    m_lazyIntegrate = std::make_shared<LazyIntegrateState>();
    m_lazyIntegrate->owner = m_sourceFeatures ? "source-feature" : "base";
    m_lazyIntegrate->libraryGeneration = ++g_lazyLibraryGeneration;
    m_lazyIntegrate->device = [m_device retain];
    m_lazyIntegrate->library = [m_library retain];
    m_lazyIntegrate->mainArchive = [(id<MTLBinaryArchive>)m_binaryArchive retain];
    if (!m_binaryArchivePath.empty()) {
        const std::string& path = m_binaryArchivePath;
        const size_t dot = path.rfind('.');
        m_lazyIntegrate->archiveBase = dot == std::string::npos ? path : path.substr(0, dot);
    }
    m_lazyIntegrate->verboseTiming = m_verboseTiming;
    m_lazyIntegrate->deviceSupportsRaytracing =
        [m_device respondsToSelector:@selector(supportsRaytracing)] && [m_device supportsRaytracing];
    // Variants already in an archive are created now, as before, without compiling; the others on first use.
    {
        std::lock_guard<std::mutex> lock(m_lazyIntegrate->mutex);
        for (int variant = 0; variant < kLazyVariantCount; ++variant) {
            if (!LazyVariantNeedsRaytracing(variant) || m_lazyIntegrate->deviceSupportsRaytracing) {
                BuildIntegrateVariantLocked(*m_lazyIntegrate, variant, /*archiveHitOnly=*/true);
            }
        }
    }
    const bool deviceSupportsRaytracing = m_lazyIntegrate->deviceSupportsRaytracing;

    m_wavefrontResetPipeline =
        createComputePipeline(@"wavefrontResetKernel", @"Wavefront Reset");
    if (!m_wavefrontResetPipeline) {
        return false;
    }

    m_wavefrontBuildDispatchArgsPipeline =
        createComputePipeline(@"wavefrontBuildDispatchArgsKernel",
                              @"Wavefront Build Dispatch Args");
    if (!m_wavefrontBuildDispatchArgsPipeline) {
        return false;
    }

    m_wavefrontCompactQueuePipeline =
        createComputePipeline(@"wavefrontCompactQueueKernel",
                              @"Wavefront Compact Queue");
    if (!m_wavefrontCompactQueuePipeline) {
        return false;
    }

    m_wavefrontPrepareIterationPipeline =
        createComputePipeline(@"wavefrontPrepareIterationKernel", @"Wavefront Prepare Iteration");
    if (!m_wavefrontPrepareIterationPipeline) {
        return false;
    }

    m_wavefrontGeneratePrimaryPipeline =
        createComputePipeline(@"wavefrontGeneratePrimaryKernel", @"Wavefront Generate Primary");
    if (!m_wavefrontGeneratePrimaryPipeline) {
        return false;
    }

    m_wavefrontIntersectPipeline =
        createComputePipeline(@"wavefrontIntersectKernel", @"Wavefront Intersect");
    if (!m_wavefrontIntersectPipeline) {
        return false;
    }

    if (deviceSupportsRaytracing) {
        m_wavefrontIntersectHardwarePipeline =
            createComputePipeline(@"wavefrontIntersectHardwareKernel",
                                  @"Wavefront Intersect (HW)");
        m_wavefrontShadowHardwarePipeline =
            createComputePipeline(@"wavefrontShadowHardwareKernel",
                                  @"Wavefront Shadow (HW)");
        m_wavefrontShadowIndexedHardwarePipeline =
            createComputePipeline(@"wavefrontShadowIndexedHardwareKernel",
                                  @"Wavefront Shadow Indexed (HW)");
    } else {
        m_wavefrontIntersectHardwarePipeline = nullptr;
        m_wavefrontShadowHardwarePipeline = nullptr;
        m_wavefrontShadowIndexedHardwarePipeline = nullptr;
    }

    // The general shade pipelines (direct and resolved surface) are built on first use (wavefrontShade(),
    // wavefrontShadeResolved()), with the integrate pipelines' lazy build.
    m_wavefrontShadeResolveSurfacePipeline =
        createComputePipeline(@"wavefrontShadeResolveSurfaceKernel",
                              @"Wavefront Shade Resolve Surface");
    if (!m_wavefrontShadeResolveSurfacePipeline) {
        return false;
    }

    m_wavefrontShadeIndirectProbePipeline =
        createComputePipeline(@"wavefrontShadeIndirectProbeKernel",
                              @"Wavefront Shade Indirect Probe");
    if (!m_wavefrontShadeIndirectProbePipeline) {
        return false;
    }
    m_wavefrontShadeSurfaceProbePipeline =
        createComputePipeline(@"wavefrontShadeSurfaceProbeKernel",
                              @"Wavefront Shade Surface Probe");
    if (!m_wavefrontShadeSurfaceProbePipeline) {
        return false;
    }
    m_wavefrontShadeMetadataProbePipeline =
        createComputePipeline(@"wavefrontShadeMetadataProbeKernel",
                              @"Wavefront Shade Metadata Probe");
    if (!m_wavefrontShadeMetadataProbePipeline) {
        return false;
    }
    m_wavefrontShadeScalarProbePipeline =
        createComputePipeline(@"wavefrontShadeScalarProbeKernel",
                              @"Wavefront Shade Scalar Probe");
    if (!m_wavefrontShadeScalarProbePipeline) {
        return false;
    }
    m_wavefrontShadeBsdfProbePipeline =
        createComputePipeline(@"wavefrontShadeBsdfProbeKernel",
                              @"Wavefront Shade BSDF Probe");
    if (!m_wavefrontShadeBsdfProbePipeline) {
        return false;
    }
    m_wavefrontShadeClosureProbePipeline =
        createComputePipeline(@"wavefrontShadeClosureProbeKernel",
                              @"Wavefront Shade Closure Probe");
    if (!m_wavefrontShadeClosureProbePipeline) {
        return false;
    }

    m_wavefrontRestirDiDirectLightingPipeline =
        createComputePipeline(@"wavefrontRestirDiDirectLightingKernel",
                              @"Wavefront ReSTIR DI Direct Lighting");
    if (!m_wavefrontRestirDiDirectLightingPipeline) {
        return false;
    }

    m_wavefrontBuildShadowIndicesPipeline =
        createComputePipeline(@"wavefrontBuildShadowIndicesKernel",
                              @"Wavefront Build Shadow Indices");
    if (!m_wavefrontBuildShadowIndicesPipeline) {
        return false;
    }

    m_wavefrontShadowPipeline =
        createComputePipeline(@"wavefrontShadowKernel", @"Wavefront Shadow");
    if (!m_wavefrontShadowPipeline) {
        return false;
    }

    m_wavefrontShadowIndexedPipeline =
        createComputePipeline(@"wavefrontShadowIndexedKernel",
                              @"Wavefront Shadow Indexed");
    if (!m_wavefrontShadowIndexedPipeline) {
        return false;
    }

    m_wavefrontSwapQueuesPipeline =
        createComputePipeline(@"wavefrontSwapQueuesKernel", @"Wavefront Swap Queues");
    if (!m_wavefrontSwapQueuesPipeline) {
        return false;
    }

    m_wavefrontRadianceCacheTrainPipeline =
        createComputePipeline(@"wavefrontRadianceCacheTrainKernel", @"Wavefront Radiance Cache Train");
    if (!m_wavefrontRadianceCacheTrainPipeline) {
        return false;
    }

    m_wavefrontAccumulatePipeline =
        createComputePipeline(@"wavefrontAccumulateKernel", @"Wavefront Accumulate");
    if (!m_wavefrontAccumulatePipeline) {
        return false;
    }

    // Present kernel
    id<MTLFunction> presentFunction = [m_library newFunctionWithName:@"pathtracePresentKernel"];
    if (!presentFunction) {
        NSLog(@"Unable to find compute function 'pathtracePresentKernel'");
        return false;
    }

    MTLComputePipelineDescriptor* presentDesc = [[MTLComputePipelineDescriptor alloc] init];
    const bool presentRayTracingFlag = EnableRayTracingIfAvailable(presentDesc);
    presentDesc.computeFunction = presentFunction;
    presentDesc.label = @"Path Trace Present";
    if (m_binaryArchive &&
        [presentDesc respondsToSelector:@selector(setBinaryArchives:)]) {
        presentDesc.binaryArchives = @[(id<MTLBinaryArchive>)m_binaryArchive];
        NSError* archiveAddError = nil;
        [(id<MTLBinaryArchive>)m_binaryArchive addComputePipelineFunctionsWithDescriptor:presentDesc
                                                                                   error:&archiveAddError];
        if (archiveAddError && m_verboseTiming) {
            NSLog(@"[PipelineCache] Failed to add present descriptor to archive: %@", archiveAddError);
        }
    }
    NSError* presentError = nil;
    CFAbsoluteTime presentStart = CFAbsoluteTimeGetCurrent();
    m_presentPipeline = [m_device newComputePipelineStateWithDescriptor:presentDesc
                                                                options:0
                                                             reflection:nil
                                                                  error:&presentError];
    double presentMs = (CFAbsoluteTimeGetCurrent() - presentStart) * 1000.0;
    [presentDesc release];
    [presentFunction release];
    recordPipeline(@"Present",
                   @"pathtracePresentKernel",
                   @"compute",
                   presentMs,
                   m_presentPipeline != nil,
                   presentRayTracingFlag,
                   presentRayTracingFlag ? @"raytracing_descriptor_enabled"
                                         : @"default_descriptor");
    if (m_verboseTiming) {
        NSLog(@"[Timing] ComputePipelineCompileMs Present=%.2f", presentMs);
    }
    if (!m_presentPipeline) {
        if (presentError) {
            NSLog(@"Failed to create present pipeline: %@", presentError);
        }
        return false;
    }

    m_svgfTemporalPipeline =
        createComputePipeline(@"svgfTemporalMomentsKernel", @"SVGF Temporal Moments");
    if (!m_svgfTemporalPipeline) {
        return false;
    }

    m_svgfAtrousPipeline =
        createComputePipeline(@"svgfAtrousFilterKernel", @"SVGF A-Trous Filter");
    if (!m_svgfAtrousPipeline) {
        return false;
    }

    m_svgfCompositeSplitPipeline =
        createComputePipeline(@"svgfCompositeSplitKernel", @"SVGF Direct/Indirect Composite");
    if (!m_svgfCompositeSplitPipeline) {
        return false;
    }

    m_mlReconstructionTinyPipeline =
        createComputePipeline(@"mlReconstructionTinyKernel", @"ML Reconstruction Tiny");
    if (!m_mlReconstructionTinyPipeline) {
        return false;
    }

    // Clear kernel
    id<MTLFunction> clearFunction = [m_library newFunctionWithName:@"pathtraceClearKernel"];
    if (!clearFunction) {
        NSLog(@"Unable to find compute function 'pathtraceClearKernel'");
        return false;
    }
    MTLComputePipelineDescriptor* clearDesc = [[MTLComputePipelineDescriptor alloc] init];
    const bool clearRayTracingFlag = EnableRayTracingIfAvailable(clearDesc);
    clearDesc.computeFunction = clearFunction;
    clearDesc.label = @"Path Trace Clear";
    if (m_binaryArchive &&
        [clearDesc respondsToSelector:@selector(setBinaryArchives:)]) {
        clearDesc.binaryArchives = @[(id<MTLBinaryArchive>)m_binaryArchive];
        NSError* archiveAddError = nil;
        [(id<MTLBinaryArchive>)m_binaryArchive addComputePipelineFunctionsWithDescriptor:clearDesc
                                                                                   error:&archiveAddError];
        if (archiveAddError && m_verboseTiming) {
            NSLog(@"[PipelineCache] Failed to add clear descriptor to archive: %@", archiveAddError);
        }
    }
    NSError* clearError = nil;
    CFAbsoluteTime clearStart = CFAbsoluteTimeGetCurrent();
    m_clearPipeline = [m_device newComputePipelineStateWithDescriptor:clearDesc
                                                              options:0
                                                           reflection:nil
                                                                error:&clearError];
    double clearMs = (CFAbsoluteTimeGetCurrent() - clearStart) * 1000.0;
    [clearDesc release];
    [clearFunction release];
    recordPipeline(@"Clear",
                   @"pathtraceClearKernel",
                   @"compute",
                   clearMs,
                   m_clearPipeline != nil,
                   clearRayTracingFlag,
                   clearRayTracingFlag ? @"raytracing_descriptor_enabled"
                                       : @"default_descriptor");
    if (m_verboseTiming) {
        NSLog(@"[Timing] ComputePipelineCompileMs Clear=%.2f", clearMs);
    }
    if (!m_clearPipeline) {
        if (clearError) {
            NSLog(@"Failed to create clear pipeline: %@", clearError);
        }
        return false;
    }

    return true;
}

bool Pipelines::createDisplayPipeline(MTLPixelFormat displayFormat) {
    if (!m_library) {
        NSLog(@"Cannot create display pipeline - library is nil");
        return false;
    }

    id<MTLFunction> vertexFunction = [m_library newFunctionWithName:@"displayVertex"];
    MTLFunctionConstantValues* displayConstants = [[MTLFunctionConstantValues alloc] init];
    BOOL displayBloomSpecializedEnabled = YES;
    [displayConstants setConstantValue:&displayBloomSpecializedEnabled
                                  type:MTLDataTypeBool
                               atIndex:0];
    NSError* fragmentFunctionError = nil;
    id<MTLFunction> fragmentFunction =
        [m_library newFunctionWithName:@"displayFragment"
                        constantValues:displayConstants
                                 error:&fragmentFunctionError];
    [displayConstants release];
    if (!vertexFunction || !fragmentFunction) {
        if (fragmentFunctionError) {
            NSLog(@"Unable to specialize display fragment shader: %@", fragmentFunctionError);
        } else {
            NSLog(@"Unable to find display shader functions");
        }
        [vertexFunction release];
        [fragmentFunction release];
        return false;
    }
    m_compilationReport.functionConstantsUsed = true;
    m_compilationReport.specializationStrategy =
        "pipeline keys split backend/execution features; display fragment uses Metal function constant kDisplayBloomSpecializedEnabled";

    MTLRenderPipelineDescriptor* descriptor = [[MTLRenderPipelineDescriptor alloc] init];
    descriptor.label = @"Display Pipeline";
    descriptor.vertexFunction = vertexFunction;
    descriptor.fragmentFunction = fragmentFunction;
    descriptor.colorAttachments[0].pixelFormat = displayFormat;
    if (m_binaryArchive &&
        [descriptor respondsToSelector:@selector(setBinaryArchives:)]) {
        descriptor.binaryArchives = @[(id<MTLBinaryArchive>)m_binaryArchive];
        NSError* archiveAddError = nil;
        [(id<MTLBinaryArchive>)m_binaryArchive addRenderPipelineFunctionsWithDescriptor:descriptor
                                                                                  error:&archiveAddError];
        if (archiveAddError && m_verboseTiming) {
            NSLog(@"[PipelineCache] Failed to add display descriptor to archive: %@", archiveAddError);
        }
    }

    NSError* error = nil;
    CFAbsoluteTime displayStart = CFAbsoluteTimeGetCurrent();
    m_displayPipeline = [m_device newRenderPipelineStateWithDescriptor:descriptor error:&error];
    double displayMs = (CFAbsoluteTimeGetCurrent() - displayStart) * 1000.0;
    [descriptor release];
    [vertexFunction release];
    [fragmentFunction release];
    CompilationRecord record{};
    record.key = "Display";
    record.functionName = "displayVertex+displayFragment";
    record.stage = "render";
    record.compileMs = displayMs;
    record.success = m_displayPipeline != nil;
    record.rayTracingSupportFlag = false;
    record.specialization = "display_pixel_format,function_constant:bloom_enabled";
    if (record.success) {
        ++m_compilationReport.renderPipelineCount;
    } else {
        ++m_compilationReport.failedPipelineCount;
    }
    m_compilationReport.records.push_back(std::move(record));
    if (m_verboseTiming) {
        NSLog(@"[Timing] RenderPipelineCompileMs=%.2f", displayMs);
    }
    if (!m_displayPipeline) {
        NSLog(@"Failed to create render pipeline: %@", error);
        return false;
    }

    return true;
}

bool Pipelines::initialize(const MetalContext& context, MTLPixelFormat displayFormat) {
    return initialize(context.device(), displayFormat);
}

bool Pipelines::initialize(MTLDeviceHandle device, MTLPixelFormat displayFormat) {
    m_compilationReport = CompilationReport{};
    // Compile shaders
    if (!compileShaders(device)) {
        return false;
    }

    // Create compute pipelines
    if (!createComputePipelines()) {
        return false;
    }

    // Create display pipeline
    if (!createDisplayPipeline(displayFormat)) {
        return false;
    }

    if (m_binaryArchive && !m_binaryArchivePath.empty() &&
        [(id<MTLBinaryArchive>)m_binaryArchive respondsToSelector:@selector(serializeToURL:error:)]) {
        NSError* serializeError = nil;
        NSURL* archiveUrl =
            [NSURL fileURLWithPath:[NSString stringWithUTF8String:m_binaryArchivePath.c_str()]];
        const BOOL serialized =
            [(id<MTLBinaryArchive>)m_binaryArchive serializeToURL:archiveUrl error:&serializeError];
        m_compilationReport.metalBinaryArchiveSerialized = serialized == YES;
        m_compilationReport.harvestedCompilationReady = serialized == YES;
        if (!serialized && serializeError) {
            m_compilationReport.cacheStrategy += ";serialize_failed:" +
                std::string([[serializeError localizedDescription] UTF8String]);
            if (m_verboseTiming) {
                NSLog(@"[PipelineCache] Failed to serialize binary archive: %@", serializeError);
            }
        }
    }

    return true;
}

bool Pipelines::reload(const MetalContext& context, MTLPixelFormat displayFormat) {
    NSLog(@"Reloading shaders and pipelines...");
    
    // Release old pipelines
    shutdown();
    
    // Reinitialize
    bool success = initialize(context, displayFormat);
    
    if (success) {
        NSLog(@"Shader reload successful");
    } else {
        NSLog(@"Shader reload failed");
    }
    
    return success;
}

void Pipelines::cancelBackgroundBuild() {
    if (!m_lazyIntegrate) {
        return;
    }
    m_lazyIntegrate->cancelled.store(true);
    std::lock_guard<std::mutex> waiters(m_lazyIntegrate->waitersMutex);
    m_lazyIntegrate->waitersChanged.notify_all();  // a paused loop wakes and stops
}

// Releases a +1 Objective-C reference held in a member and clears the member (this file is built without ARC).
template <typename Handle>
static void ReleaseAndClear(Handle& handle) {
    [(id)handle release];
    handle = nil;
}

// A Pipelines object that is destroyed without shutdown() (or after it, when m_lazyIntegrate is already null) must not
// leave a paused background loop waiting on a library nobody uses. It touches no Objective-C object: the loop holds
// its own shared state and its own retains.
Pipelines::~Pipelines() {
    cancelBackgroundBuild();
}

void Pipelines::shutdown() {
    // This file is built without ARC: every member below holds a +1 reference (new... or alloc/init), so setting it
    // to nil alone leaked it. The lazy integrate state holds its own retains of the device, library and archive.
    ReleaseAndClear(m_displayPipeline);
    ReleaseAndClear(m_clearPipeline);
    ReleaseAndClear(m_mlReconstructionTinyPipeline);
    ReleaseAndClear(m_svgfAtrousPipeline);
    ReleaseAndClear(m_svgfTemporalPipeline);
    ReleaseAndClear(m_svgfCompositeSplitPipeline);
    ReleaseAndClear(m_presentPipeline);
    ReleaseAndClear(m_wavefrontAccumulatePipeline);
    ReleaseAndClear(m_wavefrontRadianceCacheTrainPipeline);
    ReleaseAndClear(m_wavefrontSwapQueuesPipeline);
    ReleaseAndClear(m_wavefrontShadowIndexedHardwarePipeline);
    ReleaseAndClear(m_wavefrontShadowHardwarePipeline);
    ReleaseAndClear(m_wavefrontShadowIndexedPipeline);
    ReleaseAndClear(m_wavefrontShadowPipeline);
    ReleaseAndClear(m_wavefrontBuildShadowIndicesPipeline);
    ReleaseAndClear(m_wavefrontRestirDiDirectLightingPipeline);
    ReleaseAndClear(m_wavefrontShadeBsdfProbePipeline);
    ReleaseAndClear(m_wavefrontShadeClosureProbePipeline);
    ReleaseAndClear(m_wavefrontShadeScalarProbePipeline);
    ReleaseAndClear(m_wavefrontShadeMetadataProbePipeline);
    ReleaseAndClear(m_wavefrontShadeSurfaceProbePipeline);
    ReleaseAndClear(m_wavefrontShadeIndirectProbePipeline);
    ReleaseAndClear(m_wavefrontShadeResolveSurfacePipeline);
    ReleaseAndClear(m_wavefrontIntersectHardwarePipeline);
    ReleaseAndClear(m_wavefrontIntersectPipeline);
    ReleaseAndClear(m_wavefrontGeneratePrimaryPipeline);
    ReleaseAndClear(m_wavefrontPrepareIterationPipeline);
    ReleaseAndClear(m_wavefrontCompactQueuePipeline);
    ReleaseAndClear(m_wavefrontBuildDispatchArgsPipeline);
    ReleaseAndClear(m_wavefrontResetPipeline);
    ReleaseAndClear(m_materialResourcesArgumentEncoder);
    if (m_lazyIntegrate) {
        cancelBackgroundBuild();
        m_lazyIntegrate.reset();
    }
    ReleaseAndClear(m_binaryArchive);
    m_binaryArchivePath.clear();
    ReleaseAndClear(m_library);
    m_device = nil;  // not retained here: compileShaders takes the caller's device
}

}  // namespace PathTracer
