#import "renderer/DenoiserContext.h"
#import "renderer/FrameGapEvents.h"

#include <pthread.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

#ifndef PATH_TRACER_ENABLE_OIDN
#define PATH_TRACER_ENABLE_OIDN 0
#endif

#if PATH_TRACER_ENABLE_OIDN
#include <OpenImageDenoise/oidn.h>
#endif

#if PATH_TRACER_ENABLE_OIDN
namespace PathTracer {

namespace {
    /// Helper to convert Metal pixel format to bytes per pixel
    size_t bytesPerPixelForFormat(MTLPixelFormat format) {
        switch (format) {
            case MTLPixelFormatRGBA32Float:
                return 16;  // 4 x float32
            case MTLPixelFormatRGBA16Float:
                return 8;   // 4 x float16
            default:
                return 0;
        }
    }

    bool ensureStagingBuffer(id<MTLDevice> device,
                             MTLBufferHandle __strong& buffer,
                             size_t& bufferBytes,
                             size_t requiredBytes,
                             const char* purpose,
                             std::string& outError) {
        if (!device) {
            outError = "No Metal device available for staging buffer";
            return false;
        }
        if (buffer && bufferBytes >= requiredBytes) {
            return true;
        }

        buffer = [device newBufferWithLength:requiredBytes options:MTLResourceStorageModeShared];
        if (!buffer) {
            std::ostringstream oss;
            oss << "Failed to allocate " << purpose << " staging buffer (" << requiredBytes << " bytes)";
            outError = oss.str();
            bufferBytes = 0;
            return false;
        }
        bufferBytes = requiredBytes;
        return true;
    }

    /// Readback Metal texture to CPU buffer
    /// Returns true if successful, false otherwise
    bool readMetalTextureToCPU(MTLTextureHandle texture,
                               MTLCommandQueueHandle commandQueue,
                               MTLBufferHandle __strong& stagingBuffer,
                               size_t& stagingBufferBytes,
                               std::vector<float>& outBuffer,
                               size_t& outWidth,
                               size_t& outHeight,
                               std::string& outError) {
        if (!texture) {
            outError = "Invalid texture handle";
            return false;
        }

        outWidth = texture.width;
        outHeight = texture.height;
        size_t pixelCount = outWidth * outHeight;

        // Validate format
        if (texture.pixelFormat != MTLPixelFormatRGBA32Float &&
            texture.pixelFormat != MTLPixelFormatRGBA16Float) {
            outError = "Unsupported texture format for readback";
            return false;
        }

        size_t bytesPerPixel = bytesPerPixelForFormat(texture.pixelFormat);
        if (bytesPerPixel == 0) {
            outError = "Unknown texture format";
            return false;
        }

        size_t totalBytes = pixelCount * bytesPerPixel;

        // Allocate buffer (always as float32 for OIDN compatibility)
        try {
            outBuffer.resize(pixelCount * 4);  // RGBA as 4 floats
        } catch (const std::bad_alloc& e) {
            std::ostringstream oss;
            oss << "Failed to allocate CPU buffer (" << totalBytes << " bytes)";
            outError = oss.str();
            return false;
        }

        // Create temporary buffer for readback
        @autoreleasepool {
            id<MTLDevice> device = texture.device;
            if (!commandQueue) {
                outError = "No command queue available for texture readback";
                return false;
            }

            id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
            if (!commandBuffer) {
                outError = "Failed to create command buffer for texture readback";
                return false;
            }

            id<MTLBlitCommandEncoder> blitEncoder = [commandBuffer blitCommandEncoder];
            if (!blitEncoder) {
                outError = "Failed to create blit encoder for texture readback";
                return false;
            }

            if (!ensureStagingBuffer(device,
                                     stagingBuffer,
                                     stagingBufferBytes,
                                     totalBytes,
                                     "readback",
                                     outError)) {
                [blitEncoder endEncoding];
                return false;
            }

            // Blit texture to buffer
            MTLOrigin origin = MTLOriginMake(0, 0, 0);
            MTLSize size = MTLSizeMake(outWidth, outHeight, 1);
            [blitEncoder copyFromTexture:texture
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:origin
                              sourceSize:size
                                toBuffer:stagingBuffer
                       destinationOffset:0
                  destinationBytesPerRow:outWidth * bytesPerPixel
                destinationBytesPerImage:outWidth * outHeight * bytesPerPixel];

            [blitEncoder endEncoding];
            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];

            // Convert texture data to float32 if needed
            const void* srcData = [stagingBuffer contents];
            if (texture.pixelFormat == MTLPixelFormatRGBA32Float) {
                // Direct copy
                std::memcpy(outBuffer.data(), srcData, totalBytes);
            } else if (texture.pixelFormat == MTLPixelFormatRGBA16Float) {
                // Convert float16 to float32
                // This is a simplified conversion - proper implementation would use Apple's simd library
                const uint16_t* srcHalf = (const uint16_t*)srcData;
                for (size_t i = 0; i < pixelCount * 4; ++i) {
                    // Simplified float16 to float32 conversion
                    // In production, use proper half-precision conversion
                    outBuffer[i] = float(srcHalf[i]) / 65504.0f;
                }
            }
        }

        return true;
    }

    /// Writeback CPU buffer to Metal texture
    bool writeMetalTextureFromCPU(MTLTextureHandle texture,
                                  MTLCommandQueueHandle commandQueue,
                                  MTLBufferHandle __strong& stagingBuffer,
                                  size_t& stagingBufferBytes,
                                  const std::vector<float>& buffer,
                                  std::string& outError) {
        if (!texture) {
            outError = "Invalid texture handle";
            return false;
        }

        if (buffer.empty()) {
            outError = "Empty buffer for writeback";
            return false;
        }

        size_t width = texture.width;
        size_t height = texture.height;
        size_t pixelCount = width * height;

        if (buffer.size() < pixelCount * 4) {
            outError = "Buffer too small for texture";
            return false;
        }

        size_t bytesPerPixel = bytesPerPixelForFormat(texture.pixelFormat);
        if (bytesPerPixel == 0) {
            outError = "Unsupported texture format for writeback";
            return false;
        }

        size_t totalBytes = pixelCount * bytesPerPixel;

        @autoreleasepool {
            id<MTLDevice> device = texture.device;
            if (!commandQueue) {
                outError = "No command queue available for texture writeback";
                return false;
            }

            if (!ensureStagingBuffer(device,
                                     stagingBuffer,
                                     stagingBufferBytes,
                                     totalBytes,
                                     "writeback",
                                     outError)) {
                return false;
            }

            // Convert float32 to texture format if needed
            void* dstData = [stagingBuffer contents];
            if (texture.pixelFormat == MTLPixelFormatRGBA32Float) {
                std::memcpy(dstData, buffer.data(), totalBytes);
            } else if (texture.pixelFormat == MTLPixelFormatRGBA16Float) {
                // Convert float32 to float16
                uint16_t* dstHalf = (uint16_t*)dstData;
                for (size_t i = 0; i < pixelCount * 4; ++i) {
                    // Simplified float32 to float16 conversion
                    dstHalf[i] = (uint16_t)(buffer[i] * 65504.0f);
                }
            }

            // Blit buffer to texture
            id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];
            if (!commandBuffer) {
                outError = "Failed to create command buffer for texture writeback";
                return false;
            }
            id<MTLBlitCommandEncoder> blitEncoder = [commandBuffer blitCommandEncoder];
            if (!blitEncoder) {
                outError = "Failed to create blit encoder for texture writeback";
                return false;
            }

            MTLOrigin origin = MTLOriginMake(0, 0, 0);
            MTLSize size = MTLSizeMake(width, height, 1);
            [blitEncoder copyFromBuffer:stagingBuffer
                           sourceOffset:0
                      sourceBytesPerRow:width * bytesPerPixel
                    sourceBytesPerImage:width * height * bytesPerPixel
                             sourceSize:size
                              toTexture:texture
                       destinationSlice:0
                       destinationLevel:0
                      destinationOrigin:origin];

            [blitEncoder endEncoding];
            [commandBuffer commit];
            [commandBuffer waitUntilCompleted];
        }

        return true;
    }
}

// Worker-thread denoise for the window (enableAsync). The window thread encodes copies of the inputs into its frame
// command buffer (beginAsync). Once that command buffer completes, pollAsync hands the job to the worker, which runs
// OIDN on its own Metal device (the window's default) or on the CPU device, into one of two shared output buffers.
// A later frame takes the result (pollAsync) and encodes its copy into the denoised texture (encodeAsyncOutput).
// The two output buffers alternate, and a job starts only when the last copy out of its buffer has completed, so the
// worker never writes a buffer the GPU reads.
struct DenoiserContext::AsyncState {
    enum class Phase { Idle, WaitingForInputs, Queued, Running, Done };

    mutable std::mutex mutex;
    std::condition_variable cv;
    std::thread worker;
    bool stop = false;
    std::atomic<bool> cancel{false};
    Phase phase = Phase::Idle;

    // The job. The window thread sets it in beginAsync; the worker reads it while Queued or Running.
    id<MTLCommandBuffer> inputCopyCommandBuffer = nil;
    uint64_t generation = 0;
    uint32_t frameIndex = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    bool hasAlbedo = false;
    bool hasNormal = false;
    FilterType filterType = FilterType::RT;
    uint32_t slot = 0;
    uint32_t nextSlot = 0;

    id<MTLBuffer> colorInput = nil;
    id<MTLBuffer> albedoInput = nil;
    id<MTLBuffer> normalInput = nil;
    size_t colorInputBytes = 0;
    size_t albedoInputBytes = 0;
    size_t normalInputBytes = 0;
    id<MTLBuffer> output[2] = {nil, nil};
    size_t outputBytes[2] = {0, 0};
    // The last command buffer that copied output[i] into the denoised texture.
    id<MTLCommandBuffer> outputReader[2] = {nil, nil};

    AsyncResult result;

    // The worker's OIDN device: a Metal device it owns, on its own command queue, or the context's CPU device
    // (borrowed). Set by enableAsync and constant after it. Only the worker uses the filter, except while it is idle
    // under the mutex (releaseMetalStagingBuffers, which releases a Metal device's filter) and after it is joined
    // (stopAsyncWorker).
    OIDNDevice device = nullptr;
    bool ownsDevice = false;
    bool metal = false;
    id<MTLCommandQueue> metalQueue = nil;
    std::string deviceNote;
    OIDNFilter filter = nullptr;
    FilterType deviceFilterType = FilterType::RT;
};

namespace {
    bool AsyncProgressMonitor(void* userPtr, double) {
        const auto* cancel = static_cast<const std::atomic<bool>*>(userPtr);
        return !cancel->load(std::memory_order_relaxed);
    }

    bool AsyncInputUsable(MTLTextureHandle texture, MTLTextureHandle color) {
        return texture && texture.pixelFormat == MTLPixelFormatRGBA32Float && texture.width == color.width &&
               texture.height == color.height;
    }

    // OIDN takes a normal guide only together with an albedo guide. A normal guide alone is an "unsupported
    // combination of input features" (error 3 on OIDN 2.5.0), and every denoise then fails. So each entry point
    // leaves the normal guide out when it has no albedo guide, and the first time says so.
    void NoteNormalGuideLeftOutWithoutAlbedo() {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            NSLog(@"[OIDN] Warning: the normal AOV is left out because there is no albedo AOV; OIDN takes a normal "
                  @"guide only with an albedo guide (logged once)");
        }
    }
}  // namespace

bool DenoiserContext::enableAsync(AsyncDevice preferredDevice) {
    if (!isReady()) {
        return false;
    }
    if (m_async) {
        return true;
    }
    auto state = std::make_unique<AsyncState>();
    if (preferredDevice == AsyncDevice::Metal) {
        id<MTLDevice> metalDevice = m_metalDevice;
        if (!metalDevice || !oidnIsMetalDeviceSupported(metalDevice)) {
            state->deviceNote = "OIDN does not support this Metal device";
        } else if (id<MTLCommandQueue> queue = [metalDevice newCommandQueue]) {
            queue.label = @"OIDN Metal Denoise";
            MTLCommandQueue_id queues[1] = {queue};
            OIDNDevice device = oidnNewMetalDevice(queues, 1);
            const char* errorMsg = nullptr;
            if (device) {
                oidnCommitDevice(device);
                if (oidnGetDeviceError(device, &errorMsg) != OIDN_ERROR_NONE) {
                    state->deviceNote = std::string("OIDN Metal device setup failed: ") + (errorMsg ? errorMsg : "");
                    oidnReleaseDevice(device);
                    device = nullptr;
                }
            } else {
                oidnGetDeviceError(nullptr, &errorMsg);
                state->deviceNote = std::string("oidnNewMetalDevice failed: ") + (errorMsg ? errorMsg : "");
            }
            if (device) {
                state->device = device;
                state->ownsDevice = true;
                state->metal = true;
                state->metalQueue = queue;
            }
        } else {
            state->deviceNote = "Failed to create a command queue for the OIDN Metal device";
        }
    }
    if (!state->device) {
        state->device = (OIDNDevice)m_device;
        state->ownsDevice = false;
        state->metal = false;
    }
    m_async = std::move(state);
    m_async->worker = std::thread([this] { asyncWorkerMain(); });
    return true;
}

bool DenoiserContext::asyncUsesMetal() const {
    return m_async && m_async->metal;
}

std::string DenoiserContext::asyncDeviceNote() const {
    return m_async ? m_async->deviceNote : std::string();
}

bool DenoiserContext::asyncIdle() const {
    if (!m_async) {
        return true;
    }
    std::lock_guard<std::mutex> lock(m_async->mutex);
    return m_async->phase == AsyncState::Phase::Idle;
}

bool DenoiserContext::beginAsync(MTLCommandBufferHandle commandBuffer,
                                 MTLTextureHandle colorInput,
                                 MTLTextureHandle albedoInput,
                                 MTLTextureHandle normalInput,
                                 FilterType filterType,
                                 uint64_t generation,
                                 uint32_t frameIndex) {
    if (!m_async || !isReady()) {
        m_lastError = "Worker denoise is not enabled";
        return false;
    }
    if (!commandBuffer || !colorInput) {
        m_lastError = "Invalid command buffer or color texture";
        return false;
    }
    if (colorInput.pixelFormat != MTLPixelFormatRGBA32Float) {
        m_lastError = "Worker denoise needs an RGBA32Float color texture";
        return false;
    }
    if (albedoInput && !AsyncInputUsable(albedoInput, colorInput)) {
        NSLog(@"[OIDN] Warning: Albedo texture does not match the color texture; ignoring albedo AOV");
        albedoInput = nil;
    }
    if (normalInput && !AsyncInputUsable(normalInput, colorInput)) {
        NSLog(@"[OIDN] Warning: Normal texture does not match the color texture; ignoring normal AOV");
        normalInput = nil;
    }
    if (normalInput && !albedoInput) {
        NoteNormalGuideLeftOutWithoutAlbedo();
        normalInput = nil;
    }

    AsyncState& s = *m_async;
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.phase != AsyncState::Phase::Idle) {
        m_lastError = "A worker denoise is already in flight";
        return false;
    }

    const size_t width = colorInput.width;
    const size_t height = colorInput.height;
    const size_t bytesPerRow = width * 16u;
    const size_t bytes = bytesPerRow * height;
    const uint32_t slot = s.nextSlot;
    id<MTLDevice> device = colorInput.device;
    if (!ensureStagingBuffer(device, s.colorInput, s.colorInputBytes, bytes, "worker color input", m_lastError) ||
        (albedoInput &&
         !ensureStagingBuffer(device, s.albedoInput, s.albedoInputBytes, bytes, "worker albedo input", m_lastError)) ||
        (normalInput &&
         !ensureStagingBuffer(device, s.normalInput, s.normalInputBytes, bytes, "worker normal input", m_lastError)) ||
        !ensureStagingBuffer(device, s.output[slot], s.outputBytes[slot], bytes, "worker output", m_lastError)) {
        return false;
    }

    id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
    if (!blit) {
        m_lastError = "Failed to create blit encoder for the worker denoise inputs";
        return false;
    }
    blit.label = @"OIDN Worker Input Copy";
    const MTLOrigin origin = MTLOriginMake(0, 0, 0);
    const MTLSize size = MTLSizeMake(width, height, 1);
    auto copyInput = [&](MTLTextureHandle texture, id<MTLBuffer> buffer) {
        [blit copyFromTexture:texture
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:origin
                      sourceSize:size
                        toBuffer:buffer
               destinationOffset:0
          destinationBytesPerRow:bytesPerRow
        destinationBytesPerImage:bytes];
    };
    copyInput(colorInput, s.colorInput);
    if (albedoInput) {
        copyInput(albedoInput, s.albedoInput);
    }
    if (normalInput) {
        copyInput(normalInput, s.normalInput);
    }
    [blit endEncoding];

    s.inputCopyCommandBuffer = commandBuffer;
    s.generation = generation;
    s.frameIndex = frameIndex;
    s.width = static_cast<uint32_t>(width);
    s.height = static_cast<uint32_t>(height);
    s.hasAlbedo = albedoInput != nil;
    s.hasNormal = normalInput != nil;
    s.filterType = filterType;
    s.slot = slot;
    s.nextSlot = slot ^ 1u;
    s.cancel.store(false, std::memory_order_relaxed);
    s.phase = AsyncState::Phase::WaitingForInputs;
    return true;
}

bool DenoiserContext::pollAsync(AsyncResult& outResult) {
    if (!m_async) {
        return false;
    }
    AsyncState& s = *m_async;
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.phase == AsyncState::Phase::WaitingForInputs) {
        const MTLCommandBufferStatus status = s.inputCopyCommandBuffer.status;
        if (status == MTLCommandBufferStatusError) {
            s.inputCopyCommandBuffer = nil;
            s.phase = AsyncState::Phase::Idle;
            outResult = AsyncResult{};
            outResult.error = "The command buffer that copies the denoise inputs failed";
            outResult.generation = s.generation;
            outResult.frameIndex = s.frameIndex;
            return true;
        }
        id<MTLCommandBuffer> reader = s.outputReader[s.slot];
        if (status == MTLCommandBufferStatusCompleted &&
            (!reader || reader.status >= MTLCommandBufferStatusCompleted)) {
            s.inputCopyCommandBuffer = nil;
            s.outputReader[s.slot] = nil;
            s.phase = AsyncState::Phase::Queued;
            s.cv.notify_all();
        }
        return false;
    }
    if (s.phase == AsyncState::Phase::Done) {
        outResult = s.result;
        s.result = AsyncResult{};
        s.phase = AsyncState::Phase::Idle;
        return true;
    }
    return false;
}

bool DenoiserContext::encodeAsyncOutput(MTLCommandBufferHandle commandBuffer,
                                        const AsyncResult& result,
                                        MTLTextureHandle colorOutput) {
    if (!m_async || !commandBuffer || !colorOutput || !result.ok) {
        return false;
    }
    if (colorOutput.pixelFormat != MTLPixelFormatRGBA32Float || colorOutput.width != result.width ||
        colorOutput.height != result.height || result.slot > 1u) {
        return false;
    }
    AsyncState& s = *m_async;
    std::lock_guard<std::mutex> lock(s.mutex);
    id<MTLBuffer> buffer = s.output[result.slot];
    const size_t bytesPerRow = static_cast<size_t>(result.width) * 16u;
    if (!buffer || buffer.length < bytesPerRow * result.height) {
        return false;
    }
    id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
    if (!blit) {
        return false;
    }
    blit.label = @"OIDN Worker Output Copy";
    [blit copyFromBuffer:buffer
               sourceOffset:0
          sourceBytesPerRow:bytesPerRow
        sourceBytesPerImage:bytesPerRow * result.height
                 sourceSize:MTLSizeMake(result.width, result.height, 1)
                  toTexture:colorOutput
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];
    s.outputReader[result.slot] = commandBuffer;
    return true;
}

void DenoiserContext::cancelAsync(bool wait) {
    if (!m_async) {
        return;
    }
    AsyncState& s = *m_async;
    std::unique_lock<std::mutex> lock(s.mutex);
    if (s.phase == AsyncState::Phase::WaitingForInputs) {
        s.inputCopyCommandBuffer = nil;
        s.phase = AsyncState::Phase::Idle;
    } else if (s.phase == AsyncState::Phase::Queued || s.phase == AsyncState::Phase::Running) {
        s.cancel.store(true, std::memory_order_relaxed);
    }
    if (!wait) {
        return;
    }
    s.cv.wait(lock, [&s] {
        return s.phase != AsyncState::Phase::Queued && s.phase != AsyncState::Phase::Running;
    });
    if (s.phase == AsyncState::Phase::Done) {
        s.result = AsyncResult{};
        s.phase = AsyncState::Phase::Idle;
    }
}

void DenoiserContext::asyncWorkerMain() {
    pthread_setname_np("PathTracer OIDN worker");
    AsyncState& s = *m_async;
    std::unique_lock<std::mutex> lock(s.mutex);
    for (;;) {
        s.cv.wait(lock, [&s] { return s.stop || s.phase == AsyncState::Phase::Queued; });
        if (s.stop) {
            return;
        }
        s.phase = AsyncState::Phase::Running;
        AsyncResult result;
        result.generation = s.generation;
        result.frameIndex = s.frameIndex;
        result.width = s.width;
        result.height = s.height;
        result.slot = s.slot;
        const FilterType filterType = s.filterType;
        id<MTLBuffer> colorBuffer = s.colorInput;
        id<MTLBuffer> albedoBuffer = s.hasAlbedo ? s.albedoInput : nil;
        id<MTLBuffer> normalBuffer = s.hasNormal ? s.normalInput : nil;
        id<MTLBuffer> outputBuffer = s.output[s.slot];
        float* color = static_cast<float*>([colorBuffer contents]);
        float* albedo = albedoBuffer ? static_cast<float*>([albedoBuffer contents]) : nullptr;
        float* normal = normalBuffer ? static_cast<float*>([normalBuffer contents]) : nullptr;
        float* output = static_cast<float*>([outputBuffer contents]);
        lock.unlock();

        // The same filter settings and inputs as denoise(). On the CPU device a result matches denoise()'s output
        // for the same inputs; the Metal device's output differs slightly.
        const auto start = std::chrono::steady_clock::now();
        const size_t width = result.width;
        const size_t height = result.height;
        const size_t pixelCount = width * height;
        const size_t pixelStride = sizeof(float) * 4u;
        const size_t rowStride = pixelStride * width;
        bool ok = true;
        const bool newFilter = !s.filter || s.deviceFilterType != filterType;
        if (newFilter) {
            if (s.filter) {
                oidnReleaseFilter(s.filter);
            }
            s.filter = oidnNewFilter(s.device, filterType == FilterType::RTLightmap ? "RTLightmap" : "RT");
            s.deviceFilterType = filterType;
            if (!s.filter) {
                result.error = "Failed to create the worker's OIDN filter";
                ok = false;
            }
        }
        // Metal: OIDN buffers that share the MTLBuffers. The filter keeps them until the next job replaces them.
        OIDNBuffer sharedBuffers[4] = {nullptr, nullptr, nullptr, nullptr};
        if (ok) {
            OIDNDevice device = s.device;
            OIDNFilter filter = s.filter;
            if (normal) {
                for (size_t i = 0; i < pixelCount; ++i) {
                    float* n = normal + i * 4u;
                    n[0] = n[0] * 2.0f - 1.0f;
                    n[1] = n[1] * 2.0f - 1.0f;
                    n[2] = n[2] * 2.0f - 1.0f;
                }
            }
            auto setImage = [&](const char* name, id<MTLBuffer> buffer, float* data, int index) {
                if (!data) {
                    oidnUnsetFilterImage(filter, name);
                } else if (s.metal) {
                    sharedBuffers[index] = oidnNewSharedBufferFromMetal(device, buffer);
                    oidnSetFilterImage(filter, name, sharedBuffers[index], OIDN_FORMAT_FLOAT3, width, height, 0,
                                       pixelStride, rowStride);
                } else {
                    oidnSetSharedFilterImage(filter, name, data, OIDN_FORMAT_FLOAT3, width, height, 0, pixelStride,
                                             rowStride);
                }
            };
            setImage("color", colorBuffer, color, 0);
            setImage("albedo", albedoBuffer, albedo, 1);
            setImage("normal", normalBuffer, normal, 2);
            setImage("output", outputBuffer, output, 3);
            oidnSetFilterBool(filter, "hdr", true);
            oidnSetFilterBool(filter, "srgb", false);
            oidnSetFilterBool(filter, "cleanAux", albedo != nullptr || normal != nullptr);
            oidnSetFilterProgressMonitorFunction(filter, AsyncProgressMonitor, &s.cancel);
            oidnCommitFilter(filter);
            const char* errorMsg = nullptr;
            OIDNError error = oidnGetDeviceError(device, &errorMsg);
            if (error == OIDN_ERROR_NONE) {
                oidnExecuteFilter(filter);
                error = oidnGetDeviceError(device, &errorMsg);
            }
            oidnSetFilterProgressMonitorFunction(filter, nullptr, nullptr);
            for (OIDNBuffer buffer : sharedBuffers) {
                if (buffer) {
                    oidnReleaseBuffer(buffer);
                }
            }
            if (error == OIDN_ERROR_CANCELLED) {
                result.cancelled = true;
                ok = false;
            } else if (error != OIDN_ERROR_NONE) {
                result.error = std::string("OIDN filter failed");
                if (errorMsg) {
                    result.error += std::string(": ") + errorMsg;
                }
                ok = false;
            }
        }
        if (ok) {
            for (size_t i = 0; i < pixelCount; ++i) {
                output[i * 4u + 3u] = color[i * 4u + 3u];
            }
        }
        result.ok = ok;
        result.cancelled = result.cancelled || s.cancel.load(std::memory_order_relaxed);
        result.executeMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        const bool denoiseFailed = !ok && !result.cancelled;
        // Routine worker denoises still appear in "ended in the gap" when a real stall is logged, but do not break
        // the collapse of a steady run of gaps; failures and new-filter builds still do.
        if (denoiseFailed || newFilter) {
            FrameGapEvents::record("worker denoise on the %s device in %.0f ms (%ux%u%s%s)", s.metal ? "Metal" : "CPU",
                                   result.executeMs, result.width, result.height, newFilter ? ", new filter" : "",
                                   result.cancelled ? ", cancelled" : (ok ? "" : ", failed"));
        } else {
            FrameGapEvents::recordRoutine("worker denoise on the %s device in %.0f ms (%ux%u%s)",
                                          s.metal ? "Metal" : "CPU", result.executeMs, result.width, result.height,
                                          result.cancelled ? ", cancelled" : "");
        }

        lock.lock();
        s.result = std::move(result);
        s.phase = AsyncState::Phase::Done;
        s.cv.notify_all();
    }
}

void DenoiserContext::stopAsyncWorker() {
    if (!m_async) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(m_async->mutex);
        m_async->stop = true;
        m_async->cancel.store(true, std::memory_order_relaxed);
    }
    m_async->cv.notify_all();
    if (m_async->worker.joinable()) {
        m_async->worker.join();
    }
    if (m_async->filter) {
        oidnReleaseFilter(m_async->filter);
        m_async->filter = nullptr;
    }
    if (m_async->ownsDevice && m_async->device) {
        oidnReleaseDevice(m_async->device);
    }
    m_async->device = nullptr;
    m_async->metalQueue = nil;
    m_async.reset();
}

DenoiserContext::DenoiserContext()
    : m_device(nullptr),
      m_filter(nullptr),
      m_status(DeviceStatus::Uninitialized),
      m_lastError("Not initialized"),
      m_metalDevice(nullptr),
      m_commandQueue(nullptr),
      m_currentFilterType(FilterType::RT),
      m_colorBuffer(),
      m_albedoBuffer(),
      m_normalBuffer(),
      m_outputBuffer() {
}

DenoiserContext::~DenoiserContext() {
    shutdown();
}

bool DenoiserContext::initialize(MTLDeviceHandle metalDevice, MTLCommandQueueHandle commandQueue) {
    m_status = DeviceStatus::Initializing;
    m_metalDevice = metalDevice;
    m_commandQueue = commandQueue;

    try {
        // Create OIDN CPU device using C API
        // NOTE: This creates a CPU-based OIDN device. Metal GPU denoising would require
        // Metal compute shaders or OIDN's experimental Metal support.
        OIDNDevice device = oidnNewDevice(OIDN_DEVICE_TYPE_CPU);
        if (!device) {
            m_lastError = "Failed to create OIDN CPU device";
            m_status = DeviceStatus::Failed;
            return false;
        }

        // Commit device
        oidnCommitDevice(device);

        // Check for errors
        const char* errorMsg = nullptr;
        OIDNError error = oidnGetDeviceError(device, &errorMsg);
        if (error != OIDN_ERROR_NONE) {
            m_lastError = std::string("OIDN device setup failed");
            if (errorMsg) {
                m_lastError += std::string(": ") + errorMsg;
            }
            oidnReleaseDevice(device);
            m_status = DeviceStatus::Failed;
            return false;
        }

        // Store device pointer
        m_device = (void*)device;

        // Create initial filter
        if (!createFilter(FilterType::RT)) {
            m_lastError = "Failed to create initial denoising filter";
            m_status = DeviceStatus::Failed;
            oidnReleaseDevice(device);
            m_device = nullptr;
            return false;
        }

        m_status = DeviceStatus::Ready;
        m_lastError = "";
        return true;

    } catch (const std::exception& e) {
        std::ostringstream oss;
        oss << "OIDN initialization exception: " << e.what();
        m_lastError = oss.str();
        m_status = DeviceStatus::Failed;
        return false;
    } catch (...) {
        m_lastError = "Unknown exception during OIDN initialization";
        m_status = DeviceStatus::Failed;
        return false;
    }
}

bool DenoiserContext::createFilter(FilterType type) {
    if (!m_device) {
        m_lastError = "Device not initialized";
        return false;
    }

    try {
        OIDNDevice device = (OIDNDevice)m_device;

        // Select filter type
        const char* filterType = (type == FilterType::RTLightmap) ? "RTLightmap" : "RT";

        // Create filter
        OIDNFilter filter = oidnNewFilter(device, filterType);
        if (!filter) {
            m_lastError = std::string("Failed to create OIDN ") + filterType + " filter";
            return false;
        }

        // Release old filter if it exists
        if (m_filter) {
            oidnReleaseFilter((OIDNFilter)m_filter);
        }

        // Store filter pointer
        m_filter = (void*)filter;
        m_currentFilterType = type;
        m_lastError = "";
        return true;

    } catch (const std::exception& e) {
        std::ostringstream oss;
        oss << "OIDN filter creation exception: " << e.what();
        m_lastError = oss.str();
        return false;
    } catch (...) {
        m_lastError = "Unknown exception during filter creation";
        return false;
    }
}

bool DenoiserContext::denoise(MTLTextureHandle colorInput,
                              MTLTextureHandle albedoInput,
                              MTLTextureHandle normalInput,
                              MTLTextureHandle colorOutput,
                              FilterType filterType) {
    if (!isReady()) {
        m_lastError = "Denoiser not ready (status: " + std::to_string(static_cast<int>(m_status)) + ")";
        return false;
    }

    if (!colorInput || !colorOutput) {
        m_lastError = "Invalid input/output texture handles";
        return false;
    }
    if (normalInput && !albedoInput) {
        NoteNormalGuideLeftOutWithoutAlbedo();
        normalInput = nil;
    }

    try {
        // Validate texture formats
        if (colorInput.pixelFormat != MTLPixelFormatRGBA32Float &&
            colorInput.pixelFormat != MTLPixelFormatRGBA16Float) {
            m_lastError = "Color input must be RGBA32Float or RGBA16Float";
            return false;
        }

        if (colorOutput.pixelFormat != colorInput.pixelFormat) {
            m_lastError = "Output format must match input format";
            return false;
        }

        // Validate dimensions match
        if (colorInput.width != colorOutput.width || colorInput.height != colorOutput.height) {
            m_lastError = "Input and output dimensions must match";
            return false;
        }

        // Recreate filter if type changed
        if (m_currentFilterType != filterType) {
            if (!createFilter(filterType)) {
                return false;
            }
        }

        OIDNDevice device = (OIDNDevice)m_device;
        OIDNFilter filter = (OIDNFilter)m_filter;

        // STEP 1: Readback color texture to CPU buffer
        size_t colorWidth, colorHeight;
        if (!readMetalTextureToCPU(colorInput,
                                   m_commandQueue,
                                   m_colorReadbackBuffer,
                                   m_colorReadbackBufferBytes,
                                   m_colorBuffer,
                                   colorWidth,
                                   colorHeight,
                                   m_lastError)) {
            m_lastError = std::string("Failed to readback color texture: ") + m_lastError;
            return false;
        }

        // STEP 2: Readback optional auxiliary buffers
        // The vectors must hold only this call's guides, not the previous call's.
        if (!albedoInput) {
            m_albedoBuffer.clear();
        }
        if (!normalInput) {
            m_normalBuffer.clear();
        }
        size_t albedoWidth = 0, albedoHeight = 0;
        if (albedoInput) {
            if (!readMetalTextureToCPU(albedoInput,
                                       m_commandQueue,
                                       m_albedoReadbackBuffer,
                                       m_albedoReadbackBufferBytes,
                                       m_albedoBuffer,
                                       albedoWidth,
                                       albedoHeight,
                                       m_lastError)) {
                NSLog(@"[OIDN] Warning: Failed to readback albedo texture, continuing without it");
                m_albedoBuffer.clear();
            } else if (albedoWidth != colorWidth || albedoHeight != colorHeight) {
                NSLog(@"[OIDN] Warning: Albedo dimensions (%zu x %zu) do not match color buffer (%zu x %zu); ignoring albedo AOV",
                      albedoWidth, albedoHeight, colorWidth, colorHeight);
                m_albedoBuffer.clear();
            }
        }

        size_t normalWidth = 0, normalHeight = 0;
        if (normalInput) {
            if (!readMetalTextureToCPU(normalInput,
                                       m_commandQueue,
                                       m_normalReadbackBuffer,
                                       m_normalReadbackBufferBytes,
                                       m_normalBuffer,
                                       normalWidth,
                                       normalHeight,
                                       m_lastError)) {
                NSLog(@"[OIDN] Warning: Failed to readback normal texture, continuing without it");
                m_normalBuffer.clear();
            } else if (normalWidth != colorWidth || normalHeight != colorHeight) {
                NSLog(@"[OIDN] Warning: Normal dimensions (%zu x %zu) do not match color buffer (%zu x %zu); ignoring normal AOV",
                      normalWidth, normalHeight, colorWidth, colorHeight);
                m_normalBuffer.clear();
            } else {
                const size_t pixelCount = normalWidth * normalHeight;
                for (size_t i = 0; i < pixelCount; ++i) {
                    float* n = m_normalBuffer.data() + i * 4;
                    n[0] = n[0] * 2.0f - 1.0f;
                    n[1] = n[1] * 2.0f - 1.0f;
                    n[2] = n[2] * 2.0f - 1.0f;
                }
            }
        }
        // The albedo readback can fail or be refused above; the normal guide cannot go to OIDN without it.
        if (normalInput && m_albedoBuffer.empty() && !m_normalBuffer.empty()) {
            NoteNormalGuideLeftOutWithoutAlbedo();
            m_normalBuffer.clear();
        }

        // STEP 3: Allocate output buffer
        try {
            m_outputBuffer.resize(colorWidth * colorHeight * 4);
        } catch (const std::bad_alloc&) {
            m_lastError = "Failed to allocate output buffer for denoising";
            return false;
        }

        // STEP 4: Set images in OIDN filter
        // Using oidnSetSharedFilterImage to provide CPU buffers to OIDN
        const size_t colorPixelStride = sizeof(float) * 4;
        const size_t colorRowStride = colorPixelStride * colorWidth;
        oidnSetSharedFilterImage(filter,
                                "color",
                                m_colorBuffer.data(),
                                OIDN_FORMAT_FLOAT3,
                                colorWidth,
                                colorHeight,
                                0,  // byteOffset
                                colorPixelStride,
                                colorRowStride);

        if (!m_albedoBuffer.empty() && albedoInput) {
            const size_t albedoPixelStride = sizeof(float) * 4;
            const size_t albedoRowStride = albedoPixelStride * albedoWidth;
            oidnSetSharedFilterImage(filter,
                                    "albedo",
                                    m_albedoBuffer.data(),
                                    OIDN_FORMAT_FLOAT3,
                                    albedoWidth,
                                    albedoHeight,
                                    0,
                                    albedoPixelStride,
                                    albedoRowStride);
        } else {
            // The filter is reused across calls: a guide that is absent in this call must be unset, or OIDN
            // keeps the previous call's image.
            oidnUnsetFilterImage(filter, "albedo");
        }

        if (!m_normalBuffer.empty() && normalInput) {
            const size_t normalPixelStride = sizeof(float) * 4;
            const size_t normalRowStride = normalPixelStride * normalWidth;
            oidnSetSharedFilterImage(filter,
                                    "normal",
                                    m_normalBuffer.data(),
                                    OIDN_FORMAT_FLOAT3,
                                    normalWidth,
                                    normalHeight,
                                    0,
                                    normalPixelStride,
                                    normalRowStride);
        } else {
            oidnUnsetFilterImage(filter, "normal");
        }

        const size_t outputPixelStride = sizeof(float) * 4;
        const size_t outputRowStride = outputPixelStride * colorWidth;
        // Output buffer
        oidnSetSharedFilterImage(filter,
                                "output",
                                m_outputBuffer.data(),
                                OIDN_FORMAT_FLOAT3,
                                colorWidth,
                                colorHeight,
                                0,
                                outputPixelStride,
                                outputRowStride);

        oidnSetFilterBool(filter, "hdr", true);
        oidnSetFilterBool(filter, "srgb", false);
        const bool usingAux = (!m_albedoBuffer.empty() && albedoInput) ||
                              (!m_normalBuffer.empty() && normalInput);
        oidnSetFilterBool(filter, "cleanAux", usingAux);

        // STEP 5: Execute filter
        oidnCommitFilter(filter);

        // Check for commit errors
        const char* errorMsg = nullptr;
        OIDNError error = oidnGetDeviceError(device, &errorMsg);
        if (error != OIDN_ERROR_NONE) {
            m_lastError = std::string("OIDN filter commit failed");
            if (errorMsg) {
                m_lastError += std::string(": ") + errorMsg;
            }
            return false;
        }

        // Execute denoising
        oidnExecuteFilter(filter);

        // Check for execution errors
        error = oidnGetDeviceError(device, &errorMsg);
        if (error != OIDN_ERROR_NONE) {
            m_lastError = std::string("OIDN filter execution failed");
            if (errorMsg) {
                m_lastError += std::string(": ") + errorMsg;
            }
            return false;
        }

        const size_t pixelCount = colorWidth * colorHeight;
        for (size_t i = 0; i < pixelCount; ++i) {
            m_outputBuffer[i * 4 + 3] = m_colorBuffer[i * 4 + 3];
        }

        // STEP 6: Writeback denoised output to GPU texture
        if (!writeMetalTextureFromCPU(colorOutput,
                                      m_commandQueue,
                                      m_writebackBuffer,
                                      m_writebackBufferBytes,
                                      m_outputBuffer,
                                      m_lastError)) {
            m_lastError = std::string("Failed to writeback denoised texture: ") + m_lastError;
            return false;
        }

        NSLog(@"[OIDN] Denoising completed successfully for %ux%u image", (unsigned)colorWidth, (unsigned)colorHeight);
        m_lastError = "";
        return true;

    } catch (const std::exception& e) {
        std::ostringstream oss;
        oss << "OIDN denoising exception: " << e.what();
        m_lastError = oss.str();
        return false;
    } catch (...) {
        m_lastError = "Unknown exception during denoising";
        return false;
    }
}

bool DenoiserContext::denoiseLinearBuffers(const float* colorInputRGB,
                                           const float* albedoInputRGB,
                                           const float* normalInputRGB,
                                           uint32_t width,
                                           uint32_t height,
                                           std::vector<float>& outDenoisedRGB,
                                           FilterType filterType,
                                           bool hdr) {
    if (!isReady()) {
        m_lastError = "Denoiser not ready (status: " + std::to_string(static_cast<int>(m_status)) + ")";
        return false;
    }
    if (!colorInputRGB || width == 0u || height == 0u) {
        m_lastError = "Invalid color buffer or dimensions";
        return false;
    }
    if (normalInputRGB && !albedoInputRGB) {
        NoteNormalGuideLeftOutWithoutAlbedo();
        normalInputRGB = nullptr;
    }

    try {
        if (m_currentFilterType != filterType) {
            if (!createFilter(filterType)) {
                return false;
            }
        }

        const size_t pixelCount = static_cast<size_t>(width) * static_cast<size_t>(height);
        const size_t rgbaCount = pixelCount * 4u;
        m_colorBuffer.assign(rgbaCount, 1.0f);
        for (size_t i = 0; i < pixelCount; ++i) {
            m_colorBuffer[i * 4 + 0] = colorInputRGB[i * 3 + 0];
            m_colorBuffer[i * 4 + 1] = colorInputRGB[i * 3 + 1];
            m_colorBuffer[i * 4 + 2] = colorInputRGB[i * 3 + 2];
        }

        m_albedoBuffer.clear();
        if (albedoInputRGB) {
            m_albedoBuffer.assign(rgbaCount, 1.0f);
            for (size_t i = 0; i < pixelCount; ++i) {
                m_albedoBuffer[i * 4 + 0] = albedoInputRGB[i * 3 + 0];
                m_albedoBuffer[i * 4 + 1] = albedoInputRGB[i * 3 + 1];
                m_albedoBuffer[i * 4 + 2] = albedoInputRGB[i * 3 + 2];
            }
        }

        m_normalBuffer.clear();
        if (normalInputRGB) {
            m_normalBuffer.assign(rgbaCount, 1.0f);
            for (size_t i = 0; i < pixelCount; ++i) {
                m_normalBuffer[i * 4 + 0] = normalInputRGB[i * 3 + 0] * 2.0f - 1.0f;
                m_normalBuffer[i * 4 + 1] = normalInputRGB[i * 3 + 1] * 2.0f - 1.0f;
                m_normalBuffer[i * 4 + 2] = normalInputRGB[i * 3 + 2] * 2.0f - 1.0f;
            }
        }

        m_outputBuffer.assign(rgbaCount, 0.0f);
        OIDNDevice device = (OIDNDevice)m_device;
        OIDNFilter filter = (OIDNFilter)m_filter;

        const size_t pixelStride = sizeof(float) * 4u;
        const size_t rowStride = pixelStride * width;

        oidnSetSharedFilterImage(filter,
                                 "color",
                                 m_colorBuffer.data(),
                                 OIDN_FORMAT_FLOAT3,
                                 width,
                                 height,
                                 0,
                                 pixelStride,
                                 rowStride);
        if (!m_albedoBuffer.empty()) {
            oidnSetSharedFilterImage(filter,
                                     "albedo",
                                     m_albedoBuffer.data(),
                                     OIDN_FORMAT_FLOAT3,
                                     width,
                                     height,
                                     0,
                                     pixelStride,
                                     rowStride);
        } else {
            // The filter is reused across calls: a guide that is absent in this call must be unset, or OIDN
            // keeps the previous call's image.
            oidnUnsetFilterImage(filter, "albedo");
        }
        if (!m_normalBuffer.empty()) {
            oidnSetSharedFilterImage(filter,
                                     "normal",
                                     m_normalBuffer.data(),
                                     OIDN_FORMAT_FLOAT3,
                                     width,
                                     height,
                                     0,
                                     pixelStride,
                                     rowStride);
        } else {
            oidnUnsetFilterImage(filter, "normal");
        }
        oidnSetSharedFilterImage(filter,
                                 "output",
                                 m_outputBuffer.data(),
                                 OIDN_FORMAT_FLOAT3,
                                 width,
                                 height,
                                 0,
                                 pixelStride,
                                 rowStride);

        oidnSetFilterBool(filter, "hdr", hdr);
        oidnSetFilterBool(filter, "srgb", false);
        oidnSetFilterBool(filter, "cleanAux", !m_albedoBuffer.empty() || !m_normalBuffer.empty());
        oidnCommitFilter(filter);

        const char* errorMsg = nullptr;
        OIDNError error = oidnGetDeviceError(device, &errorMsg);
        if (error != OIDN_ERROR_NONE) {
            m_lastError = std::string("OIDN filter commit failed");
            if (errorMsg) {
                m_lastError += std::string(": ") + errorMsg;
            }
            return false;
        }

        oidnExecuteFilter(filter);
        error = oidnGetDeviceError(device, &errorMsg);
        if (error != OIDN_ERROR_NONE) {
            m_lastError = std::string("OIDN filter execution failed");
            if (errorMsg) {
                m_lastError += std::string(": ") + errorMsg;
            }
            return false;
        }

        outDenoisedRGB.resize(pixelCount * 3u);
        for (size_t i = 0; i < pixelCount; ++i) {
            outDenoisedRGB[i * 3 + 0] = m_outputBuffer[i * 4 + 0];
            outDenoisedRGB[i * 3 + 1] = m_outputBuffer[i * 4 + 1];
            outDenoisedRGB[i * 3 + 2] = m_outputBuffer[i * 4 + 2];
        }

        m_lastError.clear();
        return true;
    } catch (const std::exception& e) {
        m_lastError = std::string("OIDN denoiseLinearBuffers exception: ") + e.what();
        return false;
    } catch (...) {
        m_lastError = "Unknown exception during buffer denoising";
        return false;
    }
}

void DenoiserContext::shutdown() {
    stopAsyncWorker();
    if (m_filter) {
        oidnReleaseFilter((OIDNFilter)m_filter);
        m_filter = nullptr;
    }
    if (m_device) {
        oidnReleaseDevice((OIDNDevice)m_device);
        m_device = nullptr;
    }

    // Release CPU buffers
    m_colorBuffer.clear();
    m_albedoBuffer.clear();
    m_normalBuffer.clear();
    m_outputBuffer.clear();

    m_status = DeviceStatus::Uninitialized;
    m_lastError = "Shut down";
    m_metalDevice = nullptr;
    m_commandQueue = nullptr;
    releaseMetalStagingBuffers();
}

void DenoiserContext::releaseMetalStagingBuffers() {
    if (m_async) {
        // Cancel and wait for the worker, then drop the buffers, in one critical section, so no job starts between.
        AsyncState& s = *m_async;
        std::unique_lock<std::mutex> lock(s.mutex);
        if (s.phase == AsyncState::Phase::WaitingForInputs) {
            s.inputCopyCommandBuffer = nil;
            s.phase = AsyncState::Phase::Idle;
        } else if (s.phase == AsyncState::Phase::Queued || s.phase == AsyncState::Phase::Running) {
            s.cancel.store(true, std::memory_order_relaxed);
        }
        s.cv.wait(lock, [&s] {
            return s.phase != AsyncState::Phase::Queued && s.phase != AsyncState::Phase::Running;
        });
        s.result = AsyncResult{};
        s.phase = AsyncState::Phase::Idle;
        if (s.metal && s.filter) {
            // The worker is idle and cannot start a job while this thread holds the mutex. On the Metal device the
            // filter's weights and scratch are MTLDevice allocations sized for the last image (measured: about 0.8 GB
            // at 1280 x 720, 3.3 GB at 2560 x 1440), so it is released; the next job builds a new one. On the CPU
            // device releasing the filter frees no memory (measured), so it is kept.
            id<MTLDevice> metalDevice = m_metalDevice;
            const uint64_t allocatedBefore = metalDevice ? metalDevice.currentAllocatedSize : 0u;
            oidnReleaseFilter(s.filter);
            s.filter = nullptr;
            const uint64_t allocatedAfter = metalDevice ? metalDevice.currentAllocatedSize : 0u;
            NSLog(@"[Denoise] Released the worker's OIDN filter on the Metal device (MTLDevice currentAllocatedSize "
                  "%.0f -> %.0f MiB); the next denoise builds a new one",
                  static_cast<double>(allocatedBefore) / (1024.0 * 1024.0),
                  static_cast<double>(allocatedAfter) / (1024.0 * 1024.0));
            FrameGapEvents::record("released the worker's OIDN filter");
        }
        m_async->colorInput = nil;
        m_async->albedoInput = nil;
        m_async->normalInput = nil;
        m_async->colorInputBytes = 0;
        m_async->albedoInputBytes = 0;
        m_async->normalInputBytes = 0;
        for (uint32_t i = 0; i < 2u; ++i) {
            m_async->output[i] = nil;
            m_async->outputBytes[i] = 0;
            m_async->outputReader[i] = nil;
        }
    }
    m_colorReadbackBuffer = nullptr;
    m_albedoReadbackBuffer = nullptr;
    m_normalReadbackBuffer = nullptr;
    m_writebackBuffer = nullptr;
    m_colorReadbackBufferBytes = 0;
    m_albedoReadbackBufferBytes = 0;
    m_normalReadbackBufferBytes = 0;
    m_writebackBufferBytes = 0;
}

}  // namespace PathTracer
#else
namespace PathTracer {

struct DenoiserContext::AsyncState {};

DenoiserContext::DenoiserContext()
    : m_device(nullptr),
      m_filter(nullptr),
      m_status(DeviceStatus::Uninitialized),
      m_lastError("OIDN support is disabled in this build"),
      m_metalDevice(nullptr),
      m_commandQueue(nullptr),
      m_currentFilterType(FilterType::RT),
      m_colorBuffer(),
      m_albedoBuffer(),
      m_normalBuffer(),
      m_outputBuffer() {
}

DenoiserContext::~DenoiserContext() {
    shutdown();
}

bool DenoiserContext::initialize(MTLDeviceHandle metalDevice, MTLCommandQueueHandle commandQueue) {
    m_metalDevice = metalDevice;
    m_commandQueue = commandQueue;
    m_status = DeviceStatus::Failed;
    m_lastError = "OIDN support is disabled in this build";
    return false;
}

bool DenoiserContext::createFilter(FilterType type) {
    m_currentFilterType = type;
    m_lastError = "OIDN support is disabled in this build";
    return false;
}

bool DenoiserContext::denoise(MTLTextureHandle,
                              MTLTextureHandle,
                              MTLTextureHandle,
                              MTLTextureHandle,
                              FilterType) {
    m_status = DeviceStatus::Failed;
    m_lastError = "OIDN support is disabled in this build";
    return false;
}

bool DenoiserContext::denoiseLinearBuffers(const float*,
                                           const float*,
                                           const float*,
                                           uint32_t,
                                           uint32_t,
                                           std::vector<float>& outDenoisedRGB,
                                           FilterType,
                                           bool) {
    outDenoisedRGB.clear();
    m_status = DeviceStatus::Failed;
    m_lastError = "OIDN support is disabled in this build";
    return false;
}

bool DenoiserContext::updateFilterDimensions(uint32_t, uint32_t) {
    m_lastError = "OIDN support is disabled in this build";
    return false;
}

void DenoiserContext::shutdown() {
    m_device = nullptr;
    m_filter = nullptr;
    m_colorBuffer.clear();
    m_albedoBuffer.clear();
    m_normalBuffer.clear();
    m_outputBuffer.clear();
    m_status = DeviceStatus::Uninitialized;
    m_lastError = "OIDN support is disabled in this build";
    m_metalDevice = nullptr;
    m_commandQueue = nullptr;
    releaseMetalStagingBuffers();
}

void DenoiserContext::releaseMetalStagingBuffers() {
    m_colorReadbackBuffer = nullptr;
    m_albedoReadbackBuffer = nullptr;
    m_normalReadbackBuffer = nullptr;
    m_writebackBuffer = nullptr;
    m_colorReadbackBufferBytes = 0;
    m_albedoReadbackBufferBytes = 0;
    m_normalReadbackBufferBytes = 0;
    m_writebackBufferBytes = 0;
}



bool DenoiserContext::enableAsync(AsyncDevice) {
    return false;
}

bool DenoiserContext::asyncUsesMetal() const {
    return false;
}

std::string DenoiserContext::asyncDeviceNote() const {
    return std::string();
}

bool DenoiserContext::asyncIdle() const {
    return true;
}

bool DenoiserContext::beginAsync(MTLCommandBufferHandle,
                                 MTLTextureHandle,
                                 MTLTextureHandle,
                                 MTLTextureHandle,
                                 FilterType,
                                 uint64_t,
                                 uint32_t) {
    m_lastError = "OIDN support is disabled in this build";
    return false;
}

bool DenoiserContext::pollAsync(AsyncResult&) {
    return false;
}

bool DenoiserContext::encodeAsyncOutput(MTLCommandBufferHandle, const AsyncResult&, MTLTextureHandle) {
    return false;
}

void DenoiserContext::cancelAsync(bool) {}

void DenoiserContext::asyncWorkerMain() {}

void DenoiserContext::stopAsyncWorker() {}

}  // namespace PathTracer
#endif
