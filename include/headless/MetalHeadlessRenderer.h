#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "headless/IHeadlessRenderer.h"

class MetalRenderer;

class MetalHeadlessRenderer : public IHeadlessRenderer {
public:
    MetalHeadlessRenderer();
    ~MetalHeadlessRenderer() override;
    bool setRendererReuse(bool reuse) override;
    bool render(const HeadlessScene& scene,
                const HeadlessCamera& camera,
                const PathTracer::RenderSettings& settings,
                uint32_t sppTotal,
                bool verbose,
                bool statsMode,
                bool captureAuxBuffers,
                HeadlessRenderOutput& out,
                std::string& error) override;
    bool setSampleCheckpointOptions(const HeadlessSampleCheckpointOptions& options, std::string& error) override {
        (void)error;
        m_checkpoint = options;
        return true;
    }
    bool setRepeatCheckOptions(const HeadlessRepeatCheckOptions& options, std::string& error) override {
        if (options.renders == 1u) {
            error = "--repeatCheck needs at least 2 renders";
            return false;
        }
        m_repeatCheck = options;
        return true;
    }

private:
    // What a kept renderer was built for: its init options and its scene. A call that differs builds a new one. The
    // scene is compared by the address of its SceneResources, so the caller keeps that object alive while reuse is on
    // (--validate-ris holds it for the whole run): a freed scene and a new one at the same address would match.
    struct RendererKey {
        const PathTracer::SceneResources* resources = nullptr;
        std::string source;
        bool isPath = false;
        int width = 0;
        int height = 0;
        bool softwareRayTracing = false;
        bool verbose = false;
        bool operator==(const RendererKey& other) const {
            return resources == other.resources && source == other.source && isPath == other.isPath &&
                   width == other.width && height == other.height &&
                   softwareRayTracing == other.softwareRayTracing && verbose == other.verbose;
        }
    };

    HeadlessSampleCheckpointOptions m_checkpoint;
    bool m_reuseRenderer = false;
    std::unique_ptr<MetalRenderer> m_keptRenderer;
    RendererKey m_keptRendererKey;
    uint64_t m_keptRendererCalls = 0;
    HeadlessRepeatCheckOptions m_repeatCheck;
};
