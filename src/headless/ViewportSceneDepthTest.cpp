// The window's path depth on a scene load (O86, Dario 2026-12-14): ApplyWindowSceneLoadDepth and the two user
// controls in include/renderer/RenderSettings.h. A scene's maxDepth token wins, as in headless. A scene without one
// gets the window's own depth: the viewport preset's, or the Max Depth slider's once the user moves it. The depth of
// the scene shown before never carries over. The steps below follow what a scene load does to the settings
// (SceneManager: ResetPerSceneRenderSettings, then the scene's tokens; the window: ApplyWindowSceneLoadDepth).
//
// The rule test below copies the SceneManager half (LoadScene). So the test also reads the sources and fails when one
// of the four lines the rule needs is gone (O86b, #351 review finding 1): ResetPerSceneRenderSettings clears
// maxDepthFromScene, parseRenderer sets it with the maxDepth token, the window's scene-load helper
// PreserveViewportQualityAfterInteractiveSceneLoad calls ApplyWindowSceneLoadDepth (the test does not check that
// every scene load calls that helper), and the Max Depth slider calls setViewportMaxDepth. It then runs the same
// check on copies that each lack one line and expects each copy to fail, so a check that finds nothing cannot pass.
//
// Usage: ViewportSceneDepthTest <source root>

#include "renderer/RenderSettings.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using PathTracer::RenderSettings;
using Preset = RenderSettings::ViewportQualityPreset;

int g_failures = 0;

void Expect(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

// A scene load in the window: start from the window's settings, clear the scene flag as
// ResetPerSceneRenderSettings does, read the scene's maxDepth token if it has one (0 = none), then apply the rule.
RenderSettings LoadScene(const RenderSettings& window, uint32_t sceneMaxDepth) {
    RenderSettings loaded = window;
    loaded.maxDepthFromScene = false;
    if (sceneMaxDepth != 0u) {
        loaded.maxDepth = sceneMaxDepth;
        loaded.maxDepthFromScene = true;
    }
    PathTracer::ApplyWindowSceneLoadDepth(loaded, window);
    return loaded;
}

bool ReadFile(const std::filesystem::path& path, std::string& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    out = buffer.str();
    return true;
}

// The text from `start` to the brace that closes the first block opened after it; empty if `start` is not found or
// the braces do not close.
std::string BlockAfter(const std::string& text, const std::string& start) {
    const size_t begin = text.find(start);
    if (begin == std::string::npos) {
        return {};
    }
    const size_t open = text.find('{', begin);
    if (open == std::string::npos) {
        return {};
    }
    int depth = 0;
    for (size_t i = open; i < text.size(); ++i) {
        if (text[i] == '{') {
            ++depth;
        } else if (text[i] == '}' && --depth == 0) {
            return text.substr(begin, i + 1 - begin);
        }
    }
    return {};
}

struct DepthSources {
    std::string sceneManager;    // src/renderer/SceneManager.mm
    std::string metalRenderer;   // src/MetalRenderer.mm
    std::string uiOverlay;       // src/renderer/UIOverlay.mm
};

// One line the window's depth rule needs: the file, the block that must hold it, and the line itself.
struct RequiredLine {
    std::string DepthSources::*file;
    const char* fileName;
    const char* block;
    const char* line;
};

const std::vector<RequiredLine>& RequiredLines() {
    static const std::vector<RequiredLine> lines = {
        {&DepthSources::sceneManager, "src/renderer/SceneManager.mm", "void ResetPerSceneRenderSettings(",
         "settings.maxDepthFromScene = defaults.maxDepthFromScene;"},
        {&DepthSources::sceneManager, "src/renderer/SceneManager.mm", "tokens.find(\"maxDepth\")",
         "inOutSettings.maxDepthFromScene = true;"},
        {&DepthSources::metalRenderer, "src/MetalRenderer.mm",
         "inline void PreserveViewportQualityAfterInteractiveSceneLoad(",
         "PathTracer::ApplyWindowSceneLoadDepth(loadedSettings, viewportSettings);"},
        {&DepthSources::uiOverlay, "src/renderer/UIOverlay.mm", "ImGui::SliderInt(\"Max Depth\"",
         "settings.setViewportMaxDepth("},
    };
    return lines;
}

// Returns the number of required lines that are missing, and prints each one when `report` is set.
int MissingLines(const DepthSources& sources, bool report) {
    int missing = 0;
    for (const RequiredLine& required : RequiredLines()) {
        const std::string block = BlockAfter(sources.*(required.file), required.block);
        if (block.find(required.line) == std::string::npos) {
            ++missing;
            if (report) {
                std::fprintf(stderr, "FAIL: %s: the block of '%s' does not hold '%s'\n", required.fileName,
                             required.block, required.line);
            }
        }
    }
    return missing;
}

void CheckSources(const std::filesystem::path& root) {
    DepthSources sources;
    const bool read = ReadFile(root / "src/renderer/SceneManager.mm", sources.sceneManager) &&
                      ReadFile(root / "src/MetalRenderer.mm", sources.metalRenderer) &&
                      ReadFile(root / "src/renderer/UIOverlay.mm", sources.uiOverlay);
    if (!read) {
        std::fprintf(stderr, "FAIL: cannot read the sources under %s\n", root.string().c_str());
        ++g_failures;
        return;
    }
    if (MissingLines(sources, true) != 0) {
        ++g_failures;
        return;
    }
    // Each copy lacks one required line and must fail.
    for (const RequiredLine& required : RequiredLines()) {
        DepthSources altered = sources;
        std::string& text = altered.*(required.file);
        const size_t blockStart = text.find(required.block);
        const size_t at = text.find(required.line, blockStart);
        text.erase(at, std::string(required.line).size());
        if (MissingLines(altered, false) != 1) {
            std::fprintf(stderr, "FAIL: a copy of %s without '%s' passes the source check\n", required.fileName,
                         required.line);
            ++g_failures;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: ViewportSceneDepthTest <source root>\n");
        return 2;
    }
    CheckSources(argv[1]);

    RenderSettings window;
    window.applyViewportQualityPreset(Preset::Interactive);
    Expect(window.maxDepth == 32u && window.viewportMaxDepth == 32u, "Interactive preset sets depth 32");

    // A scene with maxDepth=8 (san_miguel_2_0) traces 8; the window keeps its own depth 32 for later scenes.
    window = LoadScene(window, 8u);
    Expect(window.maxDepth == 8u, "scene token 8 wins over the Interactive preset's 32");
    Expect(window.viewportMaxDepth == 32u, "the window's own depth stays 32 after a scene with a token");

    // The next scene sets no maxDepth: it gets the window's 32, not the previous scene's 8.
    window = LoadScene(window, 0u);
    Expect(window.maxDepth == 32u, "a scene without a token gets the viewport depth, not the previous scene's");

    // The user moves the Max Depth slider to 20 while a scene with a token is shown: 20 applies at once.
    window = LoadScene(window, 12u);
    Expect(window.maxDepth == 12u, "scene token 12 wins");
    window.setViewportMaxDepth(20u);
    Expect(window.maxDepth == 20u, "the slider's depth applies to the scene shown");
    Expect(window.viewportQualityPreset == Preset::Custom, "the slider marks the preset Custom");
    // A later scene without a token keeps the user's 20; a later scene with a token traces its own depth.
    window = LoadScene(window, 0u);
    Expect(window.maxDepth == 20u, "the slider's depth applies to a later scene without a token");
    window = LoadScene(window, 8u);
    Expect(window.maxDepth == 8u, "a later scene's token wins over the slider's depth");
    Expect(window.viewportMaxDepth == 20u, "the slider's depth stays the window's own depth");

    // The user picks Balanced while a scene with a token is shown: 50 applies at once and becomes the window's depth.
    window.applyViewportQualityPreset(Preset::Balanced);
    Expect(window.maxDepth == 50u && window.viewportMaxDepth == 50u, "Balanced sets depth 50 at once");
    window = LoadScene(window, 0u);
    Expect(window.maxDepth == 50u, "a later scene without a token gets Balanced's 50");
    window = LoadScene(window, 8u);
    Expect(window.maxDepth == 8u, "a later scene's token wins over Balanced's 50");

    // Picking Custom in the combo changes no depth.
    window.applyViewportQualityPreset(Preset::Custom);
    Expect(window.maxDepth == 8u && window.viewportMaxDepth == 50u, "Custom changes no depth");

    if (g_failures != 0) {
        std::fprintf(stderr, "viewport_scene_depth: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("viewport_scene_depth: all checks passed\n");
    return 0;
}
