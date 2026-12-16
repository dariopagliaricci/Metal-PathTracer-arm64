#pragma once

#include <cstdint>
#include <optional>
#include <string>

struct MetalRendererOptions {
    int width = 1280;
    int height = 720;
    std::string windowTitle = "Metal PathTracer";
    bool headless = false;           // If true, render without window/ImGui
    bool verbose = false;            // Headless timing/progress logs when true
    uint32_t fixedRngSeed = 0;       // RNG seed base (0 is also a fixed base)
    std::string initialScene;        // Optional scene identifier to load at startup
    bool enableSoftwareRayTracing = false;   // If true, force software path tracing kernels
    bool presentationMode = false;   // If true, start in Presentation Mode
    // The window's spectral flags, the same as PathTracerHeadless's (src/main.mm parses them). As in headless, they
    // apply after the scene's spectral tokens, after every scene load. Unset: the scene's tokens decide (RGB without
    // them). The window's Spectral panel changes the settings later.
    std::optional<bool> spectralHeroWavelength;              // --spectralMode=<off|hero_wavelength>
    std::optional<float> spectralMinWavelengthNm;            // --spectralMinNm
    std::optional<float> spectralMaxWavelengthNm;            // --spectralMaxNm
    std::optional<float> spectralDispersionStrength;         // --spectralDispersionStrength
    std::optional<uint32_t> spectralWavelengthsPerPath;      // --spectralWavelengthsPerPath=<1|3>
    std::optional<bool> spectralDebug;                       // --spectralDebug[=0|1]
};
