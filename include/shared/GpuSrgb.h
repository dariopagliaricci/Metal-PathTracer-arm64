#pragma once

// The linear value Metal's GPU returns for an 8-bit sRGB colour texel. Every sRGB texture Metal samples is a hardware
// *_sRGB format (RGBA8Unorm_sRGB, BGRA8Unorm_sRGB, BC1_RGBA_sRGB, BC3_RGBA_sRGB); no shader decodes sRGB itself. The
// texture unit returns code v as k / 4095, where k = round(4095 * srgb_to_linear(v / 255)): a 12-bit linear value, not
// the exact curve. Measured on Apple GPUs by reading textures back (2026-12-07): bit-exact on all 256 codes for
// RGBA8Unorm_sRGB and BC1 sRGB endpoints, and on every level of all 102 BC1/BC3 colour DDS that Sun Temple loads once
// the block decoder (shared/DdsTexture.h) has produced the 8-bit codes. The exact curve differs most on dark codes:
// codes 1 and 2 decode 20% darker than it on the GPU, code 3 7% brighter; above code 64 the difference is under 0.1%.
// A CPU copy of a texture (the one Embree reads) decodes through this table so that it holds the texels Metal samples.

#include <array>
#include <cmath>
#include <cstdint>

namespace PathTracer::GpuSrgb {

inline const std::array<float, 256>& DecodeTable() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> values{};
        for (int code = 0; code < 256; ++code) {
            const double c = code / 255.0;
            const double linear = c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
            values[static_cast<size_t>(code)] = static_cast<float>(std::lround(4095.0 * linear)) / 4095.0f;
        }
        return values;
    }();
    return table;
}

inline float ToLinear(uint8_t code) {
    return DecodeTable()[code];
}

}  // namespace PathTracer::GpuSrgb
