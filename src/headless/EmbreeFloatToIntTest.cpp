// Embree float-to-int conversions (include/headless/EmbreeFloatToInt.h), as the texture lookups use them. Inside
// +-2^29 each helper must equal the plain cast the backend used before, so images do not change. Huge, negative,
// infinite and NaN texture coordinates, which made the plain cast undefined, must give +-2^29 or 0, and the +1 of a
// bilinear footprint must not overflow. CMake builds this test with
// -fsanitize=float-cast-overflow,signed-integer-overflow and no recovery, so an overflowing cast or addition stops
// the test.

#include "headless/EmbreeFloatToInt.h"
#include "headless/EmbreeWorldCell.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

using PathTracer::EmbreeCeilToInt;
using PathTracer::EmbreeFloorToInt;
using PathTracer::EmbreeTruncToInt;

namespace {

int g_failures = 0;

void expect(bool condition, const char* what) {
    std::printf("%s %s\n", condition ? "PASS" : "FAIL", what);
    if (!condition) {
        ++g_failures;
    }
}

// The texel pair of a bilinear lookup, as SampleCpuTextureData and SampleTexturedEmitterCpuTexture compute it.
struct Footprint {
    int x0;
    int x1;
};

Footprint BilinearFootprint(float u, int width) {
    const int x0 = EmbreeFloorToInt(u * static_cast<float>(width) - 0.5f);
    return {x0, x0 + 1};
}

}  // namespace

int main() {
    constexpr int32_t kLimit = 536870912;  // 2^29
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();

    // In range: the same value as the plain casts the backend used before.
    bool same = true;
    const float values[] = {0.0f,     -0.0f,   0.25f,     -0.25f,   0.5f,      -0.5f,    0.999999f, -0.999999f,
                            1.0f,     -1.0f,   3.7f,      -3.7f,    511.5f,    -511.5f,  2047.49f,  -2047.49f,
                            1.0e6f,   -1.0e6f, 2.68e8f,   -2.68e8f, 536870912.0f, -536870912.0f};
    for (const float v : values) {
        same = same && EmbreeFloorToInt(v) == static_cast<int32_t>(std::floor(v)) &&
               EmbreeTruncToInt(v) == static_cast<int32_t>(v) &&
               EmbreeCeilToInt(v) == static_cast<int32_t>(std::ceil(v));
    }
    expect(same, "in-range values give the plain floor, truncating and ceil casts");

    // Texture coordinates past the int range: a UV of 1e30 on a 4096-texel texture, and a negative one.
    expect(EmbreeFloorToInt(1.0e30f * 4096.0f) == kLimit && EmbreeFloorToInt(-1.0e30f * 4096.0f) == -kLimit &&
               EmbreeTruncToInt(-4.0e9f) == -kLimit && EmbreeCeilToInt(3.0e9f) == kLimit,
           "huge and negative texel coordinates clamp to +-2^29");
    expect(EmbreeFloorToInt(inf) == kLimit && EmbreeFloorToInt(-inf) == -kLimit &&
               EmbreeTruncToInt(inf * 0.5f) == kLimit,
           "infinite texel coordinates clamp to +-2^29");
    expect(EmbreeFloorToInt(nan) == 0 && EmbreeTruncToInt(nan) == 0 && EmbreeCeilToInt(nan) == 0 &&
               EmbreeFloorToInt(nan * 4096.0f - 0.5f) == 0,
           "a NaN texel coordinate gives 0, as the plain cast did on arm64");

    // A bilinear footprint at the clamp: x0 + 1 must not overflow.
    const Footprint far = BilinearFootprint(1.0e30f, 4096);
    const Footprint below = BilinearFootprint(-1.0e30f, 4096);
    const Footprint missing = BilinearFootprint(nan, 4096);
    expect(far.x0 == kLimit && far.x1 == kLimit + 1 && below.x0 == -kLimit && below.x1 == -kLimit + 1 &&
               missing.x0 == 0 && missing.x1 == 1,
           "the bilinear footprint of a huge, negative or NaN UV stays in the int range");

    // Mip level and anisotropic tap count: unsigned results of a non-negative or NaN input.
    expect(static_cast<uint32_t>(EmbreeFloorToInt(nan)) == 0u &&
               static_cast<uint32_t>(EmbreeFloorToInt(3.49f + 0.5f)) == 3u &&
               static_cast<uint32_t>(EmbreeCeilToInt(inf / 1.0f)) == static_cast<uint32_t>(kLimit),
           "a NaN mip level gives level 0, and an infinite tap count stays in range");

    // Path guiding's luminance quantization: a finite luminance past 1.7e7 (or one whose product overflows to
    // infinity) clamps to the 1048576 cap, and a small one to the floor of 1, without an out-of-range cast.
    const auto quantizeLuma = [](float luma) {
        const int32_t scaled = std::max(EmbreeTruncToInt(luma * 256.0f), 0);
        const uint32_t clamped = static_cast<uint32_t>(scaled);
        return clamped < 1u ? 1u : (clamped > 1048576u ? 1048576u : clamped);
    };
    expect(quantizeLuma(2.5f) == 640u && quantizeLuma(1.0e-6f) == 1u && quantizeLuma(3.0e7f) == 1048576u &&
               quantizeLuma(std::numeric_limits<float>::max()) == 1048576u,
           "path guiding's luminance quantization stays in range for huge luminances");

    // Path guiding's direction bin and the spectral triplet flag: a NaN gives bin 0 and flag 0.
    expect(std::max(EmbreeFloorToInt(nan * 8.0f), 0) == 0 && std::max(EmbreeFloorToInt(-0.25f * 8.0f), 0) == 0 &&
               EmbreeTruncToInt(std::max(nan, 0.0f) + 0.5f) == 0 && EmbreeTruncToInt(1.0e30f + 0.5f) != 1,
           "a NaN guiding direction and a NaN or huge spectral flag stay defined");

    // The world cells of #212 now go through the same helper.
    expect(PathTracer::EmbreeCellCoordinate(nan) == 0 && PathTracer::EmbreeCellCoordinate(1.0e30f) == kLimit &&
               PathTracer::EmbreeCellCoordinate(-7.5f) == -8,
           "EmbreeCellCoordinate is EmbreeFloorToInt");

    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "OK" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
