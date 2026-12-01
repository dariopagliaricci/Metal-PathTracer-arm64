// Embree cell indices (include/headless/EmbreeWorldCell.h). Inside the clamp range a cell coordinate must equal the
// unclamped floor cast that the backend used before, so images do not change. Far-out positions and infinities,
// which made that cast undefined, must give +-2^29, a NaN must give 0, and the neighbouring-cell test must subtract two
// such coordinates without overflow. CMake builds this test with -fsanitize=float-cast-overflow,signed-integer-overflow
// and no recovery, so an overflowing cast or subtraction stops the test.

#include "headless/EmbreeWorldCell.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

using PathTracer::EmbreeCellCoordinate;
using PathTracer::EmbreeWorldCell;

namespace {

int g_failures = 0;

void expect(bool condition, const char* what) {
    std::printf("%s %s\n", condition ? "PASS" : "FAIL", what);
    if (!condition) {
        ++g_failures;
    }
}

// The neighbouring-cell test of ris_world (EmbreeHeadlessRenderer.mm).
bool Neighbours(const simd::int3& a, const simd::int3& b) {
    return std::abs(a.x - b.x) <= 1 && std::abs(a.y - b.y) <= 1 && std::abs(a.z - b.z) <= 1;
}

}  // namespace

int main() {
    constexpr int32_t kLimit = 536870912;  // 2^29

    // In range: the same value as the old unclamped cast, for a cell size of 0.5 (ris_world and ris_regir).
    bool same = true;
    const float values[] = {0.0f, -0.0f, 0.25f, -0.25f, 0.5f, -0.5f, 1.0f, -1.0f, 3.7f, -3.7f, 123.456f, -987.654f,
                            1.0e6f, -1.0e6f, 2.0e8f, -2.0e8f, 2.68435456e8f, -2.68435456e8f};
    for (const float v : values) {
        const simd::int3 cell = EmbreeWorldCell(simd_make_float3(v, -v, v * 0.5f), 0.5f);
        same = same && cell.x == static_cast<int>(std::floor(v / 0.5f)) &&
               cell.y == static_cast<int>(std::floor(-v / 0.5f)) &&
               cell.z == static_cast<int>(std::floor(v * 0.5f / 0.5f));
    }
    expect(same, "in-range positions give the unclamped floor cast");
    expect(EmbreeCellCoordinate(536870911.0f) == 536870912 && EmbreeCellCoordinate(-536870912.0f) == -kLimit,
           "values at the limit (2^29 - 1 rounds to 2^29 in float) are kept");

    // Past the int range: 1e30 / 0.5 is 2e30, far beyond 2^31.
    const simd::int3 far = EmbreeWorldCell(simd_make_float3(1.0e30f, -1.0e30f, 4.0e9f), 0.5f);
    expect(far.x == kLimit && far.y == -kLimit && far.z == kLimit, "far-out positions clamp to +-2^29");
    const float inf = std::numeric_limits<float>::infinity();
    const simd::int3 infinite = EmbreeWorldCell(simd_make_float3(inf, -inf, 0.0f), 0.5f);
    expect(infinite.x == kLimit && infinite.y == -kLimit && infinite.z == 0, "infinities clamp to +-2^29");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const simd::int3 notNumber = EmbreeWorldCell(simd_make_float3(nan, 1.0f, nan), 0.5f);
    expect(notNumber.x == 0 && notNumber.y == 2 && notNumber.z == 0, "a NaN gives 0, as the old cast did on arm64");

    // Guiding and radiance-cache cells multiply by the inverse cell size.
    expect(EmbreeCellCoordinate(-3.0e38f * 10.0f) == -kLimit && EmbreeCellCoordinate(7.9f) == 7,
           "the coordinate helper clamps a product past the float range and keeps small values");

    // The neighbouring-cell test on the two extremes: 2^29 - (-2^29) = 2^30 fits in int.
    expect(!Neighbours(far, infinite) && !Neighbours(far, EmbreeWorldCell(simd_make_float3(-1.0e30f, 1.0e30f, 0.0f),
                                                                            0.5f)),
           "the neighbouring-cell test runs on clamped extremes without overflow");
    expect(Neighbours(EmbreeWorldCell(simd_make_float3(1.0e30f, 0.0f, 0.0f), 0.5f),
                      EmbreeWorldCell(simd_make_float3(3.0e30f, 0.0f, 0.0f), 0.5f)),
           "two far-out positions on one side share the clamped cell");

    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "OK" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
