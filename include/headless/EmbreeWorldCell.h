#pragma once

// Cell indices for the Embree backend: the world cells of ris_world and ris_regir (Metal's world_reuse_cell), the
// path-guiding cells and the radiance-cache cells. A cell coordinate is floor(position / cell size), cast to int.
// Past the int range that cast is undefined behaviour in C++, and a hit far from the origin (or a NaN) reaches it. So
// the cast goes through EmbreeFloorToInt (EmbreeFloatToInt.h): clamped to +-2^29, and a NaN gives 0. Inside that
// range the result is the same as an unclamped cast, so images do not change. 2^29 also keeps the difference of two
// coordinates inside the int range, for the neighbouring-cell test.

#include "headless/EmbreeFloatToInt.h"

#include <simd/simd.h>

#include <cstdint>

namespace PathTracer {

constexpr float kEmbreeCellCoordinateLimit = kEmbreeFloatToIntLimit;

inline int32_t EmbreeCellCoordinate(float scaled) {
    return EmbreeFloorToInt(scaled);
}

// cellSize must be positive (the callers apply Metal's 1e-4 minimum first).
inline simd::int3 EmbreeWorldCell(const simd::float3& position, float cellSize) {
    return simd_make_int3(EmbreeCellCoordinate(position.x / cellSize), EmbreeCellCoordinate(position.y / cellSize),
                          EmbreeCellCoordinate(position.z / cellSize));
}

}  // namespace PathTracer
