#pragma once

// Float-to-int conversions for the Embree backend: texel, mip-level and tap counts in its texture lookups, and its
// cell indices (EmbreeWorldCell.h). In C++ a float-to-int cast past the int range, or of a NaN, is undefined
// behaviour, and a huge or NaN texture coordinate reaches these casts. So the value is clamped to +-2^29 before the
// cast. Inside that range the result equals the plain cast, so images do not change. 2^29 also leaves room for the
// +1 of a bilinear footprint and for the difference of two results, without int overflow. A NaN gives 0, the value
// the plain cast gave on arm64 (fcvtzs maps a NaN to 0), so a NaN coordinate reads the texel it read before.

#include <cmath>
#include <cstdint>

namespace PathTracer {

constexpr float kEmbreeFloatToIntLimit = 536870912.0f;  // 2^29, exact in float

// value truncated toward zero, as static_cast<int32_t> truncates.
inline int32_t EmbreeTruncToInt(float value) {
    if (std::isnan(value)) {
        return 0;
    }
    return static_cast<int32_t>(std::fmin(std::fmax(value, -kEmbreeFloatToIntLimit), kEmbreeFloatToIntLimit));
}

inline int32_t EmbreeFloorToInt(float value) {
    return EmbreeTruncToInt(std::floor(value));
}

inline int32_t EmbreeCeilToInt(float value) {
    return EmbreeTruncToInt(std::ceil(value));
}

}  // namespace PathTracer
