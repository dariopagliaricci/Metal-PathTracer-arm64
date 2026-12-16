// The source-features switch and the material-only source predicates (EP8). Metal includes this from
// core/constants.metal; the predicates that read PathtraceUniforms stay there.
#ifndef PT_SHARED_SOURCE_FEATURES_H
#define PT_SHARED_SOURCE_FEATURES_H

#include "portability.h"

#ifdef __METAL_VERSION__
#ifndef PT_SOURCE_FEATURES
#define PT_SOURCE_FEATURES 0
#endif
constant bool kSourceFeatures = PT_SOURCE_FEATURES != 0;
#endif
// C++: cpp_prelude.h defines kSourceFeatures as true; Embree has no separate legacy build of these paths.

PT_SHARED_BEGIN

inline float source_model(PT_IN(MaterialData) m) { return kSourceFeatures ? m.sourceParams.x : 0.0f; }
inline bool source_material_flag(PT_IN(MaterialData) m, const uint flag) {
    return kSourceFeatures && (m.materialFlags & flag) != 0u;
}
inline bool source_has_opacity(PT_IN(MaterialData) m) { return kSourceFeatures && m.textureControl.y != 0.0f; }
inline bool source_is_thin(PT_IN(MaterialData) m) {
    return source_model(m) == 3.0f && m.typeEta.w > 0.5f;
}

// O97: a PBR cutout (MaterialType::PbrMetallicRoughness, 7, with alpha mode MASK or BLEND in pbrExtras.w) that also
// has a source null: source opacity, or the thin source model. No backend handles its holes alike. The wavefront
// intersect loop leaves them to shade, where a hole uses a depth and is not counted; the megakernel and Embree pass
// them with no depth. Metal draws the opacity, thin and alpha numbers in that order, Embree draws opacity, alpha,
// then thin. No loader makes one today (only glTF sets an alpha mode, only .scene material lines set a source
// null), so the scene loader and Embree refuse such a material with an error instead of rendering it.
inline bool pbr_cutout_with_source_null(PT_IN(MaterialData) m) {
    return static_cast<uint>(m.typeEta.x) == 7u && m.pbrExtras.w > 0.5f &&
           (source_has_opacity(m) || source_is_thin(m));
}

PT_SHARED_END

#endif  // PT_SHARED_SOURCE_FEATURES_H
