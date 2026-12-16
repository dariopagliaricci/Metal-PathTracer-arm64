inline float bsdf_cone_spread_increment(uint lobeType, float roughness, bool isDelta) {
    if (isDelta) {
        return 0.0f;
    }
    float clampedRoughness = clamp(roughness, 0.0f, 1.0f);
    if (lobeType == 0u) {  // diffuse
        return 0.55f;
    }
    if (lobeType == 1u) {  // glossy/specular microfacet
        return mix(0.03f, 0.45f, clampedRoughness);
    }
    return mix(0.10f, 0.60f, clampedRoughness);
}

inline bool sss_use_separable(const uint sssMode,
                              const MaterialData material) {
    if (sssMode == 0u) {
        return false;
    }
    return (sssMode != 2u) && (material.sssParams.y < 0.5f);
}

inline bool sss_use_random_walk(const uint sssMode,
                                const MaterialData material) {
    return (sssMode == 2u) && (material.sssParams.y >= 0.5f);
}

inline RayCone wavefront_ray_cone(thread const WavefrontRay& ray) {
    RayCone cone;
    cone.width = max(ray.cone.x, 0.0f);
    cone.spread = max(ray.cone.y, 0.0f);
    return cone;
}

inline void wavefront_store_ray_cone(thread WavefrontRay& ray,
                                     const RayCone cone) {
    ray.cone = float2(max(cone.width, 0.0f), max(cone.spread, 0.0f));
}

inline PrimaryRayDiff wavefront_primary_ray_diff(thread const WavefrontRay& ray) {
    PrimaryRayDiff diff;
    diff.dOdx = ray.rayDiffDOdx.xyz;
    diff.dOdy = ray.rayDiffDOdy.xyz;
    diff.dDdx = ray.rayDiffDDdx.xyz;
    diff.dDdy = ray.rayDiffDDdy.xyz;
    return diff;
}

// A ray re-queued past a counted alpha hole (rule P1) carries the hole's triangle in the free w lanes of its direction
// differentials, besides its origin triangle in excludeMeshIndex/excludePrimitiveIndex (O58). The indices are stored
// complemented, so the zero those lanes hold by default (WavefrontRay{}) reads as no hole. Only these two helpers
// read or write those lanes: wavefront_store_primary_ray_diff clears them through the first one, and the
// differential readers read .xyz only. The lanes are only copied, never used in arithmetic.
inline void wavefront_store_hole_exclusion(thread WavefrontRay& ray, uint holeMesh, uint holePrimitive) {
    ray.rayDiffDDdx.w = as_type<float>(~holeMesh);
    ray.rayDiffDDdy.w = as_type<float>(~holePrimitive);
}

inline void wavefront_hole_exclusion(thread const WavefrontRay& ray, thread uint& holeMesh, thread uint& holePrimitive) {
    holeMesh = ~as_type<uint>(ray.rayDiffDDdx.w);
    holePrimitive = ~as_type<uint>(ray.rayDiffDDdy.w);
}

inline void wavefront_store_primary_ray_diff(thread WavefrontRay& ray,
                                             const PrimaryRayDiff diff) {
    ray.rayDiffDOdx = float4(diff.dOdx, 0.0f);
    ray.rayDiffDOdy = float4(diff.dOdy, 0.0f);
    ray.rayDiffDDdx.xyz = diff.dDdx;
    ray.rayDiffDDdy.xyz = diff.dDdy;
    // No hole: the complement of kInvalidIndex is 0, the bits this function wrote into these lanes before O58.
    wavefront_store_hole_exclusion(ray, kInvalidIndex, kInvalidIndex);
}
