// lastDeltaUnpaired: the last delta scatter traced no specular connection along
// its direction, so the emitter hit or environment miss is the only estimator
// for that path and must take full weight.
inline bool use_visible_emitter_mis(uint depth,
                                    bool lastScatterWasDelta,
                                    bool lastDeltaUnpaired,
                                    constant PathtraceUniforms& uniforms) {
    if (depth == 0u) {
        return false;
    }
    if (!lastScatterWasDelta) {
        return true;
    }
    if (lastDeltaUnpaired) {
        return false;
    }
    return (uniforms.enableSpecularNee != 0u) ||
           ((ENABLE_MNEE_CAUSTICS != 0) && (PT_DEFAULT_OFF(uniforms.enableMnee) != 0u));
}


inline void set_face_normal(thread const Ray& ray,
                            const float3 outwardNormal,
                            thread HitRecord& rec) {
    if (dot(ray.direction, outwardNormal) < 0.0f) {
        rec.frontFace = 1u;
        rec.normal = outwardNormal;
    } else {
        rec.frontFace = 0u;
        rec.normal = -outwardNormal;
    }
    rec.shadingNormal = rec.normal;
}

inline float3 offset_ray_origin(thread const HitRecord& rec, const float3 direction) {
    float3 normal = rec.shadingNormal;
    if (!all(isfinite(normal)) || dot(normal, normal) <= 0.0f) {
        normal = rec.normal;
    }
    float sign = dot(direction, normal) >= 0.0f ? 1.0f : -1.0f;
    float distance = max(fabs(rec.t) * 1e-4f, kRayOriginEpsilon);
    float3 offset = normal * (sign * distance);
    float3 origin = rec.point + offset;
    // Small push along the outgoing direction helps avoid self-intersections at grazing angles.
    origin += direction * kRayOriginEpsilon * 0.5f;
    return origin;
}

// A small, coordinate-scaled geometric displacement for thin source interfaces.
// Four float ULPs near the point, with a 0.1 micrometer floor; independent of camera distance.
__attribute__((noinline)) float3 offset_interface_origin(thread const HitRecord& rec, const float3 direction) {
    const float3 n = rec.normal;
    const float side = dot(direction, n) >= 0.0f ? 1.0f : -1.0f;
    const float3 step = max(abs(rec.point) * (4.0f * 1.1920928955078125e-7f), float3(1.0e-7f));
    return rec.point + side * step * n + direction * 1.0e-7f;
}

inline bool interface_precision(const MaterialData material) {
    return source_material_flag(material, kMaterialFlagInterfacePrecision);
}

// Extend the interface policy to every explicitly tagged surface, including NEE.
inline float3 offset_spawn_origin(thread const HitRecord& rec, const float3 direction,
                                  const MaterialData material) {
    return interface_precision(material) ? offset_interface_origin(rec, direction)
                                         : offset_ray_origin(rec, direction);
}

// World-space distance a source-transport ray skips after leaving a surface.
// Default: one micrometre (precise spawning). Scenes whose reference renderer
// is Tungsten may set renderer sourceRayEpsilon=5e-4, its TraceableScene
// DefaultEpsilon, so geometry closer than that to a scatter, forward or shadow
// origin (e.g. the second face of a 0.2 mm thin skin, or a 1 mm mirror slab
// hugging a glass wall) is not intersected. The uniform is zero unless
// sourceTransport selected it, so every query below is unchanged by default.
inline float source_ray_epsilon(constant PathtraceUniforms& uniforms) {
    return (source_transport_enabled(uniforms) && uniforms.sourceRayEpsilon > 0.0f)
        ? uniforms.sourceRayEpsilon : kInterfaceMinT;
}

// True for the minimum distance of a precisely spawned ray (default or source epsilon): only the
// spawning triangle is excluded and t stays in the original ray frame.
inline bool is_interface_min_t(constant PathtraceUniforms& uniforms, const float tMin) {
    return kSourceFeatures && (tMin == kInterfaceMinT || tMin == source_ray_epsilon(uniforms));
}

inline float spawn_ray_min(const MaterialData material, const float legacyMin) {
    return interface_precision(material) ? kInterfaceMinT : legacyMin;
}

// Explicit source media are selected by outgoing geometric side. Unassigned
// interfaces inherit the current medium; relative dielectric IOR is independent.
inline bool interface_select_medium(const MaterialData material,
                                     thread const HitRecord& rec,
                                     const float3 outgoing,
                                     thread float3& sigma,
                                     thread uint& depth) {
    if (source_material_flag(material, kMaterialFlagExplicitInterior)) {
        const float3 outward = rec.frontFace != 0u ? rec.normal : -rec.normal;
        const bool inside = dot(outgoing, outward) < 0.0f;
        sigma = inside ? max(material.dielectricSigmaA.xyz, float3(0.0f)) : float3(0.0f);
        depth = inside ? 1u : 0u;
        return true;
    }
    return source_material_flag(material, kMaterialFlagMediumInherit);
}

// Source forward events retain the ray line/far cap. Advance by the source ray
// epsilon in world distance, with at least one positive float ULP.
inline float source_forward_min_t(thread const Ray& ray, float t, float epsilon) {
    const float scale = max(length(ray.direction),1.0e-20f);
    const float positive = max(t,0.0f);
    const float nextUlp = as_type<float>(as_type<uint>(positive)+1u);
    return max(t+epsilon/scale,nextUlp);
}

inline float3 offset_surface_point(const float3 point,
                                   const float3 normal,
                                   const float3 direction) {
    float3 n = (all(isfinite(normal)) && dot(normal, normal) > 0.0f)
                   ? normalize(normal)
                   : float3(0.0f, 1.0f, 0.0f);
    float sign = dot(direction, n) >= 0.0f ? 1.0f : -1.0f;
    float3 origin = point + n * (sign * kRayOriginEpsilon * 4.0f);
    origin += direction * kRayOriginEpsilon * 0.5f;
    return origin;
}

inline bool intersect_aabb(const float3 boundsMin,
                           const float3 boundsMax,
                           const float3 rayOrigin,
                           const float3 invDir,
                           float tMin,
                           float tMax,
                           thread float& entryOut) {
    float3 t0 = (boundsMin - rayOrigin) * invDir;
    float3 t1 = (boundsMax - rayOrigin) * invDir;
    float3 tNear = min(t0, t1);
    float3 tFar = max(t0, t1);
    float entry = max(max(tNear.x, tNear.y), max(tNear.z, tMin));
    float exit = min(min(tFar.x, tFar.y), min(tFar.z, tMax));
    entryOut = entry;
    return exit >= entry;
}

inline bool hit_sphere(const SphereData sphere,
                       uint sphereIndex,
                       thread const Ray& ray,
                       float tMin,
                       float tMax,
                       thread HitRecord& rec) {
    float3 center = sphere.centerRadius.xyz;
    float radius = sphere.centerRadius.w;

    float3 oc = ray.origin - center;
    float a = dot(ray.direction, ray.direction);
    float half_b = dot(oc, ray.direction);
    float c = dot(oc, oc) - radius * radius;

    float discriminant = half_b * half_b - a * c;
    if (discriminant < 0.0f) {
        return false;
    }

    float sqrtD = sqrt(discriminant);
    float root = (-half_b - sqrtD) / a;
    if (root < tMin || root > tMax) {
        root = (-half_b + sqrtD) / a;
        if (root < tMin || root > tMax) {
            return false;
        }
    }

    rec.t = root;
    rec.point = ray_at(ray, rec.t);
    float3 outwardNormal = (rec.point - center) / radius;
    rec.twoSided = 1u;
    rec.meshIndex = 0u;
    rec.barycentric = float2(0.0f, 0.0f);
    set_face_normal(ray, outwardNormal, rec);
    rec.materialIndex = sphere.materialIndex.x;
    rec.primitiveType = kPrimitiveTypeSphere;
    rec.primitiveIndex = sphereIndex;
    return true;
}

inline bool hit_rectangle(const RectData rect,
                          uint rectIndex,
                          thread const Ray& ray,
                          float tMin,
                          float tMax,
                          thread HitRecord& rec) {
    if (area_primitive_is_reference_point(rect)) {
        return false;
    }
    float3 normal = rect.normalAndPlane.xyz;
    float denom = dot(normal, ray.direction);
    if (fabs(denom) < 1e-6f) {
        return false;
    }

    float planeConstant = rect.normalAndPlane.w;
    float t = (planeConstant - dot(normal, ray.origin)) / denom;
    if (t < tMin || t > tMax) {
        return false;
    }

    float3 point = ray_at(ray, t);
    float3 relative = point - rect.corner.xyz;
    if (area_primitive_is_disk(rect)) {
        float u = dot(relative, rect.edgeU.xyz) * rect.edgeU.w;
        float v = dot(relative, rect.edgeV.xyz) * rect.edgeV.w;
        if ((u * u + v * v) > 1.0f) {
            return false;
        }
    } else {
        float u = dot(relative, rect.edgeU.xyz) * rect.edgeU.w;
        float v = dot(relative, rect.edgeV.xyz) * rect.edgeV.w;
        if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f) {
            return false;
        }
    }

    rec.t = t;
    rec.point = point;
    rec.twoSided = rect.materialTwoSided.y;
    rec.meshIndex = 0u;
    rec.barycentric = float2(0.0f, 0.0f);
    set_face_normal(ray, normal, rec);
    rec.materialIndex = rect.materialTwoSided.x;
    rec.primitiveType = kPrimitiveTypeRectangle;
    rec.primitiveIndex = rectIndex;
    return true;
}


inline float3 sky_color(const float3 direction) {
    float3 unit = normalize(direction);
    float t = 0.5f * (unit.y + 1.0f);
    return mix(float3(1.0f, 1.0f, 1.0f), float3(0.5f, 0.7f, 1.0f), t);
}

inline float visor_override_mask(const float3 baseColor,
                                 const float metallic,
                                 const float roughness) {
    float luminance = dot(baseColor, float3(0.2126f, 0.7152f, 0.0722f));
    float dark = 1.0f - smoothstep(0.12f, 0.30f, luminance);
    float nonMetal = 1.0f - smoothstep(0.15f, 0.40f, metallic);
    float smooth = 1.0f - smoothstep(0.12f, 0.30f, roughness);
    return clamp(dark * nonMetal * smooth, 0.0f, 1.0f);
}

inline float visor_override_blend(const float3 baseColor,
                                  const float metallic,
                                  const float roughness,
                                  const uint materialIndex,
                                  constant PathtraceUniforms& uniforms) {
    if (uniforms.debugEnableVisorOverride == 0u) {
        return 0.0f;
    }
    const int selectedMaterial = uniforms.debugVisorOverrideMaterialId;
    if (selectedMaterial >= 0) {
        return (materialIndex == static_cast<uint>(selectedMaterial)) ? 1.0f : 0.0f;
    }
    return visor_override_mask(baseColor, metallic, roughness);
}

inline float3 environment_color(texture2d<float, access::sample> environmentTexture,
                                const float3 direction,
                                float rotation,
                                float intensity,
                                constant PathtraceUniforms& uniforms) {
    if (environmentTexture.get_width() == 0 || environmentTexture.get_height() == 0 ||
        !isfinite(intensity) || intensity <= 0.0f) {
        return float3(0.0f);
    }
    float3 unit = safe_normalize(direction);
    if (!all(isfinite(unit)) || dot(unit, unit) <= 0.0f) {
        return float3(0.0f);
    }
    float cosTheta = cos(rotation);
    float sinTheta = sin(rotation);
    float3 rotated = float3(unit.x * cosTheta - unit.z * sinTheta,
                            unit.y,
                            unit.x * sinTheta + unit.z * cosTheta);
    float u = (atan2(rotated.z, rotated.x) + kPi) / (2.0f * kPi);
    float v = 0.5f - asin(clamp(rotated.y, -1.0f, 1.0f)) / kPi;
    if (!isfinite(u) || !isfinite(v)) {
        return float3(0.0f);
    }
    u = clamp(u, 0.0f, 0.99999994f);
    v = clamp(v, 0.0f, 0.99999994f);
    sampler s = (uniforms.debugEnvNearest != 0u) ? environmentSamplerNearest : environmentSampler;
    float3 color = environmentTexture.sample(s, float2(u, v)).xyz * intensity;
    if (!all(isfinite(color))) {
        return float3(0.0f);
    }
    return all(isfinite(color)) ? color : float3(0.0f);
}

inline float3 environment_color_lod(texture2d<float, access::sample> environmentTexture,
                                    const float3 direction,
                                    float rotation,
                                    float intensity,
                                    float lod,
                                    constant PathtraceUniforms& uniforms) {
    if (environmentTexture.get_width() == 0 || environmentTexture.get_height() == 0 ||
        !isfinite(intensity) || intensity <= 0.0f || !isfinite(lod)) {
        return float3(0.0f);
    }
    float3 unit = safe_normalize(direction);
    if (!all(isfinite(unit)) || dot(unit, unit) <= 0.0f) {
        return float3(0.0f);
    }
    float cosTheta = cos(rotation);
    float sinTheta = sin(rotation);
    float3 rotated = float3(unit.x * cosTheta - unit.z * sinTheta,
                            unit.y,
                            unit.x * sinTheta + unit.z * cosTheta);
    float u = (atan2(rotated.z, rotated.x) + kPi) / (2.0f * kPi);
    float v = 0.5f - asin(clamp(rotated.y, -1.0f, 1.0f)) / kPi;
    if (!isfinite(u) || !isfinite(v)) {
        return float3(0.0f);
    }
    u = clamp(u, 0.0f, 0.99999994f);
    v = clamp(v, 0.0f, 0.99999994f);
    sampler s = (uniforms.debugEnvNearest != 0u) ? environmentSamplerNearest : environmentSampler;
    float3 color = environmentTexture.sample(s,
                                             float2(u, v),
                                             level(lod)).xyz * intensity;
    if (!all(isfinite(color))) {
        return float3(0.0f);
    }
    return all(isfinite(color)) ? color : float3(0.0f);
}

inline bool environment_mip_override(constant PathtraceUniforms& uniforms,
                                     texture2d<float, access::sample> environmentTexture,
                                     thread float& outLod) {
    if (uniforms.debugEnvMipOverride < 0.0f) {
        return false;
    }
    uint mipCount = environmentTexture.get_num_mip_levels();
    if (mipCount <= 1u) {
        return false;
    }
    float maxMip = float(mipCount - 1u);
    outLod = clamp(uniforms.debugEnvMipOverride, 0.0f, maxMip);
    return true;
}

struct EnvironmentSample {
    float3 direction;
    float3 radiance;
    float pdf;
};

inline bool environment_sampling_available(constant PathtraceUniforms& uniforms,
                         device const EnvironmentAliasEntry* conditionalAlias,
                         device const EnvironmentAliasEntry* marginalAlias,
                         device const float* pdfTable) {
    return uniforms.environmentHasDistribution != 0u &&
           uniforms.environmentAliasCount > 0u &&
           uniforms.environmentMapWidth > 0u &&
           uniforms.environmentMapHeight > 0u &&
        conditionalAlias != nullptr &&
        marginalAlias != nullptr &&
           pdfTable != nullptr;
}

inline float environment_pdf(constant PathtraceUniforms& uniforms,
                             device const float* pdfTable,
                             const float3 direction) {
    if (uniforms.environmentHasDistribution == 0u ||
        uniforms.environmentAliasCount == 0u ||
        uniforms.environmentMapWidth == 0u ||
        uniforms.environmentMapHeight == 0u ||
        pdfTable == nullptr) {
        return 0.0f;
    }

    float3 unit = normalize(direction);
    float cosTheta = cos(uniforms.environmentRotation);
    float sinTheta = sin(uniforms.environmentRotation);
    float3 rotated = float3(unit.x * cosTheta - unit.z * sinTheta,
                            unit.y,
                            unit.x * sinTheta + unit.z * cosTheta);
    float u = (atan2(rotated.z, rotated.x) + kPi) / (2.0f * kPi);
    float v = 0.5f - asin(clamp(rotated.y, -1.0f, 1.0f)) / kPi;

    uint width = max(uniforms.environmentMapWidth, 1u);
    uint height = max(uniforms.environmentMapHeight, 1u);

    u = clamp(u, 0.0f, 0.99999994f);
    v = clamp(v, 0.0f, 0.99999994f);

    uint x = min(uint(u * float(width)), width - 1u);
    uint y = min(uint(v * float(height)), height - 1u);
    uint index = min(y * width + x, uniforms.environmentAliasCount - 1u);
    float value = pdfTable[index];
    if (!isfinite(value) || value <= 0.0f) {
        return 0.0f;
    }
    return value;
}

inline bool sample_environment(constant PathtraceUniforms& uniforms,
                               texture2d<float, access::sample> environmentTexture,
                               device const EnvironmentAliasEntry* conditionalAlias,
                               device const EnvironmentAliasEntry* marginalAlias,
                               device const float* pdfTable,
                               thread uint& state,
                               thread EnvironmentSample& outSample) {
    outSample.direction = float3(0.0f);
    outSample.radiance = float3(0.0f);
    outSample.pdf = 0.0f;

    if (!environment_sampling_available(uniforms, conditionalAlias, marginalAlias, pdfTable) ||
        environmentTexture.get_width() == 0 ||
        environmentTexture.get_height() == 0) {
        return false;
    }

    uint width = max(uniforms.environmentMapWidth, 1u);
    uint height = max(uniforms.environmentMapHeight, 1u);

    float uMarginal = rand_uniform(state);
    float uConditional = rand_uniform(state);
    float uJitter = rand_uniform(state);

    float rowChoice = uMarginal * float(height);
    float rowFloor = floor(rowChoice);
    uint row = min(uint(rowFloor), height - 1u);
    float rowFraction = rowChoice - rowFloor;
    const device EnvironmentAliasEntry& rowEntry = marginalAlias[row];
    if (rowFraction >= rowEntry.threshold) {
        row = min(rowEntry.alias, height - 1u);
    }

    float colChoice = uConditional * float(width);
    float colFloor = floor(colChoice);
    uint col = min(uint(colFloor), width - 1u);
    uint aliasIndexBase = min(row * width + col, uniforms.environmentAliasCount - 1u);
    float colFraction = colChoice - colFloor;
    const device EnvironmentAliasEntry& conditionalEntry = conditionalAlias[aliasIndexBase];
    // Remap the alias branch's interval to a uniform offset inside its texel.
    // Reusing raw uConditional couples the offset to the chosen column.
    float jitterX = colFraction / max(conditionalEntry.threshold, 1.0e-7f);
    if (colFraction >= conditionalEntry.threshold) {
        jitterX = (colFraction - conditionalEntry.threshold) /
                  max(1.0f - conditionalEntry.threshold, 1.0e-7f);
        col = min(conditionalEntry.alias, width - 1u);
        aliasIndexBase = min(row * width + col, uniforms.environmentAliasCount - 1u);
    }

    float fx = (float(col) + clamp(jitterX, 0.0f, 0.99999994f)) / float(width);
    float fy = (float(row) + clamp(uJitter, 0.0f, 0.99999994f)) / float(height);

    float theta = fy * kPi;
    // Inverse of the lookup/PDF longitude u=(atan2(z,x)+pi)/(2*pi).
    float phi = (fx - 0.5f) * (2.0f * kPi);
    float sinTheta = sin(theta);
    float cosTheta = cos(theta);
    float3 mapDir = float3(sinTheta * cos(phi), cosTheta, sinTheta * sin(phi));

    float cosRot = cos(uniforms.environmentRotation);
    float sinRot = sin(uniforms.environmentRotation);
    float3 worldDir = float3(mapDir.x * cosRot + mapDir.z * sinRot,
                             mapDir.y,
                             -mapDir.x * sinRot + mapDir.z * cosRot);

    float pdf = pdfTable[aliasIndexBase];
    if (!isfinite(pdf) || pdf <= 0.0f) {
        return false;
    }

    float3 radiance = environment_color(environmentTexture,
                                        worldDir,
                                        uniforms.environmentRotation,
                                        uniforms.environmentIntensity,
                                        uniforms);
    if (!all(isfinite(radiance))) {
        return false;
    }

    outSample.direction = worldDir;
    outSample.radiance = max(radiance, float3(0.0f));
    outSample.pdf = pdf;
    return true;
}

struct TraversalCounters {
    uint nodeVisits;
    uint leafPrimTests;
    uint internalVisits;
    uint internalBothVisited;
};

inline void reset_counters(thread TraversalCounters& counters) {
    counters.nodeVisits = 0u;
    counters.leafPrimTests = 0u;
    counters.internalVisits = 0u;
    counters.internalBothVisited = 0u;
}

inline bool hit_triangle(constant PathtraceUniforms& uniforms,
                         const TriangleData tri,
                         uint triangleIndex,
                         thread const Ray& ray,
                         float tMin,
                         float tMax,
                         thread HitRecord& rec) {
    float3 v0 = tri.v0.xyz;
    float3 v1 = tri.v1.xyz;
    float3 v2 = tri.v2.xyz;

    float3 edge1 = v1 - v0;
    float3 edge2 = v2 - v0;
    float3 pVec = cross(ray.direction, edge2);
    float det = dot(edge1, pVec);
    // Reject parallel rays and degenerate triangles only. det = |direction| * 2 * area * cos(angle to the normal),
    // so the threshold is on the cosine: an absolute 1e-8 dropped every small triangle of a mesh whose instance
    // is scaled up, because the object-space direction is then short (the Stanford dragon at scale 30 lost 82%
    // of the rays that start inside it). For a unit direction and a unit-area triangle the two tests agree.
    float3 areaNormal = cross(edge1, edge2);
    float detScaleSq = dot(areaNormal, areaNormal) * dot(ray.direction, ray.direction);
    if (!(det * det > 1e-16f * detScaleSq)) {
        return false;
    }

    float invDet = 1.0f / det;
    float3 tVec = ray.origin - v0;
    float u = dot(tVec, pVec) * invDet;
    if (u < 0.0f || u > 1.0f) {
        return false;
    }

    float3 qVec = cross(tVec, edge1);
    float v = dot(ray.direction, qVec) * invDet;
    if (v < 0.0f || (u + v) > 1.0f) {
        return false;
    }

    float t = dot(edge2, qVec) * invDet;
    if (t < tMin || t > tMax) {
        return false;
    }

    float3 outwardNormal = areaNormal;
    if (!all(isfinite(outwardNormal))) {
        return false;
    }
    outwardNormal = normalize(outwardNormal);
    if (!all(isfinite(outwardNormal))) {
        return false;
    }

    rec.t = t;
    rec.point = ray_at(ray, t);
    rec.twoSided = 0u;
    rec.meshIndex = tri.metadata.y;
    rec.barycentric = float2(u, v);
    set_face_normal(ray, outwardNormal, rec);

    uint materialIndex = tri.metadata.x;
    if (uniforms.materialCount > 0u) {
        materialIndex = min(materialIndex, uniforms.materialCount - 1u);
    } else {
        materialIndex = 0u;
    }

    rec.materialIndex = materialIndex;
    rec.primitiveType = kPrimitiveTypeTriangle;
    rec.primitiveIndex = triangleIndex;
    return true;
}

inline bool brute_force_hit_triangles(constant PathtraceUniforms& uniforms,
                                      device const TriangleData* triangles,
                                      thread const Ray& ray,
                                      float tMin,
                                      thread float& closest,
                                      thread HitRecord& rec,
                                      thread uint& leafPrimTests,
                                      bool anyHitOnly) {
    if (!triangles || uniforms.triangleCount == 0u) {
        return false;
    }

    HitRecord tempRec;
    bool hitAnything = false;

    for (uint i = 0; i < uniforms.triangleCount; ++i) {
        leafPrimTests += 1u;
        if (hit_triangle(uniforms, triangles[i], i, ray, tMin, closest, tempRec)) {
            closest = tempRec.t;
            rec = tempRec;
            hitAnything = true;
            if (anyHitOnly) {
                return true;
            }
        }
    }

    return hitAnything;
}

inline bool brute_force_hit_spheres(constant PathtraceUniforms& uniforms,
                                    device const SphereData* spheres,
                                    thread const Ray& ray,
                                    float tMin,
                                    float tMax,
                                    thread HitRecord& rec,
                                    thread TraversalCounters& counters) {
    if (!spheres || uniforms.sphereCount == 0) {
        return false;
    }
    HitRecord tempRec;
    bool hitAnything = false;
    float closestSoFar = tMax;

    for (uint i = 0; i < uniforms.sphereCount; ++i) {
        counters.leafPrimTests += 1u;
        if (hit_sphere(spheres[i], i, ray, tMin, closestSoFar, tempRec)) {
            hitAnything = true;
            closestSoFar = tempRec.t;
            rec = tempRec;
        }
    }

    return hitAnything;
}

inline bool brute_force_hit_rectangles(constant PathtraceUniforms& uniforms,
                                       device const RectData* rectangles,
                                       thread const Ray& ray,
                                       float tMin,
                                       thread float& closest,
                                       thread HitRecord& rec) {
    if (!rectangles || uniforms.rectangleCount == 0) {
        return false;
    }

    HitRecord tempRec;
    bool hitAnything = false;

    for (uint i = 0; i < uniforms.rectangleCount; ++i) {
        if (hit_rectangle(rectangles[i], i, ray, tMin, closest, tempRec)) {
            closest = tempRec.t;
            rec = tempRec;
            hitAnything = true;
        }
    }

    return hitAnything;
}

inline bool traverse_bvh(device const BvhNode* nodes,
                         device const SphereData* spheres,
                         device const uint* primitiveIndices,
                         constant PathtraceUniforms& uniforms,
                         thread const Ray& ray,
                         float tMin,
                         bool anyHitOnly,
                         thread float& closest,
                         thread HitRecord& rec,
                         thread TraversalCounters& counters,
                         thread bool& earlyExit) {
    if (!nodes || !primitiveIndices || !spheres || uniforms.primitiveCount == 0) {
        return false;
    }

    float3 invDir = 1.0f / ray.direction;

    uint stack[kBvhTraversalStackSize];
    uint stackSize = 0;
    stack[stackSize++] = 0;

    bool hitAnything = false;

    while (stackSize > 0) {
        uint nodeIndex = stack[--stackSize];
        counters.nodeVisits += 1u;
        const device BvhNode& node = nodes[nodeIndex];
        float3 boundsMin = node.boundsMin.xyz;
        float3 boundsMax = node.boundsMax.xyz;
        float nodeEntry = 0.0f;

        if (!intersect_aabb(boundsMin, boundsMax, ray.origin, invDir, tMin, closest, nodeEntry)) {
            continue;
        }

        if (node.primitiveCount > 0) {
            for (uint i = 0; i < node.primitiveCount; ++i) {
                uint primIndex = primitiveIndices[node.primitiveOffset + i];
                if (primIndex >= uniforms.sphereCount) {
                    continue;
                }
                HitRecord tempRec;
                counters.leafPrimTests += 1u;
                if (hit_sphere(spheres[primIndex], primIndex, ray, tMin, closest, tempRec)) {
                    closest = tempRec.t;
                    rec = tempRec;
                    hitAnything = true;
                    if (anyHitOnly) {
                        earlyExit = true;
                        stackSize = 0;
                        break;
                    }
                }
            }
        } else {
            counters.internalVisits += 1u;

            float leftEntry = 0.0f;
            float rightEntry = 0.0f;
            bool leftHit = false;
            bool rightHit = false;

            if (node.leftChild != kInvalidIndex) {
                const device BvhNode& leftNode = nodes[node.leftChild];
                leftHit = intersect_aabb(leftNode.boundsMin.xyz,
                                          leftNode.boundsMax.xyz,
                                          ray.origin,
                                          invDir,
                                          tMin,
                                          closest,
                                          leftEntry);
            }
            if (node.rightChild != kInvalidIndex) {
                const device BvhNode& rightNode = nodes[node.rightChild];
                rightHit = intersect_aabb(rightNode.boundsMin.xyz,
                                           rightNode.boundsMax.xyz,
                                           ray.origin,
                                           invDir,
                                           tMin,
                                           closest,
                                           rightEntry);
            }

            if (leftHit && rightHit) {
                counters.internalBothVisited += 1u;
            }

            if (!leftHit && !rightHit) {
                continue;
            }

            if (leftHit && rightHit) {
                uint nearChild = node.leftChild;
                uint farChild = node.rightChild;
                if (rightEntry < leftEntry) {
                    nearChild = node.rightChild;
                    farChild = node.leftChild;
                }
                if (farChild != kInvalidIndex && stackSize < kBvhTraversalStackSize) {
                    stack[stackSize++] = farChild;
                }
                if (nearChild != kInvalidIndex && stackSize < kBvhTraversalStackSize) {
                    stack[stackSize++] = nearChild;
                }
            } else if (leftHit) {
                if (node.leftChild != kInvalidIndex && stackSize < kBvhTraversalStackSize) {
                    stack[stackSize++] = node.leftChild;
                }
            } else if (rightHit) {
                if (node.rightChild != kInvalidIndex && stackSize < kBvhTraversalStackSize) {
                    stack[stackSize++] = node.rightChild;
                }
            }
        }
    }

    return hitAnything;
}

inline bool traverse_bvh_triangles(device const BvhNode* nodes,
                                   device const TriangleData* triangles,
                                   device const uint* primitiveIndices,
                                   constant PathtraceUniforms& uniforms,
                                   thread const Ray& ray,
                                   float tMin,
                                   bool anyHitOnly,
                                   thread float& closest,
                                   thread HitRecord& rec,
                                   thread TraversalCounters& counters,
                                   thread bool& earlyExit) {
    if (!nodes || !primitiveIndices || !triangles || uniforms.primitiveCount == 0) {
        return false;
    }

    float3 invDir = 1.0f / ray.direction;

    uint stack[kBvhTraversalStackSize];
    uint stackSize = 0;
    stack[stackSize++] = 0;

    bool hitAnything = false;

    while (stackSize > 0) {
        uint nodeIndex = stack[--stackSize];
        counters.nodeVisits += 1u;
        const device BvhNode& node = nodes[nodeIndex];
        float3 boundsMin = node.boundsMin.xyz;
        float3 boundsMax = node.boundsMax.xyz;
        float nodeEntry = 0.0f;

        if (!intersect_aabb(boundsMin, boundsMax, ray.origin, invDir, tMin, closest, nodeEntry)) {
            continue;
        }

        if (node.primitiveCount > 0) {
            for (uint i = 0; i < node.primitiveCount; ++i) {
                uint primIndex = primitiveIndices[node.primitiveOffset + i];
                if (primIndex >= uniforms.triangleCount) {
                    continue;
                }
                HitRecord tempRec;
                counters.leafPrimTests += 1u;
                if (hit_triangle(uniforms, triangles[primIndex], primIndex, ray, tMin, closest, tempRec)) {
                    closest = tempRec.t;
                    rec = tempRec;
                    hitAnything = true;
                    if (anyHitOnly) {
                        earlyExit = true;
                        stackSize = 0;
                        break;
                    }
                }
            }
        } else {
            counters.internalVisits += 1u;

            float leftEntry = 0.0f;
            float rightEntry = 0.0f;
            bool leftHit = false;
            bool rightHit = false;

            if (node.leftChild != kInvalidIndex) {
                const device BvhNode& leftNode = nodes[node.leftChild];
                leftHit = intersect_aabb(leftNode.boundsMin.xyz,
                                          leftNode.boundsMax.xyz,
                                          ray.origin,
                                          invDir,
                                          tMin,
                                          closest,
                                          leftEntry);
            }
            if (node.rightChild != kInvalidIndex) {
                const device BvhNode& rightNode = nodes[node.rightChild];
                rightHit = intersect_aabb(rightNode.boundsMin.xyz,
                                           rightNode.boundsMax.xyz,
                                           ray.origin,
                                           invDir,
                                           tMin,
                                           closest,
                                           rightEntry);
            }

            if (leftHit && rightHit) {
                counters.internalBothVisited += 1u;
            }

            if (!leftHit && !rightHit) {
                continue;
            }

            if (leftHit && rightHit) {
                uint nearChild = node.leftChild;
                uint farChild = node.rightChild;
                if (rightEntry < leftEntry) {
                    nearChild = node.rightChild;
                    farChild = node.leftChild;
                }
                if (farChild != kInvalidIndex && stackSize < kBvhTraversalStackSize) {
                    stack[stackSize++] = farChild;
                }
                if (nearChild != kInvalidIndex && stackSize < kBvhTraversalStackSize) {
                    stack[stackSize++] = nearChild;
                }
            } else if (leftHit) {
                if (node.leftChild != kInvalidIndex && stackSize < kBvhTraversalStackSize) {
                    stack[stackSize++] = node.leftChild;
                }
            } else if (rightHit) {
                if (node.rightChild != kInvalidIndex && stackSize < kBvhTraversalStackSize) {
                    stack[stackSize++] = node.rightChild;
                }
            }
        }
    }

    return hitAnything;
}

inline bool traverse_bvh_triangles_segment(device const BvhNode* nodes,
                                           uint nodeRootOffset,
                                           device const TriangleData* triangles,
                                           device const uint* primitiveIndices,
                                           uint primIndexOffset,
                                           constant PathtraceUniforms& uniforms,
                                           const device SoftwareInstanceInfo& instance,
                                           uint triangleBaseOffset,
                                           thread const Ray& worldRay,
                                           float tMin,
                                           bool anyHitOnly,
                                           thread float& closestWorld,
                                           thread HitRecord& worldRec,
                                           thread TraversalCounters& counters,
                                           thread bool& earlyExit) {
    if (!nodes || !primitiveIndices || !triangles) {
        return false;
    }

    float4x4 worldToLocal4 = instance.worldToLocal;
    float4x4 localToWorld4 = instance.localToWorld;

    Ray localRay;
    localRay.origin = (worldToLocal4 * float4(worldRay.origin, 1.0f)).xyz;
    localRay.direction = (worldToLocal4 * float4(worldRay.direction, 0.0f)).xyz;

    float dirLenSqLocal = dot(localRay.direction, localRay.direction);
    if (!(dirLenSqLocal > 0.0f)) {
        return false;
    }

    float3 invDirLocal = 1.0f / localRay.direction;
    float denomWorld = dot(worldRay.direction, worldRay.direction);
    if (!(denomWorld > 0.0f)) {
        denomWorld = 1.0f;
    }

    float3x3 worldToLocal3 = float3x3(worldToLocal4[0].xyz,
                                      worldToLocal4[1].xyz,
                                      worldToLocal4[2].xyz);
    float3x3 normalMatrix = transpose(worldToLocal3);
    // A hit is faced by the world-space winding of its triangle, as on the hardware path, which takes
    // cross(worldV1 - worldV0, worldV2 - worldV0). The normal matrix keeps the normal's line, but under a
    // mirroring instance transform (negative determinant) it points to the other side of that winding: a
    // one-sided emitter or BSDF on a mirrored instance was then seen from behind.
    const float windingSign = (determinant(worldToLocal3) < 0.0f) ? -1.0f : 1.0f;

    auto toLocalPoint = [&](float3 worldPoint) -> float3 {
        return (worldToLocal4 * float4(worldPoint, 1.0f)).xyz;
    };
    auto toWorldPoint = [&](float3 localPoint) -> float3 {
        return (localToWorld4 * float4(localPoint, 1.0f)).xyz;
    };
    auto worldParamToLocal = [&](float worldT) -> float {
        if (!isfinite(worldT)) {
            return INFINITY;
        }
        float3 worldPoint = worldRay.origin + worldRay.direction * worldT;
        float3 localPoint = toLocalPoint(worldPoint);
        return dot(localPoint - localRay.origin, localRay.direction) / dirLenSqLocal;
    };

    float localTMin = max(worldParamToLocal(tMin), 0.0f);
    float localClosest = worldParamToLocal(closestWorld);
    if (!isfinite(localClosest)) {
        localClosest = INFINITY;
    }

    uint stack[kBvhTraversalStackSize];
    uint stackSize = 0;
    stack[stackSize++] = nodeRootOffset;

    bool hitAnything = false;
    while (stackSize > 0) {
        uint nodeIndex = stack[--stackSize];
        counters.nodeVisits += 1u;
        const device BvhNode& node = nodes[nodeIndex];
        float nodeEntry = 0.0f;
        if (!intersect_aabb(node.boundsMin.xyz,
                            node.boundsMax.xyz,
                            localRay.origin,
                            invDirLocal,
                            localTMin,
                            localClosest,
                            nodeEntry)) {
            continue;
        }
        if (node.primitiveCount > 0) {
            for (uint i = 0; i < node.primitiveCount; ++i) {
                uint primLocal = primitiveIndices[primIndexOffset + node.primitiveOffset + i];
                uint triIndex = triangleBaseOffset + primLocal;
                if (triIndex >= uniforms.triangleCount) {
                    continue;
                }
                const TriangleData tri = triangles[triIndex];
                HitRecord localRec;
                counters.leafPrimTests += 1u;
                if (!hit_triangle(uniforms,
                                  tri,
                                  triIndex,
                                  localRay,
                                  localTMin,
                                  localClosest,
                                  localRec)) {
                    continue;
                }

                float3 worldPoint = toWorldPoint(localRec.point);
                float3 localGeom = cross(tri.v1.xyz - tri.v0.xyz, tri.v2.xyz - tri.v0.xyz);
                float3 worldNormal = (all(isfinite(localGeom)) && dot(localGeom, localGeom) > 0.0f)
                    ? (normalMatrix * localGeom) * windingSign
                    : (normalMatrix * localRec.normal) * windingSign;
                if (!all(isfinite(worldPoint)) ||
                    !all(isfinite(worldNormal)) ||
                    dot(worldNormal, worldNormal) <= 0.0f) {
                    continue;
                }
                worldNormal = normalize(worldNormal);

                float worldT = dot(worldPoint - worldRay.origin, worldRay.direction) / denomWorld;
                if (!(worldT > tMin) || !(worldT < closestWorld)) {
                    continue;
                }

                HitRecord worldCandidate = localRec;
                worldCandidate.point = worldPoint;
                worldCandidate.t = worldT;
                set_face_normal(worldRay, worldNormal, worldCandidate);

                closestWorld = worldT;
                float localProjection = worldParamToLocal(worldT);
                if (isfinite(localProjection)) {
                    localClosest = max(localProjection, localTMin);
                }
                worldRec = worldCandidate;
                hitAnything = true;
                if (anyHitOnly) {
                    earlyExit = true;
                    stackSize = 0;
                    break;
                }
            }
        } else {
            counters.internalVisits += 1u;
            float leftEntry = 0.0f;
            float rightEntry = 0.0f;
            bool leftHit = false;
            bool rightHit = false;
            if (node.leftChild != kInvalidIndex) {
                const device BvhNode& leftNode = nodes[node.leftChild];
                leftHit = intersect_aabb(leftNode.boundsMin.xyz,
                                         leftNode.boundsMax.xyz,
                                         localRay.origin,
                                         invDirLocal,
                                         localTMin,
                                         localClosest,
                                         leftEntry);
            }
            if (node.rightChild != kInvalidIndex) {
                const device BvhNode& rightNode = nodes[node.rightChild];
                rightHit = intersect_aabb(rightNode.boundsMin.xyz,
                                          rightNode.boundsMax.xyz,
                                          localRay.origin,
                                          invDirLocal,
                                          localTMin,
                                          localClosest,
                                          rightEntry);
            }
            if (leftHit && rightHit) {
                counters.internalBothVisited += 1u;
            }
            if (!leftHit && !rightHit) {
                continue;
            }
            if (leftHit && rightHit) {
                uint nearChild = node.leftChild;
                uint farChild = node.rightChild;
                if (rightEntry < leftEntry) {
                    nearChild = node.rightChild;
                    farChild = node.leftChild;
                }
                if (farChild != kInvalidIndex && stackSize < kBvhTraversalStackSize) {
                    stack[stackSize++] = farChild;
                }
                if (nearChild != kInvalidIndex && stackSize < kBvhTraversalStackSize) {
                    stack[stackSize++] = nearChild;
                }
            } else if (leftHit) {
                if (node.leftChild != kInvalidIndex && stackSize < kBvhTraversalStackSize) {
                    stack[stackSize++] = node.leftChild;
                }
            } else if (rightHit) {
                if (node.rightChild != kInvalidIndex && stackSize < kBvhTraversalStackSize) {
                    stack[stackSize++] = node.rightChild;
                }
            }
        }
    }
    return hitAnything;
}

inline bool trace_scene_tlas_triangles(constant PathtraceUniforms& uniforms,
                                       device const BvhNode* tlasNodes,
                                       device const uint* tlasPrimIndices,
                                       device const SoftwareInstanceInfo* instanceInfos,
                                       device const BvhNode* blasNodes,
                                       device const uint* blasPrimIndices,
                                       device const TriangleData* triangles,
                                       device PathtraceStats* stats,
                                       thread const Ray& ray,
                                       float tMin,
                                       float tMax,
                                       bool anyHitOnly,
                                       thread SoftwareShadowTraceAudit* shadowAudit,
                                       thread HitRecord& rec,
                                       thread bool* shadowEarlyExitOut = nullptr) {
    if (shadowAudit != nullptr) {
        shadowAudit->consulted = true;
        shadowAudit->softwareBvhType = uniforms.softwareBvhType;
        shadowAudit->hasTlas = (tlasNodes != nullptr) && (tlasPrimIndices != nullptr);
        shadowAudit->hasBlas = (blasNodes != nullptr) && (blasPrimIndices != nullptr);
        shadowAudit->hasInstanceInfo = (instanceInfos != nullptr);
    }
    if (!tlasNodes || !tlasPrimIndices || !instanceInfos || !blasNodes || !blasPrimIndices || !triangles) {
        return false;
    }
    float closest = tMax;
    bool hitAnything = false;
    TraversalCounters counters; reset_counters(counters);
    bool earlyExit = false;

    // Traverse TLAS similarly to BVH over instance AABBs
    float3 invDir = 1.0f / ray.direction;
    uint stack[kBvhTraversalStackSize]; uint stackSize = 0; stack[stackSize++] = 0;
    while (stackSize > 0) {
        uint nodeIndex = stack[--stackSize];
        counters.nodeVisits += 1u;
        const device BvhNode& node = tlasNodes[nodeIndex];
        float nodeEntry = 0.0f;
        if (!intersect_aabb(node.boundsMin.xyz, node.boundsMax.xyz, ray.origin, invDir, tMin, closest, nodeEntry)) {
            continue;
        }
        if (node.primitiveCount > 0) {
            for (uint i = 0; i < node.primitiveCount; ++i) {
                uint instanceId = tlasPrimIndices[node.primitiveOffset + i];
                const device SoftwareInstanceInfo& info = instanceInfos[instanceId];
                HitRecord tempRec = rec;
                float closestCopy = closest;
                if (traverse_bvh_triangles_segment(blasNodes,
                                                   info.blasRootNodeOffset,
                                                   triangles,
                                                   blasPrimIndices,
                                                   info.blasPrimIndexOffset,
                                                   uniforms,
                                                   info,
                                                   info.triangleBaseOffset,
                                                   ray,
                                                   tMin,
                                                   anyHitOnly,
                                                   closestCopy,
                                                   tempRec,
                                                   counters,
                                                   earlyExit)) {
                    closest = closestCopy;
                    rec = tempRec;
                    if (shadowAudit != nullptr) {
                        shadowAudit->hit = true;
                        shadowAudit->instanceIndex = instanceId;
                        shadowAudit->meshIndex = tempRec.meshIndex;
                        shadowAudit->materialIndex = tempRec.materialIndex;
                        shadowAudit->primitiveIndex = tempRec.primitiveIndex;
                        shadowAudit->primitiveType = tempRec.primitiveType;
                        shadowAudit->frontFace = (tempRec.frontFace != 0u);
                        shadowAudit->distance = tempRec.t;
                        shadowAudit->hitPosition = tempRec.point;
                        shadowAudit->blasRootNodeOffset = info.blasRootNodeOffset;
                        shadowAudit->blasPrimIndexOffset = info.blasPrimIndexOffset;
                        shadowAudit->triangleBaseOffset = info.triangleBaseOffset;
                    }
                    hitAnything = true;
                    if (anyHitOnly) { earlyExit = true; stackSize = 0; break; }
                }
            }
        } else {
            counters.internalVisits += 1u;
            float leftEntry=0.0f, rightEntry=0.0f; bool leftHit=false, rightHit=false;
            if (node.leftChild != kInvalidIndex) {
                const device BvhNode& leftNode = tlasNodes[node.leftChild];
                leftHit = intersect_aabb(leftNode.boundsMin.xyz, leftNode.boundsMax.xyz, ray.origin, invDir, tMin, closest, leftEntry);
            }
            if (node.rightChild != kInvalidIndex) {
                const device BvhNode& rightNode = tlasNodes[node.rightChild];
                rightHit = intersect_aabb(rightNode.boundsMin.xyz, rightNode.boundsMax.xyz, ray.origin, invDir, tMin, closest, rightEntry);
            }
            if (leftHit && rightHit) { counters.internalBothVisited += 1u; }
            if (!leftHit && !rightHit) { continue; }
            if (leftHit && rightHit) {
                uint nearChild = node.leftChild, farChild = node.rightChild;
                if (rightEntry < leftEntry) { nearChild = node.rightChild; farChild = node.leftChild; }
                if (farChild != kInvalidIndex && stackSize < kBvhTraversalStackSize) stack[stackSize++] = farChild;
                if (nearChild != kInvalidIndex && stackSize < kBvhTraversalStackSize) stack[stackSize++] = nearChild;
            } else if (leftHit) {
                if (node.leftChild != kInvalidIndex && stackSize < kBvhTraversalStackSize) stack[stackSize++] = node.leftChild;
            } else if (rightHit) {
                if (node.rightChild != kInvalidIndex && stackSize < kBvhTraversalStackSize) stack[stackSize++] = node.rightChild;
            }
        }
    }

    if (stats) {
        atomic_fetch_add_explicit(&stats->primaryRayCount, 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&stats->nodesVisited, counters.nodeVisits, memory_order_relaxed);
        atomic_fetch_add_explicit(&stats->leafPrimTests, counters.leafPrimTests, memory_order_relaxed);
        atomic_fetch_add_explicit(&stats->internalNodeVisits, counters.internalVisits, memory_order_relaxed);
        atomic_fetch_add_explicit(&stats->internalBothVisited, counters.internalBothVisited, memory_order_relaxed);
        if (anyHitOnly && earlyExit) {
            atomic_fetch_add_explicit(&stats->shadowRayCount, 1u, memory_order_relaxed);
            if (shadowEarlyExitOut == nullptr) {
                atomic_fetch_add_explicit(&stats->shadowRayEarlyExitCount, 1u, memory_order_relaxed);
            }
        }
    }
    if (shadowEarlyExitOut != nullptr) {
        *shadowEarlyExitOut = anyHitOnly && earlyExit;
    }
    return hitAnything;
}

inline bool trace_scene_tlas_triangles(constant PathtraceUniforms& uniforms,
                                       device const BvhNode* tlasNodes,
                                       device const uint* tlasPrimIndices,
                                       device const SoftwareInstanceInfo* instanceInfos,
                                       device const BvhNode* blasNodes,
                                       device const uint* blasPrimIndices,
                                       device const TriangleData* triangles,
                                       device PathtraceStats* stats,
                                       thread const Ray& ray,
                                       float tMin,
                                       float tMax,
                                       bool anyHitOnly,
                                       thread HitRecord& rec) {
    return trace_scene_tlas_triangles(uniforms,
                                      tlasNodes,
                                      tlasPrimIndices,
                                      instanceInfos,
                                      blasNodes,
                                      blasPrimIndices,
                                      triangles,
                                      stats,
                                      ray,
                                      tMin,
                                      tMax,
                                      anyHitOnly,
                                      nullptr,
                                      rec);
}

inline bool trace_scene_software(constant PathtraceUniforms& uniforms,
                        device const SphereData* spheres,
                        device const RectData* rectangles,
                        device const TriangleData* triangles,
                        // TLAS/BLAS resources (software)
                        device const BvhNode* tlasNodes,
                        device const uint* tlasPrimIndices,
                        device const SoftwareInstanceInfo* instanceInfos,
                        device const BvhNode* blasNodes,
                        device const uint* blasPrimIndices,
                        // Legacy BVH (spheres or triangles)
                        device const BvhNode* nodes,
                        device const uint* primitiveIndices,
                        device PathtraceStats* stats,
                        thread const Ray& ray,
                        float tMin,
                        float tMax,
                        bool anyHitOnly,
                        bool includeTriangles,
                        thread SoftwareShadowTraceAudit* shadowAudit,
                        thread HitRecord& rec,
                        thread bool* shadowEarlyExitOut = nullptr) {
    // shadowEarlyExitOut: when set, an any-hit trace does not add its early exit to shadowRayEarlyExitCount but
    // reports it here, so a caller that may retrace the ray (the wavefront software shadow kernels) counts the early
    // exit only when the any-hit answer decides the ray. Every other stat is written as without it.
    if (shadowEarlyExitOut != nullptr) {
        *shadowEarlyExitOut = false;
    }
    float closest = tMax;
    bool hitAnything = false;
    bool usedTlasTriangles = false;
    bool spheresInBvh = false;

    TraversalCounters counters;
    reset_counters(counters);
    bool earlyExit = false;

    reset_source_shadow(rec);
    rec.primitiveType = kPrimitiveTypeNone;
    rec.primitiveIndex = kInvalidIndex;
    if (shadowAudit != nullptr) {
        shadowAudit->consulted = true;
        shadowAudit->softwareBvhType = uniforms.softwareBvhType;
        shadowAudit->hasTlas = (tlasNodes != nullptr) && (tlasPrimIndices != nullptr);
        shadowAudit->hasBlas = (blasNodes != nullptr) && (blasPrimIndices != nullptr);
        shadowAudit->hasInstanceInfo = (instanceInfos != nullptr);
    }

    // Try TLAS path for triangles first if available
    if (uniforms.softwareBvhType == kSoftwareBvhTriangles &&
        triangles && tlasNodes && tlasPrimIndices && instanceInfos && blasNodes && blasPrimIndices) {
        usedTlasTriangles = true;
        HitRecord triangleRec = rec;
        device PathtraceStats* tlasStats = anyHitOnly ? stats : nullptr;
        if (trace_scene_tlas_triangles(uniforms,
                                       tlasNodes,
                                       tlasPrimIndices,
                                       instanceInfos,
                                       blasNodes,
                                       blasPrimIndices,
                                       triangles,
                                       tlasStats,
                                       ray,
                                       tMin,
                                       tMax,
                                       anyHitOnly,
                                       shadowAudit,
                                       triangleRec,
                                       shadowEarlyExitOut)) {
            hitAnything = true;
            closest = triangleRec.t;
            rec = triangleRec;
            if (anyHitOnly) {
                reset_source_shadow(rec);
                return true;
            }
        }
    }

    if (!usedTlasTriangles &&
        uniforms.intersectionMode == kIntersectionModeSoftwareBVH &&
        nodes && primitiveIndices && uniforms.primitiveCount > 0) {
        if (uniforms.softwareBvhType == kSoftwareBvhTriangles && triangles) {
            hitAnything = traverse_bvh_triangles(nodes,
                                                 triangles,
                                                 primitiveIndices,
                                                 uniforms,
                                                 ray,
                                                 tMin,
                                                 anyHitOnly,
                                                 closest,
                                                 rec,
                                                 counters,
                                                 earlyExit);
        } else if (spheres) {
            spheresInBvh = true;
            hitAnything = traverse_bvh(nodes,
                                       spheres,
                                       primitiveIndices,
                                       uniforms,
                                       ray,
                                       tMin,
                                       anyHitOnly,
                                       closest,
                                       rec,
                                       counters,
                                       earlyExit);
        }
    }

    // Spheres outside a sphere BVH are tested against the closest hit so far, also after a triangle hit: a sphere in
    // front of a triangle is the closest hit. The rectangle test below then starts from the sphere's distance.
    if (!spheresInBvh && !(anyHitOnly && hitAnything) &&
        brute_force_hit_spheres(uniforms, spheres, ray, tMin, closest, rec, counters)) {
        hitAnything = true;
        closest = rec.t;
    }

    float rectangleClosest = hitAnything ? (closest + kAreaPrimitiveHitSlop) : closest;
    if (brute_force_hit_rectangles(uniforms, rectangles, ray, tMin, rectangleClosest, rec)) {
        hitAnything = true;
        closest = rec.t;
    }

    if (includeTriangles &&
        uniforms.softwareBvhType != kSoftwareBvhTriangles &&
        !(anyHitOnly && hitAnything) &&
        brute_force_hit_triangles(uniforms,
                                  triangles,
                                  ray,
                                  tMin,
                                  closest,
                                  rec,
                                  counters.leafPrimTests,
                                  anyHitOnly)) {
        hitAnything = true;
    }

    if (stats) {
        atomic_fetch_add_explicit(&stats->primaryRayCount, 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&stats->nodesVisited, counters.nodeVisits, memory_order_relaxed);
        atomic_fetch_add_explicit(&stats->leafPrimTests, counters.leafPrimTests, memory_order_relaxed);
        atomic_fetch_add_explicit(&stats->internalNodeVisits, counters.internalVisits, memory_order_relaxed);
        atomic_fetch_add_explicit(&stats->internalBothVisited, counters.internalBothVisited, memory_order_relaxed);
        if (anyHitOnly) {
            atomic_fetch_add_explicit(&stats->shadowRayCount, 1u, memory_order_relaxed);
            if (earlyExit && shadowEarlyExitOut == nullptr) {
                atomic_fetch_add_explicit(&stats->shadowRayEarlyExitCount, 1u, memory_order_relaxed);
            }
        }
    }
    if (shadowEarlyExitOut != nullptr && earlyExit) {
        *shadowEarlyExitOut = true;
    }

    reset_source_shadow(rec);
    return hitAnything;
}

inline bool trace_scene_software(constant PathtraceUniforms& uniforms,
                        device const SphereData* spheres,
                        device const RectData* rectangles,
                        device const TriangleData* triangles,
                        device const BvhNode* tlasNodes,
                        device const uint* tlasPrimIndices,
                        device const SoftwareInstanceInfo* instanceInfos,
                        device const BvhNode* blasNodes,
                        device const uint* blasPrimIndices,
                        device const BvhNode* nodes,
                        device const uint* primitiveIndices,
                        device PathtraceStats* stats,
                        thread const Ray& ray,
                        float tMin,
                        float tMax,
                        bool anyHitOnly,
                        bool includeTriangles,
                        thread HitRecord& rec) {
    return trace_scene_software(uniforms,
                                spheres,
                                rectangles,
                                triangles,
                                tlasNodes,
                                tlasPrimIndices,
                                instanceInfos,
                                blasNodes,
                                blasPrimIndices,
                                nodes,
                                primitiveIndices,
                                stats,
                                ray,
                                tMin,
                                tMax,
                                anyHitOnly,
                                includeTriangles,
                                nullptr,
                                rec);
}

#if __METAL_VERSION__ >= 310
// Whether a hardware trace from tMin with hardwareTMin as the start of its triangle query returned a hit from the band
// (see trace_scene_hardware_from): a triangle whose hardware distance lies at or before tMin, kept because its t lies
// past tMin. A hit that lies past tMin in the hardware's distance, or a trace that started at tMin, is not.
inline bool hardware_hit_from_band(thread const HitRecord& rec, const float tMin, const float hardwareTMin) {
    return rec.primitiveType == kPrimitiveTypeTriangle && hardwareTMin > 0.0f && hardwareTMin < tMin &&
           rec.hardwareT <= tMin;
}

// The tMin of the next trace on the same ray past an alpha hole that a hardware trace from tMin, with hardwareTMin
// as the start of its triangle query, returned (rule P1): one float past the hole's t. For a hole from the band it is
// tMin again (O52). The band's hits come in the hardware's order, which is not the order of their t: a triangle whose
// hardware distance lies past the hole's can have its t before the hole's and past tMin, where software tracing
// and Embree report it first. A next trace from one float past the hole's t, with its triangle query at the hole's
// hardware distance, would reject that triangle in the band, and a blocker that a trace from tMin finds would be lost.
// From tMin again the next trace keeps it. It cannot report the hole again (its triangle query starts at the hole's
// hardware distance, and the hole is excluded), nor a sphere or rectangle before the hole's t (the trace that
// returned the hole would have returned that one).
inline float hardware_resume_min_past_hole(thread const HitRecord& rec, const float tMin, const float hardwareTMin) {
    return hardware_hit_from_band(rec, tMin, hardwareTMin) ? tMin : nextafter(max(rec.t, tMin), INFINITY);
}

// The full hardware scene trace. A caller that resumes past an alpha hole (the alpha-aware shadow loop and the
// path-ray hole loops) passes the hole's hardware distance as hardwareTMin, and the hardware triangle query starts
// there, whether it lies past or before tMin (one float past the hole's Möller-Trumbore t). The query that reported
// the hole found no triangle before that distance, so this start skips no triangle past it in the hardware's own
// distances; with an exclusive minimum it skips a triangle at exactly that distance. A start at the later of the two
// (the rule up to O52) skipped a triangle whose hardware distance lies between the hole's and tMin, also when its t
// lies past tMin, where software tracing and Embree count it as a blocker.
// While the query is before tMin (the band), rule P1 is applied on the software t: a hit at or before tMin in the
// hardware's distance is kept when its t lies past tMin, and any other such hit (most often the hole's neighbour
// across a shared edge, at the hole's own point) is rejected, because software tracing and Embree start at tMin and
// skip it. Past is strict: software tracing accepts a t only when it is greater than tMin, and the hardware's minimum
// distance is exclusive, so a band hit whose t equals tMin is rejected as well. A rejection in the band resumes one
// float past the rejected hit's hardware distance, but never past tMin, so the query reaches tMin at the latest and a
// query from tMin is exactly the query of the rule up to O52.
// Band rejections do not spend the exclusion attempts: at most kHardwareBandMaxRejections of them, and the last one
// moves the query to tMin, which then has every attempt that a query from tMin has. Hits past tMin in the hardware's
// distance are handled as in a query from tMin. Band rejections are counted in hardwareBandRejectionCount, not in
// hardwareExcludeRetryHistogram, which keeps counting the rejections past the band only. A query that spends the band
// budget (the last rejection moves it to tMin) is counted in hardwareBandBudgetSpentCount; such a ray then runs the
// query of the rule up to O52 and can skip a triangle of the band (O52). Both counts are printed with the renderer's
// metrics.
// On the machine measured (Apple M5 Max, macOS 27.2.1) the hardware's minimum distance is exclusive, so a triangle at
// exactly hardwareTMin is not reported; that is a measurement, not a documented Metal rule (O54). Where it is
// inclusive, a hole at hardwareTMin is reported again and rejected below as the excluded triangle, and the band
// resume moves one float past its hardware distance, so the fix still holds there. The sphere and rectangle tests
// start at tMin, so they are those of a trace from tMin. Every other caller passes tMin for both, and a caller with no
// hardware distance for the hole passes a value at or below 0, so the query starts at tMin.
// A caller that resumes past a hole kept from the band passes the same tMin again (hardware_resume_min_past_hole).
inline bool trace_scene_hardware_from(constant PathtraceUniforms& uniforms,
                                      acceleration_structure<instancing> accel,
                                      device const MeshInfo* meshInfos,
                                      device const TriangleData* triangleData,
                                      device const SceneVertex* sceneVertices,
                                      device const uint3* meshIndices,
                                      device const uint* instanceUserIds,
                                      device const SphereData* spheres,
                                      device const RectData* rectangles,
                                      device const BvhNode* nodes,
                                      device const uint* primitiveIndices,
                                      device PathtraceStats* stats,
                                      thread const Ray& ray,
                                      float tMin,
                                      float hardwareTMin,
                                      float tMax,
                                      bool anyHitOnly,
                                      uint excludeMeshIndex,
                                      uint excludePrimitiveIndex,
                                      thread HardwareShadowTraceAudit* shadowAudit,
                                      thread HitRecord& rec,
                                      uint holeExcludeMeshIndex = kInvalidIndex,
                                      uint holeExcludePrimitiveIndex = kInvalidIndex) {
    // excludeMeshIndex/excludePrimitiveIndex: the ray's origin triangle (the shaded surface). holeExclude*: the alpha
    // hole a loop resumes past on the same ray (rule P1), excluded besides the origin triangle (O58).
    reset_source_shadow(rec);
    const bool preciseSpawn = is_interface_min_t(uniforms, tMin);
    rec.primitiveType = kPrimitiveTypeNone;
    rec.primitiveIndex = kInvalidIndex;

    if (shadowAudit != nullptr) {
        *shadowAudit = HardwareShadowTraceAudit{};
        shadowAudit->hwTraceUsed = true;
    }

    float closest = tMax;
    bool hitAnything = false;

    bool hardwareHit = false;
    HitRecord hardwareRec = rec;
    uint excludeMesh = excludeMeshIndex;
    uint excludePrim = excludePrimitiveIndex;

    if (stats) {
        atomic_fetch_add_explicit(&stats->hardwareRayCount, 1u, memory_order_relaxed);
    }

    bool hadCandidateDistance = false;
    float candidateDistance = closest;
    uint lastCandidateInstanceId = kInvalidIndex;
    uint lastCandidatePrimitiveId = kInvalidIndex;
    bool sawCandidate = false;
    uint retriesUsed = 0u;

    if (meshInfos != nullptr && sceneVertices != nullptr && meshIndices != nullptr &&
        uniforms.meshCount > 0u && uniforms.triangleCount > 0u) {
        intersector<triangle_data, instancing> intersector;
        intersector.assume_geometry_type(geometry_type::triangle);
        intersector.set_triangle_cull_mode(triangle_cull_mode::none);
        const uint kHardwareExcludeMaxAttempts = 4u;
        uint maxAttempts = min(max(uniforms.hardwareExcludeMaxAttempts, 1u),
                               kHardwareExcludeMaxAttempts);
        // After a rejected hit the trace resumes just past that hit's t on the same ray, so no interval behind the
        // rejected triangle is skipped. The returned t, the reach (tMax) and the sphere and rect tests that follow
        // all stay in the traced ray's frame.
        float currentTMin = hardwareTMin > 0.0f ? hardwareTMin : tMin;
        // Rejections in the band (a query before tMin; see above) do not spend the exclusion attempts: the loop runs
        // one attempt more for each, and after kHardwareBandMaxRejections of them the query moves to tMin.
        const uint kHardwareBandMaxRejections = 4u;
        uint bandRejections = 0u;
        for (uint attempt = 0u; attempt < maxAttempts + bandRejections; ++attempt) {
            if ((attempt > 0u || hardwareTMin > tMin) && !(tMax > currentTMin)) {
                break;  // the resumed trace passed the segment's end
            }
            raytracing::ray query(ray.origin, ray.direction, currentTMin, tMax);
            auto result = intersector.intersect(query, accel);
            if (shadowAudit != nullptr && attempt == 0u) {
                shadowAudit->rawResultAvailable = true;
                shadowAudit->rawResultType = static_cast<uint>(result.type);
                shadowAudit->rawInstanceId = result.instance_id;
                shadowAudit->rawPrimitiveId = result.primitive_id;
                shadowAudit->rawDistance = result.distance;
            }
            if (result.type != intersection_type::none) {
                hadCandidateDistance = true;
                candidateDistance = result.distance;
                sawCandidate = true;
                lastCandidateInstanceId = result.instance_id;
                lastCandidatePrimitiveId = result.primitive_id;
            } else {
                candidateDistance = closest;
            }

            uint instanceId = result.instance_id;
            if (stats) {
                uint32_t resultType = static_cast<uint32_t>(result.type);
                atomic_store_explicit(&stats->hardwareLastResultType, resultType, memory_order_relaxed);
                atomic_store_explicit(&stats->hardwareLastPrimitiveId,
                                      result.primitive_id,
                                      memory_order_relaxed);
                uint32_t distanceBits = as_type<uint32_t>(result.distance);
                atomic_store_explicit(&stats->hardwareLastDistanceBits,
                                      distanceBits,
                                      memory_order_relaxed);
                if (result.type == intersection_type::none) {
                    atomic_fetch_add_explicit(&stats->hardwareResultNoneCount, 1u, memory_order_relaxed);
                }
            }

            if (result.type == intersection_type::none) {
                break;
            }

            uint meshIndex = instanceId;
            if (instanceUserIds != nullptr && instanceId < uniforms.meshCount) {
                meshIndex = instanceUserIds[instanceId];
            }
            if (meshIndex >= uniforms.meshCount) {
                meshIndex = mesh_index_from_triangle(result.primitive_id,
                                                     meshInfos,
                                                     uniforms.meshCount);
            }
            if (meshIndex >= uniforms.meshCount) {
                if (anyHitOnly) {
                    hardwareHit = true;
                }
                break;
            }

            MeshInfo info = meshInfos[meshIndex];
            if (info.triangleCount == 0u) {
                if (anyHitOnly) {
                    hardwareHit = true;
                }
                break;
            }

            uint primitiveId = result.primitive_id;
            if (primitiveId >= info.triangleCount) {
                // Some drivers may report primitive IDs in index-buffer space.
                uint primitiveIdFromIndex = primitiveId / 3u;
                if (primitiveIdFromIndex < info.triangleCount) {
                    primitiveId = primitiveIdFromIndex;
                } else {
                    if (anyHitOnly) {
                        hardwareHit = true;
                    }
                    break;
                }
            }
            uint triIndex = info.triangleOffset + primitiveId;
            if (triIndex >= uniforms.triangleCount) {
                if (anyHitOnly) {
                    hardwareHit = true;
                }
                break;
            }

            if (primitiveId >= info.indexCount) {
                if (anyHitOnly) {
                    hardwareHit = true;
                }
                break;
            }
            uint indexEntry = info.indexOffset + primitiveId;
            if (primitiveId >= info.indexCount) {
                if (anyHitOnly) {
                    hardwareHit = true;
                }
                break;
            }

            uint3 triVertexIndices = meshIndices[indexEntry];
            const uint vertexRangeBegin = info.vertexOffset;
            const uint vertexRangeEnd = info.vertexOffset + info.vertexCount;
            if (triVertexIndices.x < vertexRangeBegin || triVertexIndices.x >= vertexRangeEnd ||
                triVertexIndices.y < vertexRangeBegin || triVertexIndices.y >= vertexRangeEnd ||
                triVertexIndices.z < vertexRangeBegin || triVertexIndices.z >= vertexRangeEnd) {
                if (anyHitOnly) {
                    hardwareHit = true;
                }
                break;
            }

            SceneVertex triV0 = sceneVertices[triVertexIndices.x];
            SceneVertex triV1 = sceneVertices[triVertexIndices.y];
            SceneVertex triV2 = sceneVertices[triVertexIndices.z];

            float3 localV0 = triV0.position.xyz;
            float3 localV1 = triV1.position.xyz;
            float3 localV2 = triV2.position.xyz;
            float4x4 localToWorld = info.localToWorld;
            float4x4 worldToLocal = info.worldToLocal;
            float3 worldV0 = (localToWorld * float4(localV0, 1.0f)).xyz;
            float3 worldV1 = (localToWorld * float4(localV1, 1.0f)).xyz;
            float3 worldV2 = (localToWorld * float4(localV2, 1.0f)).xyz;

            float resolvedT = 0.0f;
            float2 bary = float2(0.0f, 0.0f);
            // A query that starts before tMin (at an alpha hole's hardware distance) resolves the t from 0, so that a
            // triangle whose t lies before tMin is known as such (see beforeTMin below).
            const bool queryStartsBeforeTMin = currentTMin < tMin;
            bool resolvedHit =
                intersect_triangle_parametric(worldV0,
                                              worldV1,
                                              worldV2,
                                              ray,
                                              queryStartsBeforeTMin ? 0.0f : currentTMin,
                                              max(closest, currentTMin),
                                              resolvedT,
                                              bary);
            // In a query that starts before tMin, a hit at or before tMin in the hardware's distance is kept only when
            // its Möller-Trumbore t lies past tMin (strictly, as software tracing accepts a t and as the hardware's
            // exclusive minimum distance treats a hit at tMin): software tracing and Embree find it there, and a query
            // from tMin skipped it (the leak of O52). Any other hit at or before tMin is rejected below, as software
            // tracing skips it (rule P1 on the software t) and a query from tMin did not report it; most often it is
            // the hole's neighbour across a shared edge, at the hole's own point. A hit past tMin in the hardware's
            // distance is treated as in a query from tMin, whose t test accepts a t equal to tMin: a t before tMin
            // leaves it a hardware-only hit.
            bool beforeTMin = false;
            if (queryStartsBeforeTMin) {
                if (result.distance <= tMin) {
                    beforeTMin = !(resolvedHit && resolvedT > tMin);
                } else if (!(resolvedHit && resolvedT >= tMin)) {
                    resolvedHit = false;
                }
            }

            float3 worldPoint = ray_at(ray, result.distance);
            if (resolvedHit) {
                worldPoint = ray_at(ray, resolvedT);
            } else {
                float4 localPoint4 = worldToLocal * float4(worldPoint, 1.0f);
                float invW = (fabs(localPoint4.w) > 1.0e-8f) ? (1.0f / localPoint4.w) : 1.0f;
                float3 localPoint = localPoint4.xyz * invW;
                bary = barycentric_from_point(localV0, localV1, localV2, localPoint);
                resolvedT = result.distance;
            }

            float3 worldNormal = cross(worldV1 - worldV0, worldV2 - worldV0);
            if (!all(isfinite(worldNormal)) || length(worldNormal) <= 0.0f) {
                float3 localNormal = cross(localV1 - localV0, localV2 - localV0);
                float3x3 worldToLocal3 = float3x3(worldToLocal[0].xyz,
                                                  worldToLocal[1].xyz,
                                                  worldToLocal[2].xyz);
                worldNormal = transpose(worldToLocal3) * localNormal;
            }
            if (!all(isfinite(worldPoint)) || !all(isfinite(worldNormal))) {
                worldNormal = float3(0.0f);
            } else {
                float normalLen = length(worldNormal);
                if (normalLen > 0.0f) {
                    worldNormal /= normalLen;
                } else {
                    worldNormal = float3(0.0f);
                }
            }

            if (!(meshIndex < uniforms.meshCount &&
                  all(isfinite(worldNormal)) && length(worldNormal) > 0.0f)) {
                if (anyHitOnly) {
                    hardwareHit = true;
                }
                break;
            }

            float worldHitDistance = ray_segment_world_length(ray, resolvedT);
            if (!isfinite(worldHitDistance)) {
                worldHitDistance = kInfinity;
            }
            // Two hits are rejected, on bounce and shadow rays alike, and the trace resumes one float past them:
            // the excluded triangle (the shaded surface), at any distance, and a hardware-only near-mesh hit.
            // There is no self-hit test and no kEpsilon shadow window (a same-mesh hit within kEpsilon). Software
            // tracing and Embree have neither. At most call sites the window could not fire: the caller's tMin
            // (kEpsilon on a unit direction, or a precise interface spawn) and the same-ray resume keep every
            // candidate at or past kEpsilon (resume-hw-3). It could fire in the alpha-aware shadow trace, which
            // after a pass-through hit (source transport, source opacity) resumes at t1 + source_ray_epsilon with
            // the receiver's mesh still excluded; there it skipped a receiver surface within kEpsilon that software
            // tracing and Embree count as a blocker.
            // The origin triangle stays excluded past alpha holes, besides the last hole (O58): with the legacy
            // offset spawn the ray can cross its own triangle past tMin.
            bool excluded = (meshIndex == excludeMesh && triIndex == excludePrim) ||
                            (meshIndex == holeExcludeMeshIndex && triIndex == holeExcludePrimitiveIndex);

            // Hardware-only near-mesh hit (H5): the hardware found a same-mesh
            // triangle at short distance that the Möller-Trumbore re-test does not
            // reproduce (!resolvedHit). intersect_triangle_parametric uses the same
            // formula as hit_triangle, on world-space vertices; the instanced
            // software traversal runs hit_triangle in object space, so rounding at
            // a triangle edge can differ. HWRT rejects this hit, on bounce and
            // shadow rays alike.
            bool hwOnlyNearMeshHit = (!preciseSpawn && !resolvedHit &&
                                      (meshIndex == excludeMesh || meshIndex == holeExcludeMeshIndex) &&
                                      worldHitDistance <= kHardwareOcclusionEpsilon);
            // A band hit whose t lies at or before tMin (beforeTMin, above) is rejected as well. It has no
            // shadow-audit bit.

            if (excluded || hwOnlyNearMeshHit || beforeTMin) {
                if (shadowAudit != nullptr) {
                    if (excluded) {
                        shadowAudit->rejectionMask |= kShadowAuditRejectHwExcluded;
                    }
                    if (hwOnlyNearMeshHit) {
                        shadowAudit->rejectionMask |= kShadowAuditRejectHwOnlyNearMesh;
                    }
                }
                // Resume just past the rejected hit, in the same ray frame. The old rule re-spawned the ray
                // kHardwareOcclusionEpsilon (5 mm) past it, which skipped any geometry in those 5 mm.
                if (currentTMin < tMin && result.distance <= tMin) {
                    // In the band: one float past the hardware distance, never past tMin. A resume past the software
                    // t, or past tMin, would skip a triangle that the query from tMin reports: one at exactly
                    // tMin + 1 float when the rejected hit lies at tMin, or one whose hardware distance lies between
                    // the rejected hit's distance and its later t. The next query cannot report the same triangle
                    // again, because it starts past that triangle's hardware distance (or at tMin, where the rejected
                    // hit lay at tMin, and an exclusive minimum does not report it).
                    // Counted apart from the exclusion retries (hardwareBandRejectionCount); a band hit that is also
                    // the excluded triangle is counted here only. The last rejection of the budget moves the query
                    // to tMin, which is counted as well (hardwareBandBudgetSpentCount, an upper bound: it also counts
                    // a last rejection whose own resume would reach tMin). Both count in every run whose caller
                    // passes the statistics (the shadow audit's debug traces pass none). The host prints them with
                    // --pbrMetrics=1, in the output metadata and in the window's statistics, and logs the first
                    // spent budget of each accumulation.
                    bandRejections += 1u;
                    if (stats) {
                        atomic_fetch_add_explicit(&stats->hardwareBandRejectionCount, 1u, memory_order_relaxed);
                        if (bandRejections >= kHardwareBandMaxRejections) {
                            atomic_fetch_add_explicit(&stats->hardwareBandBudgetSpentCount, 1u,
                                                      memory_order_relaxed);
                        }
                    }
                    currentTMin = bandRejections < kHardwareBandMaxRejections
                                      ? min(nextafter(max(result.distance, currentTMin), INFINITY), tMin)
                                      : tMin;
                } else {
                    // Past the band: resume past the later of the software t and the hardware's distance, so the
                    // next query cannot report the same triangle again.
                    retriesUsed += 1u;
                    currentTMin = nextafter(max(max(resolvedT, result.distance), currentTMin), INFINITY);
                }
                continue;
            }

            float3 interpolatedNormal = worldNormal;
            if (meshInfos && sceneVertices && meshIndices) {
                float3 candidate =
                    interpolate_shading_normal(uniforms,
                                               meshIndex,
                                               triIndex,
                                               bary,
                                               meshInfos,
                                               sceneVertices,
                                               meshIndices);
                if (all(isfinite(candidate)) && dot(candidate, candidate) > 0.0f) {
                    if (dot(candidate, worldNormal) < 0.0f) {
                        candidate = -candidate;
                    }
                    interpolatedNormal = normalize(candidate);
                }
            }

            bool triangleFrontFacing = (dot(ray.direction, worldNormal) < 0.0f);
#if __METAL_VERSION__ >= 310
            bool hardwareFrontFacing = result.triangle_front_facing;
            if (hardwareFrontFacing == triangleFrontFacing) {
                triangleFrontFacing = hardwareFrontFacing;
            }
#endif
            if (!triangleFrontFacing) {
                worldNormal = -worldNormal;
                interpolatedNormal = -interpolatedNormal;
            }

            if (all(isfinite(interpolatedNormal)) && dot(interpolatedNormal, interpolatedNormal) > 0.0f) {
                if (dot(interpolatedNormal, worldNormal) < 0.0f) {
                    interpolatedNormal = -interpolatedNormal;
                }
                interpolatedNormal = normalize(interpolatedNormal);
            } else {
                interpolatedNormal = worldNormal;
            }

            hardwareRec.t = resolvedT;
            hardwareRec.hardwareT = result.distance;
            hardwareRec.point = worldPoint;
            uint materialIndex = info.materialIndex;
            if (uniforms.materialCount > 0u) {
                materialIndex = min(materialIndex, uniforms.materialCount - 1u);
            } else {
                materialIndex = 0u;
            }
            hardwareRec.materialIndex = materialIndex;
            hardwareRec.twoSided = 0u;
            hardwareRec.primitiveType = kPrimitiveTypeTriangle;
            hardwareRec.primitiveIndex = triIndex;
            hardwareRec.meshIndex = meshIndex;
            hardwareRec.barycentric = bary;
            hardwareRec.frontFace = triangleFrontFacing ? 1u : 0u;
            hardwareRec.normal = worldNormal;
            hardwareRec.shadingNormal = interpolatedNormal;
            if (shadowAudit != nullptr) {
                shadowAudit->resolvedHit = true;
                shadowAudit->resolvedMeshIndex = meshIndex;
                shadowAudit->resolvedMaterialIndex = materialIndex;
                shadowAudit->resolvedPrimitiveIndex = triIndex;
                shadowAudit->resolvedPrimitiveType = kPrimitiveTypeTriangle;
                shadowAudit->resolvedFrontFace = triangleFrontFacing;
                shadowAudit->resolvedDistance = resolvedT;
            }
            closest = hardwareRec.t;
            hardwareHit = true;
            if (stats) {
                atomic_fetch_add_explicit(&stats->hardwareHitCount, 1u, memory_order_relaxed);
                atomic_store_explicit(&stats->hardwareLastInstanceId,
                                      meshIndex,
                                      memory_order_relaxed);
            }
            break;
        }
        if (stats) {
            uint retryBin = min(retriesUsed, 3u);
            atomic_fetch_add_explicit(&stats->hardwareExcludeRetryHistogram[retryBin],
                                      1u,
                                      memory_order_relaxed);
        }
    }

    if (!hardwareHit && stats) {
        atomic_fetch_add_explicit(&stats->hardwareMissCount, 1u, memory_order_relaxed);
        float missDistance = hadCandidateDistance ? candidateDistance : closest;
        if (!isfinite(missDistance) || missDistance <= 0.0f) {
            missDistance = 0.0f;
        }
        float logValue = log2(fmax(missDistance, 1.0e-6f));
        int binIndex = clamp(int(logValue) + 8, 0, 31);
        atomic_fetch_add_explicit(&stats->hardwareMissDistanceBins[binIndex],
                                  1u,
                                  memory_order_relaxed);
        uint32_t missBits = as_type<uint32_t>(missDistance);
        atomic_store_explicit(&stats->hardwareMissLastDistanceBits,
                              missBits,
                              memory_order_relaxed);
        uint missInstanceId = sawCandidate ? lastCandidateInstanceId : kInvalidIndex;
        uint missPrimitiveId = sawCandidate ? lastCandidatePrimitiveId : kInvalidIndex;
        atomic_store_explicit(&stats->hardwareMissLastInstanceId,
                              missInstanceId,
                              memory_order_relaxed);
        atomic_store_explicit(&stats->hardwareMissLastPrimitiveId,
                              missPrimitiveId,
                              memory_order_relaxed);
    }

    if (anyHitOnly) {
        if (hardwareHit) {
            if (stats) {
                atomic_fetch_add_explicit(&stats->primaryRayCount, 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&stats->shadowRayCount, 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&stats->shadowRayEarlyExitCount, 1u, memory_order_relaxed);
            }
            rec = hardwareRec;
            reset_source_shadow(rec);
            return true;
        }
        return trace_scene_software(uniforms,
                                    spheres,
                                    rectangles,
                                    triangleData,
                                    /*tlas*/ nullptr,
                                    /*tlasPrim*/ nullptr,
                                    /*instances*/ nullptr,
                                    /*blas*/ nullptr,
                                    /*blasPrim*/ nullptr,
                                    nodes,
                                    primitiveIndices,
                                    stats,
                                    ray,
                                    tMin,
                                    tMax,
                                    /*anyHitOnly=*/true,
                                    /*includeTriangles=*/false,
                                    rec);
    }

    HitRecord bestRec = rec;
    if (hardwareHit) {
        bestRec = hardwareRec;
        hitAnything = true;
    }

    TraversalCounters counters;
    reset_counters(counters);
    bool earlyExit = false;

    if (nodes && primitiveIndices && uniforms.primitiveCount > 0 && spheres) {
        HitRecord tempRec = bestRec;
        float closestCopy = closest;
        if (traverse_bvh(nodes,
                         spheres,
                         primitiveIndices,
                         uniforms,
                         ray,
                         tMin,
                         /*anyHitOnly=*/false,
                         closestCopy,
                         tempRec,
                         counters,
                         earlyExit)) {
            closest = closestCopy;
            bestRec = tempRec;
            hitAnything = true;
        }
    }

    HitRecord sphereRec;
    if (brute_force_hit_spheres(uniforms, spheres, ray, tMin, closest, sphereRec, counters)) {
        closest = sphereRec.t;
        bestRec = sphereRec;
        hitAnything = true;
    }

    HitRecord rectRec = bestRec;
    float rectangleClosest = hitAnything ? (closest + kAreaPrimitiveHitSlop) : closest;
    if (brute_force_hit_rectangles(uniforms, rectangles, ray, tMin, rectangleClosest, rectRec)) {
        closest = rectRec.t;
        bestRec = rectRec;
        hitAnything = true;
    }

    rec = bestRec;

    if (stats) {
        atomic_fetch_add_explicit(&stats->primaryRayCount, 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&stats->nodesVisited, counters.nodeVisits, memory_order_relaxed);
        atomic_fetch_add_explicit(&stats->leafPrimTests, counters.leafPrimTests, memory_order_relaxed);
        atomic_fetch_add_explicit(&stats->internalNodeVisits, counters.internalVisits, memory_order_relaxed);
        atomic_fetch_add_explicit(&stats->internalBothVisited, counters.internalBothVisited, memory_order_relaxed);
    }

    reset_source_shadow(rec);
    return hitAnything;
}

inline bool trace_scene_hardware(constant PathtraceUniforms& uniforms,
                                 acceleration_structure<instancing> accel,
                                 device const MeshInfo* meshInfos,
                                 device const TriangleData* triangleData,
                                 device const SceneVertex* sceneVertices,
                                 device const uint3* meshIndices,
                                 device const uint* instanceUserIds,
                                 device const SphereData* spheres,
                                 device const RectData* rectangles,
                                 device const BvhNode* nodes,
                                 device const uint* primitiveIndices,
                                 device PathtraceStats* stats,
                                 thread const Ray& ray,
                                 float tMin,
                                 float tMax,
                                 bool anyHitOnly,
                                 uint excludeMeshIndex,
                                 uint excludePrimitiveIndex,
                                 thread HardwareShadowTraceAudit* shadowAudit,
                                 thread HitRecord& rec) {
    return trace_scene_hardware_from(uniforms,
                                     accel,
                                     meshInfos,
                                     triangleData,
                                     sceneVertices,
                                     meshIndices,
                                     instanceUserIds,
                                     spheres,
                                     rectangles,
                                     nodes,
                                     primitiveIndices,
                                     stats,
                                     ray,
                                     tMin,
                                     tMin,
                                     tMax,
                                     anyHitOnly,
                                     excludeMeshIndex,
                                     excludePrimitiveIndex,
                                     shadowAudit,
                                     rec);
}

inline bool trace_scene_hardware(constant PathtraceUniforms& uniforms,
                                 acceleration_structure<instancing> accel,
                                 device const MeshInfo* meshInfos,
                                 device const TriangleData* triangleData,
                                 device const SceneVertex* sceneVertices,
                                 device const uint3* meshIndices,
                                 device const uint* instanceUserIds,
                                 device const SphereData* spheres,
                                 device const RectData* rectangles,
                                 device const BvhNode* nodes,
                                 device const uint* primitiveIndices,
                                 device PathtraceStats* stats,
                                 thread const Ray& ray,
                                 float tMin,
                                 float tMax,
                                 bool anyHitOnly,
                                 uint excludeMeshIndex,
                                 uint excludePrimitiveIndex,
                                 thread HitRecord& rec) {
    return trace_scene_hardware(uniforms,
                                accel,
                                meshInfos,
                                triangleData,
                                sceneVertices,
                                meshIndices,
                                instanceUserIds,
                                spheres,
                                rectangles,
                                nodes,
                                primitiveIndices,
                                stats,
                                ray,
                                tMin,
                                tMax,
                                anyHitOnly,
                                excludeMeshIndex,
                                excludePrimitiveIndex,
                                nullptr,
                                rec);
}
#endif

inline bool trace_scene_software_with_exclusion(constant PathtraceUniforms& uniforms,
