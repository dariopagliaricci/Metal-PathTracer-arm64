inline bool build_ris_reservoir_for_hit(constant PathtraceUniforms& uniforms,
                                        device const LightPrimitive* emissivePrimitives,
                                        thread const HitRecord& rec,
                                        const MaterialData material,
                                        const float3 shadingNormal,
                                        const float3 wo,
                                        const FireflyClampParams clampParams,
                                        const float diffuseOcclusion,
                                        const bool specularOnly,
                                        uint candidateCount,
                                        thread uint& state,
                                        thread Reservoir& reservoir) {
    reservoir = make_empty_reservoir();
    constexpr float kRestirMinimumReservoirWeight = 1.0e-8f;
    uint risTargetM = max(candidateCount, 1u);
    for (uint i = 0u; i < risTargetM; ++i) {
        RISSamplePayload candidate;
        if (!sample_direct_light_baseline(uniforms,
                                          emissivePrimitives,
                                          rec,
                                          state,
                                          candidate)) {
            continue;
        }
        float distSq = ris_payload_distance_sq(rec, candidate);
        if (!(distSq > 0.0f) || !isfinite(distSq)) {
            continue;
        }
        float3 omegaL = ris_payload_omega_l(rec, candidate);
        float cosThetaSurface = direct_light_target_cos(uniforms, material, rec, shadingNormal, omegaL);
        float cosThetaLight = ris_payload_is_directional(candidate)
            ? 1.0f
            : saturate(emissive_light_cosine(candidate.flags, candidate.normal, -omegaL));
        BsdfEvalResult bsdfEval = direct_light_target_bsdf(uniforms,
                                                           material,
                                                           rec,
                                                           shadingNormal,
                                                           wo,
                                                           omegaL,
                                                           clampParams,
                                                           diffuseOcclusion,
                                                           specularOnly,
                                                           ris_payload_is_directional(candidate));
        if (bsdfEval.isDelta || bsdfEval.isBssrdf) {
            continue;
        }
        float phat = p_hat(candidate.emission,
                           bsdfEval.value,
                           cosThetaSurface,
                           cosThetaLight,
                           distSq);
        if (!(phat > 0.0f) || !(candidate.pdf > 0.0f)) {
            continue;
        }
        float weight = phat / candidate.pdf;
        if (!(weight > kRestirMinimumReservoirWeight) || !isfinite(weight)) {
            continue;
        }
        float u = (reservoir.M == 0u) ? 0.0f : rand_uniform(state);
        update_reservoir(reservoir, candidate, weight, u);
    }
    // RIS normalizes by every candidate drawn; update_reservoir counts only the
    // accepted ones, which inflated W whenever a draw had zero target weight.
    if (reservoir.valid) {
        reservoir.M = risTargetM;
    }
    return reservoir.valid && reservoir.M > 0u && reservoir.wSum > 0.0f;
}

#if PT_DEBUG_TOOLS
inline void record_ris_reservoir_candidate_audit(
    thread const PathtraceDebugContext* debugCtx,
    constant PathtraceUniforms& uniforms,
    device const LightPrimitive* emissivePrimitives,
    thread const HitRecord& rec,
    const MaterialData material,
    const float3 shadingNormal,
    const float3 wo,
    const FireflyClampParams clampParams,
    const float diffuseOcclusion,
    const bool specularOnly,
    uint candidateCount,
    uint initialState,
    const uint depth,
    const uint mediumDepth,
    const uint materialIndex) {
    if (!debugCtx || PT_DEFAULT_OFF(uniforms.debugDirectLightAudit) == 0u) {
        return;
    }

    uint replayState = initialState;
    Reservoir replayReservoir = make_empty_reservoir();
    constexpr float kRestirMinimumReservoirWeight = 1.0e-8f;
    uint risTargetM = max(candidateCount, 1u);
    for (uint i = 0u; i < risTargetM; ++i) {
        uint candidateStateBefore = replayState;
        RISSamplePayload candidate;
        bool valid = false;
        float phat = 0.0f;
        float weight = 0.0f;
        if (sample_direct_light_baseline(uniforms,
                                         emissivePrimitives,
                                         rec,
                                         replayState,
                                         candidate)) {
            float distSq = ris_payload_distance_sq(rec, candidate);
            if (distSq > 0.0f && isfinite(distSq)) {
                float3 omegaL = ris_payload_omega_l(rec, candidate);
                float cosThetaSurface = direct_light_target_cos(uniforms, material, rec, shadingNormal, omegaL);
                float cosThetaLight = ris_payload_is_directional(candidate)
                    ? 1.0f
                    : saturate(emissive_light_cosine(candidate.flags, candidate.normal, -omegaL));
                BsdfEvalResult bsdfEval = direct_light_target_bsdf(uniforms,
                                                                   material,
                                                                   rec,
                                                                   shadingNormal,
                                                                   wo,
                                                                   omegaL,
                                                                   clampParams,
                                                                   diffuseOcclusion,
                                                                   specularOnly,
                                                                   ris_payload_is_directional(candidate));
                if (!bsdfEval.isDelta && !bsdfEval.isBssrdf) {
                    phat = p_hat(candidate.emission,
                                 bsdfEval.value,
                                 cosThetaSurface,
                                 cosThetaLight,
                                 distSq);
                    if (phat > 0.0f && candidate.pdf > 0.0f) {
                        weight = phat / candidate.pdf;
                        if (weight > kRestirMinimumReservoirWeight && isfinite(weight)) {
                            float u = (replayReservoir.M == 0u) ? 0.0f : rand_uniform(replayState);
                            update_reservoir(replayReservoir, candidate, weight, u);
                            valid = true;
                        }
                    }
                }
            }
        }
        record_debug_event(*debugCtx,
                           kDebugEventRisAuditCandidate,
                           depth,
                           mediumDepth,
                           mediumDepth,
                           /*mediumEvent=*/0,
                           rec.frontFace,
                           materialIndex,
                           false,
                           float3(phat, weight, candidate.pdf),
                           float4(float(i),
                                  float(candidate.primitiveIndex),
                                  valid ? 1.0f : 0.0f,
                                  as_type<float>(candidateStateBefore)),
                           float3(as_type<float>(replayState),
                                  float(replayReservoir.M),
                                  replayReservoir.wSum));
    }
}
#endif

constant uint kRestirDILightProviderEmissive = 1u << 0u;
constant uint kRestirDILightProviderAnalytic = 1u << 1u;
constant uint kRestirDILightProviderEnvironment = 1u << 2u;
constant uint kRestirDILightProviderRegir = 1u << 3u;

struct RestirDILightCandidateProviderSet {
    uint providerMask;
    uint providerCount;
    uint rectLightCount;
};

inline RestirDILightCandidateProviderSet restir_di_make_provider_set(
    constant PathtraceUniforms& uniforms,
    device const RectData* rectangles,
    device const MaterialData* materials) {
    RestirDILightCandidateProviderSet providers;
    providers.providerMask = 0u;
    providers.providerCount = 0u;
    // Analytic lights and the environment keep their own NEE, whose MIS weights pair
    // with BSDF hits/misses; this unweighted reservoir counted them a second time.
    providers.rectLightCount = 0u;
    if (uniforms.emissivePrimitiveCount > 0u) {
        providers.providerMask |= kRestirDILightProviderEmissive;
        providers.providerCount += 1u;
    }
    return providers;
}

inline bool restir_di_provider_sample_emissive(constant PathtraceUniforms& uniforms,
                                               device const LightPrimitive* emissivePrimitives,
                                               thread const HitRecord& rec,
                                               thread uint& state,
                                               float providerPdf,
                                               thread RISSamplePayload& outSample) {
    if (!sample_direct_light_baseline(uniforms, emissivePrimitives, rec, state, outSample)) {
        return false;
    }
    outSample.pdf *= providerPdf;
    return outSample.pdf > 0.0f && isfinite(outSample.pdf);
}

inline bool restir_di_provider_sample_analytic_rect(
    constant PathtraceUniforms& uniforms,
    device const RectData* rectangles,
    device const MaterialData* materials,
    texture2d<float, access::sample> environmentTexture,
    thread const HitRecord& rec,
    thread uint& state,
    uint rectLightCount,
    float providerPdf,
    thread RISSamplePayload& outSample) {
    RectLightSample rectSample;
    if (!sample_rect_light(uniforms,
                           rectangles,
                           materials,
                           environmentTexture,
                           rec,
                           state,
                           rectLightCount,
                           rectSample)) {
        return false;
    }
    outSample.primitiveIndex = rectSample.rectIndex;
    outSample.flags = kLightPrimitiveFlagRectangle;
    outSample.bary = float2(0.0f);
    outSample.position = rec.point + rectSample.direction * rectSample.distance;
    outSample.normal = (rectSample.rectIndex < uniforms.rectangleCount)
        ? rectangles[rectSample.rectIndex].normalAndPlane.xyz
        : -rectSample.direction;
    outSample.emission = rectSample.emission;
    outSample.pdf = rectSample.pdf * providerPdf;
    return outSample.pdf > 0.0f && isfinite(outSample.pdf);
}

inline bool restir_di_provider_sample_environment(
    constant PathtraceUniforms& uniforms,
    texture2d<float, access::sample> environmentTexture,
    device const EnvironmentAliasEntry* environmentConditionalAlias,
    device const EnvironmentAliasEntry* environmentMarginalAlias,
    device const float* environmentPdf,
    thread uint& state,
    float providerPdf,
    thread RISSamplePayload& outSample) {
    outSample.primitiveIndex = kInvalidIndex;
    outSample.flags = kLightPrimitiveFlagDirectional;
    outSample.bary = float2(0.0f);
    outSample.position = float3(0.0f, 1.0f, 0.0f);
    outSample.normal = float3(0.0f, -1.0f, 0.0f);
    outSample.emission = float3(0.0f);
    outSample.pdf = 0.0f;

    EnvironmentSample envSample;
    if (uniforms.environmentIntensity <= 0.0f ||
        !sample_environment(uniforms,
                            environmentTexture,
                            environmentConditionalAlias,
                            environmentMarginalAlias,
                            environmentPdf,
                            state,
                            envSample)) {
        return false;
    }
    if (!all(isfinite(envSample.direction)) ||
        dot(envSample.direction, envSample.direction) <= 0.0f ||
        !all(isfinite(envSample.radiance)) ||
        dot(envSample.radiance, kLuminanceWeights) <= 0.0f ||
        !(envSample.pdf > 0.0f) ||
        !isfinite(envSample.pdf)) {
        return false;
    }

    outSample.position = envSample.direction;
    outSample.normal = -envSample.direction;
    outSample.emission = max(envSample.radiance, float3(0.0f));
    outSample.pdf = envSample.pdf * providerPdf;
    return outSample.pdf > 0.0f && isfinite(outSample.pdf);
}

inline bool restir_di_sample_light_candidate(
    constant PathtraceUniforms& uniforms,
    device const LightPrimitive* emissivePrimitives,
    device const RectData* rectangles,
    device const MaterialData* materials,
    texture2d<float, access::sample> environmentTexture,
    device const EnvironmentAliasEntry* environmentConditionalAlias,
    device const EnvironmentAliasEntry* environmentMarginalAlias,
    device const float* environmentPdf,
    thread const HitRecord& rec,
    thread uint& state,
    const RestirDILightCandidateProviderSet providers,
    thread RISSamplePayload& outSample) {
    if (providers.providerCount == 0u) {
        return false;
    }
    const float providerPdf = 1.0f / float(providers.providerCount);
    const uint selected = min(static_cast<uint>(rand_uniform(state) * float(providers.providerCount)),
                              providers.providerCount - 1u);
    uint ordinal = 0u;
    if ((providers.providerMask & kRestirDILightProviderEmissive) != 0u) {
        if (selected == ordinal) {
            return restir_di_provider_sample_emissive(uniforms,
                                                      emissivePrimitives,
                                                      rec,
                                                      state,
                                                      providerPdf,
                                                      outSample);
        }
        ordinal += 1u;
    }
    if ((providers.providerMask & kRestirDILightProviderAnalytic) != 0u) {
        if (selected == ordinal) {
            return restir_di_provider_sample_analytic_rect(uniforms,
                                                          rectangles,
                                                          materials,
                                                          environmentTexture,
                                                          rec,
                                                          state,
                                                          providers.rectLightCount,
                                                          providerPdf,
                                                          outSample);
        }
        ordinal += 1u;
    }
    if ((providers.providerMask & kRestirDILightProviderEnvironment) != 0u &&
        selected == ordinal) {
        return restir_di_provider_sample_environment(uniforms,
                                                     environmentTexture,
                                                     environmentConditionalAlias,
                                                     environmentMarginalAlias,
                                                     environmentPdf,
                                                     state,
                                                     providerPdf,
                                                     outSample);
    }
    return false;
}

// The target is the one the shading side evaluates for the winner (phatW): the vertex's diffuse occlusion and
// specular-only flag, as in build_ris_reservoir_for_hit. Built with occlusion 1 and specular-only off, it differed
// from the phatW that W divides by, which scaled each estimate by the ratio of the two targets: the hybrid ignored
// occlusion and the specular-only view.
inline bool build_restir_di_provider_reservoir_for_hit(
    constant PathtraceUniforms& uniforms,
    device const LightPrimitive* emissivePrimitives,
    device const RectData* rectangles,
    device const MaterialData* materials,
    texture2d<float, access::sample> environmentTexture,
    device const EnvironmentAliasEntry* environmentConditionalAlias,
    device const EnvironmentAliasEntry* environmentMarginalAlias,
    device const float* environmentPdf,
    thread const HitRecord& rec,
    const MaterialData material,
    const float3 shadingNormal,
    const float3 wo,
    const FireflyClampParams clampParams,
    const float diffuseOcclusion,
    const bool specularOnly,
    const uint candidateCount,
    thread uint& state,
    thread Reservoir& reservoir) {
    reservoir = make_empty_reservoir();
    const RestirDILightCandidateProviderSet providers =
        restir_di_make_provider_set(uniforms, rectangles, materials);
    if (providers.providerCount == 0u) {
        return false;
    }

    constexpr float kRestirMinimumReservoirWeight = 1.0e-8f;
    const uint risTargetM = max(candidateCount, 1u);
    for (uint i = 0u; i < risTargetM; ++i) {
        RISSamplePayload candidate;
        if (!restir_di_sample_light_candidate(uniforms,
                                              emissivePrimitives,
                                              rectangles,
                                              materials,
                                              environmentTexture,
                                              environmentConditionalAlias,
                                              environmentMarginalAlias,
                                              environmentPdf,
                                              rec,
                                              state,
                                              providers,
                                              candidate)) {
            continue;
        }
        float distSq = ris_payload_distance_sq(rec, candidate);
        if (!(distSq > 0.0f) || !isfinite(distSq)) {
            continue;
        }
        float3 omegaL = ris_payload_omega_l(rec, candidate);
        float cosThetaSurface = direct_light_target_cos(uniforms, material, rec, shadingNormal, omegaL);
        float cosThetaLight = ris_payload_is_directional(candidate)
            ? 1.0f
            : saturate(emissive_light_cosine(candidate.flags, candidate.normal, -omegaL));
        BsdfEvalResult bsdfEval = direct_light_target_bsdf(uniforms,
                                                           material,
                                                           rec,
                                                           shadingNormal,
                                                           wo,
                                                           omegaL,
                                                           clampParams,
                                                           diffuseOcclusion,
                                                           specularOnly,
                                                           ris_payload_is_directional(candidate));
        if (bsdfEval.isDelta || bsdfEval.isBssrdf) {
            continue;
        }
        float phat = p_hat(candidate.emission,
                           bsdfEval.value,
                           cosThetaSurface,
                           cosThetaLight,
                           distSq);
        if (!(phat > 0.0f) || !(candidate.pdf > 0.0f)) {
            continue;
        }
        float weight = phat / candidate.pdf;
        if (!(weight > kRestirMinimumReservoirWeight) || !isfinite(weight)) {
            continue;
        }
        float u = (reservoir.M == 0u) ? 0.0f : rand_uniform(state);
        update_reservoir(reservoir, candidate, weight, u);
    }
    // RIS normalizes by every candidate drawn; update_reservoir counts only the
    // accepted ones, which inflated W whenever a draw had zero target weight.
    if (reservoir.valid) {
        reservoir.M = risTargetM;
    }
    return reservoir.valid && reservoir.M > 0u && reservoir.wSum > 0.0f;
}

// cos(theta_light) / d^2 at the shading point, the solid angle per unit light area there; 1 for a directional light,
// whose candidate pdf does not depend on the point. Emissive-triangle candidate pdfs are solid-angle densities at the
// point that built the reservoir (sample_direct_light_baseline), so reusing a winner at another point needs this ratio.
inline float ris_payload_solid_angle_per_area(thread const HitRecord& rec,
                                              const RISSamplePayload payload) {
    if (ris_payload_is_directional(payload)) {
        return 1.0f;
    }
    float distSq = ris_payload_distance_sq(rec, payload);
    if (!(distSq > 0.0f) || !isfinite(distSq)) {
        return 0.0f;
    }
    float3 omegaL = ris_payload_omega_l(rec, payload);
    float cosThetaLight = saturate(emissive_light_cosine(payload.flags, payload.normal, -omegaL));
    float g = cosThetaLight / distSq;
    return isfinite(g) ? g : 0.0f;
}

inline float reservoir_winner_phat_for_hit(constant PathtraceUniforms& uniforms,
                                           thread const HitRecord& rec,
                                           const MaterialData material,
                                           const float3 shadingNormal,
                                           const float3 wo,
                                           const FireflyClampParams clampParams,
                                           const float diffuseOcclusion,
                                           const bool specularOnly,
                                           const RISSamplePayload winner) {
    float distSq = ris_payload_distance_sq(rec, winner);
    if (!(distSq > 0.0f) || !isfinite(distSq)) {
        return 0.0f;
    }
    float3 omegaL = ris_payload_omega_l(rec, winner);
    float cosThetaSurface = direct_light_target_cos(uniforms, material, rec, shadingNormal, omegaL);
    float cosThetaLight = ris_payload_is_directional(winner)
        ? 1.0f
        : saturate(emissive_light_cosine(winner.flags, winner.normal, -omegaL));
    BsdfEvalResult bsdfEval = direct_light_target_bsdf(uniforms,
                                                       material,
                                                       rec,
                                                       shadingNormal,
                                                       wo,
                                                       omegaL,
                                                       clampParams,
                                                       diffuseOcclusion,
                                                       specularOnly,
                                                       ris_payload_is_directional(winner));
    if (bsdfEval.isDelta || bsdfEval.isBssrdf) {
        return 0.0f;
    }
    return p_hat(winner.emission, bsdfEval.value, cosThetaSurface, cosThetaLight, distSq);
}

