// EP8: the shared Metal/C++ closure headers (shaders/shared) compiled as C++.
//
// For each Tungsten source model, two Monte Carlo estimates of the directional albedo must agree:
//   sampled: the mean of source_sample weights (non-delta samples only);
//   integrated: the integral of source_eval value * |cos| over the sphere, with uniform directions.
// They agree only when eval, pdf and the sampler describe the same lobe, so this exercises the C++ build of the
// same text the Metal library compiles (the dialect macros and the cpp_prelude.h overloads). It checks the C++ build
// against itself: a formula that changed eval and sample alike would pass. Metal-vs-C++ agreement is EP8b's test.
// It also checks pbr_cutout_with_source_null, the material predicate the scene loader and Embree refuse with (O97).
#include "shared/cpp_prelude.h"
#include "shared/source_closures.h"
#include "shared/plastic_coat_albedo.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using pt_shared::float3;
using pt_shared::MaterialData;

MaterialData BaseMaterial() {
    MaterialData m;
    std::memset(&m, 0, sizeof(m));
    m.baseColorRoughness = simd_make_float4(0.8f, 0.6f, 0.4f, 0.0f);
    m.typeEta = simd_make_float4(0.0f, 1.5f, 1.5f, 0.0f);
    m.sourceReflectance = simd_make_float4(1.0f, 1.0f, 1.0f, 0.0f);
    m.sourceFresnel = simd_make_float4(0.0f, 0.0f, 0.0f, 1.5f);
    return m;
}

struct Case {
    const char* name;
    MaterialData material;
    bool backSide = false;      // wo below the authored normal (frontFace false)
    bool specularOnly = false;
};

struct Estimate {
    float3 sampled{0.0f, 0.0f, 0.0f};
    float3 integrated{0.0f, 0.0f, 0.0f};
    bool finite = true;
};

Estimate Measure(const MaterialData& m, const float3& n, const float3& wo, bool frontFace, bool specularOnly,
                 uint32_t count) {
    Estimate e;
    uint32_t state = 12345u;
    double s[3] = {0, 0, 0}, g[3] = {0, 0, 0};
    for (uint32_t i = 0; i < count; ++i) {
        pt_shared::BsdfSampleResult r = pt_shared::source_sample(m, n, wo, frontFace, state, specularOnly);
        if (!pt_shared::all_finite(r.weight) || !std::isfinite(r.pdf)) e.finite = false;
        if (!r.isDelta && r.pdf > 0.0f) {
            s[0] += r.weight.x; s[1] += r.weight.y; s[2] += r.weight.z;
        }
        // Uniform direction on the sphere.
        float z = 1.0f - 2.0f * pt_shared::rand_uniform(state);
        float phi = 2.0f * pt_shared::kPi * pt_shared::rand_uniform(state);
        float rr = std::sqrt(std::fmax(0.0f, 1.0f - z * z));
        float3 wi = simd_make_float3(rr * std::cos(phi), rr * std::sin(phi), z);
        pt_shared::BsdfEvalResult v = pt_shared::source_eval(m, n, wo, wi, specularOnly);
        if (!pt_shared::all_finite(v.value)) e.finite = false;
        float w = std::fabs(simd::dot(n, wi)) * 4.0f * pt_shared::kPi;
        g[0] += v.value.x * w; g[1] += v.value.y * w; g[2] += v.value.z * w;
    }
    e.sampled = simd_make_float3(float(s[0] / count), float(s[1] / count), float(s[2] / count));
    e.integrated = simd_make_float3(float(g[0] / count), float(g[1] / count), float(g[2] / count));
    return e;
}

}  // namespace

int main() {
    std::vector<Case> cases;
    {
        MaterialData m = BaseMaterial();  // 1: rough GGX conductor with complex IOR
        m.sourceParams = simd_make_float4(1.0f, 2.0f, 0.35f, 0.0f);
        m.conductorEta = simd_make_float4(0.2f, 0.9f, 1.1f, 1.0f);
        m.conductorK = simd_make_float4(3.9f, 2.4f, 2.2f, 1.0f);
        m.sourceReflectance.w = 1.0f;  // energy compensation on
        cases.push_back({"conductor ggx 0.35", m});
        m.sourceParams.y = 1.0f;  // Beckmann
        cases.push_back({"conductor beckmann 0.35", m});
    }
    {
        MaterialData m = BaseMaterial();  // 2: rough plastic, nonlinear
        m.sourceParams = simd_make_float4(2.0f, 2.0f, 0.3f, 1.0f);
        m.sourceFresnel = simd_make_float4(0.6f, 0.9f, 0.0f, 1.5f);
        cases.push_back({"plastic ggx 0.3", m});
        m.sourceParams.y = 1.0f;
        cases.push_back({"plastic beckmann 0.3", m});
        cases.push_back({"plastic beckmann specularOnly", m, false, true});
    }
    {
        MaterialData m = BaseMaterial();  // 3: rough dielectric with refraction
        m.sourceParams = simd_make_float4(3.0f, 2.0f, 0.3f, 1.0f);
        m.typeEta.y = 1.5f;
        m.baseColorRoughness = simd_make_float4(1.0f, 1.0f, 1.0f, 0.0f);
        cases.push_back({"dielectric ggx 0.3 refract", m});
        m.sourceParams.w = 0.0f;  // reflection only
        cases.push_back({"dielectric ggx 0.3 reflect", m});
        m.sourceParams = simd_make_float4(3.0f, 1.0f, 0.3f, 1.0f);
        cases.push_back({"dielectric beckmann 0.3", m});
        // Authored normal seen from inside: source_dielectric_frame flips the frame and inverts the IOR.
        m.sourceParams.y = 2.0f;
        m.materialFlags |= PathTracerShaderTypes::kMaterialFlagAuthoredDielectricNormal;
        cases.push_back({"dielectric authored inside", m, true});
    }
    {
        MaterialData m = BaseMaterial();  // 4: smooth coat over a rough conductor
        m.sourceParams = simd_make_float4(4.0f, 2.0f, 0.3f, 0.0f);
        m.conductorEta = simd_make_float4(0.2f, 0.9f, 1.1f, 1.0f);
        m.conductorK = simd_make_float4(3.9f, 2.4f, 2.2f, 1.0f);
        m.sourceFresnel = simd_make_float4(0.6f, 0.9f, 0.0f, 1.5f);
        cases.push_back({"smooth coat conductor", m});
    }
    {
        MaterialData m = BaseMaterial();  // 5: Oren-Nayar
        m.sourceParams = simd_make_float4(5.0f, 0.0f, 0.6f, 0.0f);
        cases.push_back({"oren-nayar 0.6", m});
    }

    const float3 n = simd_make_float3(0.0f, 0.0f, 1.0f);
    const float3 wo = simd::normalize(simd_make_float3(0.4f, 0.1f, 0.8f));
    const uint32_t count = 1u << 21;
    int failures = 0;
    for (const Case& c : cases) {
        const float3 w = c.backSide ? simd_make_float3(wo.x, wo.y, -wo.z) : wo;
        Estimate e = Measure(c.material, n, w, !c.backSide, c.specularOnly, count);
        float worst = 0.0f;
        for (int k = 0; k < 3; ++k) {
            float a = e.sampled[k], b = e.integrated[k];
            float rel = std::fabs(a - b) / std::fmax(std::fmax(a, b), 1.0e-3f);
            worst = std::fmax(worst, rel);
        }
        bool ok = e.finite && worst < 0.03f && e.sampled.x > 0.0f;
        failures += ok ? 0 : 1;
        std::printf("%-28s sampled %.4f %.4f %.4f  integrated %.4f %.4f %.4f  worst rel %.4f %s\n", c.name,
                    e.sampled.x, e.sampled.y, e.sampled.z, e.integrated.x, e.integrated.y, e.integrated.z, worst,
                    ok ? "ok" : "FAIL");
    }
    // A smooth dielectric must sample a delta event.
    {
        MaterialData m = BaseMaterial();
        m.sourceParams = simd_make_float4(3.0f, 2.0f, 0.0f, 1.0f);
        uint32_t state = 7u;
        pt_shared::BsdfSampleResult r = pt_shared::source_sample(m, n, wo, true, state, false);
        bool ok = r.isDelta && pt_shared::source_has_delta_lobe(m) && !pt_shared::source_never_delta(m);
        failures += ok ? 0 : 1;
        std::printf("%-28s delta %d %s\n", "dielectric smooth", int(r.isDelta), ok ? "ok" : "FAIL");
    }
    // A smooth thin sheet samples delta events only; regularization sets the relative IOR by side.
    {
        MaterialData m = BaseMaterial();
        m.sourceParams = simd_make_float4(3.0f, 2.0f, 0.0f, 1.0f);
        m.typeEta.w = 1.0f;
        uint32_t state = 11u;
        bool ok = true;
        for (int i = 0; i < 64; ++i) {
            pt_shared::BsdfSampleResult r = pt_shared::source_sample(m, n, wo, true, state, false);
            ok = ok && r.isDelta && r.mediumEvent == 0 && pt_shared::all_finite(r.weight);
        }
        MaterialData front = BaseMaterial(), back = BaseMaterial();
        pt_shared::source_regularize_dielectric(front, true);
        pt_shared::source_regularize_dielectric(back, false);
        ok = ok && front.typeEta.y == 1.5f && std::fabs(back.typeEta.y - 1.0f / 1.5f) < 1.0e-7f;
        // F15: unit-IOR thin sheet at grazing incidence (dot(n, wo) == 0) must stay finite and transmit 1.
        MaterialData unitThin = BaseMaterial();
        unitThin.baseColorRoughness = simd_make_float4(1.0f, 1.0f, 1.0f, 0.0f);
        unitThin.sourceParams = simd_make_float4(3.0f, 2.0f, 0.0f, 1.0f);
        unitThin.typeEta = simd_make_float4(0.0f, 1.0f, 1.0f, 1.0f);
        unitThin.sourceFresnel = simd_make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        const float3 grazingWo = simd_make_float3(1.0f, 0.0f, 0.0f);
        const float3 fwdGrazing = pt_shared::source_thin_forward(unitThin, n, grazingWo);
        const float3 fwdZeroNormal = pt_shared::source_thin_forward(unitThin, simd_make_float3(0.0f, 0.0f, 0.0f), wo);
        ok = ok && pt_shared::all_finite(fwdGrazing) && fwdGrazing.x == 1.0f && fwdGrazing.y == 1.0f &&
             fwdGrazing.z == 1.0f && pt_shared::all_finite(fwdZeroNormal) && fwdZeroNormal.x == 1.0f &&
             fwdZeroNormal.y == 1.0f && fwdZeroNormal.z == 1.0f;
        failures += ok ? 0 : 1;
        std::printf("%-28s %s\n", "thin sheet, regularize", ok ? "ok" : "FAIL");
    }
    // The plastic coat-albedo table (shared/plastic_coat_albedo.h) against an independent 128 x 128 stratified VNDF
    // estimate of the coat lobe's directional albedo, E = E_vndf[F(wo.h) G1(wi)] (separable-Smith GGX, alpha =
    // max(r^2, 1e-4), exact dielectric Fresnel). These off-node points at shipped IORs stay within 0.003 (the header
    // has the error over the whole range). Points between IOR 1 and the main table's node 1 (IOR 1.069) read the
    // low-IOR layers: within 0.006 for roughness >= 0.1 and 0.009 for near-mirror coats at cos_o >= 0.01, down to IOR
    // 1.0001. Without those layers the point (0.01, 0.05, 1.03) is 0.42 low; with the 8 layers of 7808d19 the point
    // (0.01, 0.03, 1.0003) was 0.032 low. Near-mirror coats at grazing view (cos_o < 0.01) have the larger error of the
    // cos_o axis: within 0.015 at cos_o 0.002 and 0.005, and within 0.09 at cos_o 0.0005 and IOR 1.0001 (0.67 low with
    // the 8 layers).
    {
        auto lambda = [](float alpha, float c) {
            c = std::fabs(c);
            const float s = std::sqrt(std::fmax(0.0f, 1.0f - c * c));
            if (c <= 0.0f || s == 0.0f) return 0.0f;
            const float a = alpha * s / c;
            return (-1.0f + std::sqrt(1.0f + a * a)) * 0.5f;
        };
        auto albedo = [&](float mu, float roughness, float ior) {
            mu = std::fmax(mu, 1.0e-4f);
            const float alpha = std::fmax(std::fmax(roughness, 1.0e-3f) * std::fmax(roughness, 1.0e-3f), 1.0e-4f);
            const float3 v = simd_make_float3(std::sqrt(std::fmax(0.0f, 1.0f - mu * mu)), 0.0f, mu);
            const float3 vh = simd::normalize(simd_make_float3(alpha * v.x, 0.0f, v.z));
            const float3 t1 = vh.x > 0.0f ? simd_make_float3(0.0f, 1.0f, 0.0f) : simd_make_float3(1.0f, 0.0f, 0.0f);
            const float3 t2 = simd::cross(vh, t1);
            const float sh = 0.5f * (1.0f + vh.z);
            const int n = 128;
            double sum = 0.0;
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    const float u1 = (float(i) + 0.5f) / float(n), u2 = (float(j) + 0.5f) / float(n);
                    const float r = std::sqrt(u1), phi = 2.0f * pt_shared::kPi * u2;
                    const float p1 = r * std::cos(phi);
                    const float p2 = (1.0f - sh) * std::sqrt(std::fmax(0.0f, 1.0f - p1 * p1)) + sh * r * std::sin(phi);
                    const float p3 = std::sqrt(std::fmax(0.0f, 1.0f - p1 * p1 - p2 * p2));
                    const float3 nh = p1 * t1 + p2 * t2 + p3 * vh;
                    const float3 h = simd::normalize(simd_make_float3(alpha * nh.x, alpha * nh.y, std::fmax(nh.z, 0.0f)));
                    const float d = simd::dot(v, h), cosI = 2.0f * d * h.z - v.z;
                    if (cosI > 0.0f && d > 0.0f) {
                        float cosT;
                        sum += pt_shared::fresnel_dielectric_exact(d, 1.0f, ior, cosT) / (1.0f + lambda(alpha, cosI));
                    }
                }
            }
            return float(sum / double(n * n));
        };
        const float points[][3] = {{0.9f, 0.32f, 1.4f},  {0.3f, 0.32f, 1.4f},  {0.05f, 0.32f, 1.4f}, {0.02f, 0.32f, 1.4f},
                                   {0.7f, 0.1f, 1.5f},   {0.15f, 0.1f, 1.5f},  {0.5f, 0.55f, 1.52f}, {0.08f, 0.8f, 1.25f},
                                   {0.6f, 0.2f, 1.7f},   {0.25f, 0.45f, 2.2f}, {0.03f, 0.15f, 1.33f}, {1.0f, 1.0f, 1.5f}};
        float worst = 0.0f;
        for (const auto& q : points) {
            worst = std::fmax(worst, std::fabs(pt_shared::plastic_coat_albedo(q[0], q[1], q[2]) - albedo(q[0], q[1], q[2])));
        }
        const float lowIorRough[][3] = {{0.05f, 0.32f, 1.03f}, {0.1f, 0.1f, 1.05f},   {0.02f, 0.2f, 1.01f},
                                        {0.3f, 0.5f, 1.03f},   {0.01f, 0.32f, 1.03f}, {0.1f, 0.15f, 1.005f},
                                        {0.6f, 0.25f, 1.002f}, {0.04f, 0.7f, 1.06f},   {0.02f, 0.2f, 1.0001f},
                                        {0.05f, 0.32f, 1.0002f}};
        const float lowIorMirror[][3] = {{0.01f, 0.05f, 1.03f}, {0.05f, 0.05f, 1.01f}, {0.1f, 0.05f, 1.05f},
                                         {0.02f, 0.03f, 1.02f},  {0.01f, 0.03f, 1.0003f}, {0.02f, 0.05f, 1.0002f},
                                         {0.01f, 0.01f, 1.0005f}};
        const float lowIorGrazing[][3] = {{0.002f, 0.01f, 1.0002f}, {0.005f, 0.02f, 1.0002f}};
        float worstLowRough = 0.0f, worstLowMirror = 0.0f, worstLowGrazing = 0.0f;
        for (const auto& q : lowIorRough) {
            worstLowRough = std::fmax(worstLowRough, std::fabs(pt_shared::plastic_coat_albedo(q[0], q[1], q[2]) - albedo(q[0], q[1], q[2])));
        }
        for (const auto& q : lowIorMirror) {
            worstLowMirror = std::fmax(worstLowMirror, std::fabs(pt_shared::plastic_coat_albedo(q[0], q[1], q[2]) - albedo(q[0], q[1], q[2])));
        }
        for (const auto& q : lowIorGrazing) {
            worstLowGrazing = std::fmax(worstLowGrazing, std::fabs(pt_shared::plastic_coat_albedo(q[0], q[1], q[2]) - albedo(q[0], q[1], q[2])));
        }
        const float grazingNearOne = std::fabs(pt_shared::plastic_coat_albedo(0.0005f, 0.01f, 1.0001f) - albedo(0.0005f, 0.01f, 1.0001f));
        // The two tables meet at node 1 (IOR 31/29): the value just below it equals the value at it.
        const float atNode = pt_shared::plastic_coat_albedo(0.2f, 0.3f, 31.0f / 29.0f);
        const float belowNode = pt_shared::plastic_coat_albedo(0.2f, 0.3f, 31.0f / 29.0f - 1.0e-5f);
        const bool ok = worst < 0.003f && worstLowRough < 0.006f && worstLowMirror < 0.009f && worstLowGrazing < 0.015f &&
                        grazingNearOne < 0.09f && std::fabs(atNode - belowNode) < 1.0e-4f &&
                        pt_shared::plastic_coat_albedo(0.5f, 0.3f, 1.0f) == 0.0f;
        failures += ok ? 0 : 1;
        std::printf("%-28s worst abs %.5f, low IOR %.5f (roughness >= 0.1) %.5f (near mirror) %.5f (grazing) %.5f "
                    "(grazing, IOR 1.0001), node step %.6f %s\n",
                    "plastic coat albedo table", worst, worstLowRough, worstLowMirror, worstLowGrazing, grazingNearOne,
                    std::fabs(atNode - belowNode), ok ? "ok" : "FAIL");
    }
    {
        // O97: the scene loader and Embree refuse a PBR cutout (alpha mode MASK 1 or BLEND 2 in pbrExtras.w) with a
        // source null, source opacity (textureControl.y) or the thin source model (model 3, typeEta.w). The predicate
        // must name exactly those: an opaque PBR material, a Lambert with opacity (the Bitterli scenes) and a thin
        // dielectric keep loading. A Lambert or dielectric with an alpha mode and a null tests the PBR type alone.
        const auto material = [](float type, float alphaMode, bool opacity, float sourceModel, float thin) {
            MaterialData m = BaseMaterial();
            m.typeEta.x = type;
            m.typeEta.w = thin;
            m.pbrExtras.w = alphaMode;
            m.textureControl.y = opacity ? 1.0f : 0.0f;
            m.sourceParams.x = sourceModel;
            return m;
        };
        const float pbr = 7.0f;
        struct PredicateCase {
            const char* name;
            MaterialData m;
            bool refused;
        };
        const PredicateCase predicateCases[] = {
            {"pbr MASK + opacity", material(pbr, 1.0f, true, 0.0f, 0.0f), true},
            {"pbr BLEND + opacity", material(pbr, 2.0f, true, 0.0f, 0.0f), true},
            {"pbr MASK + thin", material(pbr, 1.0f, false, 3.0f, 1.0f), true},
            {"pbr BLEND + thin", material(pbr, 2.0f, false, 3.0f, 1.0f), true},
            {"pbr BLEND + opacity + thin", material(pbr, 2.0f, true, 3.0f, 1.0f), true},
            {"pbr OPAQUE + opacity", material(pbr, 0.0f, true, 0.0f, 0.0f), false},
            {"pbr OPAQUE + thin", material(pbr, 0.0f, false, 3.0f, 1.0f), false},
            {"pbr MASK", material(pbr, 1.0f, false, 0.0f, 0.0f), false},
            {"pbr BLEND", material(pbr, 2.0f, false, 0.0f, 0.0f), false},
            {"pbr MASK + model 3, not thin", material(pbr, 1.0f, false, 3.0f, 0.0f), false},
            {"pbr MASK + thin flag, model 2", material(pbr, 1.0f, false, 2.0f, 1.0f), false},
            {"lambert + opacity", material(0.0f, 0.0f, true, 0.0f, 0.0f), false},
            {"dielectric + thin", material(2.0f, 0.0f, false, 3.0f, 1.0f), false},
            {"lambert MASK + opacity", material(0.0f, 1.0f, true, 0.0f, 0.0f), false},
            {"dielectric MASK + thin", material(2.0f, 1.0f, false, 3.0f, 1.0f), false},
        };
        int wrong = 0;
        for (const PredicateCase& c : predicateCases) {
            if (pt_shared::pbr_cutout_with_source_null(c.m) != c.refused) {
                std::printf("  pbr_cutout_with_source_null(%s) is %s, expected %s\n", c.name,
                            c.refused ? "false" : "true", c.refused ? "true" : "false");
                ++wrong;
            }
        }
        failures += wrong == 0 ? 0 : 1;
        std::printf("%-28s %zu cases, %d wrong %s\n", "pbr cutout source null",
                    sizeof(predicateCases) / sizeof(predicateCases[0]), wrong, wrong == 0 ? "ok" : "FAIL");
    }
    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
