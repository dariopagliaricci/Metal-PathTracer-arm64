#import "renderer/SceneManager.h"

#import <AppKit/AppKit.h>
#import <Foundation/Foundation.h>
#include <TargetConditionals.h>

#include <algorithm>
#include <cmath>
#include <cerrno>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <filesystem>
#include <functional>
#include <type_traits>
#include <unordered_map>
#include <simd/simd.h>

#include "renderer/RenderSettings.h"
#include "renderer/SceneResources.h"
#include "assets/GltfLoader.h"
#include "shared/cpp_prelude.h"      // shaders/shared, compiled as C++ (EP8)
#include "shared/source_features.h"
#import "renderer/LoadEventPump.h"

#define TINYOBJLOADER_IMPLEMENTATION
#include "tiny_obj_loader.h"

#define TINYPLY_IMPLEMENTATION
#include "tinyply.h"

namespace {

using PathTracer::SceneManager;
using PathTracer::SceneResources;
using PathTracer::RenderSettings;
namespace fs = std::filesystem;

constexpr const char* kKeywordToken = "_keyword";
constexpr float kPi = 3.14159265358979323846f;
constexpr float kDefaultCarpaintBaseEta[3] = {1.3456f, 0.9652f, 0.6172f};
constexpr float kDefaultCarpaintBaseK[3] = {7.4746f, 6.3995f, 5.3031f};

bool SceneLoadDiagnosticsEnabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("PT_SCENE_LOAD_DIAGNOSTICS");
        if (!value || !*value) {
            return false;
        }
        return std::strcmp(value, "0") != 0 &&
               std::strcmp(value, "false") != 0 &&
               std::strcmp(value, "FALSE") != 0 &&
               std::strcmp(value, "no") != 0 &&
               std::strcmp(value, "NO") != 0;
    }();
    return enabled;
}

bool SceneLoadDiagnosticsVerboseEnabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("PT_SCENE_LOAD_DIAGNOSTICS_VERBOSE");
        if (!value || !*value) {
            return false;
        }
        return std::strcmp(value, "0") != 0 &&
               std::strcmp(value, "false") != 0 &&
               std::strcmp(value, "FALSE") != 0 &&
               std::strcmp(value, "no") != 0 &&
               std::strcmp(value, "NO") != 0;
    }();
    return SceneLoadDiagnosticsEnabled() && enabled;
}

// O97: the backends do not render the holes of a PBR cutout with a source null alike (pbr_cutout_with_source_null,
// shaders/shared/source_features.h), so the load stops with an error that names the material and the scene. The check
// runs once every material of the scene is final, so it covers .scene material lines, glTF materials and the meshes
// and primitives that use them. The window's material panel cannot set an alpha mode, source opacity or the thin
// model, and the queue has no material keys, so no later edit can make one.
bool RefusePbrCutoutsWithSourceNull(const SceneResources& resources,
                                    const std::string& scenePath,
                                    std::string* errorMessage) {
    const PathTracerShaderTypes::MaterialData* materials = resources.materialsData();
    if (!materials) {
        return true;
    }
    for (uint32_t i = 0; i < resources.materialCount(); ++i) {
        const PathTracerShaderTypes::MaterialData& material = materials[i];
        if (!pt_shared::pbr_cutout_with_source_null(material)) {
            continue;
        }
        if (errorMessage) {
            const std::string& name = resources.materialName(i);
            std::ostringstream oss;
            oss << "Refused scene '" << scenePath << "': material '" << (name.empty() ? std::string("(unnamed)") : name)
                << "' (index " << i << ") is a PBR " << (material.pbrExtras.w >= 1.5f ? "BLEND" : "MASK")
                << " cutout with "
                << (pt_shared::source_has_opacity(material) ? "source opacity" : "the thin source model")
                << ", and the backends do not handle the alpha holes of this combination alike";
            *errorMessage = oss.str();
        }
        return false;
    }
    return true;
}

struct MeshDirectiveStats {
    uint32_t meshCount = 0u;
    uint64_t vertexCount = 0u;
    uint64_t indexCount = 0u;
    uint64_t triangleCount = 0u;
};

MeshDirectiveStats CollectMeshDirectiveStats(const SceneResources& resources) {
    MeshDirectiveStats stats{};
    const auto& meshes = resources.meshes();
    stats.meshCount = static_cast<uint32_t>(meshes.size());
    for (const auto& mesh : meshes) {
        stats.vertexCount += static_cast<uint64_t>(mesh.vertices.size());
        stats.indexCount += static_cast<uint64_t>(mesh.indices.size());
    }
    stats.triangleCount = stats.indexCount / 3u;
    return stats;
}

void DeriveOrbitCameraFromPositionTarget(RenderSettings& settings,
                                         const simd::float3& position,
                                         const simd::float3& target) {
    const simd::float3 offset = position - target;
    const float distanceSq = simd::dot(offset, offset);
    if (!(distanceSq > 1.0e-12f) || !std::isfinite(distanceSq)) {
        return;
    }

    const float horizontalDistance =
        std::sqrt(std::max(offset.x * offset.x + offset.z * offset.z, 0.0f));
    settings.cameraTarget = target;
    settings.cameraDistance = std::sqrt(distanceSq);
    settings.cameraYaw = std::atan2(offset.z, offset.x);
    settings.cameraPitch = std::atan2(offset.y, horizontalDistance);
    settings.firstPersonCameraPosition = position;
}

using PathTracer::LoadEventPump::PumpEventsEvery;

struct LoadedMeshData {
    std::vector<SceneResources::MeshVertex> vertices;
    std::vector<uint32_t> indices;
};

// Per-thread cache for repeated mesh path directives within a single scene load.
// Cleared when a new parse begins.
thread_local std::unordered_map<std::string, std::shared_ptr<LoadedMeshData>> gSceneMeshLoadCache;

inline void ClearSceneMeshLoadCache() {
    gSceneMeshLoadCache.clear();
}

struct VertexKey {
    int position = -1;
    int normal = -1;
    int texcoord = -1;

    bool operator==(const VertexKey& other) const noexcept {
        return position == other.position &&
               normal == other.normal &&
               texcoord == other.texcoord;
    }
};

struct VertexKeyHasher {
    size_t operator()(const VertexKey& key) const noexcept {
        size_t h1 = std::hash<int>{}(key.position);
        size_t h2 = std::hash<int>{}(key.normal);
        size_t h3 = std::hash<int>{}(key.texcoord);
        return h1 ^ (h2 << 1) ^ (h3 << 2);
    }
};

static void ApplyFallbackNormals(SceneResources::MeshVertex& v0,
                                 SceneResources::MeshVertex& v1,
                                 SceneResources::MeshVertex& v2) {
    simd::float3 n0 = v0.normal;
    simd::float3 n1 = v1.normal;
    simd::float3 n2 = v2.normal;

    bool hasNormal = (simd::length(n0) > 0.0f) ||
                     (simd::length(n1) > 0.0f) ||
                     (simd::length(n2) > 0.0f);
    if (hasNormal) {
        return;
    }

    simd::float3 edge1 = v1.position - v0.position;
    simd::float3 edge2 = v2.position - v0.position;
    simd::float3 normal = simd::cross(edge1, edge2);
    float normalLength = simd::length(normal);
    if (normalLength <= 0.0f) {
        return;
    }
    normal = simd::normalize(normal);
    v0.normal = normal;
    v1.normal = normal;
    v2.normal = normal;
}

static bool LoadObjMesh(const fs::path& filePath,
                        LoadedMeshData& outMesh,
                        std::string& errorMessage) {
    tinyobj::ObjReaderConfig config;
    config.triangulate = true;
    config.vertex_color = false;
    config.mtl_search_path = filePath.parent_path().string();

    tinyobj::ObjReader reader;
    if (!reader.ParseFromFile(filePath.string(), config)) {
        if (!reader.Error().empty()) {
            errorMessage = reader.Error();
        } else {
            errorMessage = "Failed to parse OBJ file: " + filePath.string();
        }
        return false;
    }

    const auto& attrib = reader.GetAttrib();
    const auto& shapes = reader.GetShapes();

    if (attrib.vertices.empty()) {
        errorMessage = "OBJ file contains no vertex positions: " + filePath.string();
        return false;
    }

    size_t totalIndices = 0;
    for (const auto& shape : shapes) {
        totalIndices += shape.mesh.indices.size();
    }

    if (totalIndices == 0) {
        errorMessage = "OBJ file contains no triangle data: " + filePath.string();
        return false;
    }

    outMesh.vertices.clear();
    outMesh.indices.clear();
    outMesh.indices.reserve(totalIndices);
    outMesh.vertices.reserve(totalIndices);  // Worst-case: no shared vertices.

    std::unordered_map<VertexKey, uint32_t, VertexKeyHasher> vertexLookup;
    vertexLookup.reserve(totalIndices);

    for (const auto& shape : shapes) {
        const auto& mesh = shape.mesh;
        if (mesh.indices.size() % 3 != 0) {
            errorMessage = "OBJ mesh is not triangulated: " + filePath.string();
            return false;
        }

        for (const auto& index : mesh.indices) {
            PumpEventsEvery(outMesh.indices.size());
            if (index.vertex_index < 0) {
                errorMessage = "OBJ references a position index that is out of range";
                return false;
            }

            VertexKey key{
                .position = index.vertex_index,
                .normal = index.normal_index,
                .texcoord = index.texcoord_index,
            };

            auto [it, inserted] = vertexLookup.try_emplace(key, 0);
            if (inserted) {
                const int posIndex = index.vertex_index;
                const size_t posOffset = static_cast<size_t>(posIndex) * 3;
                if (posOffset + 2 >= attrib.vertices.size()) {
                    errorMessage = "OBJ references a position index that is out of range";
                    return false;
                }

                SceneResources::MeshVertex vertex{};
                // OBJ carries no tangents. A zero tangent (w = 0) tells the shaders and Embree to build the normal-map
                // frame from the triangle's UV derivatives; MeshVertex's default (1, 0, 0, w = 1) would pass as a
                // vertex tangent along world +x.
                vertex.tangent = simd_make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                vertex.position = simd_make_float3(
                    attrib.vertices[posOffset + 0],
                    attrib.vertices[posOffset + 1],
                    attrib.vertices[posOffset + 2]);

                if (index.normal_index >= 0 && !attrib.normals.empty()) {
                    const size_t normOffset = static_cast<size_t>(index.normal_index) * 3;
                    if (normOffset + 2 < attrib.normals.size()) {
                        vertex.normal = simd_make_float3(
                            attrib.normals[normOffset + 0],
                            attrib.normals[normOffset + 1],
                            attrib.normals[normOffset + 2]);
                    }
                }

                if (index.texcoord_index >= 0 && !attrib.texcoords.empty()) {
                    const size_t uvOffset = static_cast<size_t>(index.texcoord_index) * 2;
                    if (uvOffset + 1 < attrib.texcoords.size()) {
                        vertex.uv = simd_make_float2(
                            attrib.texcoords[uvOffset + 0],
                            attrib.texcoords[uvOffset + 1]);
                    }
                }

                uint32_t newIndex = static_cast<uint32_t>(outMesh.vertices.size());
                outMesh.vertices.push_back(vertex);
                it->second = newIndex;
            }

            outMesh.indices.push_back(it->second);
        }
    }

    for (size_t i = 0; i + 2 < outMesh.indices.size(); i += 3) {
        auto& v0 = outMesh.vertices[outMesh.indices[i + 0]];
        auto& v1 = outMesh.vertices[outMesh.indices[i + 1]];
        auto& v2 = outMesh.vertices[outMesh.indices[i + 2]];
        ApplyFallbackNormals(v0, v1, v2);
    }

    return true;
}

static std::shared_ptr<tinyply::PlyData> TryRequestPlyProperties(tinyply::PlyFile& file,
                                                                 const std::string& element,
                                                                 const std::vector<std::string>& properties,
                                                                 uint32_t listSizeHint = 0) {
    try {
        return file.request_properties_from_element(element, properties, listSizeHint);
    } catch (const std::exception&) {
        return nullptr;
    }
}

static bool LoadPlyMesh(const fs::path& filePath,
                        LoadedMeshData& outMesh,
                        std::string& errorMessage) {
    std::ifstream stream(filePath, std::ios::binary);
    if (!stream.is_open()) {
        errorMessage = "Failed to open PLY file: " + filePath.string();
        return false;
    }

    tinyply::PlyFile ply;
    try {
        if (!ply.parse_header(stream)) {
            errorMessage = "PLY header parsing failed: " + filePath.string();
            return false;
        }
    } catch (const std::exception& e) {
        errorMessage = std::string("PLY header parsing error: ") + e.what();
        return false;
    }

    auto positions = TryRequestPlyProperties(ply, "vertex", {"x", "y", "z"});
    auto normals = TryRequestPlyProperties(ply, "vertex", {"nx", "ny", "nz"});

    std::shared_ptr<tinyply::PlyData> texcoords = TryRequestPlyProperties(ply, "vertex", {"u", "v"});
    if (!texcoords) {
        texcoords = TryRequestPlyProperties(ply, "vertex", {"s", "t"});
    }
    if (!texcoords) {
        texcoords = TryRequestPlyProperties(ply, "vertex", {"texture_u", "texture_v"});
    }

    auto faces = TryRequestPlyProperties(ply, "face", {"vertex_indices"}, 3);
    if (!faces) {
        faces = TryRequestPlyProperties(ply, "face", {"vertex_index"}, 3);
    }

    try {
        ply.read(stream);
    } catch (const std::exception& e) {
        errorMessage = std::string("PLY payload read error: ") + e.what();
        return false;
    }

    if (!positions) {
        errorMessage = "PLY file is missing vertex position data";
        return false;
    }
    if (!faces) {
        errorMessage = "PLY file is missing face index data";
        return false;
    }

    const size_t vertexCount = positions->count;
    if (vertexCount == 0) {
        errorMessage = "PLY contains no vertices";
        return false;
    }

    auto assignPositions = [&](auto typeTag) -> bool {
        using ValueType = decltype(typeTag);
        const ValueType* src = reinterpret_cast<const ValueType*>(positions->buffer.get());
        const size_t values = positions->buffer.size_bytes() / sizeof(ValueType);
        if (values < vertexCount * 3) {
            errorMessage = "PLY vertex position buffer is smaller than expected";
            return false;
        }

        outMesh.vertices.resize(vertexCount);
        for (size_t i = 0; i < vertexCount; ++i) {
            PumpEventsEvery(i);
            const ValueType x = src[i * 3 + 0];
            const ValueType y = src[i * 3 + 1];
            const ValueType z = src[i * 3 + 2];
            SceneResources::MeshVertex vertex{};
            vertex.tangent = simd_make_float4(0.0f, 0.0f, 0.0f, 0.0f);  // PLY carries no tangents: the UV frame (see the OBJ loader)
            vertex.position = simd_make_float3(static_cast<float>(x),
                                               static_cast<float>(y),
                                               static_cast<float>(z));
            vertex.normal = simd_make_float3(0.0f, 0.0f, 0.0f);
            vertex.uv = simd_make_float2(0.0f, 0.0f);
            outMesh.vertices[i] = vertex;
        }
        return true;
    };

    switch (positions->t) {
        case tinyply::Type::FLOAT32:
            if (!assignPositions(float{})) {
                return false;
            }
            break;
        case tinyply::Type::FLOAT64:
            if (!assignPositions(double{})) {
                return false;
            }
            break;
        default:
            errorMessage = "PLY vertex positions must be stored as float or double";
            return false;
    }

    if (normals) {
        if (normals->count != vertexCount) {
            errorMessage = "PLY vertex normal count does not match position count";
            return false;
        }

        auto assignNormals = [&](auto typeTag) -> bool {
            using ValueType = decltype(typeTag);
            const ValueType* src = reinterpret_cast<const ValueType*>(normals->buffer.get());
            const size_t values = normals->buffer.size_bytes() / sizeof(ValueType);
            if (values < vertexCount * 3) {
                errorMessage = "PLY vertex normal buffer is smaller than expected";
                return false;
            }
            for (size_t i = 0; i < vertexCount; ++i) {
                PumpEventsEvery(i);
                const ValueType nx = src[i * 3 + 0];
                const ValueType ny = src[i * 3 + 1];
                const ValueType nz = src[i * 3 + 2];
                outMesh.vertices[i].normal = simd_make_float3(static_cast<float>(nx),
                                                              static_cast<float>(ny),
                                                              static_cast<float>(nz));
            }
            return true;
        };

        switch (normals->t) {
            case tinyply::Type::FLOAT32:
                if (!assignNormals(float{})) {
                    return false;
                }
                break;
            case tinyply::Type::FLOAT64:
                if (!assignNormals(double{})) {
                    return false;
                }
                break;
            default:
                errorMessage = "PLY vertex normals must be stored as float or double";
                return false;
        }
    }

    if (texcoords) {
        if (texcoords->count != vertexCount) {
            errorMessage = "PLY texture coordinate count does not match position count";
            return false;
        }

        auto assignTexcoords = [&](auto typeTag) -> bool {
            using ValueType = decltype(typeTag);
            const ValueType* src = reinterpret_cast<const ValueType*>(texcoords->buffer.get());
            const size_t values = texcoords->buffer.size_bytes() / sizeof(ValueType);
            if (values < vertexCount * 2) {
                errorMessage = "PLY texture coordinate buffer is smaller than expected";
                return false;
            }
            for (size_t i = 0; i < vertexCount; ++i) {
                PumpEventsEvery(i);
                const ValueType u = src[i * 2 + 0];
                const ValueType v = src[i * 2 + 1];
                outMesh.vertices[i].uv = simd_make_float2(static_cast<float>(u),
                                                          static_cast<float>(v));
            }
            return true;
        };

        switch (texcoords->t) {
            case tinyply::Type::FLOAT32:
                if (!assignTexcoords(float{})) {
                    return false;
                }
                break;
            case tinyply::Type::FLOAT64:
                if (!assignTexcoords(double{})) {
                    return false;
                }
                break;
            default:
                errorMessage = "PLY texture coordinates must be stored as float or double";
                return false;
        }
    }

    const size_t faceCount = faces->count;
    if (faceCount == 0) {
        errorMessage = "PLY contains no faces";
        return false;
    }

    outMesh.indices.clear();

    auto appendFaces = [&](auto typeTag) -> bool {
        using IndexType = decltype(typeTag);
        const IndexType* src = reinterpret_cast<const IndexType*>(faces->buffer.get());
        const size_t valueCount = faces->buffer.size_bytes() / sizeof(IndexType);
        if (valueCount == 0) {
            errorMessage = "PLY face index buffer is empty";
            return false;
        }
        if (valueCount % faceCount != 0) {
            errorMessage = "PLY uses variable-length face lists which are not currently supported";
            return false;
        }

        const size_t vertsPerFace = valueCount / faceCount;
        if (vertsPerFace < 3) {
            errorMessage = "PLY face has fewer than three indices";
            return false;
        }

        outMesh.indices.reserve(faceCount * (vertsPerFace - 2) * 3);

        size_t offset = 0;
        for (size_t face = 0; face < faceCount; ++face) {
            PumpEventsEvery(face, 2048u);
            IndexType first = src[offset + 0];
            if constexpr (std::is_signed_v<IndexType>) {
                if (first < 0) {
                    errorMessage = "PLY face index is negative";
                    return false;
                }
            }
            if (static_cast<size_t>(first) >= vertexCount) {
                errorMessage = "PLY face index is out of range";
                return false;
            }

            for (size_t k = 1; k + 1 < vertsPerFace; ++k) {
                IndexType b = src[offset + k];
                IndexType c = src[offset + k + 1];

                if constexpr (std::is_signed_v<IndexType>) {
                    if (b < 0 || c < 0) {
                        errorMessage = "PLY face index is negative";
                        return false;
                    }
                }

                if (static_cast<size_t>(b) >= vertexCount || static_cast<size_t>(c) >= vertexCount) {
                    errorMessage = "PLY face index is out of range";
                    return false;
                }

                outMesh.indices.push_back(static_cast<uint32_t>(first));
                outMesh.indices.push_back(static_cast<uint32_t>(b));
                outMesh.indices.push_back(static_cast<uint32_t>(c));
            }

            offset += vertsPerFace;
        }

        return true;
    };

    switch (faces->t) {
        case tinyply::Type::UINT8:
            if (!appendFaces(uint8_t{})) {
                return false;
            }
            break;
        case tinyply::Type::INT8:
            if (!appendFaces(int8_t{})) {
                return false;
            }
            break;
        case tinyply::Type::UINT16:
            if (!appendFaces(uint16_t{})) {
                return false;
            }
            break;
        case tinyply::Type::INT16:
            if (!appendFaces(int16_t{})) {
                return false;
            }
            break;
        case tinyply::Type::UINT32:
            if (!appendFaces(uint32_t{})) {
                return false;
            }
            break;
        case tinyply::Type::INT32:
            if (!appendFaces(int32_t{})) {
                return false;
            }
            break;
        default:
            errorMessage = "PLY face indices must be 8/16/32-bit integers";
            return false;
    }

    for (size_t i = 0; i + 2 < outMesh.indices.size(); i += 3) {
        auto& v0 = outMesh.vertices[outMesh.indices[i + 0]];
        auto& v1 = outMesh.vertices[outMesh.indices[i + 1]];
        auto& v2 = outMesh.vertices[outMesh.indices[i + 2]];
        ApplyFallbackNormals(v0, v1, v2);
    }

    return true;
}

static simd::float4x4 MakeScaleMatrix(const simd::float3& scale) {
    simd::float4x4 matrix = matrix_identity_float4x4;
    matrix.columns[0] = simd_make_float4(scale.x, 0.0f, 0.0f, 0.0f);
    matrix.columns[1] = simd_make_float4(0.0f, scale.y, 0.0f, 0.0f);
    matrix.columns[2] = simd_make_float4(0.0f, 0.0f, scale.z, 0.0f);
    return matrix;
}

static simd::float4x4 MakeTranslationMatrix(const simd::float3& translation) {
    simd::float4x4 matrix = matrix_identity_float4x4;
    matrix.columns[3] = simd_make_float4(translation, 1.0f);
    return matrix;
}

static simd::float4x4 MakeRotationMatrix(const simd::float3& degreesEuler) {
    const float radX = degreesEuler.x * (kPi / 180.0f);
    const float radY = degreesEuler.y * (kPi / 180.0f);
    const float radZ = degreesEuler.z * (kPi / 180.0f);

    const float sx = std::sinf(radX);
    const float cx = std::cosf(radX);
    const float sy = std::sinf(radY);
    const float cy = std::cosf(radY);
    const float sz = std::sinf(radZ);
    const float cz = std::cosf(radZ);

    simd::float4x4 rotX = matrix_identity_float4x4;
    rotX.columns[1] = simd_make_float4(0.0f, cx, sx, 0.0f);
    rotX.columns[2] = simd_make_float4(0.0f, -sx, cx, 0.0f);

    simd::float4x4 rotY = matrix_identity_float4x4;
    rotY.columns[0] = simd_make_float4(cy, 0.0f, -sy, 0.0f);
    rotY.columns[2] = simd_make_float4(sy, 0.0f, cy, 0.0f);

    simd::float4x4 rotZ = matrix_identity_float4x4;
    rotZ.columns[0] = simd_make_float4(cz, sz, 0.0f, 0.0f);
    rotZ.columns[1] = simd_make_float4(-sz, cz, 0.0f, 0.0f);

    return simd_mul(simd_mul(rotZ, rotY), rotX);
}

static simd::float4x4 ComposeTransform(const simd::float3& translation,
                                       const simd::float3& rotationDegrees,
                                       const simd::float3& scale) {
    simd::float4x4 scaleMat = MakeScaleMatrix(scale);
    simd::float4x4 rotMat = MakeRotationMatrix(rotationDegrees);
    simd::float4x4 transMat = MakeTranslationMatrix(translation);
    return simd_mul(transMat, simd_mul(rotMat, scaleMat));
}

std::optional<fs::path> ResolveDefaultScenesDirectory() {
    auto findRepoAssetsFrom = [](fs::path start) -> std::optional<fs::path> {
        std::error_code ec;
        if (start.empty()) {
            return std::nullopt;
        }
        start = fs::weakly_canonical(start, ec);
        if (ec) {
            ec.clear();
        }
        for (fs::path probe = start; !probe.empty(); probe = probe.parent_path()) {
            fs::path gitMarker = probe / ".git";
            fs::path assetsDir = probe / "assets";
            if (fs::exists(gitMarker, ec) &&
                fs::exists(assetsDir, ec) &&
                fs::is_directory(assetsDir, ec)) {
                fs::path canonical = fs::canonical(assetsDir, ec);
                if (!ec) {
                    return canonical;
                }
                ec.clear();
            }
            fs::path parent = probe.parent_path();
            if (parent == probe) {
                break;
            }
        }
        return std::nullopt;
    };

    // Prefer repo-root assets during development to avoid stale copied assets
    // inside build directories.
    std::error_code ec;
    fs::path cwd = fs::current_path(ec);
    if (!ec) {
        // Walk up ancestors and prefer the first directory that looks like the repo root.
        if (auto repoAssets = findRepoAssetsFrom(cwd)) {
            return repoAssets;
        }

        // Fallback: use cwd/assets.
        fs::path candidate = cwd / "assets";
        if (fs::exists(candidate, ec) && fs::is_directory(candidate, ec)) {
            fs::path canonical = fs::canonical(candidate, ec);
            if (!ec) {
                return canonical;
            }
        }
    }

#if TARGET_OS_OSX
    @autoreleasepool {
        NSBundle* bundle = [NSBundle mainBundle];
        if (bundle) {
            NSString* bundlePath = [bundle bundlePath];
            if (bundlePath) {
                if (auto repoAssets = findRepoAssetsFrom(fs::path([bundlePath UTF8String]))) {
                    return repoAssets;
                }
            }
            NSString* resourcePath = [bundle resourcePath];
            if (resourcePath) {
                fs::path candidate([resourcePath UTF8String]);
                candidate /= "assets";
                std::error_code bundleEc;
                if (fs::exists(candidate, bundleEc) && fs::is_directory(candidate, bundleEc)) {
                    fs::path canonical = fs::canonical(candidate, bundleEc);
                    if (!bundleEc) {
                        return canonical;
                    }
                }
            }
        }
    }
#endif

    return std::nullopt;
}

}  // namespace

namespace PathTracer {

SceneManager::SceneManager() {
    if (auto defaultDir = ResolveDefaultScenesDirectory()) {
        setSceneDirectory(defaultDir->string());
    } else {
        refresh(nullptr);
    }
}

SceneManager::SceneManager(std::string scenesDirectory) {
    setSceneDirectory(scenesDirectory);
}

bool SceneManager::setSceneDirectory(const std::string& directory, std::string* errorMessage) {
    std::error_code ec;
    fs::path absolute;
    if (!directory.empty()) {
        absolute = fs::weakly_canonical(fs::path(directory), ec);
        if (ec) {
            if (errorMessage) {
                *errorMessage = "Failed to canonicalize scenes directory: " + directory;
            }
            return false;
        }
        if (!fs::exists(absolute, ec) || !fs::is_directory(absolute, ec)) {
            if (errorMessage) {
                *errorMessage = "Scene directory does not exist or is not a directory: " +
                                absolute.string();
            }
            return false;
        }
        m_sceneDirectory = absolute.string();
    } else {
        m_sceneDirectory.clear();
    }
    return refresh(errorMessage);
}

bool SceneManager::refresh(std::string* errorMessage) {
    return discoverScenes(errorMessage);
}

const SceneManager::SceneInfo* SceneManager::currentScene() const {
    if (auto it = m_sceneIndexById.find(m_currentSceneId); it != m_sceneIndexById.end()) {
        return &m_scenes[it->second];
    }
    return nullptr;
}

bool SceneManager::loadScene(const std::string& identifier,
                             SceneResources& resources,
                             RenderSettings& inOutSettings,
                             std::string* errorMessage) {
    const SceneInfo* info = findScene(identifier);
    if (!info) {
        if (errorMessage) {
            *errorMessage = "Unknown scene identifier: " + identifier;
        }
        return false;
    }

    if (!loadSceneFromPath(info->filePath, resources, inOutSettings, errorMessage)) {
        return false;
    }

    m_currentSceneId = identifier;
    return true;
}

bool SceneManager::loadSceneFromPath(const std::string& path,
                                     SceneResources& resources,
                                     RenderSettings& inOutSettings,
                                     std::string* errorMessage) {
    StagedLoadState state{};
    std::string beginError;
    if (!beginStagedLoadSceneFromPath(path, resources, inOutSettings, state, &beginError)) {
        if (errorMessage) {
            *errorMessage = beginError;
        }
        return false;
    }

    std::string continueError;
    while (true) {
        const StagedLoadStatus status =
            continueStagedLoadScene(state, resources, inOutSettings, std::numeric_limits<size_t>::max(), &continueError);
        if (status == StagedLoadStatus::Complete) {
            return true;
        }
        if (status == StagedLoadStatus::Failed) {
            resources.clear();
            if (errorMessage) {
                // A refusal (O97) names the scene itself and is not a parse error.
                *errorMessage = state.refused ? continueError : "Failed parsing scene '" + path + "': " + continueError;
            }
            return false;
        }
    }
}

void ResetPerSceneRenderSettings(RenderSettings& settings) {
    const RenderSettings defaults{};
    settings.cameraControlMode = defaults.cameraControlMode;
    settings.firstPersonCameraPosition = defaults.firstPersonCameraPosition;
    settings.firstPersonMoveSpeed = defaults.firstPersonMoveSpeed;
    settings.cameraVerticalFov = defaults.cameraVerticalFov;
    settings.cameraDefocusAngle = defaults.cameraDefocusAngle;
    settings.cameraFocusDistance = defaults.cameraFocusDistance;
    settings.explicitCameraEnabled = defaults.explicitCameraEnabled;
    settings.explicitCameraPosition = defaults.explicitCameraPosition;
    settings.explicitCameraForward = defaults.explicitCameraForward;
    settings.explicitCameraUp = defaults.explicitCameraUp;
    settings.backgroundMode = defaults.backgroundMode;
    settings.backgroundColor = defaults.backgroundColor;
    settings.environmentMapPath = defaults.environmentMapPath;
    settings.environmentRotation = defaults.environmentRotation;
    settings.environmentIntensity = defaults.environmentIntensity;
    settings.environmentBackgroundScale = defaults.environmentBackgroundScale;
    settings.environmentSunClamp = defaults.environmentSunClamp;
    settings.fireflyClampEnabled = defaults.fireflyClampEnabled;
    settings.fireflyClampFactor = defaults.fireflyClampFactor;
    settings.fireflyClampFloor = defaults.fireflyClampFloor;
    settings.fireflyClampMode = defaults.fireflyClampMode;
    settings.fireflyClampMaxContribution = defaults.fireflyClampMaxContribution;
    settings.throughputClamp = defaults.throughputClamp;
    settings.minSpecularPdf = defaults.minSpecularPdf;
    settings.renderWidth = defaults.renderWidth;
    settings.renderHeight = defaults.renderHeight;
    settings.enableSoftwareRayTracing = defaults.enableSoftwareRayTracing;
    settings.enableRussianRoulette = defaults.enableRussianRoulette;
    settings.sourceTransport = defaults.sourceTransport;
    settings.sourceRayEpsilon = defaults.sourceRayEpsilon;
    settings.denoiseMirrorGuides = defaults.denoiseMirrorGuides;
    settings.denoiseTransmissionGuides = defaults.denoiseTransmissionGuides;
    // glTF load options describe how this scene's assets are read; an interactive scene switch must not
    // inherit them from the previous scene (e.g. San Miguel's gltfFlipTexcoordV=1 scrambling the next asset).
    settings.gltfViewerCompatibilityMode = defaults.gltfViewerCompatibilityMode;
    settings.gltfThinWalledFallback = defaults.gltfThinWalledFallback;
    settings.gltfEmissiveScale = defaults.gltfEmissiveScale;
    settings.gltfCompatForceLinearBaseColor = defaults.gltfCompatForceLinearBaseColor;
    settings.gltfCompatForceLinearEmissive = defaults.gltfCompatForceLinearEmissive;
    settings.gltfCompatFlipTexcoordV = defaults.gltfCompatFlipTexcoordV;
    // The direct-light mode is the scene's too: a scene without the token gets the default, not the previous scene's.
    settings.directLightMode = defaults.directLightMode;
    // So are the subsurface mode, its step limit and the walk roulette: only scene tokens set them.
    settings.sssMode = defaults.sssMode;
    settings.sssMaxSteps = defaults.sssMaxSteps;
    settings.sssWalkRoulette = defaults.sssWalkRoulette;
    // So are the spectral mode, the dispersion strength and the wavelengths per path (the renderer tokens spectralMode,
    // spectralDispersionStrength and spectralWavelengthsPerPath): a scene without them renders RGB. The --spectral*
    // flags of PathTracerHeadless and of the window apply after the scene's tokens.
    settings.spectralRenderingMode = defaults.spectralRenderingMode;
    settings.spectralDispersionStrength = defaults.spectralDispersionStrength;
    settings.spectralWavelengthsPerPath = defaults.spectralWavelengthsPerPath;
    // Only the scene's own maxDepth token sets this. maxDepth itself is not reset here: headless keeps its own value,
    // and a window scene load replaces it with the scene's or the viewport's depth.
    settings.maxDepthFromScene = defaults.maxDepthFromScene;
}

bool SceneManager::beginStagedLoadSceneFromPath(const std::string& path,
                                                SceneResources& resources,
                                                RenderSettings& inOutSettings,
                                                StagedLoadState& state,
                                                std::string* errorMessage) {
    std::ifstream stream(path);
    if (!stream.is_open()) {
        if (errorMessage) {
            *errorMessage = "Failed to open scene file: " + path;
        }
        return false;
    }

    ClearSceneMeshLoadCache();
    resources.clear();
    state = StagedLoadState{};
    state.scenePath = path;
    state.sceneDirectoryOverride = m_sceneDirectory;
    state.parsedSettings = inOutSettings;
    ResetPerSceneRenderSettings(state.parsedSettings);

    const fs::path directScenePath(path);
    std::string extensionLower = directScenePath.extension().string();
    std::transform(extensionLower.begin(),
                   extensionLower.end(),
                   extensionLower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (extensionLower == ".gltf" || extensionLower == ".glb") {
        state.sceneDirectoryOverride = directScenePath.parent_path().string();
        state.directives.emplace_back(1u,
                                      "mesh path=\"" + directScenePath.filename().string() + "\"");
        if (SceneLoadDiagnosticsEnabled()) {
            std::fprintf(stderr,
                         "[SceneDiag] directAssetRoute scene='%s' route=gltf_mesh_directive directives=%zu\n",
                         path.c_str(),
                         state.directives.size());
        }
        return true;
    }

    std::string line;
    size_t lineNumber = 0;
    std::string pending;
    size_t pendingStartLine = 0;
    while (std::getline(stream, line)) {
        ++lineNumber;
        std::string trimmed = trim(line);
        if (trimmed.empty() || trimmed[0] == '#') {
            if (!pending.empty()) {
                state.directives.emplace_back(pendingStartLine == 0 ? lineNumber : pendingStartLine, pending);
                pending.clear();
                pendingStartLine = 0;
            }
            continue;
        }

        bool continuation = false;
        if (!trimmed.empty() && trimmed.back() == '\\') {
            continuation = true;
            trimmed.pop_back();
            trimmed = trim(trimmed);
        }

        if (!trimmed.empty()) {
            if (pending.empty()) {
                pending = trimmed;
                pendingStartLine = lineNumber;
            } else {
                pending.append(" ");
                pending.append(trimmed);
            }
        }

        if (!continuation && !pending.empty()) {
            state.directives.emplace_back(pendingStartLine, pending);
            pending.clear();
            pendingStartLine = 0;
        }
    }

    if (!pending.empty()) {
        state.directives.emplace_back(pendingStartLine == 0 ? lineNumber : pendingStartLine, pending);
    }

    if (SceneLoadDiagnosticsEnabled()) {
        std::fprintf(stderr,
                     "[SceneDiag] beginParse scene='%s' directives=%zu\n",
                     path.c_str(),
                     state.directives.size());
    }

    return true;
}

SceneManager::StagedLoadStatus SceneManager::continueStagedLoadScene(StagedLoadState& state,
                                                                     SceneResources& resources,
                                                                     RenderSettings& inOutSettings,
                                                                     size_t maxDirectives,
                                                                     std::string* errorMessage) const {
    auto flushDirective = [&](const std::string& content, size_t startLine, std::string& localError) -> bool {
        if (content.empty()) {
            return true;
        }

        auto tokens = tokenize(content);
        auto keywordIt = tokens.find(kKeywordToken);
        if (keywordIt == tokens.end()) {
            return true;
        }

        const std::string& keyword = keywordIt->second;
        bool success = false;

        if (keyword == "camera") {
            success = parseCamera(tokens, state.parsedSettings, localError);
            if (success) {
                state.sawExplicitCameraDirective = true;
            }
        } else if (keyword == "renderer") {
            success = parseRenderer(tokens, state.parsedSettings, localError, &state.deprecationNoted);
        } else if (keyword == "background") {
            success = parseBackground(tokens, state.parsedSettings, localError, state.sceneDirectoryOverride);
        } else if (keyword == "material") {
            success = parseMaterial(tokens,
                                    resources,
                                    localError,
                                    state.materialIndicesByName,
                                    state.sceneDirectoryOverride);
        } else if (keyword == "sphere") {
            success = parseSphere(tokens, resources, localError);
        } else if (keyword == "box") {
            success = parseBox(tokens, resources, localError);
        } else if (keyword == "rectangle" || keyword == "rect") {
            success = parseRectangle(tokens, resources, localError);
        } else if (keyword == "disk") {
            success = parseDisk(tokens, resources, localError);
        } else if (keyword == "reference_point") {
            success = parseReferencePoint(tokens, resources, localError);
        } else if (keyword == "sun" || keyword == "directional" || keyword == "distant") {
            success = parseDirectionalLight(tokens, resources, localError);
        } else if (keyword == "mesh") {
            success = parseMesh(tokens,
                                resources,
                                localError,
                                state.parsedSettings,
                                !state.sawExplicitCameraDirective,
                                state.sceneDirectoryOverride,
                                state.materialIndicesByName);
        } else {
            return true;
        }

        if (!success) {
            std::ostringstream oss;
            oss << "line " << startLine << ": " << localError;
            localError = oss.str();
        }
        return success;
    };

    if (state.nextDirective >= state.directives.size()) {
        if (!RefusePbrCutoutsWithSourceNull(resources, state.scenePath, errorMessage)) {
            state.refused = true;
            // A failed load keeps none of the scene: the window's staged loader does not clear its CPU copy.
            resources.clear();
            return StagedLoadStatus::Failed;
        }
        inOutSettings = state.parsedSettings;
        if (SceneLoadDiagnosticsEnabled()) {
            const MeshDirectiveStats stats = CollectMeshDirectiveStats(resources);
            std::fprintf(stderr,
                         "[SceneDiag] parseComplete scene='%s' materials=%u meshes=%u vertices=%llu indices=%llu triangles=%llu\n",
                         state.scenePath.c_str(),
                         resources.materialCount(),
                         stats.meshCount,
                         static_cast<unsigned long long>(stats.vertexCount),
                         static_cast<unsigned long long>(stats.indexCount),
                         static_cast<unsigned long long>(stats.triangleCount));
        }
        return StagedLoadStatus::Complete;
    }

    const size_t limit = std::max<size_t>(1u, maxDirectives);
    size_t processed = 0u;
    while (state.nextDirective < state.directives.size() && processed < limit) {
        const auto& directive = state.directives[state.nextDirective];
        std::string localError;
        if (!flushDirective(directive.second, directive.first, localError)) {
            if (errorMessage) {
                *errorMessage = localError;
            }
            resources.clear();
            return StagedLoadStatus::Failed;
        }
        ++state.nextDirective;
        ++processed;
    }

    if (state.nextDirective >= state.directives.size()) {
        if (!RefusePbrCutoutsWithSourceNull(resources, state.scenePath, errorMessage)) {
            state.refused = true;
            // A failed load keeps none of the scene: the window's staged loader does not clear its CPU copy.
            resources.clear();
            return StagedLoadStatus::Failed;
        }
        inOutSettings = state.parsedSettings;
        if (SceneLoadDiagnosticsEnabled()) {
            const MeshDirectiveStats stats = CollectMeshDirectiveStats(resources);
            std::fprintf(stderr,
                         "[SceneDiag] parseComplete scene='%s' materials=%u meshes=%u vertices=%llu indices=%llu triangles=%llu\n",
                         state.scenePath.c_str(),
                         resources.materialCount(),
                         stats.meshCount,
                         static_cast<unsigned long long>(stats.vertexCount),
                         static_cast<unsigned long long>(stats.indexCount),
                         static_cast<unsigned long long>(stats.triangleCount));
        }
        return StagedLoadStatus::Complete;
    }

    return StagedLoadStatus::InProgress;
}

bool SceneManager::discoverScenes(std::string* errorMessage) {
    m_scenes.clear();
    m_sceneIndexById.clear();

    if (m_sceneDirectory.empty()) {
        return true;
    }

    std::error_code ec;
    fs::path directoryPath(m_sceneDirectory);
    if (!fs::exists(directoryPath, ec) || !fs::is_directory(directoryPath, ec)) {
        if (errorMessage) {
            *errorMessage = "Scene directory is not accessible: " + m_sceneDirectory;
        }
        return false;
    }

    std::vector<SceneInfo> discovered;
    for (const auto& entry : fs::directory_iterator(directoryPath, ec)) {
        if (ec) {
            break;
        }
        if (!entry.is_regular_file()) {
            continue;
        }
        const fs::path& filePath = entry.path();
        if (filePath.extension() != ".scene") {
            continue;
        }
        const std::string sceneId = filePath.stem().string();
        // Keep the four Emerald reference views in the picker. Lighting and
        // camera probes remain loadable by an explicit .scene file path.
        if (sceneId.rfind("emerald_square_", 0) == 0 &&
            sceneId.find("_probe") != std::string::npos) {
            continue;
        }

        SceneInfo info{};
        fs::path absolutePath = fs::absolute(filePath, ec);
        std::string pathString;
        if (!ec) {
            pathString = absolutePath.string();
        } else {
            ec.clear();
            pathString = filePath.string();
        }
        info.filePath = std::move(pathString);
        info.identifier = sceneId;
        info.displayName = readDisplayName(info.filePath);
        if (info.displayName.empty()) {
            info.displayName = info.identifier;
        }

        discovered.push_back(std::move(info));
    }

    if (ec) {
        if (errorMessage) {
            *errorMessage = "Failed iterating scene directory: " + ec.message();
        }
        return false;
    }

    std::sort(discovered.begin(), discovered.end(), [](const SceneInfo& a, const SceneInfo& b) {
        return a.displayName < b.displayName;
    });

    m_scenes = std::move(discovered);
    for (size_t i = 0; i < m_scenes.size(); ++i) {
        m_sceneIndexById[m_scenes[i].identifier] = i;
    }
    return true;
}

bool SceneManager::parseScene(std::istream& stream,
                              SceneResources& resources,
                              RenderSettings& inOutSettings,
                              std::string& errorMessage) const {
    ClearSceneMeshLoadCache();

    std::string line;
    size_t lineNumber = 0;
    std::string pending;
    size_t pendingStartLine = 0;
    bool sawExplicitCameraDirective = false;
    bool deprecationNoted = false;
    std::unordered_map<std::string, uint32_t> materialIndicesByName;

    auto flush = [&](const std::string& content, size_t startLine) -> bool {
        if (content.empty()) {
            return true;
        }

        auto tokens = tokenize(content);
        auto keywordIt = tokens.find(kKeywordToken);
        if (keywordIt == tokens.end()) {
            return true;
        }

        const std::string& keyword = keywordIt->second;
        std::string localError;
        bool success = false;

        if (keyword == "camera") {
            success = parseCamera(tokens, inOutSettings, localError);
            if (success) {
                sawExplicitCameraDirective = true;
            }
        } else if (keyword == "renderer") {
            success = parseRenderer(tokens, inOutSettings, localError, &deprecationNoted);
        } else if (keyword == "background") {
            success = parseBackground(tokens, inOutSettings, localError, m_sceneDirectory);
        } else if (keyword == "material") {
            success = parseMaterial(tokens,
                                    resources,
                                    localError,
                                    materialIndicesByName,
                                    m_sceneDirectory);
        } else if (keyword == "sphere") {
            success = parseSphere(tokens, resources, localError);
        } else if (keyword == "box") {
            success = parseBox(tokens, resources, localError);
        } else if (keyword == "rectangle" || keyword == "rect") {
            success = parseRectangle(tokens, resources, localError);
        } else if (keyword == "disk") {
            success = parseDisk(tokens, resources, localError);
        } else if (keyword == "reference_point") {
            success = parseReferencePoint(tokens, resources, localError);
        } else if (keyword == "sun" || keyword == "directional" || keyword == "distant") {
            success = parseDirectionalLight(tokens, resources, localError);
        } else if (keyword == "mesh") {
            success = parseMesh(tokens,
                                resources,
                                localError,
                                inOutSettings,
                                !sawExplicitCameraDirective,
                                m_sceneDirectory,
                                materialIndicesByName);
        } else {
            return true;
        }

        if (!success) {
            std::ostringstream oss;
            oss << "line " << startLine << ": " << localError;
            errorMessage = oss.str();
        }
        return success;
    };

    while (std::getline(stream, line)) {
        ++lineNumber;
        std::string trimmed = trim(line);
        if (trimmed.empty() || trimmed[0] == '#') {
            if (!pending.empty()) {
                if (!flush(pending, pendingStartLine == 0 ? lineNumber : pendingStartLine)) {
                    return false;
                }
                pending.clear();
                pendingStartLine = 0;
            }
            continue;
        }

        bool continuation = false;
        if (!trimmed.empty() && trimmed.back() == '\\') {
            continuation = true;
            trimmed.pop_back();
            trimmed = trim(trimmed);
        }

        if (!trimmed.empty()) {
            if (pending.empty()) {
                pending = trimmed;
                pendingStartLine = lineNumber;
            } else {
                pending.append(" ");
                pending.append(trimmed);
            }
        }

        if (continuation) {
            continue;
        }

        if (!pending.empty()) {
            if (!flush(pending, pendingStartLine)) {
                return false;
            }
            pending.clear();
            pendingStartLine = 0;
        }
    }

    if (!pending.empty()) {
        if (!flush(pending, pendingStartLine == 0 ? lineNumber : pendingStartLine)) {
            return false;
        }
    }

    return true;
}

std::unordered_map<std::string, std::string> SceneManager::tokenize(const std::string& line) {
    std::unordered_map<std::string, std::string> tokens;

    size_t cursor = 0u;
    auto skipWhitespace = [&]() {
        while (cursor < line.size() &&
               std::isspace(static_cast<unsigned char>(line[cursor]))) {
            ++cursor;
        }
    };
    skipWhitespace();
    const size_t keywordStart = cursor;
    while (cursor < line.size() &&
           !std::isspace(static_cast<unsigned char>(line[cursor]))) {
        ++cursor;
    }
    if (cursor == keywordStart) {
        return tokens;
    }

    tokens.emplace(kKeywordToken, line.substr(keywordStart, cursor - keywordStart));
    while (cursor < line.size()) {
        skipWhitespace();
        if (cursor >= line.size()) {
            break;
        }
        const size_t keyStart = cursor;
        while (cursor < line.size() &&
               line[cursor] != '=' &&
               !std::isspace(static_cast<unsigned char>(line[cursor]))) {
            ++cursor;
        }
        if (cursor >= line.size() || line[cursor] != '=') {
            while (cursor < line.size() &&
                   !std::isspace(static_cast<unsigned char>(line[cursor]))) {
                ++cursor;
            }
            continue;
        }
        std::string key = line.substr(keyStart, cursor - keyStart);
        ++cursor;
        std::string value;
        if (cursor < line.size() && line[cursor] == '"') {
            ++cursor;
            const size_t valueStart = cursor;
            while (cursor < line.size() && line[cursor] != '"') {
                ++cursor;
            }
            value = line.substr(valueStart, cursor - valueStart);
            if (cursor < line.size() && line[cursor] == '"') {
                ++cursor;
            }
        } else {
            const size_t valueStart = cursor;
            while (cursor < line.size() &&
                   !std::isspace(static_cast<unsigned char>(line[cursor]))) {
                ++cursor;
            }
            value = line.substr(valueStart, cursor - valueStart);
        }
        tokens[std::move(key)] = std::move(value);
    }

    return tokens;
}

std::string SceneManager::trim(const std::string& value) {
    size_t start = 0;
    size_t end = value.size();
    while (start < end && std::isspace(static_cast<unsigned char>(value[start]))) {
        ++start;
    }
    while (end > start && std::isspace(static_cast<unsigned char>(value[end - 1]))) {
        --end;
    }
    return value.substr(start, end - start);
}

bool SceneManager::parseFloat(const std::string& value, float& out) {
    std::string trimmed = trim(value);
    if (trimmed.empty()) {
        return false;
    }

    char* end = nullptr;
    errno = 0;
    float parsed = std::strtof(trimmed.c_str(), &end);
    if (errno != 0 || end == trimmed.c_str()) {
        return false;
    }

    while (end && *end != '\0') {
        if (!std::isspace(static_cast<unsigned char>(*end))) {
            return false;
        }
        ++end;
    }

    out = parsed;
    return true;
}

bool SceneManager::parseUInt(const std::string& value, uint32_t& out) {
    std::string trimmed = trim(value);
    if (trimmed.empty()) {
        return false;
    }

    char* end = nullptr;
    errno = 0;
    unsigned long parsed = std::strtoul(trimmed.c_str(), &end, 10);
    if (errno != 0 || end == trimmed.c_str()) {
        return false;
    }

    while (end && *end != '\0') {
        if (!std::isspace(static_cast<unsigned char>(*end))) {
            return false;
        }
        ++end;
    }

    if (parsed > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(parsed);
    return true;
}

bool SceneManager::parseFloat2(const std::string& value, simd::float2& out) {
    std::istringstream stream(value);
    std::string component;
    float components[2] = {0.0f, 0.0f};
    int index = 0;

    while (std::getline(stream, component, ',')) {
        if (index >= 2) {
            return false;
        }
        if (!parseFloat(component, components[index])) {
            return false;
        }
        ++index;
    }

    if (index != 2) {
        return false;
    }

    out = simd_make_float2(components[0], components[1]);
    return true;
}

bool SceneManager::parseFloat3(const std::string& value, simd::float3& out) {
    std::istringstream stream(value);
    std::string component;
    float components[3] = {0.0f, 0.0f, 0.0f};
    int index = 0;

    while (std::getline(stream, component, ',')) {
        if (index >= 3) {
            return false;
        }
        if (!parseFloat(component, components[index])) {
            return false;
        }
        ++index;
    }

    if (index != 3) {
        return false;
    }

    out = simd_make_float3(components[0], components[1], components[2]);
    return true;
}

bool SceneManager::parseFloatRange(const std::string& value,
                                   float& outMin,
                                   float& outMax,
                                   bool& outIsFixed) {
    std::string trimmed = trim(value);
    if (trimmed.empty()) {
        return false;
    }

    auto commaPos = trimmed.find(',');
    if (commaPos == std::string::npos) {
        if (!parseFloat(trimmed, outMin)) {
            return false;
        }
        outMax = outMin;
        outIsFixed = true;
        return true;
    }

    std::string first = trimmed.substr(0, commaPos);
    std::string second = trimmed.substr(commaPos + 1);
    if (!parseFloat(first, outMin)) {
        return false;
    }
    if (!parseFloat(second, outMax)) {
        return false;
    }

    if (outMin > outMax) {
        std::swap(outMin, outMax);
    }

    outIsFixed = std::fabs(outMax - outMin) < 1e-6f;
    return true;
}

bool SceneManager::parseMaterialType(const std::string& value,
                                     PathTracerShaderTypes::MaterialType& out) {
    std::string lower;
    lower.reserve(value.size());
    for (char ch : value) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }

    if (lower == "lambert" || lower == "lambertian") {
        out = PathTracerShaderTypes::MaterialType::Lambertian;
        return true;
    }
    if (lower == "metal" || lower == "metallic") {
        out = PathTracerShaderTypes::MaterialType::Metal;
        return true;
    }
    if (lower == "dielectric" || lower == "glass") {
        out = PathTracerShaderTypes::MaterialType::Dielectric;
        return true;
    }
    if (lower == "diffuse_light" || lower == "light" || lower == "emissive") {
        out = PathTracerShaderTypes::MaterialType::DiffuseLight;
        return true;
    }
    if (lower == "plastic") {
        out = PathTracerShaderTypes::MaterialType::Plastic;
        return true;
    }
    if (lower == "sss" || lower == "subsurface") {
        out = PathTracerShaderTypes::MaterialType::Subsurface;
        return true;
    }
    if (lower == "carpaint" || lower == "car_paint" || lower == "automotive") {
        out = PathTracerShaderTypes::MaterialType::CarPaint;
        return true;
    }
    if (lower == "pbr" || lower == "pbr_mr" || lower == "pbrmetallicroughness") {
        out = PathTracerShaderTypes::MaterialType::PbrMetallicRoughness;
        return true;
    }

    return false;
}

bool SceneManager::parseCamera(const std::unordered_map<std::string, std::string>& tokens,
                               RenderSettings& inOutSettings,
                               std::string& errorMessage) {
    bool explicitCameraTokenSeen = false;
    bool explicitPositionSeen = false;
    bool explicitForwardSeen = false;
    bool explicitTargetSeen = false;
    if (auto it = tokens.find("position"); it != tokens.end()) {
        simd::float3 position{};
        if (!parseFloat3(it->second, position)) {
            errorMessage = "camera position expects three comma-separated floats";
            return false;
        }
        inOutSettings.explicitCameraPosition = position;
        explicitPositionSeen = true;
        explicitCameraTokenSeen = true;
    }

    if (auto it = tokens.find("forward"); it != tokens.end()) {
        simd::float3 forward{};
        if (!parseFloat3(it->second, forward)) {
            errorMessage = "camera forward expects three comma-separated floats";
            return false;
        }
        inOutSettings.explicitCameraForward = forward;
        explicitForwardSeen = true;
        explicitCameraTokenSeen = true;
    }

    if (auto it = tokens.find("up"); it != tokens.end()) {
        simd::float3 up{};
        if (!parseFloat3(it->second, up)) {
            errorMessage = "camera up expects three comma-separated floats";
            return false;
        }
        inOutSettings.explicitCameraUp = up;
        explicitCameraTokenSeen = true;
    }

    if (auto it = tokens.find("target"); it != tokens.end()) {
        simd::float3 target{};
        if (!parseFloat3(it->second, target)) {
            errorMessage = "camera target expects three comma-separated floats";
            return false;
        }
        inOutSettings.cameraTarget = target;
        explicitTargetSeen = true;
    }

    if (auto it = tokens.find("distance"); it != tokens.end()) {
        float distance = 0.0f;
        if (!parseFloat(it->second, distance)) {
            errorMessage = "camera distance expects a float";
            return false;
        }
        inOutSettings.cameraDistance = std::max(distance, 0.0f);
    }

    if (auto it = tokens.find("yaw"); it != tokens.end()) {
        float yaw = 0.0f;
        if (!parseFloat(it->second, yaw)) {
            errorMessage = "camera yaw expects a float (radians)";
            return false;
        }
        inOutSettings.cameraYaw = yaw;
    }

    if (auto it = tokens.find("pitch"); it != tokens.end()) {
        float pitch = 0.0f;
        if (!parseFloat(it->second, pitch)) {
            errorMessage = "camera pitch expects a float (radians)";
            return false;
        }
        inOutSettings.cameraPitch = pitch;
    }

    if (auto it = tokens.find("vfov"); it != tokens.end()) {
        float vfov = 0.0f;
        if (!parseFloat(it->second, vfov)) {
            errorMessage = "camera vfov expects a float (degrees)";
            return false;
        }
        inOutSettings.cameraVerticalFov = vfov;
    }

    if (auto it = tokens.find("defocusAngle"); it != tokens.end()) {
        float defocus = 0.0f;
        if (!parseFloat(it->second, defocus)) {
            errorMessage = "camera defocusAngle expects a float (degrees)";
            return false;
        }
        inOutSettings.cameraDefocusAngle = std::max(defocus, 0.0f);
    }

    if (explicitPositionSeen && explicitTargetSeen && !explicitForwardSeen) {
        const simd::float3 forward =
            inOutSettings.cameraTarget - inOutSettings.explicitCameraPosition;
        const float forwardLenSq = simd::dot(forward, forward);
        if (forwardLenSq > 1.0e-12f && std::isfinite(forwardLenSq)) {
            inOutSettings.explicitCameraForward = forward / std::sqrt(forwardLenSq);
        }
        explicitCameraTokenSeen = true;
    }

    if (explicitPositionSeen && explicitTargetSeen) {
        DeriveOrbitCameraFromPositionTarget(inOutSettings,
                                            inOutSettings.explicitCameraPosition,
                                            inOutSettings.cameraTarget);
    }

    if (explicitCameraTokenSeen) {
        inOutSettings.explicitCameraEnabled = true;
    }

    if (auto it = tokens.find("focusDist"); it != tokens.end()) {
        float focus = 0.0f;
        if (!parseFloat(it->second, focus)) {
            errorMessage = "camera focusDist expects a float";
            return false;
        }
        inOutSettings.cameraFocusDistance = focus;
    }

    return true;
}

bool SceneManager::parseRenderer(const std::unordered_map<std::string, std::string>& tokens,
                                 RenderSettings& inOutSettings,
                                 std::string& errorMessage,
                                 bool* deprecationNoted) {
    if (auto it = tokens.find("samplesPerFrame"); it != tokens.end()) {
        uint32_t value = 0;
        if (!parseUInt(it->second, value)) {
            errorMessage = "renderer samplesPerFrame expects an integer";
            return false;
        }
        inOutSettings.samplesPerFrame = std::max<uint32_t>(1, value);
    }

    if (auto it = tokens.find("width"); it != tokens.end()) {
        uint32_t value = 0;
        if (!parseUInt(it->second, value)) {
            errorMessage = "renderer width expects an integer";
            return false;
        }
        inOutSettings.renderWidth = std::max<uint32_t>(value, 8u);
    }

    if (auto it = tokens.find("height"); it != tokens.end()) {
        uint32_t value = 0;
        if (!parseUInt(it->second, value)) {
            errorMessage = "renderer height expects an integer";
            return false;
        }
        inOutSettings.renderHeight = std::max<uint32_t>(value, 8u);
    }

    if (auto it = tokens.find("maxDepth"); it != tokens.end()) {
        uint32_t value = 0;
        if (!parseUInt(it->second, value)) {
            errorMessage = "renderer maxDepth expects an integer";
            return false;
        }
        inOutSettings.maxDepth = value;
        inOutSettings.maxDepthFromScene = true;
    }

    if (auto it = tokens.find("tonemap"); it != tokens.end()) {
        uint32_t value = 0;
        if (!parseUInt(it->second, value)) {
            errorMessage = "renderer tonemap expects an integer";
            return false;
        }
        inOutSettings.tonemapMode = std::max<uint32_t>(1u, std::min<uint32_t>(value, 6u));
    }

    if (auto it = tokens.find("exposure"); it != tokens.end()) {
        float exposure = 0.0f;
        if (!parseFloat(it->second, exposure)) {
            errorMessage = "renderer exposure expects a float";
            return false;
        }
        inOutSettings.exposure = exposure;
    }

    if (auto it = tokens.find("envRotation"); it != tokens.end()) {
        float rotationDegrees = 0.0f;
        if (!parseFloat(it->second, rotationDegrees)) {
            errorMessage = "renderer envRotation expects a float (degrees)";
            return false;
        }
        inOutSettings.environmentRotation = rotationDegrees * (kPi / 180.0f);
    }

    if (auto it = tokens.find("envIntensity"); it != tokens.end()) {
        float intensity = 0.0f;
        if (!parseFloat(it->second, intensity)) {
            errorMessage = "renderer envIntensity expects a float";
            return false;
        }
        inOutSettings.environmentIntensity = std::max(intensity, 0.0f);
    }

    // Reference capture calibration affects depth-zero HDR misses only.
    if (auto it = tokens.find("envBackgroundScale"); it != tokens.end()) {
        float scale = 1.0f;
        if (!parseFloat(it->second, scale) || !std::isfinite(scale) || scale < 0.0f) {
            errorMessage = "renderer envBackgroundScale expects a finite nonnegative float";
            return false;
        }
        inOutSettings.environmentBackgroundScale = scale;
    }

    if (auto it = tokens.find("envSunClamp"); it != tokens.end()) {
        float clampLuminance = 0.0f;
        if (!parseFloat(it->second, clampLuminance) || !std::isfinite(clampLuminance) ||
            clampLuminance < 0.0f) {
            errorMessage = "renderer envSunClamp expects a finite nonnegative float";
            return false;
        }
        inOutSettings.environmentSunClamp = clampLuminance;
    }

    if (auto it = tokens.find("directLightMode"); it != tokens.end()) {
        std::string lower;
        lower.reserve(it->second.size());
        for (char ch : it->second) {
            lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
        if (lower == "legacy" || lower == "legacy_rect") {
            inOutSettings.directLightMode = RenderSettings::DirectLightMode::LegacyRect;
        } else if (lower == "baseline_emissive" || lower == "emissive") {
            inOutSettings.directLightMode = RenderSettings::DirectLightMode::BaselineEmissive;
        } else if (lower == "ris") {
            inOutSettings.directLightMode = RenderSettings::DirectLightMode::Ris;
        } else if (lower == "ris_spatial" || lower == "spatial_ris") {
            inOutSettings.directLightMode = RenderSettings::DirectLightMode::RisSpatialReuse;
        } else if (lower == "ris_temporal" || lower == "temporal_ris") {
            inOutSettings.directLightMode = RenderSettings::DirectLightMode::RisTemporalReuse;
        } else if (lower == "ris_world" || lower == "world_ris") {
            inOutSettings.directLightMode = RenderSettings::DirectLightMode::RisWorldReuse;
        } else if (lower == "ris_regir" || lower == "regir") {
            inOutSettings.directLightMode = RenderSettings::DirectLightMode::RisRegirCache;
        } else if (lower == "restir_di") {
            inOutSettings.directLightMode = RenderSettings::DirectLightMode::RestirDi;
        } else if (lower == "restir_di_regir_hybrid" || lower == "restir_regir_hybrid") {
            inOutSettings.directLightMode = RenderSettings::DirectLightMode::RestirDiRegirHybrid;
        } else {
            errorMessage = "renderer directLightMode expects legacy, baseline_emissive, ris, ris_spatial, ris_temporal, ris_world, ris_regir, restir_di, or restir_di_regir_hybrid";
            return false;
        }
    }

    if (auto it = tokens.find("risCandidateCount"); it != tokens.end()) {
        uint32_t value = 0u;
        if (!parseUInt(it->second, value)) {
            errorMessage = "renderer risCandidateCount expects an integer";
            return false;
        }
        inOutSettings.risCandidateCount = std::max<uint32_t>(1u, value);
    } else if (auto risMIt = tokens.find("risM"); risMIt != tokens.end()) {
        uint32_t value = 0u;
        if (!parseUInt(risMIt->second, value)) {
            errorMessage = "renderer risM expects an integer";
            return false;
        }
        inOutSettings.risCandidateCount = std::max<uint32_t>(1u, value);
    }

    if (auto it = tokens.find("reinhardWhite"); it != tokens.end()) {
        float white = 0.0f;
        if (!parseFloat(it->second, white)) {
            errorMessage = "renderer reinhardWhite expects a float";
            return false;
        }
        inOutSettings.reinhardWhitePoint = white;
    }

    if (auto it = tokens.find("seed"); it != tokens.end()) {
        uint32_t seed = 0;
        if (!parseUInt(it->second, seed)) {
            errorMessage = "renderer seed expects an integer";
            return false;
        }
        inOutSettings.fixedRngSeed = seed;
    }

    if (auto it = tokens.find("russianRoulette"); it != tokens.end()) {
        uint32_t flag = 0;
        if (!parseUInt(it->second, flag)) {
            errorMessage = "renderer russianRoulette expects 0 or 1";
            return false;
        }
        inOutSettings.enableRussianRoulette = (flag != 0);
    }

    auto parseExecutionMode = [&](const std::string& tokenName) -> bool {
        auto itTok = tokens.find(tokenName);
        if (itTok == tokens.end()) {
            return true;
        }
        std::string lower;
        lower.reserve(itTok->second.size());
        for (char ch : itTok->second) {
            lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
        if (lower == "0" || lower == "megakernel" || lower == "legacy" || lower == "path") {
            inOutSettings.executionMode = RenderSettings::ExecutionMode::Megakernel;
            return true;
        }
        if (lower == "1" || lower == "wavefront") {
            inOutSettings.executionMode = RenderSettings::ExecutionMode::Wavefront;
            return true;
        }
        errorMessage = "renderer " + tokenName + " expects megakernel or wavefront";
        return false;
    };

    if (!parseExecutionMode("renderMode")) {
        return false;
    }
    if (!parseExecutionMode("executionMode")) {
        return false;
    }

    if (auto it = tokens.find("acesVariant"); it != tokens.end()) {
        uint32_t variant = 0;
        if (!parseUInt(it->second, variant)) {
            errorMessage = "renderer acesVariant expects an integer";
            return false;
        }
        inOutSettings.acesVariant = variant;
    }

    auto parseSoftwareFlag = [&](const std::string& tokenName) -> bool {
        auto itTok = tokens.find(tokenName);
        if (itTok == tokens.end()) {
            return true;
        }
        uint32_t flag = 0;
        if (!parseUInt(itTok->second, flag)) {
            errorMessage = "renderer " + tokenName + " expects 0 or 1";
            return false;
        }
        inOutSettings.enableSoftwareRayTracing = (flag != 0);
        return true;
    };

    if (!parseSoftwareFlag("enableSoftwareRayTracing")) {
        return false;
    }
    if (!parseSoftwareFlag("softwareRayTracing")) {
        return false;
    }
    if (!parseSoftwareFlag("forceSoftwareBvh")) {
        return false;
    }

    if (auto it = tokens.find("sss"); it != tokens.end()) {
        std::string lower;
        lower.reserve(it->second.size());
        for (char ch : it->second) {
            lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
        if (lower == "off" || lower == "disabled" || lower == "0") {
            inOutSettings.sssMode = RenderSettings::SssMode::Off;
        } else if (lower == "separable" || lower == "diffusion" || lower == "approx") {
            inOutSettings.sssMode = RenderSettings::SssMode::Separable;
        } else if (lower == "randomwalk" || lower == "random_walk" || lower == "random-walk") {
            inOutSettings.sssMode = RenderSettings::SssMode::RandomWalk;
        } else {
            errorMessage = "renderer sss expects off, separable, or randomwalk";
            return false;
        }
    }

    if (auto it = tokens.find("sssMaxSteps"); it != tokens.end()) {
        uint32_t value = 0;
        if (!parseUInt(it->second, value)) {
            errorMessage = "renderer sssMaxSteps expects an integer";
            return false;
        }
        inOutSettings.sssMaxSteps = std::max<uint32_t>(1u, value);
    }

    if (auto it = tokens.find("sssWalkRoulette"); it != tokens.end()) {
        uint32_t flag = 0;
        if (!parseUInt(it->second, flag)) {
            errorMessage = "renderer sssWalkRoulette expects 0 or 1";
            return false;
        }
        inOutSettings.sssWalkRoulette = (flag != 0);
    }

    if (auto it = tokens.find("fireflyClampEnabled"); it != tokens.end()) {
        uint32_t flag = 0;
        if (!parseUInt(it->second, flag)) {
            errorMessage = "renderer fireflyClampEnabled expects 0 or 1";
            return false;
        }
        inOutSettings.fireflyClampEnabled = (flag != 0);
    }

    if (auto it = tokens.find("fireflyClampMode"); it != tokens.end()) {
        std::string lower;
        lower.reserve(it->second.size());
        for (char ch : it->second) {
            lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
        if (lower == "luminance") {
            inOutSettings.fireflyClampMode = RenderSettings::FireflyClampMode::Luminance;
        } else if (lower == "maxcomponent") {
            inOutSettings.fireflyClampMode = RenderSettings::FireflyClampMode::MaxComponent;
        } else {
            errorMessage = "renderer fireflyClampMode expects luminance or maxcomponent";
            return false;
        }
    }

    if (auto it = tokens.find("fireflyClampFactor"); it != tokens.end()) {
        float value = 0.0f;
        if (!parseFloat(it->second, value)) {
            errorMessage = "renderer fireflyClampFactor expects a float";
            return false;
        }
        inOutSettings.fireflyClampFactor = std::max(value, 0.0f);
    }

    if (auto it = tokens.find("fireflyClampFloor"); it != tokens.end()) {
        float value = 0.0f;
        if (!parseFloat(it->second, value)) {
            errorMessage = "renderer fireflyClampFloor expects a float";
            return false;
        }
        inOutSettings.fireflyClampFloor = std::max(value, 0.0f);
    }

    if (auto it = tokens.find("throughputClamp"); it != tokens.end()) {
        float value = 0.0f;
        if (!parseFloat(it->second, value)) {
            errorMessage = "renderer throughputClamp expects a float";
            return false;
        }
        inOutSettings.throughputClamp = std::max(value, 0.0f);
    }

    // Deprecated no-ops: these configured a GGX lobe-value cap that was removed
    // (the lobe is only sanitized now). Scene files may still carry them, so
    // validate the value, ignore it and note it once per scene load.
    bool sawDeprecatedTailClamp = false;
    for (const char* key : {"specularTailClampBase", "specularTailClampRoughnessScale"}) {
        if (auto it = tokens.find(key); it != tokens.end()) {
            float ignored = 0.0f;
            if (!parseFloat(it->second, ignored)) {
                errorMessage = std::string("renderer ") + key + " expects a float";
                return false;
            }
            sawDeprecatedTailClamp = true;
        }
    }
    if (sawDeprecatedTailClamp && !(deprecationNoted && *deprecationNoted)) {
        std::fprintf(stderr,
                     "[Scene] renderer specularTailClampBase/specularTailClampRoughnessScale are deprecated "
                     "and ignored (the specular tail clamp was removed)\n");
        if (deprecationNoted) {
            *deprecationNoted = true;
        }
    }

    if (auto it = tokens.find("minSpecularPdf"); it != tokens.end()) {
        float value = 0.0f;
        if (!parseFloat(it->second, value)) {
            errorMessage = "renderer minSpecularPdf expects a float";
            return false;
        }
        inOutSettings.minSpecularPdf = std::max(value, 0.0f);
    }

    if (auto it = tokens.find("fireflyClampMaxContribution"); it != tokens.end()) {
        float value = 0.0f;
        if (!parseFloat(it->second, value)) {
            errorMessage = "renderer fireflyClampMaxContribution expects a float";
            return false;
        }
        inOutSettings.fireflyClampMaxContribution = std::max(value, 0.0f);
    }

    if (auto it = tokens.find("enableSpecularNee"); it != tokens.end()) {
        uint32_t flag = 0;
        if (!parseUInt(it->second, flag)) {
            errorMessage = "renderer enableSpecularNee expects 0 or 1";
            return false;
        }
        inOutSettings.enableSpecularNee = (flag != 0);
    }

    if (auto it = tokens.find("enableMnee"); it != tokens.end()) {
        uint32_t flag = 0;
        if (!parseUInt(it->second, flag)) {
            errorMessage = "renderer enableMnee expects 0 or 1";
            return false;
        }
        inOutSettings.enableMnee = (flag != 0);
    }

    if (tokens.find("enableMneeSecondary") != tokens.end()) {
        errorMessage = "renderer enableMneeSecondary was removed by O72: the secondary environment delta chain double counted the environment. Delete the token.";
        return false;
    }

    if (auto it = tokens.find("causticTransportMode"); it != tokens.end()) {
        std::string mode;
        mode.reserve(it->second.size());
        for (char ch : it->second) {
            mode.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
        if (mode == "off") {
            inOutSettings.causticTransportMode = RenderSettings::CausticTransportMode::Off;
        } else if (mode == "path_space") {
            inOutSettings.causticTransportMode = RenderSettings::CausticTransportMode::PathSpacePrototype;
        } else {
            errorMessage = "renderer causticTransportMode expects off or path_space";
            return false;
        }
    }

    // Spectral mode, read the same way by the window and PathTracerHeadless (ResetPerSceneRenderSettings resets these
    // three first; the --spectral* flags apply after them). The values are those of the flags of the same names.
    if (auto it = tokens.find("spectralMode"); it != tokens.end()) {
        std::string mode;
        mode.reserve(it->second.size());
        for (char ch : it->second) {
            mode.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
        if (mode == "off" || mode == "0" || mode == "disabled") {
            inOutSettings.spectralRenderingMode = RenderSettings::SpectralRenderingMode::Off;
        } else if (mode == "hero" || mode == "hero_wavelength" || mode == "hero-wavelength" || mode == "1") {
            inOutSettings.spectralRenderingMode = RenderSettings::SpectralRenderingMode::HeroWavelength;
        } else {
            errorMessage = "renderer spectralMode expects off or hero_wavelength";
            return false;
        }
    }

    if (auto it = tokens.find("spectralDispersionStrength"); it != tokens.end()) {
        float value = 0.0f;
        if (!parseFloat(it->second, value) || !std::isfinite(value)) {
            errorMessage = "renderer spectralDispersionStrength expects a finite float";
            return false;
        }
        inOutSettings.spectralDispersionStrength = std::max(value, 0.0f);
    }

    if (auto it = tokens.find("spectralWavelengthsPerPath"); it != tokens.end()) {
        uint32_t value = 0;
        if (!parseUInt(it->second, value) || (value != 1u && value != 3u)) {
            errorMessage = "renderer spectralWavelengthsPerPath expects 1 or 3";
            return false;
        }
        inOutSettings.spectralWavelengthsPerPath = value;
    }

    auto parseBoolRendererToken = [&](const char* tokenName, bool& outValue) -> bool {
        auto it = tokens.find(tokenName);
        if (it == tokens.end()) {
            return true;
        }
        uint32_t flag = 0;
        if (!parseUInt(it->second, flag)) {
            errorMessage = std::string("renderer ") + tokenName + " expects 0 or 1";
            return false;
        }
        outValue = (flag != 0);
        return true;
    };

    if (!parseBoolRendererToken("sourceTransport", inOutSettings.sourceTransport)) return false;
    if (auto it = tokens.find("sourceRayEpsilon"); it != tokens.end()) {
        float value = 0.0f;
        if (!parseFloat(it->second, value) || !std::isfinite(value) || value < 0.0f) {
            errorMessage = "renderer sourceRayEpsilon expects a finite nonnegative float (world distance)";
            return false;
        }
        inOutSettings.sourceRayEpsilon = value;
    }
    if (!parseBoolRendererToken("denoiseMirrorGuides", inOutSettings.denoiseMirrorGuides)) return false;
    if (!parseBoolRendererToken("denoiseTransmissionGuides", inOutSettings.denoiseTransmissionGuides)) return false;
    if (!parseBoolRendererToken("gltfViewerCompatibilityMode", inOutSettings.gltfViewerCompatibilityMode)) {
        return false;
    }
    if (!parseBoolRendererToken("gltfCompat", inOutSettings.gltfViewerCompatibilityMode)) {
        return false;
    }
    if (!parseBoolRendererToken("gltfThinWalledFallback", inOutSettings.gltfThinWalledFallback)) {
        return false;
    }
    if (!parseBoolRendererToken("gltfThinFallback", inOutSettings.gltfThinWalledFallback)) {
        return false;
    }
    if (!parseBoolRendererToken("gltfCompatLinearBaseColor", inOutSettings.gltfCompatForceLinearBaseColor)) {
        return false;
    }
    if (!parseBoolRendererToken("gltfCompatLinearEmissive", inOutSettings.gltfCompatForceLinearEmissive)) {
        return false;
    }
    if (!parseBoolRendererToken("gltfCompatFlipTexcoordV", inOutSettings.gltfCompatFlipTexcoordV)) {
        return false;
    }
    if (!parseBoolRendererToken("gltfFlipTexcoordV", inOutSettings.gltfCompatFlipTexcoordV)) {
        return false;
    }
    if (!parseBoolRendererToken("debugShowBaseColor", inOutSettings.debugShowBaseColor)) {
        return false;
    }
    if (!parseBoolRendererToken("debugShowMetallic", inOutSettings.debugShowMetallic)) {
        return false;
    }
    if (!parseBoolRendererToken("debugShowRoughness", inOutSettings.debugShowRoughness)) {
        return false;
    }
    if (!parseBoolRendererToken("debugShowAO", inOutSettings.debugShowAO)) {
        return false;
    }
    if (!parseBoolRendererToken("debugDisableAO", inOutSettings.debugDisableAO)) {
        return false;
    }
    if (!parseBoolRendererToken("debugAoIndirectOnly", inOutSettings.debugAoIndirectOnly)) {
        return false;
    }
    if (auto it = tokens.find("referencePointExactNee"); it != tokens.end()) {
        uint32_t flag = 0u;
        if (!parseUInt(it->second, flag) || flag > 1u) {
            errorMessage = "renderer referencePointExactNee expects 0 or 1";
            return false;
        }
        inOutSettings.referencePointExactNee = flag != 0u;
    }
    if (!parseBoolRendererToken("normalVarianceRoughness", inOutSettings.normalVarianceRoughness)) {
        return false;
    }
    if (auto it = tokens.find("textureLodBias"); it != tokens.end()) {
        float value = 0.0f;
        if (!parseFloat(it->second, value) || !std::isfinite(value)) {
            errorMessage = "renderer textureLodBias expects a finite float";
            return false;
        }
        inOutSettings.textureLodBias = std::clamp(value, -16.0f, 16.0f);
    }
    if (!parseBoolRendererToken("debugDisableNormalMap", inOutSettings.debugDisableNormalMap)) {
        return false;
    }
    if (!parseBoolRendererToken("debugFlipNormalGreen", inOutSettings.debugFlipNormalGreen)) {
        return false;
    }
    if (!parseBoolRendererToken("debugSpecularOnly", inOutSettings.debugSpecularOnly)) {
        return false;
    }
    if (auto it = tokens.find("debugNormalStrengthScale"); it != tokens.end()) {
        float value = 1.0f;
        if (!parseFloat(it->second, value)) {
            errorMessage = "renderer debugNormalStrengthScale expects a float";
            return false;
        }
        inOutSettings.debugNormalStrengthScale = std::max(value, 0.0f);
    }
    if (auto it = tokens.find("debugNormalLodBias"); it != tokens.end()) {
        float value = 0.0f;
        if (!parseFloat(it->second, value)) {
            errorMessage = "renderer debugNormalLodBias expects a float";
            return false;
        }
        inOutSettings.debugNormalLodBias = std::max(value, 0.0f);
    }

    if (auto it = tokens.find("gltfEmissiveScale"); it != tokens.end()) {
        float value = 1.0f;
        if (!parseFloat(it->second, value)) {
            errorMessage = "renderer gltfEmissiveScale expects a float";
            return false;
        }
        inOutSettings.gltfEmissiveScale = std::max(value, 0.0f);
    }

    if (!parseBoolRendererToken("bloomEnabled", inOutSettings.bloomEnabled)) {
        return false;
    }
    if (!parseBoolRendererToken("bloom", inOutSettings.bloomEnabled)) {
        return false;
    }
    if (auto it = tokens.find("bloomThreshold"); it != tokens.end()) {
        float value = 0.0f;
        if (!parseFloat(it->second, value)) {
            errorMessage = "renderer bloomThreshold expects a float";
            return false;
        }
        inOutSettings.bloomThreshold = std::max(value, 0.0f);
    }
    if (auto it = tokens.find("bloomIntensity"); it != tokens.end()) {
        float value = 0.0f;
        if (!parseFloat(it->second, value)) {
            errorMessage = "renderer bloomIntensity expects a float";
            return false;
        }
        inOutSettings.bloomIntensity = std::max(value, 0.0f);
    }
    if (auto it = tokens.find("bloomRadius"); it != tokens.end()) {
        float value = 0.0f;
        if (!parseFloat(it->second, value)) {
            errorMessage = "renderer bloomRadius expects a float";
            return false;
        }
        inOutSettings.bloomRadius = std::max(value, 0.0f);
    }
    if (!parseBoolRendererToken("srgbOutput", inOutSettings.srgbOutputEncoding)) {
        return false;
    }
    if (auto it = tokens.find("referenceBloom"); it != tokens.end()) {
        float value = 0.0f;
        if (!parseFloat(it->second, value)) {
            errorMessage = "renderer referenceBloom expects a float";
            return false;
        }
        inOutSettings.referenceBloomIntensity = std::max(value, 0.0f);
    }

    return true;
}

bool SceneManager::parseBackground(const std::unordered_map<std::string, std::string>& tokens,
                                   RenderSettings& inOutSettings,
                                   std::string& errorMessage,
                                   const std::string& sceneDirectory) {
    auto solidIt = tokens.find("solid");
    auto envIt = tokens.find("env");

    if (solidIt != tokens.end() && envIt != tokens.end()) {
        errorMessage = "background cannot specify both solid and env";
        return false;
    }

    if (solidIt != tokens.end()) {
        simd::float3 color{};
        if (!parseFloat3(solidIt->second, color)) {
            errorMessage = "background solid expects three floats";
            return false;
        }
        inOutSettings.backgroundMode = RenderSettings::BackgroundMode::Solid;
        inOutSettings.backgroundColor = color;
        inOutSettings.environmentMapPath.clear();
        return true;
    }

    if (envIt != tokens.end()) {
        std::string value = envIt->second;
        fs::path envPath(value);
        if (envPath.is_relative()) {
            fs::path base(sceneDirectory);
            if (envPath.has_parent_path()) {
                envPath = base / envPath;
            } else {
                envPath = base / "HDR" / envPath;
            }
        }

        std::error_code ec;
        fs::path canonical = fs::weakly_canonical(envPath, ec);
        if (ec || !fs::exists(canonical)) {
            errorMessage = "background env map not found: " + envPath.string();
            return false;
        }

        inOutSettings.backgroundMode = RenderSettings::BackgroundMode::Environment;
        inOutSettings.backgroundColor = simd_make_float3(0.0f, 0.0f, 0.0f);
        inOutSettings.environmentMapPath = canonical.string();
        return true;
    }

    inOutSettings.backgroundMode = RenderSettings::BackgroundMode::Gradient;
    inOutSettings.backgroundColor = simd_make_float3(0.0f, 0.0f, 0.0f);
    inOutSettings.environmentMapPath.clear();
    return true;
}

bool SceneManager::parseMaterial(const std::unordered_map<std::string, std::string>& tokens,
                                 SceneResources& resources,
                                 std::string& errorMessage,
                                 std::unordered_map<std::string, uint32_t>& materialIndicesByName,
                                 const std::string& sceneDirectory) {
    auto typeIt = tokens.find("type");
    if (typeIt == tokens.end()) {
        errorMessage = "material requires a type token";
        return false;
    }

    PathTracerShaderTypes::MaterialType type{};
    if (!parseMaterialType(typeIt->second, type)) {
        errorMessage = "material type is not recognized";
        return false;
    }

    simd::float3 baseColor = simd_make_float3(1.0f, 1.0f, 1.0f);
    if (auto itBase = tokens.find("base"); itBase != tokens.end()) {
        if (!parseFloat3(itBase->second, baseColor)) {
            errorMessage = "material base expects three floats";
            return false;
        }
    } else if (auto it = tokens.find("albedo"); it != tokens.end()) {
        if (!parseFloat3(it->second, baseColor)) {
            errorMessage = "material albedo expects three floats";
            return false;
        }
    } else if (auto itColor = tokens.find("color"); itColor != tokens.end()) {
        if (!parseFloat3(itColor->second, baseColor)) {
            errorMessage = "material color expects three floats";
            return false;
        }
    }

    std::string baseColorTexturePath;
    if (auto it = tokens.find("baseColorTexture"); it != tokens.end()) {
        baseColorTexturePath = it->second;
    } else if (auto albedoIt = tokens.find("albedoTexture"); albedoIt != tokens.end()) {
        baseColorTexturePath = albedoIt->second;
    } else if (auto textureIt = tokens.find("texture"); textureIt != tokens.end()) {
        baseColorTexturePath = textureIt->second;
    }
    simd::float2 baseColorUvScale = simd_make_float2(1.0f, 1.0f);
    simd::float2 baseColorUvOffset = simd_make_float2(0.0f, 0.0f);
    if (auto it = tokens.find("uvScale"); it != tokens.end()) {
        if (!parseFloat2(it->second, baseColorUvScale)) {
            errorMessage = "material uvScale expects two floats";
            return false;
        }
    }
    if (auto it = tokens.find("uvOffset"); it != tokens.end()) {
        if (!parseFloat2(it->second, baseColorUvOffset)) {
            errorMessage = "material uvOffset expects two floats";
            return false;
        }
    }

    MaterialTextureSamplerDesc textureSampler;
    const MaterialTextureSamplerDesc* textureSamplerPtr = nullptr;
    if (auto it = tokens.find("textureFilter"); it != tokens.end()) {
        if (it->second != "bilinear" && it->second != "nearest") {
            errorMessage = "material textureFilter expects bilinear or nearest";
            return false;
        }
        textureSampler.magFilter = textureSampler.minFilter = it->second == "bilinear" ? 9729 : 9728;
        textureSampler.maxAnisotropy = 1u;
        textureSamplerPtr = &textureSampler;
    }
    bool baseTextureSrgb = true;
    if (auto it = tokens.find("baseColorTextureColorSpace"); it != tokens.end()) {
        if (it->second != "linear" && it->second != "srgb") {
            errorMessage = "baseColorTextureColorSpace expects linear or srgb";
            return false;
        }
        baseTextureSrgb = it->second == "srgb";
    }

    float roughness = 0.0f;
    bool roughnessExplicit = false;
    if (auto it = tokens.find("roughness"); it != tokens.end()) {
        if (!parseFloat(it->second, roughness)) {
            errorMessage = "material roughness expects a float";
            return false;
        }
        roughness = std::clamp(roughness, 0.0f, 1.0f);
        roughnessExplicit = true;
    }

    float fuzz = 0.0f;
    if (auto it = tokens.find("fuzz"); it != tokens.end()) {
        if (!parseFloat(it->second, fuzz)) {
            errorMessage = "material fuzz expects a float";
            return false;
        }
        fuzz = std::clamp(fuzz, 0.0f, 1.0f);
    }
    if (!roughnessExplicit) {
        roughness = fuzz;
    }

    float ior = 1.5f;
    bool iorExplicit = false;
    if (auto it = tokens.find("ior"); it != tokens.end()) {
        if (!parseFloat(it->second, ior)) {
            errorMessage = "material ior expects a float";
            return false;
        }
        iorExplicit = true;
    }
    float coatIorValue = 1.5f;

    auto parseBoolToken = [&](const std::string& value, bool& outFlag) -> bool {
        std::string lower;
        lower.reserve(value.size());
        for (char ch : value) {
            lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
        if (lower == "on" || lower == "true" || lower == "1") {
            outFlag = true;
            return true;
        }
        if (lower == "off" || lower == "false" || lower == "0") {
            outFlag = false;
            return true;
        }
        return false;
    };

    simd::float3 emission = simd_make_float3(0.0f, 0.0f, 0.0f);
    if (auto it = tokens.find("emit"); it != tokens.end()) {
        if (!parseFloat3(it->second, emission)) {
            errorMessage = "material emit expects three floats";
            return false;
        }
    } else if (auto itE = tokens.find("emission"); itE != tokens.end()) {
        if (!parseFloat3(itE->second, emission)) {
            errorMessage = "material emission expects three floats";
            return false;
        }
    }

    float spectralDispersionScaleValue = 0.0f;
    float spectralAbsorptionScaleValue = 1.0f;
    uint32_t spectralMaterialPolicyValue = 0u;
    uint32_t spectralTexturePolicyValue = 0u;
    auto markExplicitSpectralTriplet = [&]() {
        spectralMaterialPolicyValue = 1u;
    };
    auto parseSpectralPolicyToken = [&](const char* tokenName) -> bool {
        auto it = tokens.find(tokenName);
        if (it == tokens.end()) {
            return true;
        }
        std::string lower;
        lower.reserve(it->second.size());
        for (char ch : it->second) {
            lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
        if (lower == "rgb_approx" || lower == "rgb_approx_d65" ||
            lower == "rgbreflectanced65" || lower == "rgb_reflectance_d65" ||
            lower == "off" || lower == "0") {
            spectralMaterialPolicyValue = 0u;
            return true;
        }
        if (lower == "sampled_triplet" || lower == "explicit_triplet" ||
            lower == "spectral_triplet" || lower == "triplet" ||
            lower == "on" || lower == "1") {
            spectralMaterialPolicyValue = 1u;
            return true;
        }
        errorMessage = std::string("material ") + tokenName +
                       " expects rgb_approx_d65 or sampled_triplet";
        return false;
    };
    if (!parseSpectralPolicyToken("spectralPolicy")) {
        return false;
    }
    if (!parseSpectralPolicyToken("spectralMaterialPolicy")) {
        return false;
    }
    if (auto it = tokens.find("spectralDispersion"); it != tokens.end()) {
        if (!parseFloat(it->second, spectralDispersionScaleValue)) {
            errorMessage = "material spectralDispersion expects a float";
            return false;
        }
        spectralDispersionScaleValue = std::max(spectralDispersionScaleValue, 0.0f);
        markExplicitSpectralTriplet();
    }
    if (auto it = tokens.find("spectralAbsorptionScale"); it != tokens.end()) {
        if (!parseFloat(it->second, spectralAbsorptionScaleValue)) {
            errorMessage = "material spectralAbsorptionScale expects a float";
            return false;
        }
        spectralAbsorptionScaleValue = std::max(spectralAbsorptionScaleValue, 0.0f);
        markExplicitSpectralTriplet();
    }
    if (auto it = tokens.find("spectralEmission"); it != tokens.end()) {
        if (!parseFloat3(it->second, emission)) {
            errorMessage = "material spectralEmission expects three floats";
            return false;
        }
        markExplicitSpectralTriplet();
    }

    bool emissionUsesEnvironment = false;
    if (auto it = tokens.find("emitEnv"); it != tokens.end()) {
        uint32_t flag = 0;
        if (!parseUInt(it->second, flag)) {
            errorMessage = "material emitEnv expects 0 or 1";
            return false;
        }
        emissionUsesEnvironment = (flag != 0);
    } else if (auto itPortal = tokens.find("envPortal"); itPortal != tokens.end()) {
        uint32_t flag = 0;
        if (!parseUInt(itPortal->second, flag)) {
            errorMessage = "material envPortal expects 0 or 1";
            return false;
        }
        emissionUsesEnvironment = (flag != 0);
    }

    if (type == PathTracerShaderTypes::MaterialType::DiffuseLight) {
       roughness = 0.0f;
       ior = 1.0f;
   }

    std::string materialName;
    if (auto itName = tokens.find("name"); itName != tokens.end()) {
        materialName = itName->second;
    }

    bool thinDielectric = false;
    if (auto it = tokens.find("thin"); it != tokens.end()) {
        if (!parseBoolToken(it->second, thinDielectric)) {
            errorMessage = "material thin expects on/off";
            return false;
        }
    } else if (auto thinWalledIt = tokens.find("thinWalled"); thinWalledIt != tokens.end()) {
        if (!parseBoolToken(thinWalledIt->second, thinDielectric)) {
            errorMessage = "material thinWalled expects on/off";
            return false;
        }
    } else if (auto thinDielectricIt = tokens.find("thinDielectric"); thinDielectricIt != tokens.end()) {
        if (!parseBoolToken(thinDielectricIt->second, thinDielectric)) {
            errorMessage = "material thinDielectric expects on/off";
            return false;
        }
    }

    const bool isPlastic = (type == PathTracerShaderTypes::MaterialType::Plastic);
    const bool isSubsurface = (type == PathTracerShaderTypes::MaterialType::Subsurface);
    const bool isCarPaint = (type == PathTracerShaderTypes::MaterialType::CarPaint);

    float coatRoughnessValue = 0.0f;
    if (isPlastic || isSubsurface) {
        coatRoughnessValue = 0.05f;
    } else if (isCarPaint) {
        coatRoughnessValue = 0.04f;
    }
    float coatThicknessValue = 0.0f;
    simd::float3 coatTintValue = simd_make_float3(1.0f, 1.0f, 1.0f);
    simd::float3 coatAbsorptionValue = simd_make_float3(0.0f, 0.0f, 0.0f);
    bool sssCoatEnabledValue = false;

    float carpaintBaseMetallicValue = 0.0f;
    float carpaintBaseRoughnessValue = roughness;
    bool carpaintBaseRoughnessExplicit = false;
    simd::float3 carpaintBaseEtaValue = simd_make_float3(kDefaultCarpaintBaseEta[0],
                                                         kDefaultCarpaintBaseEta[1],
                                                         kDefaultCarpaintBaseEta[2]);
    simd::float3 carpaintBaseKValue = simd_make_float3(kDefaultCarpaintBaseK[0],
                                                       kDefaultCarpaintBaseK[1],
                                                       kDefaultCarpaintBaseK[2]);
    bool carpaintBaseConductorExplicit = false;
    bool carpaintHasBaseConductorValue = false;
    simd::float3 carpaintBaseTintValue = simd_make_float3(1.0f, 1.0f, 1.0f);
    float carpaintFlakeDensityValue = 0.0f;
    float carpaintFlakeRoughnessValue = 0.15f;
    float carpaintFlakeAnisotropyValue = 0.0f;
    float carpaintFlakeScaleValue = 1.0f;
    float carpaintFlakeNormalStrengthValue = 0.35f;
    float carpaintFlakeReflectanceScaleValue = 1.0f;

    if (isCarPaint) {
        if (auto it = tokens.find("baseMetallic"); it != tokens.end()) {
            if (!parseFloat(it->second, carpaintBaseMetallicValue)) {
                errorMessage = "material baseMetallic expects a float";
                return false;
            }
            carpaintBaseMetallicValue = std::clamp(carpaintBaseMetallicValue, 0.0f, 1.0f);
        }
        if (!roughnessExplicit) {
            carpaintBaseRoughnessValue = 0.2f;
        }
        if (auto it = tokens.find("baseRoughness"); it != tokens.end()) {
            if (!parseFloat(it->second, carpaintBaseRoughnessValue)) {
                errorMessage = "material baseRoughness expects a float";
                return false;
            }
            carpaintBaseRoughnessValue = std::clamp(carpaintBaseRoughnessValue, 0.0f, 1.0f);
            carpaintBaseRoughnessExplicit = true;
        }
        if (!carpaintBaseRoughnessExplicit && roughnessExplicit) {
            carpaintBaseRoughnessValue = std::clamp(roughness, 0.0f, 1.0f);
        }
        if (auto it = tokens.find("flakeDensity"); it != tokens.end()) {
            if (!parseFloat(it->second, carpaintFlakeDensityValue)) {
                errorMessage = "material flakeDensity expects a float";
                return false;
            }
            carpaintFlakeDensityValue = std::max(carpaintFlakeDensityValue, 0.0f);
        } else {
            carpaintFlakeDensityValue = 2000000.0f;
        }
        if (auto it = tokens.find("flakeRoughness"); it != tokens.end()) {
            if (!parseFloat(it->second, carpaintFlakeRoughnessValue)) {
                errorMessage = "material flakeRoughness expects a float";
                return false;
            }
            carpaintFlakeRoughnessValue = std::clamp(carpaintFlakeRoughnessValue, 0.0f, 1.0f);
        } else {
            carpaintFlakeRoughnessValue = 0.15f;
        }
        if (auto it = tokens.find("flakeAnisotropy"); it != tokens.end()) {
            if (!parseFloat(it->second, carpaintFlakeAnisotropyValue)) {
                errorMessage = "material flakeAnisotropy expects a float";
                return false;
            }
            carpaintFlakeAnisotropyValue = std::clamp(carpaintFlakeAnisotropyValue, -0.99f, 0.99f);
        } else {
            carpaintFlakeAnisotropyValue = 0.3f;
        }
        if (auto it = tokens.find("flakeScale"); it != tokens.end()) {
            if (!parseFloat(it->second, carpaintFlakeScaleValue)) {
                errorMessage = "material flakeScale expects a float";
                return false;
            }
            carpaintFlakeScaleValue = std::max(carpaintFlakeScaleValue, 1.0e-4f);
        } else {
            carpaintFlakeScaleValue = 0.5f;
        }
        if (auto it = tokens.find("flakeNormalStrength"); it != tokens.end()) {
            if (!parseFloat(it->second, carpaintFlakeNormalStrengthValue)) {
                errorMessage = "material flakeNormalStrength expects a float";
                return false;
            }
            carpaintFlakeNormalStrengthValue = std::clamp(carpaintFlakeNormalStrengthValue, 0.0f, 1.0f);
        }
        if (auto it = tokens.find("flakeReflectanceScale"); it != tokens.end()) {
            if (!parseFloat(it->second, carpaintFlakeReflectanceScaleValue)) {
                errorMessage = "material flakeReflectanceScale expects a float";
                return false;
            }
            carpaintFlakeReflectanceScaleValue = std::clamp(carpaintFlakeReflectanceScaleValue, 0.0f, 1.0f);
        }
        if (auto it = tokens.find("baseTint"); it != tokens.end()) {
            simd::float3 tint{};
            if (!parseFloat3(it->second, tint)) {
                errorMessage = "material baseTint expects three floats";
                return false;
            }
            carpaintBaseTintValue = simd_make_float3(std::clamp(tint.x, 0.0f, 1.0f),
                                                     std::clamp(tint.y, 0.0f, 1.0f),
                                                     std::clamp(tint.z, 0.0f, 1.0f));
        }
        if (auto it = tokens.find("baseEta"); it != tokens.end()) {
            simd::float3 eta{};
            if (!parseFloat3(it->second, eta)) {
                errorMessage = "material baseEta expects three floats";
                return false;
            }
            carpaintBaseEtaValue = simd_make_float3(std::max(eta.x, 0.0f),
                                                    std::max(eta.y, 0.0f),
                                                    std::max(eta.z, 0.0f));
            carpaintBaseConductorExplicit = true;
        }
        if (auto it = tokens.find("baseK"); it != tokens.end()) {
            simd::float3 k{};
            if (!parseFloat3(it->second, k)) {
                errorMessage = "material baseK expects three floats";
                return false;
            }
            carpaintBaseKValue = simd_make_float3(std::max(k.x, 0.0f),
                                                  std::max(k.y, 0.0f),
                                                  std::max(k.z, 0.0f));
            carpaintBaseConductorExplicit = true;
        }
        roughness = carpaintBaseRoughnessValue;
        carpaintHasBaseConductorValue = carpaintBaseConductorExplicit || (carpaintBaseMetallicValue > 1.0e-4f);
    }

    float carpaintFlakeSampleWeightValue = 0.0f;
    if (isCarPaint) {
        carpaintFlakeSampleWeightValue = std::clamp(carpaintFlakeDensityValue * 1.0e-7f, 0.0f, 0.6f);
    }
    if (!isCarPaint) {
        carpaintBaseMetallicValue = 0.0f;
        carpaintBaseRoughnessValue = 0.0f;
        carpaintFlakeDensityValue = 0.0f;
        carpaintFlakeSampleWeightValue = 0.0f;
        carpaintFlakeRoughnessValue = 0.0f;
        carpaintFlakeAnisotropyValue = 0.0f;
        carpaintFlakeNormalStrengthValue = 0.0f;
        carpaintFlakeScaleValue = 1.0f;
        carpaintFlakeReflectanceScaleValue = 1.0f;
        carpaintBaseEtaValue = simd_make_float3(0.0f, 0.0f, 0.0f);
        carpaintBaseKValue = simd_make_float3(0.0f, 0.0f, 0.0f);
        carpaintHasBaseConductorValue = false;
        carpaintBaseTintValue = simd_make_float3(1.0f, 1.0f, 1.0f);
    }

    if (isPlastic || isSubsurface || isCarPaint || tokens.count("closure")) {
        if (auto it = tokens.find("coatRoughness"); it != tokens.end()) {
            if (!parseFloat(it->second, coatRoughnessValue)) {
                errorMessage = "material coatRoughness expects a float";
                return false;
            }
            coatRoughnessValue = std::clamp(coatRoughnessValue, 0.0f, 1.0f);
        }
        if (auto it = tokens.find("coatThickness"); it != tokens.end()) {
            if (!parseFloat(it->second, coatThicknessValue)) {
                errorMessage = "material coatThickness expects a float";
                return false;
            }
            coatThicknessValue = std::max(coatThicknessValue, 0.0f);
        }
        if (auto it = tokens.find("coatTint"); it != tokens.end()) {
            simd::float3 tint{};
            if (!parseFloat3(it->second, tint)) {
                errorMessage = "material coatTint expects three floats";
                return false;
            }
            coatTintValue = simd_make_float3(std::clamp(tint.x, 0.0f, 1.0f),
                                             std::clamp(tint.y, 0.0f, 1.0f),
                                             std::clamp(tint.z, 0.0f, 1.0f));
        }
        if (auto it = tokens.find("coatAbsorption"); it != tokens.end()) {
            simd::float3 absorption{};
            if (!parseFloat3(it->second, absorption)) {
                errorMessage = "material coatAbsorption expects three floats";
                return false;
            }
            coatAbsorptionValue = simd_make_float3(std::max(absorption.x, 0.0f),
                                                   std::max(absorption.y, 0.0f),
                                                   std::max(absorption.z, 0.0f));
        }
    }
    if (auto it = tokens.find("coatIOR"); it != tokens.end()) {
        if (!parseFloat(it->second, coatIorValue)) {
            errorMessage = "material coatIOR expects a float";
            return false;
        }
    }

    if (isPlastic && !iorExplicit) {
        ior = coatIorValue;
    }
    if (isCarPaint && !iorExplicit) {
        ior = 1.5f;
    }

    if (isSubsurface) {
        if (auto it = tokens.find("coat"); it != tokens.end()) {
            std::string value = it->second;
            std::string lower;
            lower.reserve(value.size());
            for (char ch : value) {
                lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
            }
            if (lower == "on" || lower == "true" || lower == "1") {
                sssCoatEnabledValue = true;
            } else if (lower == "off" || lower == "false" || lower == "0") {
                sssCoatEnabledValue = false;
            } else {
                errorMessage = "material coat expects on/off";
                return false;
            }
        }
    }
    // The plastic closure's coat-albedo table (shaders/shared/plastic_coat_albedo.h) covers coat IOR 1 to 3; above
    // it the diffuse layering takes the IOR 3 value. A coated SSS material's dense limit is a plastic with coatIOR.
    // An uncoated SSS material never reads the table, so it gets no warning.
    if (const float layerIor = isPlastic ? ior : coatIorValue;
        (isPlastic || (isSubsurface && sssCoatEnabledValue)) && layerIor > 3.0f) {
        NSLog(@"[Material] warning: %s coat IOR %.3f is above 3; its plastic layering uses the coat albedo at IOR 3",
              materialName.empty() ? "(unnamed)" : materialName.c_str(), layerIor);
    }

    simd::float3 conductorEta = simd_make_float3(0.0f, 0.0f, 0.0f);
    simd::float3 conductorK = simd_make_float3(0.0f, 0.0f, 0.0f);
    bool hasConductorParameters = false;
    if (type == PathTracerShaderTypes::MaterialType::Metal ||
        (tokens.count("closure") && tokens.at("closure") == "tungsten_smooth_coat")) {
        if (auto itEta = tokens.find("eta"); itEta != tokens.end()) {
            if (!parseFloat3(itEta->second, conductorEta)) {
                errorMessage = "material eta expects three floats";
                return false;
            }
            hasConductorParameters = true;
        }
        if (auto itK = tokens.find("k"); itK != tokens.end()) {
            if (!parseFloat3(itK->second, conductorK)) {
                errorMessage = "material k expects three floats";
                return false;
            }
            hasConductorParameters = true;
        }
    }
    if (auto itEta = tokens.find("spectralEta"); itEta != tokens.end()) {
        if (!parseFloat3(itEta->second, conductorEta)) {
            errorMessage = "material spectralEta expects three floats";
            return false;
        }
        hasConductorParameters = true;
        markExplicitSpectralTriplet();
    }
    if (auto itK = tokens.find("spectralK"); itK != tokens.end()) {
        if (!parseFloat3(itK->second, conductorK)) {
            errorMessage = "material spectralK expects three floats";
            return false;
        }
        hasConductorParameters = true;
        markExplicitSpectralTriplet();
    }

    float sssMeanFreePathValue = 0.0f;
    float sssAnisotropyValue = 0.0f;
    uint32_t sssMethodValue = 0u;
    simd::float3 sssSigmaAValue = simd_make_float3(0.0f, 0.0f, 0.0f);
    simd::float3 sssSigmaSValue = simd_make_float3(0.0f, 0.0f, 0.0f);
    bool sssSigmaAProvided = false;
    bool sssSigmaSProvided = false;
    bool sssSigmaOverrideValue = false;

    if (isSubsurface) {
        sssMeanFreePathValue = 1.0f;
        if (auto it = tokens.find("method"); it != tokens.end()) {
            std::string lower;
            lower.reserve(it->second.size());
            for (char ch : it->second) {
                lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
            }
            if (lower == "separable" || lower == "diffusion") {
                sssMethodValue = 0u;
            } else if (lower == "randomwalk" || lower == "random_walk") {
                sssMethodValue = 1u;
            } else {
                errorMessage = "material method for sss must be separable or randomwalk";
                return false;
            }
        }
        // The walk takes sigma_t from mfp and its albedo from base, and a coat takes coatIOR, so an explicit ior= on a
        // random-walk material changes nothing. Metal and Embree both parse materials here.
        if (sssMethodValue == 1u && iorExplicit) {
            if (sssCoatEnabledValue) {
                NSLog(@"[Material] %s: ior=%s has no effect on a method=randomwalk material: the walk does not use an "
                      @"IOR, and the coat uses coatIOR (%.3f)",
                      materialName.empty() ? "(unnamed)" : materialName.c_str(), tokens.at("ior").c_str(),
                      coatIorValue);
            } else {
                NSLog(@"[Material] %s: ior=%s has no effect on a method=randomwalk material: the walk does not use an "
                      @"IOR, and the material has no coat (a coat uses coatIOR)",
                      materialName.empty() ? "(unnamed)" : materialName.c_str(), tokens.at("ior").c_str());
            }
        }
        if (auto it = tokens.find("mfp"); it != tokens.end()) {
            if (!parseFloat(it->second, sssMeanFreePathValue)) {
                errorMessage = "material mfp expects a float";
                return false;
            }
        }
        if (auto it = tokens.find("g"); it != tokens.end()) {
            if (!parseFloat(it->second, sssAnisotropyValue)) {
                errorMessage = "material g expects a float";
                return false;
            }
            sssAnisotropyValue = std::clamp(sssAnisotropyValue, -0.99f, 0.99f);
        }
        if (auto it = tokens.find("sigma_a"); it != tokens.end()) {
            if (!parseFloat3(it->second, sssSigmaAValue)) {
                errorMessage = "material sigma_a expects three floats";
                return false;
            }
            sssSigmaAValue = simd_make_float3(std::max(sssSigmaAValue.x, 0.0f),
                                              std::max(sssSigmaAValue.y, 0.0f),
                                              std::max(sssSigmaAValue.z, 0.0f));
            sssSigmaAProvided = true;
        }
        if (auto it = tokens.find("sigma_s"); it != tokens.end()) {
            if (!parseFloat3(it->second, sssSigmaSValue)) {
                errorMessage = "material sigma_s expects three floats";
                return false;
            }
            sssSigmaSValue = simd_make_float3(std::max(sssSigmaSValue.x, 0.0f),
                                              std::max(sssSigmaSValue.y, 0.0f),
                                              std::max(sssSigmaSValue.z, 0.0f));
            sssSigmaSProvided = true;
        }
        if (sssSigmaAProvided != sssSigmaSProvided) {
            errorMessage = "material sigma_a and sigma_s must both be provided together";
            return false;
        }
        sssSigmaOverrideValue = sssSigmaAProvided && sssSigmaSProvided;
        sssMeanFreePathValue = std::max(sssMeanFreePathValue, 1.0e-4f);

    }

    simd::float3 dielectricSigmaAValue = simd_make_float3(0.0f, 0.0f, 0.0f);
    if (auto it = tokens.find("sigmaA"); it != tokens.end()) {
        if (!parseFloat3(it->second, dielectricSigmaAValue)) {
            errorMessage = "material sigmaA expects three floats";
            return false;
        }
        dielectricSigmaAValue = simd_make_float3(std::max(dielectricSigmaAValue.x, 0.0f),
                                                 std::max(dielectricSigmaAValue.y, 0.0f),
                                                 std::max(dielectricSigmaAValue.z, 0.0f));
    } else {
        auto absorbIt = tokens.find("absorption");
        auto thicknessIt = tokens.find("thickness");
        if (absorbIt != tokens.end() && thicknessIt != tokens.end()) {
            simd::float3 absorption{};
            float thicknessValue = 0.0f;
            if (!parseFloat3(absorbIt->second, absorption)) {
                errorMessage = "material absorption expects three floats";
                return false;
            }
            if (!parseFloat(thicknessIt->second, thicknessValue)) {
                errorMessage = "material thickness expects a float";
                return false;
            }
            float denom = std::max(thicknessValue, 1.0e-6f);
            dielectricSigmaAValue = simd_make_float3(std::max(absorption.x / denom, 0.0f),
                                                     std::max(absorption.y / denom, 0.0f),
                                                     std::max(absorption.z / denom, 0.0f));
        }
    }
    if (auto it = tokens.find("spectralSigmaA"); it != tokens.end()) {
        if (!parseFloat3(it->second, dielectricSigmaAValue)) {
            errorMessage = "material spectralSigmaA expects three floats";
            return false;
        }
        dielectricSigmaAValue = simd_make_float3(std::max(dielectricSigmaAValue.x, 0.0f),
                                                 std::max(dielectricSigmaAValue.y, 0.0f),
                                                 std::max(dielectricSigmaAValue.z, 0.0f));
        markExplicitSpectralTriplet();
    }

    // New source closures are selected explicitly. Never infer them from names or paths.
    float sourceModel = 0.0f;
    bool tungstenClosure = false;
    if (auto it = tokens.find("closure"); it != tokens.end()) {
        if (it->second == "tungsten" || it->second == "tungsten_smooth_coat" || it->second == "tungsten_oren_nayar") {
            tungstenClosure = true;
            sourceModel = it->second == "tungsten_oren_nayar" ?
                (type == PathTracerShaderTypes::MaterialType::Lambertian ? 5.0f : 0.0f) :
                it->second == "tungsten_smooth_coat" ? 4.0f :
                (type == PathTracerShaderTypes::MaterialType::Metal ? 1.0f :
                 type == PathTracerShaderTypes::MaterialType::Plastic ? 2.0f :
                 type == PathTracerShaderTypes::MaterialType::Dielectric ? 3.0f : 0.0f);
            if (sourceModel == 0.0f || (sourceModel == 4.0f && !isPlastic)) {
                errorMessage = "closure=tungsten requires metal/plastic/dielectric; tungsten_smooth_coat requires plastic; tungsten_oren_nayar requires lambert";
                return false;
            }
        } else if (it->second != "legacy") {
            errorMessage = "material closure expects legacy, tungsten, tungsten_smooth_coat or tungsten_oren_nayar";
            return false;
        }
    }
    float sourceDistribution = 2.0f;
    for (const auto& entry : {std::make_pair("nonlinear", 2.0f),
                              std::make_pair("dielectricRefraction", 3.0f),
                              std::make_pair("dielectricInterfaceAlbedo", 3.0f)}) {
        if (tokens.count(entry.first) && sourceModel != entry.second) {
            errorMessage = std::string(entry.first) + " is inapplicable to this closure";
            return false;
        }
    }
    for (const char* key : {"conductorReflectance", "conductorSingleScatter"}) {
        if (tokens.count(key) && sourceModel != 1.0f && sourceModel != 4.0f) {
            errorMessage = std::string(key) + " requires a conductor or coated conductor closure";
            return false;
        }
    }
    if (auto it = tokens.find("distribution"); it != tokens.end()) {
        if (it->second == "beckmann") sourceDistribution = 1.0f;
        else if (it->second != "ggx") {
            errorMessage = "material distribution expects beckmann or ggx";
            return false;
        }
        if (!tungstenClosure) {
            errorMessage = "material distribution requires an opt-in Tungsten closure";
            return false;
        }
    }
    float sourceAlpha = (isPlastic ? coatRoughnessValue * coatRoughnessValue : roughness * roughness);
    if (auto it = tokens.find("alpha"); it != tokens.end()) {
        if (!parseFloat(it->second, sourceAlpha) || !std::isfinite(sourceAlpha) || sourceAlpha < 0.0f || !tungstenClosure) {
            errorMessage = "material alpha expects a nonnegative finite float and a Tungsten closure";
            return false;
        }
    }
    if (sourceModel == 4.0f && !(sourceAlpha > 0.0f)) {
        errorMessage = "tungsten_smooth_coat requires positive substrate alpha";
        return false;
    }
    // Oren-Nayar keeps Tungsten's authored roughness (not squared) in sourceParams.z.
    if (sourceModel == 5.0f) sourceAlpha = roughness;
    bool sourceNonlinear = true;
    if ((sourceModel == 1.0f || sourceModel == 4.0f) &&
        (!tokens.count("eta") || !tokens.count("k") ||
         !std::isfinite(conductorEta.x) || !std::isfinite(conductorEta.y) || !std::isfinite(conductorEta.z) ||
         !std::isfinite(conductorK.x) || !std::isfinite(conductorK.y) || !std::isfinite(conductorK.z) ||
         conductorEta.x < 0 || conductorEta.y < 0 || conductorEta.z < 0 ||
         conductorK.x < 0 || conductorK.y < 0 || conductorK.z < 0 ||
         conductorEta.x+conductorK.x <= 0 || conductorEta.y+conductorK.y <= 0 || conductorEta.z+conductorK.z <= 0)) {
        errorMessage = "Tungsten conductor requires finite nonnegative eta and k with positive eta+k in every channel";
        return false;
    }
    if (thinDielectric && tokens.count("dielectricRefraction")) {
        errorMessage = "dielectricRefraction is only applicable to solid dielectric interfaces";
        return false;
    }
    bool conductorSingleScatter = true;
    bool sourceUseBaseColor = false;
    for (const auto& entry : {std::make_pair("nonlinear", &sourceNonlinear),
                              std::make_pair("dielectricRefraction", &sourceNonlinear),
                              std::make_pair("conductorSingleScatter", &conductorSingleScatter)}) {
        if (auto it = tokens.find(entry.first); it != tokens.end()) {
            if (!tungstenClosure || !parseBoolToken(it->second, *entry.second)) {
                errorMessage = std::string("material ") + entry.first + " expects on/off and a Tungsten closure";
                return false;
            }
        }
    }
    simd::float3 sourceReflectance = simd_make_float3(1.0f, 1.0f, 1.0f);
    for (const char* key : {"conductorReflectance", "dielectricInterfaceAlbedo"}) {
        if (auto it = tokens.find(key); it != tokens.end()) {
            if (!tungstenClosure) { errorMessage = std::string(key) + " requires a Tungsten closure"; return false; }
            if (it->second == "baseColor" && std::string(key) == "conductorReflectance") sourceUseBaseColor = true;
            else if (!parseFloat3(it->second, sourceReflectance) ||
                     !std::isfinite(sourceReflectance.x) || !std::isfinite(sourceReflectance.y) || !std::isfinite(sourceReflectance.z) ||
                     sourceReflectance.x < 0 || sourceReflectance.y < 0 || sourceReflectance.z < 0) {
                errorMessage = std::string(key) + " expects nonnegative finite RGB (or conductor baseColor)";
                return false;
            }
        }
    }

    uint32_t materialIndex = resources.addMaterial(baseColor,
                          roughness,
                          type,
                          ior,
                          emission,
                          emissionUsesEnvironment,
                          conductorEta,
                          conductorK,
                          hasConductorParameters,
                          coatRoughnessValue,
                          coatThicknessValue,
                          coatTintValue,
                          coatAbsorptionValue,
                          coatIorValue,
                          dielectricSigmaAValue,
                          sssSigmaAValue,
                          sssSigmaSValue,
                          sssMeanFreePathValue,
                          sssAnisotropyValue,
                          sssMethodValue,
                          sssCoatEnabledValue,
                          sssSigmaOverrideValue,
                          carpaintBaseMetallicValue,
                          carpaintBaseRoughnessValue,
                          carpaintFlakeSampleWeightValue,
                          carpaintFlakeRoughnessValue,
                          carpaintFlakeAnisotropyValue,
                          carpaintFlakeNormalStrengthValue,
                          carpaintFlakeScaleValue,
                          carpaintFlakeReflectanceScaleValue,
                          carpaintBaseEtaValue,
                          carpaintBaseKValue,
                          carpaintHasBaseConductorValue,
                          carpaintBaseTintValue,
                          thinDielectric,
                          spectralDispersionScaleValue,
                          spectralAbsorptionScaleValue,
                          spectralMaterialPolicyValue,
                          spectralTexturePolicyValue,
                          materialName);

    if (tungstenClosure) {
        auto updated = resources.materialsData()[materialIndex];
        // Integrate internal hemispherical Fresnel over cos², as Tungsten does.
        const float layerIor = (sourceModel == 2.0f || sourceModel == 4.0f) && tokens.count("coatIOR") ? coatIorValue : ior;
        if (!(layerIor > 0.0f) || !std::isfinite(layerIor)) {
            errorMessage = "Tungsten closure requires finite positive relative IOR";
            return false;
        }
        double diffuseFresnel = 0.0;
        constexpr int samples = 65536;
        auto fresnelInternal = [&](double cosI) {
            const double sinT2 = double(layerIor) * layerIor * (1.0 - cosI*cosI);
            if (sinT2 >= 1.0) return 1.0;
            const double cosT = std::sqrt(std::max(0.0, 1.0 - sinT2));
            const double rs = (layerIor*cosI - cosT)/(layerIor*cosI + cosT);
            const double rp = (cosI - layerIor*cosT)/(cosI + layerIor*cosT);
            return 0.5*(rs*rs + rp*rp);
        };
        if (sourceModel == 2.0f && layerIor != 1.0f) {
            for (int i = 0; i <= samples; ++i)
                diffuseFresnel += (i == 0 || i == samples ? 0.5 : 1.0) * fresnelInternal(std::sqrt(double(i)/samples));
            diffuseFresnel /= samples;
        }
        const float meanSigma = (coatAbsorptionValue.x + coatAbsorptionValue.y + coatAbsorptionValue.z)/3.0f;
        updated.sourceParams = simd_make_float4(sourceModel, sourceDistribution, sourceAlpha, sourceNonlinear ? 1.0f : 0.0f);
        updated.sourceReflectance = simd_make_float4(sourceReflectance, conductorSingleScatter ? 0.0f : 1.0f);
        updated.sourceFresnel = simd_make_float4(float(diffuseFresnel), std::exp(-2.0f*coatThicknessValue*meanSigma), sourceUseBaseColor ? 1.0f : 0.0f, layerIor);
        resources.updateMaterial(materialIndex, updated);
    }

    // Medium assignment is independent of dielectric relative IOR, as in Tungsten.
    uint32_t interfaceFlags = 0u;
    for (const auto& entry : {std::make_pair("interfacePrecision", PathTracerShaderTypes::kMaterialFlagInterfacePrecision),
                              std::make_pair("authoredDielectricNormal", PathTracerShaderTypes::kMaterialFlagAuthoredDielectricNormal)}) {
        if (auto it = tokens.find(entry.first); it != tokens.end()) {
            bool enabled = false;
            if ((entry.second == PathTracerShaderTypes::kMaterialFlagAuthoredDielectricNormal &&
                 type != PathTracerShaderTypes::MaterialType::Dielectric) || !parseBoolToken(it->second, enabled)) {
                errorMessage = std::string("material ") + entry.first + " expects on/off (authoredDielectricNormal requires dielectric)";
                return false;
            }
            if (enabled && entry.second == PathTracerShaderTypes::kMaterialFlagAuthoredDielectricNormal && sourceModel != 3.0f) {
                errorMessage = "authoredDielectricNormal requires closure=tungsten";
                return false;
            }
            if (enabled) interfaceFlags |= entry.second;
        }
    }
    if (auto it = tokens.find("mediumBoundary"); it != tokens.end()) {
        if (type != PathTracerShaderTypes::MaterialType::Dielectric ||
            (it->second != "legacy" && it->second != "interior" && it->second != "inherit")) {
            errorMessage = "material mediumBoundary expects legacy/interior/inherit on a dielectric";
            return false;
        }
        if (it->second == "interior") interfaceFlags |= PathTracerShaderTypes::kMaterialFlagExplicitInterior;
        if (it->second == "inherit") interfaceFlags |= PathTracerShaderTypes::kMaterialFlagMediumInherit;
    }
    if (interfaceFlags != 0u) {
        auto updated = resources.materialsData()[materialIndex];
        updated.materialFlags |= interfaceFlags;
        if (!resources.updateMaterial(materialIndex, updated)) {
            errorMessage = "failed to update dielectric interface transport";
            return false;
        }
    }

    if (!baseColorTexturePath.empty()) {
        fs::path texturePath(baseColorTexturePath);
        if (texturePath.is_relative()) {
            texturePath = fs::path(sceneDirectory) / texturePath;
        }
        std::error_code textureEc;
        fs::path textureCanonical = fs::weakly_canonical(texturePath, textureEc);
        if (textureEc || !fs::exists(textureCanonical, textureEc)) {
            errorMessage = "material baseColorTexture not found: " + texturePath.string();
            return false;
        }

        std::string textureError;
        PathTracer::TextureLoadStatus textureStatus = PathTracer::TextureLoadStatus::Failed;
        uint32_t textureIndex = resources.addMaterialTextureFromFile(textureCanonical.string(),
                                                                     /*srgb=*/baseTextureSrgb,
                                                                     &textureError,
                                                                     textureSamplerPtr,
                                                                     PathTracer::MaterialTextureSemantic::BaseColor,
                                                                     &textureStatus);
        if (textureIndex == 0xFFFFFFFFu) {
            if (textureStatus == PathTracer::TextureLoadStatus::SkippedByPolicy) {
                textureIndex = 0xFFFFFFFFu;
            } else {
                errorMessage = textureError.empty()
                    ? "failed to load material baseColorTexture"
                    : textureError;
                return false;
            }
        }

        if (textureIndex != 0xFFFFFFFFu) {
            const auto* materials = resources.materialsData();
            if (!materials || materialIndex >= resources.materialCount()) {
                errorMessage = "internal error while assigning material texture";
                return false;
            }

            auto updated = materials[materialIndex];
            updated.textureIndices0.x = textureIndex;
            updated.textureUvSet0.x = 0u;
            updated.textureTransform0 = simd_make_float4(baseColorUvScale.x, 0.0f, baseColorUvOffset.x, 0.0f);
            updated.textureTransform1 = simd_make_float4(0.0f, baseColorUvScale.y, baseColorUvOffset.y, 0.0f);
            if (type == PathTracerShaderTypes::MaterialType::PbrMetallicRoughness) {
                updated.pbrParams.x = 0.0f;
                updated.pbrParams.y = std::max(roughness, 1.0e-4f);
            }
            if (!resources.updateMaterial(materialIndex, updated)) {
                errorMessage = "failed to update textured material";
                return false;
            }
        }
    }

    // A tangent-space normal map on a random-walk subsurface material. It shapes only the material's coat lobe and the
    // coat/walk lobe choice, at the walk's entry (subsurface_coat_mapped_normal, material_access.metal); without a coat, or with another method, it
    // changes nothing, and the log says so. Linear data with the normal-map mip chain, as a glTF normalTexture (OpenGL
    // +Y), UV set 0, and the material's uvScale/uvOffset (the same transform as its baseColorTexture). normalScale scales x and y, as glTF.
    if (auto it = tokens.find("normalTexture"); it != tokens.end()) {
        if (type != PathTracerShaderTypes::MaterialType::Subsurface) {
            errorMessage = "material normalTexture is supported on type=sss materials only";
            return false;
        }
        float normalScale = 1.0f;
        if (auto scaleIt = tokens.find("normalScale"); scaleIt != tokens.end()) {
            if (!parseFloat(scaleIt->second, normalScale) || !std::isfinite(normalScale) || normalScale < 0.0f) {
                errorMessage = "material normalScale expects a finite float >= 0 (0 turns the map off)";
                return false;
            }
        }
        fs::path normalPath(it->second);
        if (normalPath.is_relative()) {
            normalPath = fs::path(sceneDirectory) / normalPath;
        }
        std::error_code normalEc;
        fs::path normalCanonical = fs::weakly_canonical(normalPath, normalEc);
        if (normalEc || !fs::exists(normalCanonical, normalEc)) {
            errorMessage = "material normalTexture not found: " + normalPath.string();
            return false;
        }
        std::string normalError;
        PathTracer::TextureLoadStatus normalStatus = PathTracer::TextureLoadStatus::Failed;
        const uint32_t normalIndex = resources.addMaterialTextureFromFile(normalCanonical.string(),
                                                                          /*srgb=*/false,
                                                                          &normalError,
                                                                          textureSamplerPtr,
                                                                          PathTracer::MaterialTextureSemantic::Normal,
                                                                          &normalStatus);
        if (normalIndex == 0xFFFFFFFFu && normalStatus != PathTracer::TextureLoadStatus::SkippedByPolicy) {
            errorMessage = normalError.empty() ? "failed to load material normalTexture" : normalError;
            return false;
        }
        if (normalIndex == 0xFFFFFFFFu) {
            NSLog(@"[Material] normalTexture %s skipped by the texture policy; the material renders without its normal map",
                  normalCanonical.string().c_str());
        }
        if (normalIndex != 0xFFFFFFFFu) {
            auto withNormal = resources.materialsData()[materialIndex];
            withNormal.textureIndices0.z = normalIndex;
            withNormal.textureUvSet0.z = 0u;
            withNormal.textureTransform4 = simd_make_float4(baseColorUvScale.x, 0.0f, baseColorUvOffset.x, 0.0f);
            withNormal.textureTransform5 = simd_make_float4(0.0f, baseColorUvScale.y, baseColorUvOffset.y, 0.0f);
            withNormal.pbrParams.w = normalScale;
            if (!resources.updateMaterial(materialIndex, withNormal)) {
                errorMessage = "failed to update the material's normalTexture";
                return false;
            }
            if (withNormal.sssParams.z <= 0.5f || withNormal.sssParams.y < 0.5f) {
                NSLog(@"[Material] normalTexture %s on a type=sss material without coat=on and method=randomwalk has no "
                      @"effect: the map shapes only a random-walk material's coat",
                      normalCanonical.string().c_str());
            }
        }
    } else if (tokens.find("normalScale") != tokens.end()) {
        errorMessage = "material normalScale needs normalTexture";
        return false;
    }

    // Independent scalar bindings share the source UV transform but retain their own dimensions.
    auto updated = resources.materialsData()[materialIndex];
    updated.textureTransform0 = simd_make_float4(baseColorUvScale.x, 0.0f, baseColorUvOffset.x, 0.0f);
    updated.textureTransform1 = simd_make_float4(0.0f, baseColorUvScale.y, baseColorUvOffset.y, 0.0f);
    updated.textureControl = simd_make_float4(1.0f, 0.0f, 1.0f, 0.0f);
    if (auto it = tokens.find("opacity"); it != tokens.end()) {
        float value;
        if (!parseFloat(it->second, value) || !std::isfinite(value) || value < 0.0f || value > 1.0f) {
            errorMessage = "material opacity expects a finite value in [0,1]";
            return false;
        }
        updated.textureControl.x = value;
        updated.textureControl.y = 1.0f;
    }
    if (auto it = tokens.find("bumpScale"); it != tokens.end()) {
        float scale;
        if (!parseFloat(it->second, scale) || !std::isfinite(scale)) {
            errorMessage = "material bumpScale expects a finite float";
            return false;
        }
        updated.textureControl.z = scale;
    }
    MaterialTextureSemantic opacitySemantic = MaterialTextureSemantic::ScalarAverage;
    if (auto it = tokens.find("opacityChannel"); it != tokens.end()) {
        if (it->second != "average" && it->second != "alpha") {
            errorMessage = "material opacityChannel expects average or alpha";
            return false;
        }
        if (it->second == "alpha") opacitySemantic = MaterialTextureSemantic::ScalarAlpha;
    }
    MaterialTextureSamplerDesc scalarSampler;
    scalarSampler.magFilter = scalarSampler.minFilter = 9729;
    scalarSampler.maxAnisotropy = 1u;
    for (const char* token : {"opacityTexture", "bumpTexture"}) {
        auto it = tokens.find(token);
        if (it == tokens.end()) continue;
        fs::path path(it->second);
        if (path.is_relative()) path = fs::path(sceneDirectory) / path;
        std::error_code ec;
        path = fs::weakly_canonical(path, ec);
        if (ec || !fs::is_regular_file(path)) {
            errorMessage = std::string(token) + " not found: " + it->second;
            return false;
        }
        std::string loadError;
        bool isOpacity = std::string(token) == "opacityTexture";
        auto index = resources.addMaterialTextureFromFile(path.string(), false, &loadError, &scalarSampler,
            isOpacity ? opacitySemantic : MaterialTextureSemantic::ScalarAverage);
        if (index == 0xFFFFFFFFu) {
            errorMessage = std::string(token) + ": " + loadError;
            return false;
        }
        if (isOpacity) {
            updated.textureIndices1.z = index;
            updated.textureControl.y = 1.0f;
        } else updated.textureIndices1.w = index;
    }
    for (const char* key : {"closure", "distribution", "alpha", "conductorReflectance", "conductorSingleScatter", "nonlinear", "dielectricInterfaceAlbedo", "dielectricRefraction", "interfacePrecision", "mediumBoundary", "authoredDielectricNormal", "bumpTexture", "bumpScale", "opacity", "opacityTexture", "opacityChannel", "textureFilter", "baseColorTextureColorSpace"}) {
        if (tokens.count(key)) updated.materialFlags |= PathTracerShaderTypes::kMaterialFlagSourceFeatures;
    }
    if (!resources.updateMaterial(materialIndex, updated)) return false;

    if (!materialName.empty()) {
        materialIndicesByName[materialName] = materialIndex;
    }
    return true;
}

bool SceneManager::parseSphere(const std::unordered_map<std::string, std::string>& tokens,
                               SceneResources& resources,
                               std::string& errorMessage) {
    auto centerIt = tokens.find("center");
    auto radiusIt = tokens.find("radius");
    auto materialIt = tokens.find("material");
    if (centerIt == tokens.end() || radiusIt == tokens.end() || materialIt == tokens.end()) {
        errorMessage = "sphere requires center, radius, and material tokens";
        return false;
    }

    simd::float3 center{};
    float radius = 0.0f;
    uint32_t materialIndex = 0;

    if (!parseFloat3(centerIt->second, center)) {
        errorMessage = "sphere center expects three floats";
        return false;
    }
    if (!parseFloat(radiusIt->second, radius)) {
        errorMessage = "sphere radius expects a float";
        return false;
    }
    if (!parseUInt(materialIt->second, materialIndex)) {
        errorMessage = "sphere material expects an integer index";
        return false;
    }
    if (materialIndex >= resources.materialCount()) {
        errorMessage = "sphere references material index that has not been defined yet";
        return false;
    }

    resources.addSphere(center, radius, materialIndex);
    return true;
}

bool SceneManager::parseBox(const std::unordered_map<std::string, std::string>& tokens,
                            SceneResources& resources,
                            std::string& errorMessage) {
    auto minIt = tokens.find("min");
    auto maxIt = tokens.find("max");
    auto materialIt = tokens.find("material");
    if (minIt == tokens.end() || maxIt == tokens.end() || materialIt == tokens.end()) {
        errorMessage = "box requires min, max, and material tokens";
        return false;
    }

    simd::float3 minCorner{};
    simd::float3 maxCorner{};
    if (!parseFloat3(minIt->second, minCorner)) {
        errorMessage = "box min expects three floats";
        return false;
    }
    if (!parseFloat3(maxIt->second, maxCorner)) {
        errorMessage = "box max expects three floats";
        return false;
    }

    uint32_t materialIndex = 0;
    if (!parseUInt(materialIt->second, materialIndex)) {
        errorMessage = "box material expects an integer index";
        return false;
    }
    if (materialIndex >= resources.materialCount()) {
        errorMessage = "box references material index that has not been defined yet";
        return false;
    }

    bool includeBottom = true;
    if (auto includeIt = tokens.find("includeBottom"); includeIt != tokens.end()) {
        uint32_t flag = 1;
        if (!parseUInt(includeIt->second, flag)) {
            errorMessage = "box includeBottom expects 0 or 1";
            return false;
        }
        includeBottom = (flag != 0);
    }

    bool twoSided = false;
    if (auto twoSidedIt = tokens.find("twoSided"); twoSidedIt != tokens.end()) {
        uint32_t flag = 0;
        if (!parseUInt(twoSidedIt->second, flag)) {
            errorMessage = "box twoSided expects 0 or 1";
            return false;
        }
        twoSided = (flag != 0);
    }

    simd::float3 translate = simd_make_float3(0.0f, 0.0f, 0.0f);
    bool hasTranslate = false;
    if (auto translateIt = tokens.find("translate"); translateIt != tokens.end()) {
        if (!parseFloat3(translateIt->second, translate)) {
            errorMessage = "box translate expects three floats";
            return false;
        }
        hasTranslate = true;
    }

    float rotateYDegrees = 0.0f;
    bool hasRotate = false;
    if (auto rotateIt = tokens.find("rotateY"); rotateIt != tokens.end()) {
        if (!parseFloat(rotateIt->second, rotateYDegrees)) {
            errorMessage = "box rotateY expects a float (degrees)";
            return false;
        }
        hasRotate = true;
    }

    if (!hasTranslate && !hasRotate) {
        resources.addBox(minCorner, maxCorner, materialIndex, includeBottom, twoSided);
        return true;
    }

    const float radians = rotateYDegrees * (kPi / 180.0f);
    float cosTheta = std::cosf(radians);
    float sinTheta = std::sinf(radians);

    simd::float4x4 rotation = matrix_identity_float4x4;
    rotation.columns[0] = simd_make_float4(cosTheta, 0.0f, -sinTheta, 0.0f);
    rotation.columns[1] = simd_make_float4(0.0f, 1.0f, 0.0f, 0.0f);
    rotation.columns[2] = simd_make_float4(sinTheta, 0.0f, cosTheta, 0.0f);

    simd::float4x4 translation = matrix_identity_float4x4;
    translation.columns[3] = simd_make_float4(translate, 1.0f);

    simd::float4x4 transform = simd_mul(translation, rotation);
    resources.addBoxTransformed(minCorner, maxCorner, materialIndex, transform, includeBottom, twoSided);
    return true;
}

bool SceneManager::parseRectangle(const std::unordered_map<std::string, std::string>& tokens,
                                  SceneResources& resources,
                                  std::string& errorMessage) {
    auto materialIt = tokens.find("material");
    if (materialIt == tokens.end()) {
        errorMessage = "rectangle requires a material token";
        return false;
    }

    uint32_t materialIndex = 0;
    if (!parseUInt(materialIt->second, materialIndex)) {
        errorMessage = "rectangle material expects an integer index";
        return false;
    }
    if (materialIndex >= resources.materialCount()) {
        errorMessage = "rectangle references material index that has not been defined yet";
        return false;
    }

    const char* axisLabels[3] = {"x", "y", "z"};
    struct AxisRange {
        float min = 0.0f;
        float max = 0.0f;
        bool isFixed = false;
    } axes[3];

    for (uint32_t axis = 0; axis < 3; ++axis) {
        auto it = tokens.find(axisLabels[axis]);
        if (it == tokens.end()) {
            std::ostringstream oss;
            oss << "rectangle requires " << axisLabels[axis] << " token";
            errorMessage = oss.str();
            return false;
        }
        bool isFixed = false;
        if (!parseFloatRange(it->second, axes[axis].min, axes[axis].max, isFixed)) {
            std::ostringstream oss;
            oss << "rectangle " << axisLabels[axis]
                << " expects either a single value or a min,max range";
            errorMessage = oss.str();
            return false;
        }
        axes[axis].isFixed = isFixed;
    }

    uint32_t fixedAxisCount = 0;
    uint32_t normalAxis = 0;
    for (uint32_t axis = 0; axis < 3; ++axis) {
        if (axes[axis].isFixed) {
            normalAxis = axis;
            ++fixedAxisCount;
        }
    }

    if (fixedAxisCount != 1) {
        errorMessage = "rectangle requires exactly one axis to be fixed to a single value";
        return false;
    }

    for (uint32_t axis = 0; axis < 3; ++axis) {
        if (axis == normalAxis) {
            continue;
        }
        if (axes[axis].isFixed) {
            std::ostringstream oss;
            oss << "rectangle " << axisLabels[axis]
                << " must provide a range (min,max) for in-plane axes";
            errorMessage = oss.str();
            return false;
        }
    }

    simd::float3 boundsMin = simd_make_float3(axes[0].min, axes[1].min, axes[2].min);
    simd::float3 boundsMax = simd_make_float3(axes[0].max, axes[1].max, axes[2].max);

    bool normalPositive = true;
    if (auto normalIt = tokens.find("normal"); normalIt != tokens.end()) {
        float normalValue = 1.0f;
        if (!parseFloat(normalIt->second, normalValue)) {
            errorMessage = "rectangle normal expects a float";
            return false;
        }
        normalPositive = normalValue >= 0.0f;
    }

    bool twoSided = false;
    if (auto twoSidedIt = tokens.find("twoSided"); twoSidedIt != tokens.end()) {
        uint32_t two = 0;
        if (!parseUInt(twoSidedIt->second, two)) {
            errorMessage = "rectangle twoSided expects 0 or 1";
            return false;
        }
        twoSided = (two != 0);
    }

    resources.addRectangle(boundsMin, boundsMax, normalAxis, normalPositive, twoSided, materialIndex);
    return true;
}

bool SceneManager::parseDisk(const std::unordered_map<std::string, std::string>& tokens,
                             SceneResources& resources,
                             std::string& errorMessage) {
    auto materialIt = tokens.find("material");
    if (materialIt == tokens.end()) {
        errorMessage = "disk requires a material token";
        return false;
    }

    uint32_t materialIndex = 0;
    if (!parseUInt(materialIt->second, materialIndex)) {
        errorMessage = "disk material expects an integer index";
        return false;
    }
    if (materialIndex >= resources.materialCount()) {
        errorMessage = "disk references material index that has not been defined yet";
        return false;
    }

    const char* axisLabels[3] = {"x", "y", "z"};
    simd::float3 center = simd_make_float3(0.0f, 0.0f, 0.0f);
    for (uint32_t axis = 0; axis < 3; ++axis) {
        auto it = tokens.find(axisLabels[axis]);
        if (it == tokens.end()) {
            std::ostringstream oss;
            oss << "disk requires " << axisLabels[axis] << " token";
            errorMessage = oss.str();
            return false;
        }
        float valueMin = 0.0f;
        float valueMax = 0.0f;
        bool isFixed = false;
        if (!parseFloatRange(it->second, valueMin, valueMax, isFixed) || !isFixed) {
            std::ostringstream oss;
            oss << "disk " << axisLabels[axis] << " expects a single float";
            errorMessage = oss.str();
            return false;
        }
        center[axis] = valueMin;
    }

    auto radiusIt = tokens.find("radius");
    if (radiusIt == tokens.end()) {
        errorMessage = "disk requires a radius token";
        return false;
    }
    float radius = 0.0f;
    if (!parseFloat(radiusIt->second, radius)) {
        errorMessage = "disk radius expects a float";
        return false;
    }
    radius = std::max(radius, 0.0f);
    if (!(radius > 0.0f)) {
        errorMessage = "disk radius must be > 0";
        return false;
    }

    auto axisIt = tokens.find("axis");
    if (axisIt == tokens.end()) {
        errorMessage = "disk requires an axis token (x, y, or z)";
        return false;
    }

    uint32_t normalAxis = 2u;
    std::string axisValue = axisIt->second;
    std::string axisLower;
    axisLower.reserve(axisValue.size());
    for (char ch : axisValue) {
        axisLower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    if (axisLower == "x") {
        normalAxis = 0u;
    } else if (axisLower == "y") {
        normalAxis = 1u;
    } else if (axisLower == "z") {
        normalAxis = 2u;
    } else {
        errorMessage = "disk axis must be x, y, or z";
        return false;
    }

    bool normalPositive = true;
    if (auto normalIt = tokens.find("normal"); normalIt != tokens.end()) {
        float normalValue = 1.0f;
        if (!parseFloat(normalIt->second, normalValue)) {
            errorMessage = "disk normal expects a float";
            return false;
        }
        normalPositive = normalValue >= 0.0f;
    }

    bool twoSided = false;
    if (auto twoSidedIt = tokens.find("twoSided"); twoSidedIt != tokens.end()) {
        uint32_t flag = 0;
        if (!parseUInt(twoSidedIt->second, flag)) {
            errorMessage = "disk twoSided expects 0 or 1";
            return false;
        }
        twoSided = (flag != 0);
    }

    resources.addDisk(center, normalAxis, normalPositive, radius, twoSided, materialIndex);
    return true;
}

// Invisible punctual lights, with optional receiver-facing disk jitter.
// Material RGB is intensity. Legacy falloff defaults to the reference's 1 m cap;
// inverse_square evaluates physical 1/r^2 falloff without that cap.
bool SceneManager::parseReferencePoint(const std::unordered_map<std::string, std::string>& tokens,
                                      SceneResources& resources,
                                      std::string& errorMessage) {
    const auto positionIt = tokens.find("position");
    const auto materialIt = tokens.find("material");
    simd::float3 position{};
    uint32_t materialIndex = 0u;
    if (positionIt == tokens.end() || !parseFloat3(positionIt->second, position) ||
        !std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(position.z)) {
        errorMessage = "reference_point requires finite position=<x,y,z>";
        return false;
    }
    if (materialIt == tokens.end() || !parseUInt(materialIt->second, materialIndex) ||
        materialIndex >= resources.materialCount()) {
        errorMessage = "reference_point requires a previously defined material index";
        return false;
    }
    float radius = 0.1f;
    if (auto it = tokens.find("radius"); it != tokens.end()) {
        if (!parseFloat(it->second, radius)) {
            errorMessage = "reference_point radius expects a float";
            return false;
        }
    }
    if (!std::isfinite(radius) || radius < 0.0f) {
        errorMessage = "reference_point radius must be finite and nonnegative";
        return false;
    }
    bool inverseSquareFalloff = false;
    if (auto it = tokens.find("falloff"); it != tokens.end()) {
        if (it->second == "inverse_square") {
            inverseSquareFalloff = true;
        } else if (it->second != "legacy") {
            errorMessage = "reference_point falloff expects legacy or inverse_square";
            return false;
        }
    }
    float minimumDistance = 1.0f;
    if (auto it = tokens.find("minDistance"); it != tokens.end()) {
        if (!parseFloat(it->second, minimumDistance) || !std::isfinite(minimumDistance) ||
            !(minimumDistance > 0.0f) ||
            !std::isnormal(minimumDistance * minimumDistance)) {
            errorMessage = "reference_point minDistance must be finite and positive with a normal float square";
            return false;
        }
        if (inverseSquareFalloff && minimumDistance != 1.0f) {
            errorMessage = "reference_point custom minDistance applies only to falloff=legacy";
            return false;
        }
    }
    resources.addReferencePointLight(position, radius, materialIndex, inverseSquareFalloff, minimumDistance);
    return true;
}

bool SceneManager::parseDirectionalLight(const std::unordered_map<std::string, std::string>& tokens,
                                         SceneResources& resources,
                                         std::string& errorMessage) {
    simd::float3 directionToLight = simd_make_float3(0.0f, 1.0f, 0.0f);
    bool hasDirection = false;
    for (const char* key : {"direction", "dir", "directionToLight"}) {
        auto it = tokens.find(key);
        if (it == tokens.end()) {
            continue;
        }
        if (!parseFloat3(it->second, directionToLight)) {
            errorMessage = "sun direction expects three floats";
            return false;
        }
        hasDirection = true;
        break;
    }
    if (!hasDirection) {
        errorMessage = "sun requires direction=<x,y,z> pointing from the shaded point toward the light";
        return false;
    }

    simd::float3 color = simd_make_float3(1.0f, 0.93f, 0.82f);
    if (auto colorIt = tokens.find("color"); colorIt != tokens.end()) {
        if (!parseFloat3(colorIt->second, color)) {
            errorMessage = "sun color expects three floats";
            return false;
        }
    } else if (auto radianceIt = tokens.find("radiance"); radianceIt != tokens.end()) {
        if (!parseFloat3(radianceIt->second, color)) {
            errorMessage = "sun radiance expects three floats";
            return false;
        }
    }

    float intensity = 1.0f;
    if (auto intensityIt = tokens.find("intensity"); intensityIt != tokens.end()) {
        if (!parseFloat(intensityIt->second, intensity)) {
            errorMessage = "sun intensity expects a float";
            return false;
        }
    }

    float selectionWeight = 1.0f;
    if (auto weightIt = tokens.find("selectionWeight"); weightIt != tokens.end()) {
        if (!parseFloat(weightIt->second, selectionWeight)) {
            errorMessage = "sun selectionWeight expects a float";
            return false;
        }
    }

    float angularRadiusDegrees = 0.0f;
    if (auto radiusIt = tokens.find("angularRadius"); radiusIt != tokens.end()) {
        if (!parseFloat(radiusIt->second, angularRadiusDegrees) ||
            !std::isfinite(angularRadiusDegrees) ||
            angularRadiusDegrees < 0.0f || angularRadiusDegrees > 90.0f) {
            errorMessage = "sun angularRadius expects a finite number of degrees in [0, 90]";
            return false;
        }
    }

    resources.addDirectionalLight(directionToLight,
                                  simd_make_float3(std::max(color.x * intensity, 0.0f),
                                                   std::max(color.y * intensity, 0.0f),
                                                   std::max(color.z * intensity, 0.0f)),
                                  selectionWeight,
                                  angularRadiusDegrees);
    return true;
}

bool SceneManager::parseMesh(const std::unordered_map<std::string, std::string>& tokens,
                             SceneResources& resources,
                             std::string& errorMessage,
                             RenderSettings& inOutSettings,
                             bool allowEmbeddedCameraOverride,
                             const std::string& sceneDirectory,
                             const std::unordered_map<std::string, uint32_t>& materialIndicesByName) {
    std::string meshName;
    if (auto nameIt = tokens.find("name"); nameIt != tokens.end()) {
        meshName = nameIt->second;
    }

    std::string typeLower;
    if (auto typeIt = tokens.find("type"); typeIt != tokens.end()) {
        typeLower.reserve(typeIt->second.size());
        for (char ch : typeIt->second) {
            typeLower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
    }
    const bool isPlane = (typeLower == "plane" || typeLower == "quad");

    const auto pathIt = tokens.find("path");
    const auto fileIt = tokens.find("file");

    fs::path meshPath;
    if (!isPlane) {
        const std::string* pathValue = nullptr;
        if (pathIt != tokens.end()) {
            pathValue = &pathIt->second;
        } else if (fileIt != tokens.end()) {
            pathValue = &fileIt->second;
        }

        if (!pathValue) {
            errorMessage = "mesh requires path or file token";
            return false;
        }

        meshPath = fs::path(*pathValue);
        if (meshPath.is_relative()) {
            if (!sceneDirectory.empty()) {
                meshPath = fs::path(sceneDirectory) / meshPath;
            } else {
                std::error_code cwdEc;
                meshPath = fs::current_path(cwdEc) / meshPath;
            }
        }

        std::error_code canonicalEc;
        fs::path canonical = fs::weakly_canonical(meshPath, canonicalEc);
        if (canonicalEc || !fs::exists(canonical)) {
            std::ostringstream oss;
            oss << "mesh file not found: " << meshPath.string();
            errorMessage = oss.str();
            return false;
        }
        meshPath = canonical;
    }

    simd::float3 translation = simd_make_float3(0.0f, 0.0f, 0.0f);
    simd::float3 rotationDeg = simd_make_float3(0.0f, 0.0f, 0.0f);
    simd::float3 scale = simd_make_float3(1.0f, 1.0f, 1.0f);

    if (auto translateIt = tokens.find("translate"); translateIt != tokens.end()) {
        if (!parseFloat3(translateIt->second, translation)) {
            errorMessage = "mesh translate expects three floats";
            return false;
        }
    } else if (auto positionIt = tokens.find("position"); positionIt != tokens.end()) {
        if (!parseFloat3(positionIt->second, translation)) {
            errorMessage = "mesh position expects three floats";
            return false;
        }
    }

    if (auto rotateIt = tokens.find("rotate"); rotateIt != tokens.end()) {
        if (!parseFloat3(rotateIt->second, rotationDeg)) {
            errorMessage = "mesh rotate expects three floats (degrees)";
            return false;
        }
    }

    if (auto scaleIt = tokens.find("scale"); scaleIt != tokens.end()) {
        if (!parseFloat3(scaleIt->second, scale)) {
            float uniformScale = 1.0f;
            if (!parseFloat(scaleIt->second, uniformScale)) {
                errorMessage = "mesh scale expects one float or three floats";
                return false;
            }
            scale = simd_make_float3(uniformScale, uniformScale, uniformScale);
        }
    }

    uint32_t materialIndex = 0;
    auto materialIt = tokens.find("material");
    if (!isPlane) {
        std::string extension = meshPath.extension().string();
        std::string extensionLower;
        extensionLower.reserve(extension.size());
        for (char ch : extension) {
            extensionLower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }

        if (extensionLower == ".gltf" || extensionLower == ".glb") {
        if (SceneLoadDiagnosticsVerboseEnabled()) {
            std::fprintf(stderr,
                         "[SceneDiag] meshRoute path='%s' ext='%s' route=gltf\n",
                         meshPath.string().c_str(),
                         extensionLower.c_str());
        }
            std::string gltfError;
            GltfCameraInfo gltfCamera{};
            GltfLoadOptions gltfOptions{};
            gltfOptions.enableViewerCompatibilityMode = inOutSettings.gltfViewerCompatibilityMode;
            gltfOptions.thinWalledTransmissionFallback = inOutSettings.gltfThinWalledFallback;
            gltfOptions.emissiveScale = std::max(inOutSettings.gltfEmissiveScale, 0.0f);
            gltfOptions.forceLinearBaseColor = inOutSettings.gltfCompatForceLinearBaseColor;
            gltfOptions.forceLinearEmissive = inOutSettings.gltfCompatForceLinearEmissive;
            gltfOptions.flipTexcoordV = inOutSettings.gltfCompatFlipTexcoordV;
            auto parseMeshBoolToken = [&](const char* tokenName, bool& outValue) -> bool {
                auto itTok = tokens.find(tokenName);
                if (itTok == tokens.end()) {
                    return true;
                }
                uint32_t flag = 0;
                if (!parseUInt(itTok->second, flag)) {
                    errorMessage = std::string("mesh ") + tokenName + " expects 0 or 1";
                    return false;
                }
                outValue = (flag != 0u);
                return true;
            };
            if (!parseMeshBoolToken("gltfAnimation", gltfOptions.enableAnimationSampling)) {
                return false;
            }
            if (!parseMeshBoolToken("gltfSampleAnimation", gltfOptions.enableAnimationSampling)) {
                return false;
            }
            if (!parseMeshBoolToken("gltfLoopAnimation", gltfOptions.loopAnimation)) {
                return false;
            }
            if (!parseMeshBoolToken("gltfPunctualLights", gltfOptions.importPunctualLights)) {
                return false;
            }
            if (!parseMeshBoolToken("gltfTexturedEmissionNee", gltfOptions.texturedEmissionNee)) {
                return false;
            }
            if (!parseMeshBoolToken("gltfReferenceDielectricContinuation",
                                    gltfOptions.referenceDielectricContinuation)) {
                return false;
            }
            if (!parseMeshBoolToken("gltfBarcelonaPavilionRules", gltfOptions.barcelonaPavilionRules)) {
                return false;
            }
            if (auto it = tokens.find("gltfAnimationIndex"); it != tokens.end()) {
                uint32_t value = 0u;
                if (!parseUInt(it->second, value)) {
                    errorMessage = "mesh gltfAnimationIndex expects an integer";
                    return false;
                }
                gltfOptions.animationIndex = static_cast<int>(value);
            }
            if (auto it = tokens.find("gltfAnimationTime"); it != tokens.end()) {
                float value = 0.0f;
                if (!parseFloat(it->second, value)) {
                    errorMessage = "mesh gltfAnimationTime expects a float";
                    return false;
                }
                gltfOptions.animationTimeSeconds = value;
            }
            if (auto it = tokens.find("gltfPunctualLightScale"); it != tokens.end()) {
                float value = 1.0f;
                if (!parseFloat(it->second, value)) {
                    errorMessage = "mesh gltfPunctualLightScale expects a float";
                    return false;
                }
                gltfOptions.punctualLightIntensityScale = std::max(value, 0.0f);
            }
            if (auto it = tokens.find("gltfTransmissionScale"); it != tokens.end()) {
                float value = 1.0f;
                if (!parseFloat(it->second, value)) {
                    errorMessage = "mesh gltfTransmissionScale expects a float";
                    return false;
                }
                gltfOptions.transmissionScale = std::max(value, 0.0f);
            }
            if (auto it = tokens.find("gltfRoughnessOverride"); it != tokens.end()) {
                float value = -1.0f;
                if (!parseFloat(it->second, value)) {
                    errorMessage = "mesh gltfRoughnessOverride expects a float";
                    return false;
                }
                gltfOptions.roughnessOverride = std::clamp(value, 0.0f, 1.0f);
            }
            if (auto it = tokens.find("gltfMaterialFactors"); it != tokens.end()) {
                const char* factorError =
                    "mesh gltfMaterialFactors expects material:roughness:R:G:B:metallic pairs "
                    "(roughness in [0,1.5], metallic in [0,1], RGB in [0,4])";
                if (it->second.empty() || it->second.back() == ',') {
                    errorMessage = factorError;
                    return false;
                }
                std::istringstream entries(it->second);
                std::string entry;
                while (std::getline(entries, entry, ',')) {
                    float values[5]{};
                    for (int i = 4; i >= 0; --i) {
                        const size_t separator = entry.rfind(':');
                        if (separator == std::string::npos ||
                            !parseFloat(entry.substr(separator + 1u), values[i]) ||
                            !std::isfinite(values[i]) || values[i] < 0.0f ||
                            values[i] > (i == 0 ? 1.5f : (i == 4 ? 1.0f : 4.0f))) {
                            errorMessage = factorError;
                            return false;
                        }
                        entry.resize(separator);
                    }
                    const std::string name = trim(entry);
                    GltfMaterialFactors factors;
                    factors.roughnessMultiplier = values[0];
                    factors.baseColorMultiplier = simd_make_float3(values[1], values[2], values[3]);
                    factors.metallicMultiplier = values[4];
                    if (name.empty() || !gltfOptions.materialFactorsByName.emplace(name, factors).second) {
                        errorMessage = factorError;
                        return false;
                    }
                }
            }
            if (auto it = tokens.find("gltfAlphaOverride"); it != tokens.end()) {
                float value = -1.0f;
                if (!parseFloat(it->second, value)) {
                    errorMessage = "mesh gltfAlphaOverride expects a float";
                    return false;
                }
                gltfOptions.alphaOverride = std::clamp(value, 0.0f, 1.0f);
            }
            auto appendDisableOrmPatterns = [&](const std::string& value) {
                std::string token;
                token.reserve(value.size());
                auto flushToken = [&]() {
                    std::string trimmed = SceneManager::trim(token);
                    if (!trimmed.empty()) {
                        gltfOptions.disableOrmMaterialNameSubstrings.push_back(trimmed);
                    }
                    token.clear();
                };
                for (char c : value) {
                    if (c == ',' || c == ';') {
                        flushToken();
                        continue;
                    }
                    token.push_back(c);
                }
                flushToken();
            };
            if (auto it = tokens.find("disableOrmMaterials"); it != tokens.end()) {
                appendDisableOrmPatterns(it->second);
            }
            if (auto it = tokens.find("gltfDisableOrmMaterials"); it != tokens.end()) {
                appendDisableOrmPatterns(it->second);
            }
            if (auto it = tokens.find("disableOrmRoughness"); it != tokens.end()) {
                float value = -1.0f;
                if (!parseFloat(it->second, value)) {
                    errorMessage = "mesh disableOrmRoughness expects a float";
                    return false;
                }
                gltfOptions.disableOrmRoughnessOverride = std::clamp(value, 0.0f, 1.0f);
            }
            if (auto it = tokens.find("gltfDisableOrmRoughness"); it != tokens.end()) {
                float value = -1.0f;
                if (!parseFloat(it->second, value)) {
                    errorMessage = "mesh gltfDisableOrmRoughness expects a float";
                    return false;
                }
                gltfOptions.disableOrmRoughnessOverride = std::clamp(value, 0.0f, 1.0f);
            }
            size_t meshStartIndex = resources.meshes().size();
            if (!LoadGltfScene(meshPath.string(), resources, gltfError, &gltfCamera, &gltfOptions)) {
                errorMessage = gltfError.empty() ? "Failed to load glTF scene" : gltfError;
                return false;
            }
            simd::float4x4 sceneTransform = ComposeTransform(translation, rotationDeg, scale);
            size_t meshEndIndex = resources.meshes().size();
            for (size_t i = meshStartIndex; i < meshEndIndex; ++i) {
                uint32_t meshIndex = static_cast<uint32_t>(i);
                const simd::float4x4& meshLocalToWorld = resources.meshTransform(meshIndex);
                simd::float4x4 combined = simd_mul(sceneTransform, meshLocalToWorld);
                resources.setMeshTransform(meshIndex, combined);
            }
            if (SceneLoadDiagnosticsVerboseEnabled()) {
                const size_t loadedMeshCount = (meshEndIndex > meshStartIndex) ? (meshEndIndex - meshStartIndex) : 0u;
                std::fprintf(stderr,
                             "[SceneDiag] meshRoute path='%s' ext='%s' route=gltf loadedMeshes=%zu\n",
                             meshPath.string().c_str(),
                             extensionLower.c_str(),
                             loadedMeshCount);
            }
            bool useEmbeddedCamera = allowEmbeddedCameraOverride;
            if (auto it = tokens.find("useEmbeddedCamera"); it != tokens.end()) {
                uint32_t flag = 0u;
                if (!parseUInt(it->second, flag)) {
                    errorMessage = "mesh useEmbeddedCamera expects 0 or 1";
                    return false;
                }
                useEmbeddedCamera = (flag != 0u);
            }
            if (auto it = tokens.find("gltfUseEmbeddedCamera"); it != tokens.end()) {
                uint32_t flag = 0u;
                if (!parseUInt(it->second, flag)) {
                    errorMessage = "mesh gltfUseEmbeddedCamera expects 0 or 1";
                    return false;
                }
                useEmbeddedCamera = (flag != 0u);
            }
            if (useEmbeddedCamera &&
                gltfCamera.valid && gltfCamera.hasPerspective && gltfCamera.yfov > 0.0f) {
                constexpr float kPi = 3.14159265358979323846f;
                float distance = gltfCamera.hasSceneBounds
                    ? std::max(gltfCamera.sceneRadius * 2.0f, 0.1f)
                    : 1.0f;
                simd::float3 forward = simd_normalize(gltfCamera.forward);
                simd::float3 target = gltfCamera.position + forward * distance;
                simd::float3 offset = gltfCamera.position - target;
                float yaw = std::atan2(offset.z, offset.x);
                float pitch = std::atan2(offset.y, std::sqrt(offset.x * offset.x + offset.z * offset.z));
                inOutSettings.cameraTarget = target;
                inOutSettings.cameraDistance = distance;
                inOutSettings.cameraYaw = yaw;
                inOutSettings.cameraPitch = pitch;
                inOutSettings.cameraVerticalFov = gltfCamera.yfov * (180.0f / kPi);
                inOutSettings.cameraDefocusAngle = 0.0f;
                inOutSettings.cameraFocusDistance = distance;
            } else if (useEmbeddedCamera && gltfCamera.hasSceneBounds) {
                const float distance = std::max(gltfCamera.sceneRadius * 2.25f, 0.1f);
                inOutSettings.cameraTarget = gltfCamera.sceneCenter;
                inOutSettings.cameraDistance = distance;
                inOutSettings.cameraYaw = 0.72f;
                inOutSettings.cameraPitch = 0.18f;
                inOutSettings.cameraVerticalFov = std::max(inOutSettings.cameraVerticalFov, 45.0f);
                inOutSettings.cameraDefocusAngle = 0.0f;
                inOutSettings.cameraFocusDistance = distance;
            }
            return true;
        }
    }

    if (materialIt == tokens.end()) {
        errorMessage = "mesh requires material token";
        return false;
    }

    if (!parseUInt(materialIt->second, materialIndex)) {
        auto nameIt = materialIndicesByName.find(materialIt->second);
        if (nameIt == materialIndicesByName.end()) {
            errorMessage = "mesh material expects an index or known material name";
            return false;
        }
        materialIndex = nameIt->second;
    }
    if (materialIndex >= resources.materialCount()) {
        errorMessage = "mesh references material index that has not been defined yet";
        return false;
    }

    std::shared_ptr<LoadedMeshData> meshData = std::make_shared<LoadedMeshData>();
    bool meshCacheHit = false;
    std::string loadError;
    if (isPlane) {
        meshData->vertices.resize(4);
        meshData->indices = {0, 1, 2, 0, 2, 3};

        meshData->vertices[0].position = simd_make_float3(-0.5f, 0.0f, -0.5f);
        meshData->vertices[1].position = simd_make_float3(0.5f, 0.0f, -0.5f);
        meshData->vertices[2].position = simd_make_float3(0.5f, 0.0f, 0.5f);
        meshData->vertices[3].position = simd_make_float3(-0.5f, 0.0f, 0.5f);

        for (auto& vertex : meshData->vertices) {
            vertex.normal = simd_make_float3(0.0f, 1.0f, 0.0f);
        }
        meshData->vertices[0].uv = simd_make_float2(0.0f, 0.0f);
        meshData->vertices[1].uv = simd_make_float2(1.0f, 0.0f);
        meshData->vertices[2].uv = simd_make_float2(1.0f, 1.0f);
        meshData->vertices[3].uv = simd_make_float2(0.0f, 1.0f);
    } else {
        std::string extension = meshPath.extension().string();
        std::string extensionLower;
        extensionLower.reserve(extension.size());
        for (char ch : extension) {
            extensionLower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }

        if (extensionLower != ".obj" && extensionLower != ".ply") {
            errorMessage = "mesh format not supported: " + extension;
            return false;
        }

        const std::string meshCacheKey = meshPath.string();
        auto cacheIt = gSceneMeshLoadCache.find(meshCacheKey);
        if (cacheIt != gSceneMeshLoadCache.end() && cacheIt->second) {
            meshData = cacheIt->second;
            meshCacheHit = true;
        } else {
            bool loaded = false;
            if (extensionLower == ".obj") {
                loaded = LoadObjMesh(meshPath, *meshData, loadError);
            } else {
                loaded = LoadPlyMesh(meshPath, *meshData, loadError);
            }

            if (!loaded) {
                errorMessage = loadError;
                return false;
            }

            gSceneMeshLoadCache[meshCacheKey] = meshData;
        }

        if (SceneLoadDiagnosticsVerboseEnabled()) {
            std::fprintf(stderr,
                         "[SceneDiag] meshRoute path='%s' ext='%s' route=%s cacheHit=%d vertices=%zu indices=%zu triangles=%zu\n",
                         meshPath.string().c_str(),
                         extensionLower.c_str(),
                         (extensionLower == ".ply") ? "tinyply" : "tinyobj",
                         meshCacheHit ? 1 : 0,
                         meshData->vertices.size(),
                         meshData->indices.size(),
                         meshData->indices.size() / 3u);
        }
    }

    if (meshData->indices.size() % 3 != 0) {
        errorMessage = "mesh loader produced a non-triangle index buffer";
        return false;
    }

    simd::float4x4 localToWorld = ComposeTransform(translation, rotationDeg, scale);
    uint32_t vertexCount = static_cast<uint32_t>(meshData->vertices.size());
    uint32_t indexCount = static_cast<uint32_t>(meshData->indices.size());

    if (vertexCount == 0 || indexCount == 0) {
        errorMessage = "mesh contains no renderable geometry";
        return false;
    }

    // Every mesh line that names the same file shares the cached arrays instead of copying them: the aliasing
    // pointers keep the cached LoadedMeshData alive, and SceneResources never writes through them.
    std::shared_ptr<const std::vector<SceneResources::MeshVertex>> sharedVertices(meshData, &meshData->vertices);
    std::shared_ptr<const std::vector<uint32_t>> sharedIndices(meshData, &meshData->indices);
    resources.addMesh(std::move(sharedVertices),
                      std::move(sharedIndices),
                      localToWorld,
                      localToWorld,
                      materialIndex,
                      std::move(meshName),
                      isPlane ? std::string{} : meshPath.string());

    if (SceneLoadDiagnosticsVerboseEnabled() && isPlane) {
        std::fprintf(stderr,
                     "[SceneDiag] meshRoute route=proceduralPlane vertices=%u indices=%u triangles=%u\n",
                     vertexCount,
                     indexCount,
                     indexCount / 3u);
    }

    return true;
}

std::string SceneManager::readDisplayName(const std::string& filePath) {
    std::ifstream stream(filePath);
    if (!stream.is_open()) {
        return {};
    }

    std::string line;
    while (std::getline(stream, line)) {
        std::string trimmed = trim(line);
        if (trimmed.empty()) {
            continue;
        }
        if (trimmed.front() == '#') {
            trimmed.erase(trimmed.begin());
            return trim(trimmed);
        }
        break;
    }

    return {};
}

const SceneManager::SceneInfo* SceneManager::findScene(const std::string& identifier) const {
    auto it = m_sceneIndexById.find(identifier);
    if (it == m_sceneIndexById.end()) {
        return nullptr;
    }
    return &m_scenes[it->second];
}

}  // namespace PathTracer
