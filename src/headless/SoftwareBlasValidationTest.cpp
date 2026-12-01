// Software BVH tree validation (include/renderer/SoftwareBlasPacking.h): a valid TinyBVH tree passes, and each kind
// of broken tree fails with a message that names the node. The broken trees are made on purpose: a truncated
// primitive index list (the triCount copy that spatial splits break), a primitive index past the triangle count,
// an invalid child, and a stack smaller than the tree depth. BuildSoftwareBlasTree keeps the reference tree for
// standard, measures the hq tree's depth, and rebuilds an hq tree deeper than the stack with the reference builder.

#define TINYBVH_IMPLEMENTATION
#include "tiny_bvh.h"
#include "renderer/SoftwareBlasPacking.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using PathTracer::PackSoftwareBlasNode;
using PathTracer::SoftwareBlasCheck;
using PathTracer::ValidateSoftwareBlas;

namespace {

int g_failures = 0;

void expect(bool condition, const char* what, const SoftwareBlasCheck& check) {
    std::printf("%s %s%s%s\n", condition ? "PASS" : "FAIL", what, check.error.empty() ? "" : ": ",
                check.error.c_str());
    if (!condition) {
        ++g_failures;
    }
}

// Deterministic triangle soup: small triangles, plus long thin diagonal ones that spatial splits cut.
std::vector<tinybvh::bvhvec4> MakeTriangles(uint32_t count, bool longDiagonals) {
    std::vector<tinybvh::bvhvec4> verts;
    uint32_t state = 12345u;
    auto rnd = [&state]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state >> 8) / static_cast<float>(1u << 24);
    };
    for (uint32_t t = 0; t < count; ++t) {
        const float x = rnd() * 10.0f, y = rnd() * 10.0f, z = rnd() * 10.0f;
        if (longDiagonals && (t % 4u) == 0u) {
            verts.emplace_back(x * 0.1f, y * 0.1f, z * 0.1f, 0.0f);
            verts.emplace_back(10.0f - x * 0.1f, 10.0f - y * 0.1f, 10.0f - z * 0.1f, 0.0f);
            verts.emplace_back(10.0f - x * 0.1f, 10.0f - y * 0.1f + 0.05f, 10.0f - z * 0.1f, 0.0f);
        } else {
            verts.emplace_back(x, y, z, 0.0f);
            verts.emplace_back(x + 0.2f * rnd(), y + 0.2f * rnd(), z, 0.0f);
            verts.emplace_back(x, y + 0.2f * rnd(), z + 0.2f * rnd(), 0.0f);
        }
    }
    return verts;
}

// Packs a built tree as SceneAccel.mm does, behind kNodePad dummy nodes and kIndexPad dummy indices, so the checks
// also cover the offsets of a BLAS that is not the first one in the packed arrays.
struct Packed {
    std::vector<PathTracerShaderTypes::BvhNode> nodes;
    std::vector<uint32_t> indices;
    uint32_t nodeBase = 0;
    uint32_t nodeCount = 0;
    uint32_t primBase = 0;
    uint32_t primIndexCount = 0;
};

Packed Pack(const tinybvh::BVH& bvh, uint32_t copiedIndices) {
    constexpr uint32_t kNodePad = 5u;
    constexpr uint32_t kIndexPad = 7u;
    Packed p;
    p.nodes.resize(kNodePad);
    p.indices.assign(kIndexPad, 0u);
    p.nodeBase = kNodePad;
    p.nodeCount = bvh.usedNodes;
    p.primBase = kIndexPad;
    p.primIndexCount = copiedIndices;
    for (uint32_t n = 0; n < bvh.usedNodes; ++n) {
        p.nodes.push_back(PackSoftwareBlasNode(bvh.bvhNode[n], p.nodeBase, bvh.usedNodes));
    }
    p.indices.insert(p.indices.end(), bvh.primIdx, bvh.primIdx + copiedIndices);
    return p;
}

SoftwareBlasCheck Validate(const Packed& p, uint32_t primIndexCount, uint32_t triangleCount, uint32_t stackSize) {
    return ValidateSoftwareBlas(p.nodes.data(), p.nodes.size(), p.nodeBase, p.nodeCount, p.indices.data(),
                                p.indices.size(), p.primBase, primIndexCount, triangleCount, stackSize);
}

// Same nodes (bytes) and the same idxCount primitive indices.
bool SameTree(const tinybvh::BVH& a, const tinybvh::BVH& b) {
    return a.usedNodes == b.usedNodes && a.idxCount == b.idxCount &&
           std::memcmp(a.bvhNode, b.bvhNode, sizeof(tinybvh::BVH::BVHNode) * a.usedNodes) == 0 &&
           std::memcmp(a.primIdx, b.primIdx, sizeof(uint32_t) * a.idxCount) == 0;
}

bool Contains(const SoftwareBlasCheck& check, const char* text) {
    return check.error.find(text) != std::string::npos && check.error.find("node ") == 0;
}

}  // namespace

int main() {
    const uint32_t kStack = PathTracer::kSoftwareBvhTraversalStackSize;

    // 1. The reference builder (as SceneAccel.mm builds), packed with all idxCount indices: valid.
    const uint32_t triCount = 4000u;
    const std::vector<tinybvh::bvhvec4> verts = MakeTriangles(triCount, true);
    tinybvh::BVH reference;
    reference.settings.useSIMDifavailable = false;
    reference.Build(verts.data(), triCount);
    const Packed packed = Pack(reference, reference.idxCount);
    const SoftwareBlasCheck valid = Validate(packed, packed.primIndexCount, triCount, kStack);
    expect(valid.ok && valid.reachableNodes == reference.usedNodes - 1u, "reference tree is valid", valid);
    std::printf("     reference: triangles %u, primitive indices %u, nodes %u (reachable %u), max leaf depth %u\n",
                triCount, reference.idxCount, reference.usedNodes, valid.reachableNodes, valid.maxLeafDepth);

    // 2. Deliberate break: the index list truncated by one entry.
    const SoftwareBlasCheck truncated = Validate(packed, packed.primIndexCount - 1u, triCount, kStack);
    expect(!truncated.ok && Contains(truncated, "is past the BLAS's"), "truncated index list fails", truncated);

    // 3. A primitive index that is not below the triangle count.
    const SoftwareBlasCheck badIndex = Validate(packed, packed.primIndexCount, triCount - 1u, kStack);
    expect(!badIndex.ok && Contains(badIndex, "is not below the triangle count"), "index past triangle count fails",
           badIndex);

    // 4. An interior node whose child was dropped (as the packer does for a child past usedNodes).
    Packed brokenChild = packed;
    brokenChild.nodes[brokenChild.nodeBase].rightChild = PathTracer::kSoftwareBvhInvalidIndex;
    const SoftwareBlasCheck child = Validate(brokenChild, brokenChild.primIndexCount, triCount, kStack);
    expect(!child.ok && Contains(child, "child invalid"), "invalid child fails", child);

    // 5. A traversal stack smaller than the tree is deep.
    const SoftwareBlasCheck shallow = Validate(packed, packed.primIndexCount, triCount, 4u);
    expect(!shallow.ok && Contains(shallow, "traversal stack"), "tree deeper than the stack fails", shallow);

    // 6. Spatial splits (BuildHQ): more primitive indices than triangles. All idxCount indices validate; a copy of
    //    only triCount indices (the old packing) fails, which is the trap this check guards.
    tinybvh::BVH hq;
    hq.BuildHQ(verts.data(), triCount);
    std::printf("     BuildHQ: triangles %u, primitive indices %u, nodes %u\n", triCount, hq.idxCount, hq.usedNodes);
    const Packed hqPacked = Pack(hq, hq.idxCount);
    const SoftwareBlasCheck hqValid = Validate(hqPacked, hqPacked.primIndexCount, triCount, kStack);
    expect(hqValid.ok, "spatial-split tree with all idxCount indices is valid", hqValid);
    if (hq.idxCount > triCount) {
        const Packed hqOld = Pack(hq, triCount);
        const SoftwareBlasCheck hqTruncated = Validate(hqOld, triCount, triCount, kStack);
        expect(!hqTruncated.ok && Contains(hqTruncated, "is past the BLAS's"),
               "spatial-split tree packed with triCount indices fails", hqTruncated);
    } else {
        std::printf("FAIL BuildHQ made no spatial split on this input, so the triCount trap is not exercised\n");
        ++g_failures;
    }

    // 7. BuildSoftwareBlasTree (the build both SceneAccel.mm sites call). standard: the reference tree, unchanged,
    //    no depth walk. hq: depth measured on the built tree, equal to the packed tree's depth.
    const SoftwareBlasCheck none{};
    tinybvh::BVH viaStandard;
    const PathTracer::SoftwareBlasBuild standardBuild =
        PathTracer::BuildSoftwareBlasTree(viaStandard, verts.data(), triCount, false, false);
    expect(!standardBuild.depthFallback && standardBuild.maxLeafDepth == 0u && SameTree(viaStandard, reference),
           "standard build is the reference tree", none);
    expect(PathTracer::SoftwareBlasMaxLeafDepth(reference) == valid.maxLeafDepth,
           "depth walk on the built tree equals the packed tree's depth", none);
    tinybvh::BVH viaHq;
    const PathTracer::SoftwareBlasBuild hqBuild =
        PathTracer::BuildSoftwareBlasTree(viaHq, verts.data(), triCount, true, false);
    expect(!hqBuild.depthFallback && hqBuild.maxLeafDepth == hqValid.maxLeafDepth && SameTree(viaHq, hq),
           "hq build keeps the BuildHQ tree and measures its depth", none);
    std::printf("     hq leaf depth %u, reference leaf depth %u\n", hqBuild.maxLeafDepth, valid.maxLeafDepth);

    // 8. An hq tree deeper than the stack (stack 4 here) is rebuilt with the reference builder: the result says so,
    //    and the kept tree is the reference tree, byte for byte.
    tinybvh::BVH viaHqShallow;
    const PathTracer::SoftwareBlasBuild fallback =
        PathTracer::BuildSoftwareBlasTree(viaHqShallow, verts.data(), triCount, true, true, 4u);
    expect(fallback.depthFallback && fallback.hqMaxLeafDepth >= 4u && SameTree(viaHqShallow, reference) &&
               fallback.maxLeafDepth == valid.maxLeafDepth,
           "hq tree deeper than the stack falls back to the reference tree", none);

    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "OK" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
