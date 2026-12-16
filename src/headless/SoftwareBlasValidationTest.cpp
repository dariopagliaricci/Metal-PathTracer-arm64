// Software BVH tree validation (include/renderer/SoftwareBlasPacking.h): a valid TinyBVH tree passes, and each kind
// of broken tree fails with a message that names the node. The broken trees are made on purpose: a truncated
// primitive index list (the triCount copy that spatial splits break), a primitive index past the triangle count,
// an invalid child, and a stack smaller than the tree depth. BuildSoftwareBlasTree keeps the reference tree for
// standard, measures the hq tree's depth, and rebuilds an hq tree deeper than the stack with the reference builder.
// LargeBlockAlloc maps large blocks (TinyBVH's included), so freeing them drops the footprint at once.

#define TINYBVH_IMPLEMENTATION
#include "renderer/TinyBvh.h"
#include "renderer/SoftwareBlasPacking.h"

#include <mach/mach.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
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

// The process's physical footprint, the number the OS's memory limits and the per-render guard read.
uint64_t PhysFootprintBytes() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) {
        return 0u;
    }
    return info.phys_footprint;
}

// LargeBlockAlloc's header: the mapped size for a block from mmap, 0 for one from posix_memalign.
size_t LargeBlockHeader(const void* ptr) {
    return *reinterpret_cast<const size_t*>(static_cast<const uint8_t*>(ptr) - PathTracer::kLargeBlockHeaderBytes);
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

    // 9. LargeBlockAlloc (renderer/LargeBlockAllocator.h), which TinyBVH and the software build's vectors use. Blocks of
    //    16 MiB or more come from mmap, and freeing one drops the footprint at once; smaller blocks use posix_memalign.
    //    The trees above are too small for the mmap branch, so it is run here.
    {
        constexpr size_t kBig = size_t(64) << 20;  // 64 MiB
        constexpr uint64_t kSeen = uint64_t(48) << 20;  // at least 3/4 of it must show in the footprint
        const uint64_t before = PhysFootprintBytes();
        void* big = PathTracer::LargeBlockAlloc(64u, kBig);
        expect(big != nullptr && (reinterpret_cast<uintptr_t>(big) % 64u) == 0u &&
                   LargeBlockHeader(big) == kBig + PathTracer::kLargeBlockHeaderBytes,
               "64 MiB block comes from mmap, 64-byte aligned", none);
        if (big) {
            std::memset(big, 0x5a, kBig);
            const uint64_t touched = PhysFootprintBytes();
            const uint8_t* bytes = static_cast<const uint8_t*>(big);
            expect(bytes[0] == 0x5a && bytes[kBig - 1u] == 0x5a && touched >= before + kSeen,
                   "touched 64 MiB block is in the footprint", none);
            PathTracer::LargeBlockFree(big);
            const uint64_t freed = PhysFootprintBytes();
            expect(freed + kSeen <= touched, "freed 64 MiB block leaves the footprint at once", none);
            std::printf("     footprint MiB: before %.1f, touched %.1f, freed %.1f\n", before / 1048576.0,
                        touched / 1048576.0, freed / 1048576.0);
        }

        void* small = PathTracer::LargeBlockAlloc(64u, 1024u);
        expect(small != nullptr && (reinterpret_cast<uintptr_t>(small) % 64u) == 0u && LargeBlockHeader(small) == 0u,
               "1 KiB block comes from posix_memalign, 64-byte aligned", none);
        PathTracer::LargeBlockFree(small);

        // MappedBlockAlloc maps a small block too (the size estimate's kept BLAS trees), so freeing it unmaps it.
        void* mappedSmall = PathTracer::MappedBlockAlloc(64u, 1024u);
        expect(mappedSmall != nullptr && (reinterpret_cast<uintptr_t>(mappedSmall) % 64u) == 0u &&
                   LargeBlockHeader(mappedSmall) == 1024u + PathTracer::kLargeBlockHeaderBytes,
               "1 KiB block from MappedBlockAlloc is mapped, 64-byte aligned", none);
        static_cast<uint8_t*>(mappedSmall)[1023] = 1u;
        PathTracer::LargeBlockFree(mappedSmall);
        PathTracer::MappedBlockVector<uint32_t> mappedVec(300u, 7u);
        expect(LargeBlockHeader(mappedVec.data()) != 0u && mappedVec[299] == 7u, "small MappedBlockVector is mapped",
               none);
        // MappedBlockBytes (the kept trees' bytes in the size estimate's log): size and header in whole pages.
        const size_t page = static_cast<size_t>(getpagesize());
        expect(PathTracer::MappedBlockBytes(0u) == 0u && PathTracer::MappedBlockBytes(1024u) == page &&
                   PathTracer::MappedBlockBytes(page - PathTracer::kLargeBlockHeaderBytes) == page &&
                   PathTracer::MappedBlockBytes(page - PathTracer::kLargeBlockHeaderBytes + 1u) == 2u * page &&
                   PathTracer::MappedBlockVectorBytes(mappedVec) == page,
               "MappedBlockBytes counts the size and the header in whole pages", none);

        // A vector that grows past 16 MiB moves from a posix_memalign block to a mapped one and keeps its contents.
        PathTracer::LargeBlockVector<uint32_t> grown;
        constexpr uint32_t kEntries = 8u << 20;  // 32 MiB of uint32_t
        for (uint32_t v = 0; v < kEntries; ++v) {
            grown.push_back(v * 2654435761u);
        }
        bool same = true;
        for (uint32_t v = 0; v < kEntries; ++v) {
            same = same && grown[v] == v * 2654435761u;
        }
        expect(same && LargeBlockHeader(grown.data()) != 0u, "vector grown past 16 MiB is mapped and intact", none);

        // TinyBVH allocates through the same hooks: a mesh whose node array passes 16 MiB gets a mapped node array,
        // and the tree validates.
        const uint32_t bigTriCount = 400000u;
        const std::vector<tinybvh::bvhvec4> bigVerts = MakeTriangles(bigTriCount, false);
        tinybvh::BVH bigTree;
        (void)PathTracer::BuildSoftwareBlasTree(bigTree, bigVerts.data(), bigTriCount, false, false);
        const Packed bigPacked = Pack(bigTree, bigTree.idxCount);
        const SoftwareBlasCheck bigValid = Validate(bigPacked, bigPacked.primIndexCount, bigTriCount, kStack);
        expect(bigValid.ok && LargeBlockHeader(bigTree.bvhNode) != 0u,
               "TinyBVH node array over 16 MiB is mapped, and the tree is valid", bigValid);
    }

    // 10. The build packs the size estimate's kept trees instead of building them again (SceneAccel.mm), so a kept
    //     tree must be the tree a new build gives. Two builds of the same vertices, at each build quality, below and
    //     above TinyBVH's threaded-build threshold (MT_BUILD_THRESHOLD, 50000 triangles):
    //     - below it, and hq_optimized at any size (Optimize lays the nodes out again): the same bytes;
    //     - standard and hq above it: the threaded build takes node slots from a shared counter, so the node order
    //       can change from build to build. The tree must still be the same (SameSoftwareBlasShape).
    //     A tree with one leaf's primitive order changed must not pass SameSoftwareBlasShape.
    {
        const uint32_t sizes[2] = {triCount, 120000u};
        const char* qualities[3] = {"standard", "hq", "hq_optimized"};
        for (const uint32_t size : sizes) {
            const std::vector<tinybvh::bvhvec4> v = MakeTriangles(size, true);
            for (int q = 0; q < 3; ++q) {
                tinybvh::BVH first;
                tinybvh::BVH second;
                (void)PathTracer::BuildSoftwareBlasTree(first, v.data(), size, q > 0, q == 2);
                (void)PathTracer::BuildSoftwareBlasTree(second, v.data(), size, q > 0, q == 2);
                const bool sameBytes = SameTree(first, second);
                const bool sameShape = PathTracer::SameSoftwareBlasShape(
                    first.bvhNode, first.usedNodes, first.primIdx, first.idxCount, second.bvhNode, second.usedNodes,
                    second.primIdx, second.idxCount);
                const bool bytesRequired = size < 50000u || q == 2;
                const std::string what = std::string("two ") + qualities[q] + " builds of " + std::to_string(size) +
                                         " triangles give the same tree" + (bytesRequired ? ", byte for byte" : "");
                expect(sameShape && (sameBytes || !bytesRequired), what.c_str(), none);
                std::printf("     same bytes %s, same tree %s\n", sameBytes ? "yes" : "no", sameShape ? "yes" : "no");
                if (q == 1 && size == triCount) {
                    tinybvh::BVH changed;
                    (void)PathTracer::BuildSoftwareBlasTree(changed, v.data(), size, true, false);
                    uint32_t leaf = 2u;  // node 0 is the root, node 1 is unused
                    while (leaf < changed.usedNodes && changed.bvhNode[leaf].triCount < 2u) {
                        ++leaf;
                    }
                    bool caught = false;
                    if (leaf < changed.usedNodes) {
                        uint32_t* p = changed.primIdx + changed.bvhNode[leaf].leftFirst;
                        std::swap(p[0], p[1]);
                        caught = p[0] != p[1] && !PathTracer::SameSoftwareBlasShape(
                                                     first.bvhNode, first.usedNodes, first.primIdx, first.idxCount,
                                                     changed.bvhNode, changed.usedNodes, changed.primIdx,
                                                     changed.idxCount);
                    }
                    expect(caught, "a leaf with two primitive indices swapped is not the same tree", none);
                }
            }
        }
    }

    std::printf("%s: %d failure(s)\n", g_failures == 0 ? "OK" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}
