#pragma once

// Software BVH (SWRT) BLAS packing and validation, shared by SceneAccel.mm and SoftwareBlasValidationTest.
// Include renderer/TinyBvh.h before this header (SceneAccel.mm defines TINYBVH_IMPLEMENTATION there).

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "MetalShaderTypes.h"
#include "renderer/TinyBvh.h"

namespace PathTracer {

// Mirrors kBvhTraversalStackSize in shaders/core/constants.metal: the software traversal's per-BLAS node stack.
// The shader drops a node when the stack is full, with no error, so the host checks the tree depth against it.
constexpr uint32_t kSoftwareBvhTraversalStackSize = 128u;

constexpr uint32_t kSoftwareBvhInvalidIndex = std::numeric_limits<uint32_t>::max();

// Converts one TinyBVH node to the renderer's node. Children become indices into the packed node array
// (nodeBase + leftFirst, nodeBase + leftFirst + 1); a child past usedNodeCount becomes kSoftwareBvhInvalidIndex,
// which validation reports. Leaves keep their range into the BLAS's own primitive indices.
inline PathTracerShaderTypes::BvhNode PackSoftwareBlasNode(const tinybvh::BVH::BVHNode& srcNode, uint32_t nodeBase,
                                                           uint32_t usedNodeCount) {
    PathTracerShaderTypes::BvhNode dstNode{};
    dstNode.boundsMin = simd_make_float4(srcNode.aabbMin.x, srcNode.aabbMin.y, srcNode.aabbMin.z, 0.0f);
    dstNode.boundsMax = simd_make_float4(srcNode.aabbMax.x, srcNode.aabbMax.y, srcNode.aabbMax.z, 0.0f);
    if (srcNode.triCount > 0) {
        // Leaf nodes refer to triangle ranges; no child nodes.
        dstNode.leftChild = kSoftwareBvhInvalidIndex;
        dstNode.rightChild = kSoftwareBvhInvalidIndex;
        dstNode.primitiveOffset = srcNode.leftFirst;
        dstNode.primitiveCount = srcNode.triCount;
    } else {
        // Interior nodes reference children relative to this mesh's node segment.
        uint32_t leftChildIndex = nodeBase + srcNode.leftFirst;
        uint32_t rightChildIndex = nodeBase + srcNode.leftFirst + 1;
        if (srcNode.leftFirst >= usedNodeCount) {
            leftChildIndex = kSoftwareBvhInvalidIndex;
        }
        if ((srcNode.leftFirst + 1u) >= usedNodeCount) {
            rightChildIndex = kSoftwareBvhInvalidIndex;
        }
        dstNode.leftChild = leftChildIndex;
        dstNode.rightChild = rightChildIndex;
        dstNode.primitiveOffset = 0;
        dstNode.primitiveCount = 0;
    }
    return dstNode;
}

struct SoftwareBlasCheck {
    bool ok = true;
    std::string error;            // first failure: "node <local> (packed <global>): <reason>"
    uint32_t reachableNodes = 0;
    uint32_t maxLeafDepth = 0;    // edges from the root to the deepest leaf
};

// Walks one packed BLAS from its root (packed node nodeBase) and checks what the traversal kernels rely on but do not
// check themselves:
// - every interior node has two children inside [nodeBase, nodeBase + nodeCount), and no node is reached twice;
// - every leaf range satisfies primitiveOffset + primitiveCount <= primIndexCount (the BLAS's packed primitive index
//   count, TinyBVH's idxCount, which spatial splits make larger than the triangle count);
// - every primitive index in a leaf is smaller than triangleCount;
// - the deepest leaf fits the traversal stack: a node at depth d leaves at most d + 2 entries on it, so the leaf
//   depth must stay below stackSize.
// nodes and primIndices are the whole packed arrays (nodeTotal and primIndexTotal entries).
inline SoftwareBlasCheck ValidateSoftwareBlas(const PathTracerShaderTypes::BvhNode* nodes, uint64_t nodeTotal,
                                              uint32_t nodeBase, uint32_t nodeCount, const uint32_t* primIndices,
                                              uint64_t primIndexTotal, uint32_t primBase, uint32_t primIndexCount,
                                              uint32_t triangleCount, uint32_t stackSize) {
    SoftwareBlasCheck check;
    auto fail = [&](uint64_t global, const std::string& reason) {
        check.ok = false;
        check.error = "node " + std::to_string(global - nodeBase) + " (packed " + std::to_string(global) + "): " + reason;
        return check;
    };
    if (nodeCount == 0u || uint64_t(nodeBase) + nodeCount > nodeTotal) {
        return fail(nodeBase, "node range [" + std::to_string(nodeBase) + ", +" + std::to_string(nodeCount) +
                                  ") is empty or past the packed node array (" + std::to_string(nodeTotal) + ")");
    }
    if (uint64_t(primBase) + primIndexCount > primIndexTotal) {
        return fail(nodeBase, "primitive index range [" + std::to_string(primBase) + ", +" +
                                  std::to_string(primIndexCount) + ") is past the packed index array (" +
                                  std::to_string(primIndexTotal) + ")");
    }
    std::vector<uint8_t> seen(nodeCount, 0u);
    struct Item { uint32_t node; uint32_t depth; };
    std::vector<Item> stack;
    stack.push_back({nodeBase, 0u});
    while (!stack.empty()) {
        const Item item = stack.back();
        stack.pop_back();
        const uint32_t local = item.node - nodeBase;
        if (seen[local]) {
            return fail(item.node, "reached twice (the tree has a cycle or a shared child)");
        }
        seen[local] = 1u;
        ++check.reachableNodes;
        const PathTracerShaderTypes::BvhNode& node = nodes[item.node];
        if (node.primitiveCount > 0u) {
            if (uint64_t(node.primitiveOffset) + node.primitiveCount > primIndexCount) {
                return fail(item.node, "leaf range [" + std::to_string(node.primitiveOffset) + ", +" +
                                           std::to_string(node.primitiveCount) + ") is past the BLAS's " +
                                           std::to_string(primIndexCount) + " primitive indices");
            }
            for (uint32_t i = 0; i < node.primitiveCount; ++i) {
                const uint32_t prim = primIndices[primBase + node.primitiveOffset + i];
                if (prim >= triangleCount) {
                    return fail(item.node, "primitive index " + std::to_string(prim) + " at leaf slot " +
                                               std::to_string(i) + " is not below the triangle count " +
                                               std::to_string(triangleCount));
                }
            }
            if (item.depth > check.maxLeafDepth) {
                check.maxLeafDepth = item.depth;
            }
            if (item.depth >= stackSize) {
                return fail(item.node, "leaf depth " + std::to_string(item.depth) + " does not fit the " +
                                           std::to_string(stackSize) + "-entry traversal stack");
            }
            continue;
        }
        const uint32_t children[2] = {node.leftChild, node.rightChild};
        for (uint32_t c : children) {
            if (c == kSoftwareBvhInvalidIndex || c < nodeBase || uint64_t(c) >= uint64_t(nodeBase) + nodeCount ||
                c == nodeBase) {
                return fail(item.node, "interior node child " + (c == kSoftwareBvhInvalidIndex ? std::string("invalid")
                                                                                              : std::to_string(c)) +
                                           " is outside the BLAS's nodes [" + std::to_string(nodeBase) + ", +" +
                                           std::to_string(nodeCount) + ")");
            }
            stack.push_back({c, item.depth + 1u});
        }
    }
    return check;
}

// Edges from the root to the deepest leaf of a built TinyBVH tree (the depth ValidateSoftwareBlas measures on the
// packed tree). Layout BVH: node 0 is the root, an interior node's children are leftFirst and leftFirst + 1.
// Returns kSoftwareBvhInvalidIndex for a tree the walk cannot follow (a child past usedNodes, or more nodes visited
// than the tree holds), so a caller that compares it with the stack size treats such a tree as too deep.
inline uint32_t SoftwareBlasMaxLeafDepth(const tinybvh::BVH& blas) {
    if (blas.usedNodes == 0u || blas.bvhNode == nullptr) {
        return kSoftwareBvhInvalidIndex;
    }
    struct Item { uint32_t node; uint32_t depth; };
    std::vector<Item> stack;
    stack.push_back({0u, 0u});
    uint32_t maxDepth = 0u;
    uint64_t visited = 0u;
    while (!stack.empty()) {
        const Item item = stack.back();
        stack.pop_back();
        if (++visited > blas.usedNodes) {
            return kSoftwareBvhInvalidIndex;
        }
        const tinybvh::BVH::BVHNode& node = blas.bvhNode[item.node];
        if (node.triCount > 0u) {
            maxDepth = item.depth > maxDepth ? item.depth : maxDepth;
            continue;
        }
        if (uint64_t(node.leftFirst) + 1u >= blas.usedNodes) {
            return kSoftwareBvhInvalidIndex;
        }
        stack.push_back({node.leftFirst, item.depth + 1u});
        stack.push_back({node.leftFirst + 1u, item.depth + 1u});
    }
    return maxDepth;
}

// Whether two TinyBVH trees are the same tree, whatever the order of their nodes in the node array: from the roots
// down, each pair of nodes has the same bounds (bit for bit), interior nodes have their children in the same
// left-right order, and leaves hold the same primitive indices in the same order. TinyBVH's threaded builds (meshes of
// MT_BUILD_THRESHOLD triangles or more) take node slots from a shared counter, so two standard or hq builds of one
// mesh can store the same tree in a different node order (SoftwareBlasValidationTest case 10). Nodes that no walk
// reaches (node 1) are not compared. A child or leaf range out of range, or a cycle, gives false.
inline bool SameSoftwareBlasShape(const tinybvh::BVH::BVHNode* nodesA, uint32_t nodeCountA, const uint32_t* primA,
                                  uint32_t primCountA, const tinybvh::BVH::BVHNode* nodesB, uint32_t nodeCountB,
                                  const uint32_t* primB, uint32_t primCountB) {
    if (nodeCountA == 0u || nodeCountB == 0u) {
        return nodeCountA == nodeCountB;
    }
    struct Pair { uint32_t a; uint32_t b; };
    std::vector<Pair> stack;
    stack.push_back({0u, 0u});
    uint64_t visited = 0u;
    while (!stack.empty()) {
        const Pair pair = stack.back();
        stack.pop_back();
        if (pair.a >= nodeCountA || pair.b >= nodeCountB || ++visited > nodeCountA) {
            return false;
        }
        const tinybvh::BVH::BVHNode& a = nodesA[pair.a];
        const tinybvh::BVH::BVHNode& b = nodesB[pair.b];
        if (std::memcmp(&a.aabbMin, &b.aabbMin, sizeof(a.aabbMin)) != 0 ||
            std::memcmp(&a.aabbMax, &b.aabbMax, sizeof(a.aabbMax)) != 0 || a.triCount != b.triCount) {
            return false;
        }
        if (a.triCount == 0u) {
            stack.push_back({a.leftFirst + 1u, b.leftFirst + 1u});
            stack.push_back({a.leftFirst, b.leftFirst});
            continue;
        }
        if (uint64_t(a.leftFirst) + a.triCount > primCountA || uint64_t(b.leftFirst) + b.triCount > primCountB ||
            std::memcmp(primA + a.leftFirst, primB + b.leftFirst, sizeof(uint32_t) * a.triCount) != 0) {
            return false;
        }
    }
    return true;
}

// How BuildSoftwareBlasTree built one BLAS.
struct SoftwareBlasBuild {
    bool depthFallback = false;   // the hq tree did not fit the stack and was rebuilt with the reference builder
    uint32_t hqMaxLeafDepth = 0;  // leaf depth of the hq tree (hq requests only)
    uint32_t maxLeafDepth = 0;    // leaf depth of the kept tree (hq requests only; 0 for standard)
};

// Builds one software BLAS.
// - hq false (standard): the scalar reference binned SAH builder (useSIMDifavailable off), as before; no depth walk.
// - hq true: BuildHQ (on Apple Silicon the Bonsai builder with spatial splits), followed by Optimize when optimize is
//   set. The tree's leaf depth is always measured, whatever the validation setting. A tree whose deepest leaf does
//   not fit the traversal stack (depth >= stackSize; the shader would drop nodes with no error) is rebuilt with the
//   reference builder, and the result says so; the caller logs and reports it.
inline SoftwareBlasBuild BuildSoftwareBlasTree(tinybvh::BVH& blas, const tinybvh::bvhvec4* vertices,
                                               uint32_t triangleCount, bool hq, bool optimize,
                                               uint32_t stackSize = kSoftwareBvhTraversalStackSize) {
    SoftwareBlasBuild result;
    if (hq) {
        blas.settings.postOptimize = optimize;
        blas.BuildHQ(vertices, triangleCount);
        result.hqMaxLeafDepth = SoftwareBlasMaxLeafDepth(blas);
        if (result.hqMaxLeafDepth < stackSize) {
            result.maxLeafDepth = result.hqMaxLeafDepth;
            return result;
        }
        result.depthFallback = true;
        blas.settings.postOptimize = false;
    }
    blas.settings.useSIMDifavailable = false;
    blas.Build(vertices, triangleCount);
    if (result.depthFallback) {
        result.maxLeafDepth = SoftwareBlasMaxLeafDepth(blas);
    }
    return result;
}

}  // namespace PathTracer
