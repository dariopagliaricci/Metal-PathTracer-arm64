// TinyBVH build pool stack test (external/tinybvh/PATCHES.md, patch 1).
//
// A thread that waits for a TinyBVH fan-out runs other jobs meanwhile, also spawned Bonsai HQ partitions that wait in
// turn, one ~32 KB BonsaiHQPartition frame per level. On 512 KB thread stacks that overflowed (lucy, 17 levels). This
// test builds hq_optimized trees (BuildSoftwareBlasTree, the renderer's software BLAS build) on a host thread with a
// small stack, as the window's scene-load GCD thread is, and checks:
// - the build finishes (unpatched, the host steals partitions until its stack overflows: SIGBUS);
// - every build gives the same tree (FNV-1a 64 of the node array and of the primitive index array);
// - the pool reports the worker stack and the wait reserve (patched TinyBVH only).
//
// Usage: TinyBvhStackTest [--ply=<binary ply>] [--tris=<synthetic triangles>] [--builds=<n>]
//                         [--host-stack-kb=<kb>] [--expect-hash=<hex>]
// Without --ply it builds a deterministic synthetic triangle soup.

#define TINYBVH_IMPLEMENTATION
#include "renderer/TinyBvh.h"
#include "renderer/SoftwareBlasPacking.h"

#define TINYPLY_IMPLEMENTATION
#include "tinyply.h"

#include <pthread.h>

#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

uint64_t Fnv1a(const void* data, size_t bytes, uint64_t h = 1469598103934665603ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

bool LoadPly(const std::string& path, std::vector<tinybvh::bvhvec4>& out) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return false;
    tinyply::PlyFile ply;
    ply.parse_header(file);
    std::shared_ptr<tinyply::PlyData> verts = ply.request_properties_from_element("vertex", {"x", "y", "z"});
    std::shared_ptr<tinyply::PlyData> faces = ply.request_properties_from_element("face", {"vertex_indices"}, 3);
    ply.read(file);
    if (verts->t != tinyply::Type::FLOAT32 || (faces->t != tinyply::Type::INT32 && faces->t != tinyply::Type::UINT32))
        return false;
    const float* v = reinterpret_cast<const float*>(verts->buffer.get());
    const uint32_t* f = reinterpret_cast<const uint32_t*>(faces->buffer.get());
    out.resize(faces->count * 3);
    for (size_t i = 0; i < faces->count * 3; ++i) {
        const float* p = v + 3 * size_t(f[i]);
        out[i] = tinybvh::bvhvec4(p[0], p[1], p[2], 0.0f);
    }
    return true;
}

// Small triangles scattered in a unit cube (fixed LCG), with long thin ones that straddle split planes.
void Synthetic(uint32_t tris, std::vector<tinybvh::bvhvec4>& out) {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    auto rnd = [&s]() { s = s * 6364136223846793005ull + 1442695040888963407ull; return float(s >> 40) / float(1u << 24); };
    out.resize(size_t(tris) * 3);
    for (uint32_t t = 0; t < tris; ++t) {
        const float cx = rnd(), cy = rnd(), cz = rnd(), size = (t % 64 == 0) ? 0.05f : 0.002f;
        for (size_t k = 0; k < 3; ++k)
            out[size_t(t) * 3 + k] = tinybvh::bvhvec4(cx + size * rnd(), cy + size * rnd(), cz + size * rnd(), 0.0f);
    }
}

struct Job {
    const std::vector<tinybvh::bvhvec4>* verts = nullptr;
    uint32_t builds = 1;
    std::vector<uint64_t> hashes;
    std::vector<double> seconds;
    uint32_t nodes = 0, indices = 0;
};

void* RunBuilds(void* arg) {
    Job& job = *static_cast<Job*>(arg);
    const uint32_t tris = uint32_t(job.verts->size() / 3);
    for (uint32_t b = 0; b < job.builds; ++b) {
        const auto t0 = std::chrono::steady_clock::now();
        tinybvh::BVH blas;
        PathTracer::BuildSoftwareBlasTree(blas, job.verts->data(), tris, /*hq*/ true, /*optimize*/ true);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        uint64_t h = Fnv1a(blas.bvhNode, size_t(blas.usedNodes) * sizeof(tinybvh::BVH::BVHNode));
        h = Fnv1a(blas.primIdx, size_t(blas.idxCount) * sizeof(uint32_t), h);
        job.hashes.push_back(h), job.seconds.push_back(sec);
        job.nodes = blas.usedNodes, job.indices = blas.idxCount;
        std::printf("build %u: nodes %u, indices %u, hash %016" PRIx64 ", %.2f s\n", b, blas.usedNodes, blas.idxCount,
                    h, sec);
        std::fflush(stdout);
    }
    return nullptr;
}

}  // namespace

int main(int argc, char** argv) {
    std::string ply, expect;
    uint32_t tris = 1u << 20, builds = 2, hostStackKb = 64;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&a](const char* key) { return a.rfind(key, 0) == 0 ? a.substr(std::strlen(key)) : std::string(); };
        if (a.rfind("--ply=", 0) == 0) ply = val("--ply=");
        else if (a.rfind("--tris=", 0) == 0) tris = uint32_t(std::strtoul(val("--tris=").c_str(), nullptr, 10));
        else if (a.rfind("--builds=", 0) == 0) builds = uint32_t(std::strtoul(val("--builds=").c_str(), nullptr, 10));
        else if (a.rfind("--host-stack-kb=", 0) == 0)
            hostStackKb = uint32_t(std::strtoul(val("--host-stack-kb=").c_str(), nullptr, 10));
        else if (a.rfind("--expect-hash=", 0) == 0) expect = val("--expect-hash=");
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    std::vector<tinybvh::bvhvec4> verts;
    if (!ply.empty()) {
        if (!LoadPly(ply, verts)) { std::printf("FAIL cannot read %s\n", ply.c_str()); return 1; }
        std::printf("mesh %s: %zu triangles\n", ply.c_str(), verts.size() / 3);
    } else {
        Synthetic(tris, verts);
        std::printf("mesh synthetic: %u triangles\n", tris);
    }
    std::printf("host thread stack %u KB, %u builds\n", hostStackKb, builds);
    std::fflush(stdout);

    Job job;
    job.verts = &verts, job.builds = builds;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    if (pthread_attr_setstacksize(&attr, size_t(hostStackKb) << 10) != 0) {
        std::printf("FAIL host stack of %u KB refused\n", hostStackKb);
        return 1;
    }
    pthread_t host;
    if (pthread_create(&host, &attr, &RunBuilds, &job) != 0) { std::printf("FAIL cannot start the host\n"); return 1; }
    pthread_join(host, nullptr);
    pthread_attr_destroy(&attr);

    bool ok = true;
#ifdef TINYBVH_WAIT_STACK_RESERVE
    uint32_t workers = 0;
    size_t workerStack = 0, reserve = 0;
    uint64_t waitsWithoutHelp = 0;
    tinybvh::tinybvh_builtin_pool_info(workers, workerStack, reserve, waitsWithoutHelp);
    std::printf("pool: %u workers, worker stack %zu KB, wait reserve %zu KB, waits without help %" PRIu64 "\n", workers,
                workerStack >> 10, reserve >> 10, waitsWithoutHelp);
    // The pool rounds the requested size up to whole 16 KB pages (JobSystem::Initialize); compare with the same rounding.
    const size_t expectedStack = (size_t(TINYBVH_WORKER_STACK_SIZE) + 16383) & ~size_t(16383);
    if (workerStack != expectedStack) {
        std::printf("FAIL the workers got a %zu-byte stack, not the %zu bytes asked for\n", workerStack, expectedStack);
        ok = false;
    }
#else
    std::printf("pool: unpatched TinyBVH (no stack settings)\n");
#endif
    for (uint64_t h : job.hashes)
        if (h != job.hashes[0]) { std::printf("FAIL the builds gave different trees\n"); ok = false; break; }
    if (!expect.empty() && !job.hashes.empty() && std::strtoull(expect.c_str(), nullptr, 16) != job.hashes[0]) {
        std::printf("FAIL tree hash %016" PRIx64 " is not the expected %s\n", job.hashes[0], expect.c_str());
        ok = false;
    }
    std::printf("%s %zu builds, tree hash %016" PRIx64 "\n", ok ? "PASS" : "FAIL", job.hashes.size(),
                job.hashes.empty() ? 0 : job.hashes[0]);
    return ok ? 0 : 1;
}
