#pragma once

// Large temporary blocks that leave the process footprint when they are freed.
//
// On this macOS, memory that free() releases from a large malloc block stays in the process's physical footprint
// (phys_footprint, which the OS's memory limits and our 24 GiB per-render guard read). Measured on 2026-12-03 (macOS
// 27.2): a touched 2 GiB malloc block still counts after free() and 3 s later, malloc_zone_pressure_relief() frees
// 0 bytes, and a later 512 MiB malloc does not reuse the freed space; only a block of the same size does. munmap()
// drops the footprint at once. The software BVH build makes and frees several GB of such blocks per large mesh (TinyBVH's
// builder arrays, the triangle copies it reads, the packed node arrays), so on lucy-plastic they piled up to more
// than the 24 GiB cap although the live data was far smaller.
//
// LargeBlockAlloc maps blocks of kLargeBlockMinBytes or more with mmap, so LargeBlockFree unmaps them and the footprint
// drops at once; smaller blocks use posix_memalign and free(). The block contents are the same either way.
// TinyBVH reads these through TINYBVH_ALIGNED_ALLOC / TINYBVH_ALIGNED_FREE (renderer/TinyBvh.h), and the build's
// std::vectors through LargeBlockAllocator.

#include <sys/mman.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <vector>

namespace PathTracer {

constexpr size_t kLargeBlockMinBytes = size_t(16) << 20;  // 16 MiB
// Every block starts with this header; the caller's pointer follows it, so it keeps the header's 64-byte alignment.
constexpr size_t kLargeBlockHeaderBytes = 64u;

// alignment must be at most 64 (TinyBVH asks for 64; std::vector for alignof(T)). Returns nullptr on failure.
// mapAlways maps the block whatever its size (MappedBlockAlloc).
inline void* LargeBlockAllocImpl(size_t alignment, size_t size, bool mapAlways) {
    if (size == 0u || alignment > kLargeBlockHeaderBytes ||
        size > std::numeric_limits<size_t>::max() - kLargeBlockHeaderBytes) {
        return nullptr;
    }
    const size_t total = size + kLargeBlockHeaderBytes;
    uint8_t* base = nullptr;
    size_t mappedBytes = 0u;  // 0: the block came from posix_memalign
    if (mapAlways || total >= kLargeBlockMinBytes) {
        void* mapped = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (mapped == MAP_FAILED) {
            return nullptr;
        }
        base = static_cast<uint8_t*>(mapped);
        mappedBytes = total;
    } else {
        void* p = nullptr;
        if (posix_memalign(&p, kLargeBlockHeaderBytes, total) != 0) {
            return nullptr;
        }
        base = static_cast<uint8_t*>(p);
    }
    *reinterpret_cast<size_t*>(base) = mappedBytes;
    return base + kLargeBlockHeaderBytes;
}

inline void* LargeBlockAlloc(size_t alignment, size_t size) { return LargeBlockAllocImpl(alignment, size, false); }

// Maps every block, small ones included (at least one 16 KiB page each), so freeing it always leaves the footprint.
// For many small blocks that are all alive at once and then freed, which free() would leave in the footprint:
// the size estimate's software BLAS trees, which the build keeps and packs (SceneAccel.mm). LargeBlockFree frees it.
inline void* MappedBlockAlloc(size_t alignment, size_t size) { return LargeBlockAllocImpl(alignment, size, true); }

inline void LargeBlockFree(void* ptr) {
    if (!ptr) {
        return;
    }
    uint8_t* base = static_cast<uint8_t*>(ptr) - kLargeBlockHeaderBytes;
    const size_t mappedBytes = *reinterpret_cast<const size_t*>(base);
    if (mappedBytes != 0u) {
        munmap(base, mappedBytes);
    } else {
        std::free(base);
    }
}

template <class T>
struct LargeBlockAllocator {
    using value_type = T;
    static_assert(alignof(T) <= kLargeBlockHeaderBytes, "LargeBlockAllocator aligns to at most 64 bytes");

    LargeBlockAllocator() noexcept = default;
    template <class U>
    LargeBlockAllocator(const LargeBlockAllocator<U>&) noexcept {}

    T* allocate(size_t n) {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::bad_array_new_length();
        }
        void* p = LargeBlockAlloc(alignof(T), n * sizeof(T));
        if (!p) {
            throw std::bad_alloc();
        }
        return static_cast<T*>(p);
    }
    void deallocate(T* p, size_t) noexcept { LargeBlockFree(p); }

    template <class U>
    bool operator==(const LargeBlockAllocator<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const LargeBlockAllocator<U>&) const noexcept { return false; }
};

template <class T>
using LargeBlockVector = std::vector<T, LargeBlockAllocator<T>>;

template <class T>
struct MappedBlockAllocator {
    using value_type = T;
    static_assert(alignof(T) <= kLargeBlockHeaderBytes, "MappedBlockAllocator aligns to at most 64 bytes");

    MappedBlockAllocator() noexcept = default;
    template <class U>
    MappedBlockAllocator(const MappedBlockAllocator<U>&) noexcept {}

    T* allocate(size_t n) {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::bad_array_new_length();
        }
        void* p = MappedBlockAlloc(alignof(T), n * sizeof(T));
        if (!p) {
            throw std::bad_alloc();
        }
        return static_cast<T*>(p);
    }
    void deallocate(T* p, size_t) noexcept { LargeBlockFree(p); }

    template <class U>
    bool operator==(const MappedBlockAllocator<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const MappedBlockAllocator<U>&) const noexcept { return false; }
};

template <class T>
using MappedBlockVector = std::vector<T, MappedBlockAllocator<T>>;

// The bytes MappedBlockAlloc maps for a block of `size` bytes: the size and the header, in whole pages (16 KiB on
// Apple Silicon). Each block is a mapping of its own, so once its pages are written this is what it adds to the
// footprint, however small the size. 0 for size 0 (no block).
inline size_t MappedBlockBytes(size_t size) {
    if (size == 0u) {
        return 0u;
    }
    const size_t page = static_cast<size_t>(getpagesize());
    const size_t total = size + kLargeBlockHeaderBytes;
    return (total + page - 1u) / page * page;
}

// MappedBlockBytes of a MappedBlockVector's block (its capacity).
template <class T>
size_t MappedBlockVectorBytes(const MappedBlockVector<T>& v) {
    return MappedBlockBytes(v.capacity() * sizeof(T));
}

}  // namespace PathTracer
