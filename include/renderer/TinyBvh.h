#pragma once

// Include TinyBVH through this header only. It gives TinyBVH our block allocator (renderer/LargeBlockAllocator.h), so
// the multi-GB arrays its builders free leave the process footprint at once. Every translation unit must see the
// same allocator macros: tinybvh::malloc64 and free64 are inline functions, so two definitions would break the
// one-definition rule.

#if defined(TINY_BVH_H_) && !defined(TINYBVH_ALIGNED_ALLOC)
#error "tiny_bvh.h was included before renderer/TinyBvh.h; include TinyBVH only through renderer/TinyBvh.h"
#endif

#include "renderer/LargeBlockAllocator.h"

#define TINYBVH_ALIGNED_ALLOC(alignment, size) ::PathTracer::LargeBlockAlloc((alignment), (size))
#define TINYBVH_ALIGNED_FREE(ptr) ::PathTracer::LargeBlockFree(ptr)

#include "tiny_bvh.h"
