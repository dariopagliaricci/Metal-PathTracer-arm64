# Local patches to TinyBVH 1.9.2

The files in this folder are TinyBVH 1.9.2 (UPSTREAM.txt) except for the patches below. Each patched place is
marked `PathTracer patch` in the source. Re-apply them when TinyBVH is updated, or drop one when upstream fixes it.

## 1. Stack of the build pool (tiny_bvh_base.h)

Problem: a thread that waits for a fan-out (`JobSystem::Wait`, called by `tinybvh_builtin_parallel_for` and
`tinybvh_builtin_barrier`) runs other jobs meanwhile. Spawned Bonsai HQ partitions are jobs on the same queues, and
each one waits for its own fan-outs, so the waits nest: `BonsaiHQPartition -> tinybvh_builtin_parallel_for ->
JobSystem::Wait -> Resources::work -> tinybvh_spawn_task -> BonsaiHQPartition`. Nothing bounds the depth except the
number of spawned tasks (one per node above depth `MT_SPAWN_DEPTH`, at most 511 per build). One level costs one
`BonsaiHQPartition` frame, 32,512 bytes on arm64 (mostly `Task stack[BONSAI_HQ_MAX_DEPTH]`). The workers were
`std::thread`, which gets 512 KB of stack on macOS: about 15 levels. A hq_optimized build of lucy (3 x 28M
triangles) overflowed a worker at level 17 (SIGBUS, "Thread stack size exceeded"). The thread that calls the build
nests the same way; in the window that is the scene-load GCD thread, also 512 KB.

Change:
- `TINYBVH_WORKER_STACK_SIZE` (default 16 MB, rounded up to 16 KB pages): on Apple the workers are pthreads with
  this stack. 0 keeps `std::thread` and the system default. If the system refuses the size, stderr says so and the
  remaining workers use the default (`tinybvh_builtin_pool_info` then reports 0).
- `TINYBVH_WAIT_STACK_RESERVE` (default 256 KB): `JobSystem::Wait` runs other jobs only while the waiting thread has
  at least this much stack left (`pthread_get_stackaddr_np`, `pthread_get_stacksize_np`); else it only waits, and
  other threads run the jobs. 0 disables the check. Not measured off Apple (no limit there).
- `tinybvh_builtin_pool_info()`: worker count, worker stack, reserve, and the number of waits that only waited.
  `SceneAccel.mm` logs the first three once per process (`[SoftwareBVH] TinyBVH build pool: ...`).

Why these sizes: the largest single-job frames in the build (arm64, Release) are BVH<double> BonsaiHQPartition
55.7 KB, BuildHQTask 53.2 KB, RadixSort<uint64> 49.2 KB; for float 32.4, 26.8, 24.6 and BuildSIMDSubtree 23.5 KB. A
job runs up to its own next wait, where the check applies again, so 256 KB covers any one job chain several times.
16 MB lets a worker nest about 480 levels before the check stops it. All threads stuck at the check at once would
need about 17 x 480 = 8,000 nested tasks; one hq build spawns at most 511 and the renderer runs at most 8 builds at
once (kParallelBlasBuilds), about 4,100.

Not changed: the tree. Bonsai HQ sorts its cells by position after partitioning, so who runs a job does not change
the output; node and index arrays hash the same before and after (checked and recorded in the pull request of the patch, in the private development line).

Test: `tinybvh_pool_stack` (src/headless/TinyBvhStackTest.cpp) builds on a 64 KB host thread; unpatched, the host
overflows in most runs.
