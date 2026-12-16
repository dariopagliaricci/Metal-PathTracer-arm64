inline uint2 wavefront_pixel_coord(const uint pixelIndex,
                                   constant PathtraceUniforms& uniforms) {
    uint width = max(uniforms.width, 1u);
    return uint2(pixelIndex % width, pixelIndex / width);
}

inline uint wavefront_shadow_stride(constant PathtraceUniforms& uniforms) {
    return kWavefrontShadowCapacityMultiplier + uniforms.referencePointNeeShadowExtra;
}

inline uint wavefront_shadow_capacity(constant PathtraceUniforms& uniforms) {
    return max(uniforms.width * uniforms.height * wavefront_shadow_stride(uniforms), 1u);
}

inline void wavefront_init_queue_header(device WavefrontQueueHeader& header,
                                        const uint queueType,
                                        const uint capacity,
                                        const uint frameIndex,
                                        const uint debugLabel,
                                        const uint producerPass,
                                        const uint consumerPass) {
    atomic_store_explicit(&header.activeCount, 0u, memory_order_relaxed);
    header.capacity = capacity;
    atomic_store_explicit(&header.overflowCount, 0u, memory_order_relaxed);
    header.queueType = queueType;
    header.frameIndex = frameIndex;
    header.debugLabel = debugLabel;
    header.producerPass = producerPass;
    header.consumerPass = consumerPass;
    header.lastResetFrame = frameIndex;
    atomic_store_explicit(&header.peakActiveCount, 0u, memory_order_relaxed);
    header.storagePolicy = capacity > 0u ? kWavefrontQueueStoragePhysical
                                         : kWavefrontQueueStorageMetadataOnly;
    header.reserved2 = 0u;
}

inline uint wavefront_note_queue_enqueue(device WavefrontQueueHeader& header) {
    const uint previous = atomic_fetch_add_explicit(&header.activeCount, 1u, memory_order_relaxed);
    atomic_fetch_max_explicit(&header.peakActiveCount, previous + 1u, memory_order_relaxed);
    return previous;
}

inline void wavefront_note_queue_overflow(device WavefrontQueueHeader& header) {
    atomic_fetch_add_explicit(&header.overflowCount, 1u, memory_order_relaxed);
}

// Bounce epoch for PathState.reserved0/1. The reset kernel sets queueCounters->iterationIndex to 0 at the start of
// each sample, and Prepare Iteration adds 1 to it once per bounce, so bounce d of a sample has epoch (d + 1) & 0xFFFF.
// A path's reserved0 holds the epoch in its high 16 bits and its shadow slot count for that bounce in the low 16 bits;
// reserved1 holds the ReSTIR DI accept tag of that epoch. A value written in an earlier bounce, and the zero that
// Generate Primary writes, read as "no slot" and "not accepted", so no kernel has to clear the two words of every
// path each bounce. The epochs of one sample stay distinct up to 65536 bounces (the last one is 0, which only the
// zero word of Generate Primary carries before it). ensureWavefrontResources (RenderLoop.mm) refuses a wavefront run
// with maxDepth above 65536. An earlier dispatch wrote iterationIndex, so a relaxed load reads it.
inline uint wavefront_bounce_epoch(device QueueCounters* queueCounters) {
    return queueCounters
        ? (atomic_load_explicit(&queueCounters->iterationIndex, memory_order_relaxed) & 0xFFFFu)
        : 0u;
}

inline uint wavefront_shadow_slot_word(const uint epoch, const uint slotCount) {
    return (epoch << 16) | min(slotCount, 0xFFFFu);
}

// The shadow slot count a path reserved in this bounce: 0 when its reserved0 comes from an earlier bounce.
inline uint wavefront_shadow_slot_count(const uint reserved0, const uint epoch) {
    return (reserved0 >> 16) == epoch ? (reserved0 & 0xFFFFu) : 0u;
}

inline uint wavefront_reserve_shadow_slot(constant PathtraceUniforms& uniforms,
                                          const uint pathIndex,
                                          thread PathState& state,
                                          device QueueCounters* queueCounters,
                                          device PathtraceStats* stats) {
    if (queueCounters) {
        atomic_fetch_add_explicit(&queueCounters->shadowRayCount, 1u, memory_order_relaxed);
    }
    if (stats) {
        atomic_fetch_add_explicit(&stats->wavefrontShadowRayEnqueueCount,
                                  1u,
                                  memory_order_relaxed);
    }

    const uint pixelCount = max(uniforms.width * uniforms.height, 1u);
    if (pathIndex >= pixelCount) {
        if (queueCounters) {
            atomic_store_explicit(&queueCounters->overflowFlag, 1u, memory_order_relaxed);
            wavefront_note_queue_overflow(queueCounters->shadowRayQueue);
        }
        return kInvalidIndex;
    }

    // The count saturates at 0xFFFF instead of growing past it. Every reader takes min(count, stride), so the
    // readers see the same slots while the stride is at most 0xFFFF: a path that reaches the stride sets the
    // overflow flag below. The stride is 4 plus the exact-NEE point light count. ensureWavefrontResources
    // (RenderLoop.mm) refuses a wavefront run whose stride is above 0xFFFF.
    const uint epoch = wavefront_bounce_epoch(queueCounters);
    const uint localSlot = wavefront_shadow_slot_count(state.reserved0, epoch);
    state.reserved0 = wavefront_shadow_slot_word(epoch, localSlot + 1u);
    if (localSlot >= wavefront_shadow_stride(uniforms)) {
        if (queueCounters) {
            atomic_store_explicit(&queueCounters->overflowFlag, 1u, memory_order_relaxed);
            wavefront_note_queue_overflow(queueCounters->shadowRayQueue);
        }
        return kInvalidIndex;
    }
    if (queueCounters) {
        wavefront_note_queue_enqueue(queueCounters->shadowRayQueue);
    }
    return pathIndex * wavefront_shadow_stride(uniforms) + localSlot;
}

inline void wavefront_store_queue_stats(device QueueCounters* queueCounters,
                                        device PathtraceStats* stats) {
    if (!queueCounters || !stats) {
        return;
    }
    atomic_store_explicit(&stats->wavefrontActiveRayCount,
                          atomic_load_explicit(&queueCounters->activeRayCount, memory_order_relaxed),
                          memory_order_relaxed);
    atomic_store_explicit(&stats->wavefrontNextRayCount,
                          atomic_load_explicit(&queueCounters->nextRayCount, memory_order_relaxed),
                          memory_order_relaxed);
    atomic_store_explicit(&stats->wavefrontShadowRayCount,
                          atomic_load_explicit(&queueCounters->shadowRayCount, memory_order_relaxed),
                          memory_order_relaxed);
    atomic_store_explicit(&stats->wavefrontTerminatedCount,
                          atomic_load_explicit(&queueCounters->terminatedCount, memory_order_relaxed),
                          memory_order_relaxed);
    atomic_store_explicit(&stats->wavefrontOverflowFlag,
                          atomic_load_explicit(&queueCounters->overflowFlag, memory_order_relaxed),
                          memory_order_relaxed);
}

inline void wavefront_note_termination(device QueueCounters* queueCounters,
                                       device PathtraceStats* stats,
                                       const uint reason) {
    if (queueCounters) {
        atomic_fetch_add_explicit(&queueCounters->terminatedCount, 1u, memory_order_relaxed);
    }
    if (!stats) {
        return;
    }
    switch (reason) {
        case 1u:
            atomic_fetch_add_explicit(&stats->wavefrontTerminateMissCount, 1u, memory_order_relaxed);
            break;
        case 2u:
            atomic_fetch_add_explicit(&stats->wavefrontTerminateEmissiveCount, 1u, memory_order_relaxed);
            break;
        case 3u:
            atomic_fetch_add_explicit(&stats->wavefrontTerminateMaxDepthCount, 1u, memory_order_relaxed);
            break;
        case 4u:
            atomic_fetch_add_explicit(&stats->wavefrontTerminateOverflowCount, 1u, memory_order_relaxed);
            break;
        default:
            break;
    }
}

// hardwareT is the distance the hardware query reported for a triangle hit (HitRecord::hardwareT), or a negative
// value when the hit has none: a software hit, a sphere or rectangle, a miss. The shade kernel's alpha-discard
// branch hands it to the next query of a ray that resumes past a counted hole.
inline WavefrontHitRecord pack_wavefront_hit(thread const HitRecord& rec,
                                             const float hardwareT,
                                             const float resumeMinT,
                                             const bool hit) {
    WavefrontHitRecord packed{};
    packed.pointT = float4(rec.point, rec.t);
    packed.normalFrontFace = float4(rec.normal, float(rec.frontFace));
    packed.shadingNormalPrimitiveType = float4(rec.shadingNormal, float(rec.primitiveType));
    packed.ids = uint4(rec.materialIndex, rec.primitiveIndex, rec.meshIndex, as_type<uint>(hardwareT));
    packed.barycentric = rec.barycentric;
    packed.hit = hit ? (1u | (rec.twoSided != 0u ? 2u : 0u)) : 0u;
    packed.resumeMinT = resumeMinT;
    return packed;
}

inline HitRecord unpack_wavefront_hit(thread const WavefrontHitRecord& packed) {
    HitRecord rec = make_empty_hit_record();
    rec.point = packed.pointT.xyz;
    rec.t = packed.pointT.w;
    rec.normal = packed.normalFrontFace.xyz;
    rec.frontFace = packed.normalFrontFace.w > 0.5f ? 1u : 0u;
    rec.shadingNormal = packed.shadingNormalPrimitiveType.xyz;
    rec.primitiveType = static_cast<uint>(packed.shadingNormalPrimitiveType.w);
    rec.materialIndex = packed.ids.x;
    rec.primitiveIndex = packed.ids.y;
    rec.meshIndex = packed.ids.z;
    rec.barycentric = packed.barycentric;
    rec.twoSided = (packed.hit >> 1u) & 1u;
    rec.hardwareT = as_type<float>(packed.ids.w);  // negative: the hit has no hardware distance
    return rec;
}
