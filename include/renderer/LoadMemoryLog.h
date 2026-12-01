#pragma once

// Opt-in load-memory markers on the Metal path (PT_LOAD_MEMORY_LOG=1), the counterpart of the Embree backend's
// [LoadMemory] lines: at each load stage, the process's physical footprint (phys_footprint, as the OS's memory limits
// count it, GPU memory included), its peak so far, the Metal device's allocated size, and the wall time since the
// first marker. Off by default; the lines go to stderr.

#include <mach/mach.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace PathTracerLoadMemory {

inline bool Enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("PT_LOAD_MEMORY_LOG");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

inline std::chrono::steady_clock::time_point StartTime() {
    static const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    return start;
}

// deviceAllocatedBytes: MTLDevice.currentAllocatedSize, or UINT64_MAX when no device is at hand.
inline void Log(const char* stage, uint64_t deviceAllocatedBytes, const char* detail = nullptr) {
    if (!Enabled()) {
        return;
    }
    const double wallSeconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - StartTime()).count();
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) {
        return;
    }
    constexpr double kGiB = 1073741824.0;
    char device[64];
    if (deviceAllocatedBytes == UINT64_MAX) {
        std::snprintf(device, sizeof(device), "n/a");
    } else {
        std::snprintf(device, sizeof(device), "%.2f GB", static_cast<double>(deviceAllocatedBytes) / kGiB);
    }
    std::fprintf(stderr,
                 "[LoadMemory] %s: footprint %.2f GB (peak so far %.2f GB), device allocated %s; at %.2f s%s%s\n",
                 stage,
                 static_cast<double>(info.phys_footprint) / kGiB,
                 static_cast<double>(info.ledger_phys_footprint_peak) / kGiB,
                 device,
                 wallSeconds,
                 detail ? "; " : "",
                 detail ? detail : "");
}

}  // namespace PathTracerLoadMemory
