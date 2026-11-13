// SPDX-License-Identifier: Apache-2.0
// SYCL port for autoengine, 2026. Process-wide count of the pinned / USM host memory a GPU backend holds (SYCL
// malloc_host staging rings, engine buffers, pools). The Linux host ledger (ledger.h) adds it to the process's anonymous
// memory when it checks host.budget_mib, because the driver may keep such pages out of the cgroup's and RSS's view.
#pragma once
#include <atomic>
#include <cstdint>

namespace ssd { namespace host {

inline std::atomic<uint64_t> & pinned_counter() noexcept {
    static std::atomic<uint64_t> bytes{0};
    return bytes;
}
inline void pinned_add(uint64_t bytes) noexcept { pinned_counter().fetch_add(bytes, std::memory_order_relaxed); }
inline void pinned_sub(uint64_t bytes) noexcept {
    uint64_t seen = pinned_counter().load(std::memory_order_relaxed);
    while (!pinned_counter().compare_exchange_weak(seen, seen > bytes ? seen - bytes : 0, std::memory_order_relaxed)) {}
}
inline uint64_t pinned_bytes() noexcept { return pinned_counter().load(std::memory_order_relaxed); }

}} // namespace ssd::host
