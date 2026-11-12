// SPDX-License-Identifier: Apache-2.0
// autoengine (2026): Linux read ring with a positional-read fallback. io_uring is refused inside containers whose
// seccomp profile blocks io_uring_setup (Docker's default) and on kernels with it disabled; instead of failing the CPU
// sink ("io_uring_setup (no fallback)"), fall back once to pool_ring, the portable reader with the same interface.
// SSD_READ_RING=pool forces the pool; SSD_READ_RING=io_uring keeps the old fail-hard behaviour.
#pragma once
#include "linux-ring.h"
#include "pool-ring.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ssd { namespace io {
class fallback_ring {
public:
    fallback_ring() noexcept = default;
    fallback_ring(const fallback_ring &) = delete;
    fallback_ring & operator=(const fallback_ring &) = delete;
    [[nodiscard]] result<void> init(unsigned depth, bool fixed) noexcept {
        const char * force = std::getenv("SSD_READ_RING");
        if (!force || std::strcmp(force, "pool") != 0) {
            auto r = uring_.init(depth, fixed);
            if (r || (force && std::strcmp(force, "io_uring") == 0)) { pool_ = false; return r; }
            std::fprintf(stderr, "[ssd_io] io_uring unavailable (%s): using the positional-read pool\n", r.error.c_str());
        }
        pool_ = true;
        return pool_ring_.init(depth, fixed);
    }
    void close_ring() noexcept { pool_ ? pool_ring_.close_ring() : uring_.close_ring(); }
    [[nodiscard]] result<void> register_buffers(const std::vector<buffer_span> & b) noexcept {
        return pool_ ? pool_ring_.register_buffers(b) : uring_.register_buffers(b);
    }
    [[nodiscard]] result<void> unregister_buffers() noexcept {
        return pool_ ? pool_ring_.unregister_buffers() : uring_.unregister_buffers();
    }
    [[nodiscard]] result<void> queue(const read_range & r, void * d, uint64_t t, bool f) noexcept {
        return pool_ ? pool_ring_.queue(r, d, t, f) : uring_.queue(r, d, t, f);
    }
    [[nodiscard]] result<void> submit(unsigned n) noexcept { return pool_ ? pool_ring_.submit(n) : uring_.submit(n); }
    [[nodiscard]] result<bool> pop(completion & c) noexcept { return pool_ ? pool_ring_.pop(c) : uring_.pop(c); }
    [[nodiscard]] result<void> wait() noexcept { return pool_ ? pool_ring_.wait() : uring_.wait(); }
    [[nodiscard]] result<void> drain(void * u, void (*fn)(void *, const completion &)) noexcept {
        return pool_ ? pool_ring_.drain(u, fn) : uring_.drain(u, fn);
    }
    uint64_t pending() const noexcept { return pool_ ? pool_ring_.pending() : uring_.pending(); }
    uint64_t completed() const noexcept { return pool_ ? pool_ring_.completed() : uring_.completed(); }
    bool read_fixed() const noexcept { return pool_ ? pool_ring_.read_fixed() : uring_.read_fixed(); }
    bool buffers_registered() const noexcept { return pool_ ? pool_ring_.buffers_registered() : uring_.buffers_registered(); }
    bool is_pool() const noexcept { return pool_; }
private:
    linux_ring uring_;
    pool_ring pool_ring_;
    bool pool_ = false;
};
}} // namespace ssd::io
