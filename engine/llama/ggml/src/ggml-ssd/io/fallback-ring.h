// SPDX-License-Identifier: Apache-2.0
// autoengine (2026): Linux read ring with a positional-read fallback. io_uring is refused inside containers whose
// seccomp profile blocks io_uring_setup (Docker's default) and on kernels with it disabled; instead of failing the CPU
// sink ("io_uring_setup (no fallback)"), fall back once to pool_ring, the portable reader with the same interface.
// SSD_READ_RING=pool forces the pool; SSD_READ_RING=io_uring keeps the old fail-hard behaviour.
// AE_SSD_STRIPE (io/stripe.h): reads of a striped source split into pieces on two disks; the ring then queues pieces,
// and pop/wait/drain report one completion per caller read. Unset: every call goes straight to the inner ring.
#pragma once
#include "linux-ring.h"
#include "pool-ring.h"
#include "stripe.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <vector>

namespace ssd { namespace io {
class fallback_ring {
public:
    fallback_ring() noexcept = default;
    fallback_ring(const fallback_ring &) = delete;
    fallback_ring & operator=(const fallback_ring &) = delete;
    [[nodiscard]] result<void> init(unsigned depth, bool fixed) noexcept {
        striped_ = stripe::enabled();
        if (striped_) {
            // pieces need more SQEs; a piece target is inside a caller buffer, so no READ_FIXED
            depth = std::min(depth * piece_factor, 4096u);
            fixed = false;
        }
        depth_ = depth;
        const char * force = std::getenv("SSD_READ_RING");
        if (!force || std::strcmp(force, "pool") != 0) {
            auto r = uring_.init(depth, fixed);
            if (r || (force && std::strcmp(force, "io_uring") == 0)) { pool_ = false; return r; }
            std::fprintf(stderr, "[ssd_io] io_uring unavailable (%s): using the positional-read pool\n", r.error.c_str());
        }
        pool_ = true;
        return pool_ring_.init(depth, fixed);
    }
    void close_ring() noexcept {
        pool_ ? pool_ring_.close_ring() : uring_.close_ring();
        parents_.clear(); free_parents_.clear(); slots_.clear(); free_slots_.clear(); ready_.clear();
        unsubmitted_ = 0; user_pending_ = 0;
    }
    [[nodiscard]] result<void> register_buffers(const std::vector<buffer_span> & b) noexcept {
        return pool_ ? pool_ring_.register_buffers(b) : uring_.register_buffers(b);
    }
    [[nodiscard]] result<void> unregister_buffers() noexcept {
        return pool_ ? pool_ring_.unregister_buffers() : uring_.unregister_buffers();
    }
    [[nodiscard]] result<void> queue(const read_range & r, void * d, uint64_t t, bool f) noexcept {
        if (!striped_) { return inner_queue(r, d, t, f); }
        if (scratch_.empty()) { scratch_.resize(16); }
        size_t n = 1;
        scratch_[0] = { r.fd_direct, r.offset, r.nbytes, 0 };
        uint64_t total = r.nbytes;
        if (const stripe::map * m = stripe::lookup(r.fd_direct)) {
            n = stripe::split(m->lay, r.fd_direct, m->side_fd, r.offset, r.nbytes, scratch_.data(), scratch_.size());
            if (n > scratch_.size()) {
                scratch_.resize(n);
                n = stripe::split(m->lay, r.fd_direct, m->side_fd, r.offset, r.nbytes, scratch_.data(), scratch_.size());
            }
            if (n == 0) { return { status::invalid, "striped read of zero bytes" }; }
            // side-file padding past the source's end is not data: report what a plain read would
            total = std::min<uint64_t>(total, m->src_size > r.offset ? m->src_size - r.offset : 0);
        }
        uint32_t p;
        if (free_parents_.empty()) { p = uint32_t(parents_.size()); parents_.emplace_back(); }
        else { p = free_parents_.back(); free_parents_.pop_back(); }
        parents_[p] = { t, uint32_t(n), 0, total, total };
        for (size_t i = 0; i < n; ++i) {
            const stripe::piece & pc = scratch_[i];
            // keep the inner ring inside its limits: staged <= depth, in flight < 2 x depth
            if (unsubmitted_ >= depth_) {
                auto sb = inner_submit(unsubmitted_);
                if (!sb) { return sb; }
                unsubmitted_ = 0;
            }
            while (inner_pending() >= 2 * uint64_t(depth_) - 1) {
                auto h = harvest();
                if (!h) { return h; }
                if (inner_pending() < 2 * uint64_t(depth_) - 1) { break; }
                auto w = pool_ ? pool_ring_.wait() : uring_.wait();
                if (!w) { return w; }
            }
            uint32_t s;
            if (free_slots_.empty()) { s = uint32_t(slots_.size()); slots_.emplace_back(); }
            else { s = free_slots_.back(); free_slots_.pop_back(); }
            slots_[s] = { p, uint64_t(pc.buf), uint64_t(pc.nbytes) };
            auto q = inner_queue({ pc.fd, pc.offset, pc.nbytes }, static_cast<char *>(d) + pc.buf, s, false);
            if (!q) { return q; }
            ++unsubmitted_;
        }
        ++user_pending_;
        return {};
    }
    [[nodiscard]] result<void> submit(unsigned n) noexcept {
        if (!striped_) { return inner_submit(n); }
        const unsigned k = unsubmitted_;
        unsubmitted_ = 0;
        return k ? inner_submit(k) : result<void>{};
    }
    [[nodiscard]] result<bool> pop(completion & c) noexcept {
        if (!striped_) { return pool_ ? pool_ring_.pop(c) : uring_.pop(c); }
        if (ready_.empty()) {
            auto h = harvest();
            if (!h) { return { false, h.code, h.error }; }
        }
        if (ready_.empty()) { return { false, status::ok, {} }; }
        c = ready_.front();
        ready_.pop_front();
        --user_pending_;
        ++user_completed_;
        return { true, status::ok, {} };
    }
    [[nodiscard]] result<void> wait() noexcept {
        if (!striped_) { return pool_ ? pool_ring_.wait() : uring_.wait(); }
        auto h = harvest();
        while (h && ready_.empty() && inner_pending()) {
            auto w = pool_ ? pool_ring_.wait() : uring_.wait();
            if (!w) { return w; }
            h = harvest();
        }
        return h;
    }
    [[nodiscard]] result<void> drain(void * u, void (*fn)(void *, const completion &)) noexcept {
        if (!striped_) { return pool_ ? pool_ring_.drain(u, fn) : uring_.drain(u, fn); }
        auto d = pool_ ? pool_ring_.drain(this, on_piece_cb) : uring_.drain(this, on_piece_cb);
        while (!ready_.empty()) {
            const completion c = ready_.front();
            ready_.pop_front();
            --user_pending_;
            ++user_completed_;
            fn(u, c);
        }
        return d;
    }
    uint64_t pending() const noexcept { return striped_ ? user_pending_ : inner_pending(); }
    uint64_t completed() const noexcept {
        if (striped_) { return user_completed_; }
        return pool_ ? pool_ring_.completed() : uring_.completed();
    }
    bool read_fixed() const noexcept { return pool_ ? pool_ring_.read_fixed() : uring_.read_fixed(); }
    bool buffers_registered() const noexcept { return pool_ ? pool_ring_.buffers_registered() : uring_.buffers_registered(); }
    bool is_pool() const noexcept { return pool_; }
    bool is_striped() const noexcept { return striped_; }
private:
    static constexpr unsigned piece_factor = 16;
    struct parent { uint64_t tag; uint32_t remaining; int32_t err; uint64_t total; uint64_t prefix; };
    struct slot { uint32_t parent; uint64_t buf; uint64_t nbytes; };

    result<void> inner_queue(const read_range & r, void * d, uint64_t t, bool f) noexcept {
        return pool_ ? pool_ring_.queue(r, d, t, f) : uring_.queue(r, d, t, f);
    }
    result<void> inner_submit(unsigned n) noexcept { return pool_ ? pool_ring_.submit(n) : uring_.submit(n); }
    uint64_t inner_pending() const noexcept { return pool_ ? pool_ring_.pending() : uring_.pending(); }
    static void on_piece_cb(void * self, const completion & c) { static_cast<fallback_ring *>(self)->on_piece(c); }
    // A short or failed piece cuts the caller's result to the bytes before it, so a hole never reads as data.
    void on_piece(const completion & c) {
        const slot s = slots_[size_t(c.user_data)];
        free_slots_.push_back(uint32_t(c.user_data));
        parent & p = parents_[s.parent];
        if (c.res < 0) { if (!p.err) { p.err = c.res; } }
        else if (uint64_t(c.res) < s.nbytes) { p.prefix = std::min(p.prefix, s.buf + uint64_t(c.res)); }
        if (--p.remaining) { return; }
        ready_.push_back({ p.tag, p.err ? p.err : int32_t(std::min(p.total, p.prefix)), 0 });
        free_parents_.push_back(s.parent);
    }
    result<void> harvest() noexcept {
        completion c;
        for (;;) {
            auto r = pool_ ? pool_ring_.pop(c) : uring_.pop(c);
            if (!r) { return { r.code, r.error }; }
            if (!r.value) { return {}; }
            on_piece(c);
        }
    }

    linux_ring uring_;
    pool_ring pool_ring_;
    bool pool_ = false;
    bool striped_ = false;
    unsigned depth_ = 0;
    std::vector<stripe::piece> scratch_;
    std::vector<parent> parents_;
    std::vector<uint32_t> free_parents_;
    std::vector<slot> slots_;
    std::vector<uint32_t> free_slots_;
    std::deque<completion> ready_;
    unsigned unsubmitted_ = 0;
    uint64_t user_pending_ = 0, user_completed_ = 0;
};
}} // namespace ssd::io
