// SPDX-License-Identifier: Apache-2.0
// SYCL port for autoengine, 2026. Adapted from ggml-cuda/ssd/vram-tier.cpp (inferssd, Apache-2.0). Stage A: a
// decode-only VRAM expert tier on one SYCL device (the refill cache, device 0 of the tier). Stage C: an optional second
// device holds a PINNED hot tier (experts promoted once after a warm-up, never evicted or refilled); a layer's hits run
// on both devices at once and their rows land in disjoint output rows. Kept from the CUDA tier: the slot table (vram-slot-table.h), the
// layer/format declaration, the lease/admission/publication sequence, deferred uploads with an upload thread, the
// admission cost model and the C ABI tables the CPU sink consumes. Replaced: cudaMalloc/cudaMemcpyAsync/streams/events
// become USM (sycl::malloc_device/malloc_host), in-order sycl::queues and sycl::events; cudaHostRegister is replaced
// by a pinned malloc_host staging ring (SYCL cannot register pageable memory). Dropped (stage B/C or CUDA specific):
// grouped prefill (the sink keeps prefill on the CPU), elastic growth/reclaim, host jobs, unified memory.
// autoengine (engine/llama/VBATCH.md step 5): the prefill API's batched lane serves the decode phase only, for MTP
// verify batches (the CUDA tier's vector engine, a call per token, ported as one multi-row decode-engine call per pass
// of at most 32 (expert, row) pairs); prefill keeps lane NONE.
#include "vram-slot-table.h"
#include "decode-engine.h"
#include "../common.hpp"
#include "ggml-sycl.h"
#include "ggml.h"
#include "ggml-ssd/gpu-tier-settings.h"
#include "ggml-ssd/settings/settings.h"
#include "ggml-ssd/telemetry/telemetry.h"
#include "ggml-ssd/platform/threads.h"
#include "ggml-ssd/host/pinned-account.h"
#include <sycl/sycl.hpp>
#if defined(GGML_SYCL_SUPPORT_LEVEL_ZERO_API)
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#endif
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <variant>

namespace {
using clock_type = std::chrono::steady_clock;
double micros(clock_type::time_point t) { return std::chrono::duration<double, std::micro>(clock_type::now() - t).count(); }
// Every cross-thread wait has a deadline: a lost wakeup or a hung device must fail the layer, not stall it.
constexpr auto wait_deadline = std::chrono::seconds(300);
constexpr uint64_t automatic_budget = UINT64_MAX; // vram.budget=auto

struct tier_config {
    uint64_t budget = automatic_budget;         // vram.budget: the refill cache on the attached device
    uint64_t pinned_budget = automatic_budget;  // vram.budget_pinned: the pinned hot tier on the second device (0: off)
    size_t reserve_mib = 0, max_slots = 0;
    bool timing = false;
    // Promotion rule of the pinned tier: after warmup_tokens decode tokens, a missed expert whose decayed selection count
    // is at least pin_min_count and among its layer's top quota (pinned slots / layers) is copied to the second device once.
    uint64_t warmup_tokens = 32;
    double pin_min_count = 1.0; // decayed counts of a token-by-token stream stay low (an expert chosen 1 token in 8 sits near 3)
};

// A ring of pinned host buffers between pageable payloads (the RAM cache, the read ring) and the device: SYCL has no
// cudaHostRegister, so a payload is copied into a pinned slot on the uploading thread and DMA'd from there. A slot is
// reused once its copy completed.
struct staging_ring {
    static constexpr int slots = 4;
    char * buf[slots] = {};
    sycl::event ev[slots];
    bool used[slots] = {};
    size_t cap = 0;
    int next = 0;
    void init(sycl::queue & q, size_t chunk) {
        cap = chunk;
        for (auto & b : buf) {
            b = sycl::malloc_host<char>(cap, q);
            if (!b) { destroy(q); throw std::runtime_error("SYCL tier: pinned staging allocation failed"); }
            ssd::host::pinned_add(cap); // counted against host.budget_mib (ledger.h)
        }
    }
    void wait() { for (int k = 0; k < slots; ++k) { if (used[k]) { ev[k].wait(); used[k] = false; } } }
    void destroy(sycl::queue & q) noexcept {
        try { wait(); } catch (...) {}
        for (auto & b : buf) { if (b) { try { sycl::free(b, q); } catch (...) {} b = nullptr; ssd::host::pinned_sub(cap); } }
    }
    // Queues the copy of n bytes from src into device memory dst; src may be reused on return.
    void upload(sycl::queue & q, char * dst, const char * src, size_t n) {
        for (size_t off = 0; off < n;) {
            const size_t len = std::min(cap, n - off);
            const int k = next;
            next = (next + 1) % slots;
            if (used[k]) { ev[k].wait(); }
            std::memcpy(buf[k], src + off, len);
            ev[k] = q.memcpy(dst + off, buf[k], len);
            used[k] = true;
            off += len;
        }
    }
};

// ---- b50-link upload ring (VBATCH.md "b50-link ring"; optional, GGML_SYCL_B50LINK_RING=1) ----------------------------
// libb50link.so (Rust, rust/b50-link, not ours) is dlopen'ed RTLD_LOCAL: only its b50l_ring_* entry points are used, its
// LD_PRELOAD interposers never enter the global scope. Its header declares the ring outside extern "C", so the
// signatures are restated here as C function pointers.
struct b50l_ring_stats_c { uint64_t uploads, reuse_wait_spins, fd_reads; };
struct b50link_api {
    void * (*ring_new)(void *, void *, uint32_t, size_t, uint32_t) = nullptr;
    void (*ring_free)(void *) = nullptr;
    int64_t (*upload)(void *, void *, const void *, size_t, void **) = nullptr;
    int32_t (*poll)(void *, int64_t) = nullptr;
    int32_t (*wait)(void *, int64_t, uint64_t) = nullptr;
    void (*stats)(void *, b50l_ring_stats_c *) = nullptr;
    bool ok = false;
    std::string reason, path;
};
const b50link_api & b50link() {
    static const b50link_api api = [] {
        b50link_api a;
        const char * on = std::getenv("GGML_SYCL_B50LINK_RING");
        if (!on || std::strcmp(on, "1") != 0) { a.reason = "env_unset"; return a; }
#if !defined(GGML_SYCL_SUPPORT_LEVEL_ZERO_API)
        a.reason = "no_level_zero_api_in_build";
        return a;
#else
        const char * env = std::getenv("B50LINK_LIB");
        a.path = env && *env ? env : "/app/libb50link.so";
        void * h = dlopen(a.path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h && !(env && *env)) { a.path = "libb50link.so"; h = dlopen(a.path.c_str(), RTLD_NOW | RTLD_LOCAL); } // LD_LIBRARY_PATH
        if (!h) { const char * e = dlerror(); a.reason = std::string("dlopen_failed:") + (e ? e : "?"); return a; }
        const auto sym = [&](const char * name) { return dlsym(h, name); };
        a.ring_new = reinterpret_cast<decltype(a.ring_new)>(sym("b50l_ring_new"));
        a.ring_free = reinterpret_cast<decltype(a.ring_free)>(sym("b50l_ring_free"));
        a.upload = reinterpret_cast<decltype(a.upload)>(sym("b50l_ring_upload"));
        a.poll = reinterpret_cast<decltype(a.poll)>(sym("b50l_ring_poll"));
        a.wait = reinterpret_cast<decltype(a.wait)>(sym("b50l_ring_wait"));
        a.stats = reinterpret_cast<decltype(a.stats)>(sym("b50l_ring_stats"));
        if (!a.ring_new || !a.ring_free || !a.upload || !a.poll || !a.wait || !a.stats) { a.reason = "missing_symbols"; return a; }
        a.ok = true;
        a.reason = "loaded";
        return a;
#endif
    }();
    return api;
}
// One upload of a ring: its ticket and the ring slot's ze_event_handle_t (valid for this ticket while poll says 0).
struct ring_upload { int64_t ticket; void * event; };
// A device's ring. Only ever a dependency of that device's own queues (an event of device N's ring never gates device M).
struct upload_ring {
    void * ring = nullptr;
    uint32_t n_slots = 0;
    size_t slot_bytes = 0;
    std::vector<int64_t> outstanding; // issued tickets not yet seen complete; guarded by tier::mutex
};

struct tier {
    const tier_config configuration;
    int device;         // the attached device: the refill cache (dv[0])
    int pinned_device;  // the second device, or -1: the pinned hot tier (dv[1])
    // One SYCL device of the tier: in-order profiling queues (compute, synchronous uploads, deferred uploads), the
    // slot arena blocks and the staging rings of its uploads.
    struct device_state {
        int index = -1;
        std::unique_ptr<sycl::queue> cq, uq, dq, mq; // mq: migration copies (dev0 -> host on dev0's, host -> dev1 on dev1's)
        std::vector<char *> blocks;
        size_t block_slots = 0, slots = 0;
        staging_ring sync_ring, deferred_ring;
        upload_ring ring; // b50-link ring (ring.ring null: the staging rings above carry every upload)
        uint64_t ring_barriers = 0, ring_deps = 0;
        // counters
        uint64_t hits = 0, uploads = 0, upload_bytes = 0, launches = 0;
        double upload_us = 0, compute_us = 0, resident_us_per_expert = 0;
        bool logged_first_hit = false;
    };
    device_state dv[2];
    int n_dev() const { return pinned_device >= 0 && dv[1].slots ? 2 : 1; }
    // the model's expert formats (the layers' types, fixed by the first call); engine null: the CPU keeps that format
    struct expert_format {
        int weight_type = -1, down_type = -1;
        // role_bytes: a role's room in the slot (4 KiB padded); payload: its bytes in the sink's source = the expert
        // tensor's nb[2] (kimi_vram_request role bytes, expert-cache.h key()), which is unpadded. They differ whenever
        // nb[2] is no 4 KiB multiple (IQ2_*/IQ3_* up at 2560 x 640, Q2_0 down: 0042-0419/025a); the UD-Q4_K_XL roles
        // all happened to be multiples.
        size_t role_bytes[3] = {}, payload[3] = {}, bytes = 0;
        std::unique_ptr<ssd_sycl::decode_engine> engine[2]; // one per device
        std::unique_ptr<ssd_sycl::decode_engine> batch_engine[2]; // VBATCH.md step 5: multi-row, made at first use
        bool unsupported = false;
    };
    std::vector<expert_format> formats;
    std::vector<int> layer_format;
    size_t cur = 0, stride = 0;
    int declared_layers = 0, latent = 0, hidden = 0, n_experts = 0;
    bool format_mode = false, disabled = false, active = false, have_token = false;
    uint64_t epoch = 0, token = 0, arena_epoch = 0;
    size_t capacity_slots = 0; // all devices: slots [0, dv[0].slots) refill, [dv[0].slots, capacity) pinned
    std::unique_ptr<vram_slot_table> table;
    // a layer's decode calls in flight, one per device with hits
    struct decode_call {
        bool active = false;
        int dev = 0;
        sycl::event start, end;
        int count = 0;
        std::vector<size_t> rows;
        std::vector<int> slots; // global slot of each row (SSD_SYCL_TIER_VERIFY)
        ssd_sycl::decode_engine * engine = nullptr;
        clock_type::time_point launched;
    } calls[2];
    // SSD_SYCL_TIER_VERIFY=1: for the first SSD_SYCL_TIER_VERIFY_LAYERS (default 8) decode layers with hits, each hit expert is also
    // computed on the host from its slot's bytes and the layer's input, and compared with the device rows
    bool verify = false;
    uint64_t verify_layers = 8, verify_done = 0;
    bool verify_this = false;
    std::vector<float> verify_input;
    std::vector<ssd_sycl::expert_ref> work;
    kimi_vram_activation activation = {};
    // ---- decode batches (VBATCH.md step 5): the prefill API's batched lane in the decode phase ---------------------
    // An MTP verify batch's layer: the sink's decode prepare of its first row (heat, hits, admissions: table->in_flight)
    // comes first; the lane's prepare then pins the union's other residents read-only (no heat, no admission); launch
    // queues their (expert, row) pairs as passes of at most 32 on each device's multi-row engine; finish adds the weighted
    // rows to the caller's token-major output in route order and unpins (the decode finish closes the layer after).
    static constexpr int batch_vector_tokens = 4, batch_max_pairs = 32;
    struct batch_pair { int32_t route, token; int slot; float weight; };
    struct batch_pass { int dev = 0; std::vector<size_t> pairs; sycl::event start, end; bool launched = false; clock_type::time_point at; };
    bool batch_prepared = false;
    int batch_layer = -1, batch_ntokens = 0;
    size_t batch_row_floats = 0;
    std::vector<int> batch_slots, batch_pins;   // per union request: its global slot or -1; the slots this lane locked
    std::vector<batch_pair> batch_pairs;        // the GPU routes in route order
    std::vector<batch_pass> batch_passes;
    std::vector<float> batch_input, batch_rows, batch_post_norm, batch_scratch;
    std::vector<int32_t> batch_row_of;
    float batch_post_norm_eps = 0;
    kimi_vram_activation batch_activation = {};
    uint64_t batch_layers = 0, batch_routes = 0, batch_pass_count = 0, batch_pinned = 0;
    double batch_us = 0;
    bool batch_logged = false;
    // pinned promotions of the layer in flight: per request the reserved pinned slot (-1: none) and whether its copy was queued
    int promote_slot[16];
    bool promote_done[16];
    std::vector<uint32_t> pinned_per_layer = std::vector<uint32_t>(KIMI_VRAM_MAX_LAYERS, 0);
    uint64_t pin_seen = 0, rej_warmup = 0, rej_count = 0, rej_quota = 0, rej_full = 0, offers_received = 0, migrations = 0;
    struct migration { size_t row; int src, dst; };
    std::vector<migration> migrating; // hits of the layer in flight chosen to move (started at finish)
    // Asynchronous migrations of hot dev0 hits to the pinned tier. stage 1: dev0 slot -> pinned host buffer on dev0's copy
    // queue; stage 2 (submitted by a later poll once stage 1 completed): buffer -> dev1 slot on dev1's copy queue; the pinned
    // slot is published and the dev0 slot released when stage 2 completed. The sink thread never waits on them. The dev0
    // slot is marked uploading meanwhile: it still serves hits but is never a victim.
    struct inflight_migration {
        int src, dst, stage; kimi_vram_request key; char * buf; sycl::event e0, e1; clock_type::time_point started; size_t bytes;
    };
    std::vector<inflight_migration> inflight;
    std::vector<char *> mig_free, mig_all;
    static constexpr size_t max_inflight = 4, max_per_call = 2;
    size_t inflight_max = 0;
    uint64_t rej_phase = 0;
    double migrate_wait_us = 0;
    bool migrate_ok = false; // this token is one more decode token of its sequence (not a prompt batch or a first token)
    uint64_t pinned_promotions = 0, pinned_cancelled = 0, late_dev1_bytes = 0, report_dev1_bytes = 0, report_dev0_bytes = 0;
    double report_dev0_us = 0;
    int n_layers_declared_supported = 0;
    size_t pinned_used = 0; // pinned slots reserved or filled
    // uploads
    struct deferred_job {
        uint64_t id; int slot; kimi_vram_request key; const void * data[3]; bool started, completed, aborted;
        const expert_format * format;
        std::vector<ring_upload> ring_uploads; // b50-link ring: the DMAs queued for it (moved to slot_ring at collect)
    };
    std::deque<deferred_job> deferred;
    // b50-link ring: per global slot, the ring DMAs a consumer of the slot must depend on (until polled complete). Sink
    // thread only (the upload thread hands its DMAs over through deferred_job::ring_uploads).
    std::vector<std::vector<ring_upload>> slot_ring;
    std::thread upload_thread;
    std::condition_variable cv, upload_cv;
    std::mutex mutex, lifecycle_mutex;
    bool stopping = false;
    size_t deferred_capacity = 32;
    uint64_t deferred_sequence = 0;
    std::string failure;
    ssd::platform::cpu_list thread_cpus;
    // statistics
    uint64_t gpu_hits = 0, cpu_requests = 0, tokens = 0;
    double upload_us_per_expert = 0;
    // admission policy (kimi_vram_policy_api)
    double ram_us = 0, drive_us = 0;
    uint64_t admission_updates = 0;
    int (*ram_holds)(void *, int32_t, int32_t) = nullptr;
    void * ram_holds_arg = nullptr;

    tier(const tier_config & c, int dev, int pinned_dev) : configuration(c), device(dev), pinned_device(pinned_dev) {
        dv[0].index = dev; dv[1].index = pinned_dev;
        if (const char * e = std::getenv("SSD_SYCL_TIER_VERIFY")) { verify = std::atoi(e) != 0; }
        if (const char * e = std::getenv("SSD_SYCL_TIER_VERIFY_LAYERS")) { verify_layers = std::strtoull(e, nullptr, 10); }
        if (verify) { std::fprintf(stderr, "[ssd_sycl_tier] event=verify_enabled layers=%llu reference=host_dequant_q8_0_activations\n", (unsigned long long) verify_layers); }
        std::fill(promote_slot, promote_slot + 16, -1); std::fill(promote_done, promote_done + 16, false);
    }
    ~tier() {
        try { release(); } catch (const std::exception & e) { std::fprintf(stderr, "[ssd_sycl_tier] release failed: %s\n", e.what()); }
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        cv.notify_all();
        upload_cv.notify_all();
        if (upload_thread.joinable()) { upload_thread.join(); }
        report("destroy");
        for (auto & x : formats) { for (auto & e : x.engine) { e.reset(); } for (auto & e : x.batch_engine) { e.reset(); } } // engines free through their queue, which outlives them
        for (auto & d : dv) { free_ring(d); if (d.cq) { d.sync_ring.destroy(*d.uq); d.deferred_ring.destroy(*d.dq); } }
    }
    void report(const char * reason) {
        const auto gbps = [](uint64_t bytes, double us) { return us > 0 ? double(bytes) / us / 1e3 : 0.0; };
        const device_state & a = dv[0], & b = dv[1];
        std::fprintf(stderr,
            "[ssd_sycl_tier] event=report reason=%s tokens=%llu devices=%d cpu_misses=%llu stride=%zu "
            "dev0=%d dev0_role=refill dev0_slots=%zu dev0_hits=%llu dev0_launches=%llu dev0_compute_us=%.0f dev0_hit_us_per_expert=%.1f "
            "dev0_refill_uploads=%llu dev0_refill_bytes=%llu dev0_refill_gbps=%.2f dev0_refill_bytes_delta=%llu "
            "dev1=%d dev1_role=pinned dev1_slots=%zu dev1_pinned_used=%zu dev1_hits=%llu dev1_launches=%llu dev1_compute_us=%.0f "
            "dev1_hit_us_per_expert=%.1f dev1_uploads=%llu dev1_upload_bytes=%llu dev1_upload_bytes_delta=%llu "
            "dev1_upload_gbps=%.2f promotions=%llu promotions_cancelled=%llu migrations=%llu "
            "pin_candidates_seen=%llu rejected_warmup=%llu rejected_count=%llu rejected_quota=%llu rejected_full=%llu "
            "offers_received=%llu warmup_tokens_done=%llu warmup_tokens_needed=%llu rejected_phase=%llu "
            "migrations_inflight=%zu migrations_inflight_max=%zu migrate_wait_us=%.0f "
            "batch_layers=%llu batch_routes=%llu batch_passes=%llu batch_pinned=%llu batch_us=%.0f\n",
            reason, (unsigned long long) tokens, n_dev(), (unsigned long long) cpu_requests, stride,
            a.index, a.slots, (unsigned long long) a.hits, (unsigned long long) a.launches, a.compute_us, a.resident_us_per_expert,
            (unsigned long long) a.uploads, (unsigned long long) a.upload_bytes, gbps(a.upload_bytes, a.upload_us),
            (unsigned long long) (a.upload_bytes - report_dev0_bytes),
            b.index, b.slots, pinned_used, (unsigned long long) b.hits, (unsigned long long) b.launches, b.compute_us,
            b.resident_us_per_expert, (unsigned long long) b.uploads, (unsigned long long) b.upload_bytes,
            (unsigned long long) (b.upload_bytes - report_dev1_bytes), gbps(b.upload_bytes, b.upload_us),
            (unsigned long long) pinned_promotions, (unsigned long long) pinned_cancelled, (unsigned long long) migrations,
            (unsigned long long) pin_seen, (unsigned long long) rej_warmup, (unsigned long long) rej_count,
            (unsigned long long) rej_quota, (unsigned long long) rej_full, (unsigned long long) offers_received,
            (unsigned long long) std::min<uint64_t>(tokens, configuration.warmup_tokens), (unsigned long long) configuration.warmup_tokens,
            (unsigned long long) rej_phase, inflight.size(), inflight_max, migrate_wait_us,
            (unsigned long long) batch_layers, (unsigned long long) batch_routes, (unsigned long long) batch_pass_count,
            (unsigned long long) batch_pinned, batch_us);
        report_dev0_bytes = a.upload_bytes;
        report_dev1_bytes = b.upload_bytes;
        ring_report(reason);
    }

    // ---- formats -------------------------------------------------------------------------------------------------
    static int declared_weight(const kimi_vram_expert_format & f, int i) { return f.layer_weight_types ? f.layer_weight_types[i] : f.weight_type; }
    static int declared_down(const kimi_vram_expert_format & f, int i) { return f.layer_down_types ? f.layer_down_types[i] : f.down_type; }
    const expert_format & now() const { return formats.at(cur); }
    const expert_format * format_of(int layer) const {
        if (layer < 0 || size_t(layer) >= layer_format.size() || layer_format[size_t(layer)] < 0) { return nullptr; }
        return &formats[size_t(layer_format[size_t(layer)])];
    }
    // Global slot ids: [0, dv[0].slots) are the refill cache's, the rest the pinned tier's (the second device).
    int device_of(size_t slot) const { return slot >= dv[0].slots ? 1 : 0; }
    char * slot_base(size_t slot) const {
        if (!table || slot >= table->slots.size() || slot >= capacity_slots) { throw std::runtime_error("VRAM slot address out of range"); }
        const int d = device_of(slot);
        const size_t local = slot - (d ? dv[0].slots : 0);
        return dv[d].blocks[local / dv[d].block_slots] + (local % dv[d].block_slots) * stride;
    }
    // The first call's declaration: each distinct (up/gate, down) type pair with its padded role bytes (as the pack
    // pads them, 4 KiB); a slot takes the largest format the engine can run.
    void declare(const kimi_vram_expert_format & f) {
        std::vector<expert_format> found;
        std::vector<int> map(KIMI_VRAM_MAX_LAYERS, -1);
        for (int i = 0; i < f.n_layers; ++i) {
            const int layer = f.layers[i], w = declared_weight(f, i), d = declared_down(f, i);
            if (layer < 0 || layer >= KIMI_VRAM_MAX_LAYERS || map[size_t(layer)] >= 0) { throw std::runtime_error("invalid VRAM expert layer list"); }
            if (w < 0 || w >= int(GGML_TYPE_COUNT) || d < 0 || d >= int(GGML_TYPE_COUNT) || ggml_blck_size(ggml_type(w)) <= 0 ||
                    ggml_blck_size(ggml_type(d)) <= 0 || f.latent % ggml_blck_size(ggml_type(w)) || f.hidden % ggml_blck_size(ggml_type(d))) {
                throw std::runtime_error("invalid VRAM expert format of layer " + std::to_string(layer));
            }
            size_t k = 0;
            while (k < found.size() && !(found[k].weight_type == w && found[k].down_type == d)) { ++k; }
            if (k == found.size()) {
                expert_format x;
                x.weight_type = w; x.down_type = d;
                x.payload[0] = x.payload[1] = ggml_row_size(ggml_type(w), f.latent) * size_t(f.hidden);
                x.payload[2] = ggml_row_size(ggml_type(d), f.hidden) * size_t(f.latent);
                for (int i = 0; i < 3; ++i) { x.role_bytes[i] = (x.payload[i] + 4095) & ~size_t(4095); }
                x.bytes = x.role_bytes[0] + x.role_bytes[1] + x.role_bytes[2];
                x.unsupported = !ssd_sycl::engine_supports(w) || !ssd_sycl::engine_supports(d);
                found.push_back(std::move(x));
            }
            map[size_t(layer)] = int(k);
        }
        formats = std::move(found);
        layer_format = std::move(map);
        declared_layers = f.n_layers;
        stride = 0;
        for (const auto & x : formats) { if (!x.unsupported) { stride = std::max(stride, x.bytes); } }
        latent = f.latent; hidden = f.hidden; n_experts = f.n_experts;
        for (const auto & x : formats) {
            // once per format: which path its decode takes
            if (x.unsupported) {
                std::fprintf(stderr, "[ssd_sycl_tier] event=format_path format=%s/%s path=cpu_sink "
                    "reason=no_sycl_mmvq_kernel\n", ggml_type_name(ggml_type(x.weight_type)), ggml_type_name(ggml_type(x.down_type)));
            } else {
                std::fprintf(stderr, "[ssd_sycl_tier] event=format_path format=%s/%s path=gpu up_gate_kernel=%s down_kernel=%s\n",
                    ggml_type_name(ggml_type(x.weight_type)), ggml_type_name(ggml_type(x.down_type)),
                    ssd_sycl::engine_kernel(x.weight_type), ssd_sycl::engine_kernel(x.down_type));
            }
        }
    }
    void adopt(const kimi_vram_request & r, const kimi_vram_expert_format & f) {
        if (!f.layers || f.n_layers <= 0 || f.n_layers > KIMI_VRAM_MAX_LAYERS || f.n_experts <= 0 || f.n_experts > 65536 ||
                f.latent <= 0 || f.hidden <= 0 || f.latent > 16384 || f.hidden > 16384 ||
                f.weight_type < 0 || f.weight_type >= int(GGML_TYPE_COUNT) || f.down_type < 0 || f.down_type >= int(GGML_TYPE_COUNT) ||
                (!f.layer_weight_types) != (!f.layer_down_types)) {
            throw std::runtime_error("invalid VRAM expert format");
        }
        if (formats.empty()) { declare(f); }
        else {
            if (latent != f.latent || hidden != f.hidden || n_experts != f.n_experts) {
                throw std::runtime_error("VRAM expert geometry changed: every routed layer needs the latent, hidden and expert count of the first");
            }
            bool same = f.n_layers == declared_layers;
            for (int i = 0; same && i < f.n_layers; ++i) {
                const expert_format * x = format_of(f.layers[i]);
                same = x && x->weight_type == declared_weight(f, i) && x->down_type == declared_down(f, i);
            }
            if (!same) { throw std::runtime_error("VRAM expert format changed"); }
        }
        const expert_format * x = format_of(r.layer);
        if (!x) { throw std::runtime_error("VRAM expert layer " + std::to_string(r.layer) + " is not in the declared layer list"); }
        if (x->weight_type != f.weight_type || x->down_type != f.down_type) {
            throw std::runtime_error("VRAM expert format of layer " + std::to_string(r.layer) + " differs from its declaration");
        }
        cur = size_t(x - formats.data());
    }

    // ---- device storage ------------------------------------------------------------------------------------------
    std::unique_ptr<sycl::queue> make_queue(int index) {
        auto & dev = dpct::get_device(unsigned(index));
        sycl::context ctx = dev.default_queue().get_context(); // the context ggml-sycl allocates in
        sycl::property_list props{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()};
        return std::make_unique<sycl::queue>(ctx, static_cast<sycl::device>(dev), [](sycl::exception_list l) {
            for (auto & e : l) {
                try { std::rethrow_exception(e); }
                catch (const std::exception & x) { std::fprintf(stderr, "[ssd_sycl_tier] async SYCL error: %s\n", x.what()); }
            }
        }, props);
    }
    // The second device failed to come up: the tier runs on the attached device alone (stage A's behaviour).
    void drop_pinned_device(const char * why) {
        std::fprintf(stderr, "[ssd_sycl_tier] event=pinned_disabled device=%d reason=%s\n", pinned_device, why);
        for (auto & x : formats) { x.engine[1].reset(); x.batch_engine[1].reset(); }
        device_state & d = dv[1];
        free_ring(d);
        if (d.cq) { d.sync_ring.destroy(*d.uq); d.deferred_ring.destroy(*d.dq); }
        d = device_state();
        pinned_device = -1;
    }
    // ---- b50-link upload ring ------------------------------------------------------------------------------------
    // One ring per device on that device's own L0 context (the tier queues' context), slot_bytes = the staging chunk.
    // Sizing (the ring device-resets a slot's event on reuse): at least every upload that can be queued before its
    // consumer runs, i.e. a layer's 16 synchronous admissions plus the deferred-upload depth, times an expert's chunks.
    // Any failure leaves that device on the staging rings (today's path).
    void create_rings(size_t chunk) {
        const b50link_api & api = b50link();
        if (!api.ok) {
            std::fprintf(stderr, "[ssd_sycl_tier] event=b50link_ring enabled=0 reason=%s\n", api.reason.c_str());
            return;
        }
#if defined(GGML_SYCL_SUPPORT_LEVEL_ZERO_API)
        size_t per_expert = 1;
        for (const auto & x : formats) {
            if (x.unsupported) { continue; }
            size_t n = 0;
            for (size_t b : x.payload) { n += (b + chunk - 1) / chunk; }
            per_expert = std::max(per_expert, n);
        }
        size_t n_slots = (16 + deferred_capacity) * per_expert;
        if (const char * e = std::getenv("GGML_SYCL_B50LINK_RING_SLOTS")) {
            n_slots = std::max<size_t>(std::strtoull(e, nullptr, 10), 16 * per_expert);
        }
        n_slots = std::min<size_t>(n_slots, 4096);
        for (int d = 0; d < 2; ++d) {
            device_state & D = dv[d];
            if (D.index < 0 || !D.cq) { continue; }
            const char * why = nullptr;
            uint32_t ordinal = 0;
            try {
                if (D.cq->get_backend() != sycl::backend::ext_oneapi_level_zero) { why = "not_level_zero"; }
                else {
                    auto ze_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(D.cq->get_context());
                    auto ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(D.cq->get_device());
                    ordinal = copy_ordinal(ze_dev);
                    D.ring.ring = api.ring_new(ze_ctx, ze_dev, uint32_t(n_slots), chunk, ordinal);
                    if (!D.ring.ring) { why = "ring_new_failed"; }
                }
            } catch (const std::exception &) { why = "native_handles_unavailable"; }
            if (why) {
                std::fprintf(stderr, "[ssd_sycl_tier] event=b50link_ring enabled=0 device=%d reason=%s\n", D.index, why);
                continue;
            }
            D.ring.n_slots = uint32_t(n_slots);
            D.ring.slot_bytes = chunk;
            ssd::host::pinned_add(n_slots * chunk); // the ring's zeMemAllocHost slots, counted against host.budget_mib
            std::fprintf(stderr, "[ssd_sycl_tier] event=b50link_ring enabled=1 device=%d role=%s reason=%s lib=%s slots=%zu "
                "slot_kib=%zu pinned_mib=%zu chunks_per_expert=%zu copy_ordinal=%u\n", D.index, d ? "pinned" : "refill",
                api.reason.c_str(), api.path.c_str(), n_slots, chunk >> 10, (n_slots * chunk) >> 20, per_expert, ordinal);
        }
#endif
    }
#if defined(GGML_SYCL_SUPPORT_LEVEL_ZERO_API)
    // The device's first copy-only queue group (GGML_SYCL_B50LINK_COPY_ORDINAL overrides), else 0.
    static uint32_t copy_ordinal(ze_device_handle_t dev) {
        if (const char * e = std::getenv("GGML_SYCL_B50LINK_COPY_ORDINAL")) { return uint32_t(std::strtoul(e, nullptr, 10)); }
        uint32_t n = 0;
        if (zeDeviceGetCommandQueueGroupProperties(dev, &n, nullptr) != ZE_RESULT_SUCCESS || !n) { return 0; }
        std::vector<ze_command_queue_group_properties_t> props(n);
        for (auto & p : props) { p = {}; p.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES; }
        if (zeDeviceGetCommandQueueGroupProperties(dev, &n, props.data()) != ZE_RESULT_SUCCESS) { return 0; }
        for (uint32_t i = 0; i < n; ++i) {
            const auto f = props[i].flags;
            if ((f & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) && !(f & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)) { return i; }
        }
        return 0;
    }
#endif
    // Frees a device's ring once its DMAs are drained (the caller drained them, or the ring never ran).
    void free_ring(device_state & D) noexcept {
        if (!D.ring.ring) { return; }
        b50link().ring_free(D.ring.ring);
        ssd::host::pinned_sub(size_t(D.ring.n_slots) * D.ring.slot_bytes);
        D.ring = upload_ring();
    }
    // Remembers issued tickets for the drain; prunes the completed ones once the list outgrows the ring.
    void ring_issued(upload_ring & R, const std::vector<ring_upload> & ups) {
        std::lock_guard<std::mutex> lock(mutex);
        for (const auto & u : ups) { R.outstanding.push_back(u.ticket); }
        if (R.outstanding.size() > 2 * size_t(R.n_slots)) {
            const auto & api = b50link();
            R.outstanding.erase(std::remove_if(R.outstanding.begin(), R.outstanding.end(),
                [&](int64_t t) { return api.poll(R.ring, t) != 0; }), R.outstanding.end());
        }
    }
    // Waits (300 s deadline per ticket) until every DMA of every ring completed; then no slot has a pending dependency.
    void drain_rings() {
        const auto & api = b50link();
        for (auto & D : dv) {
            if (!D.ring.ring) { continue; }
            std::vector<int64_t> tickets;
            {
                std::lock_guard<std::mutex> lock(mutex);
                tickets.swap(D.ring.outstanding);
            }
            for (int64_t t : tickets) {
                if (api.wait(D.ring.ring, t, uint64_t(std::chrono::nanoseconds(wait_deadline).count())) == 0) {
                    throw std::runtime_error("SYCL tier wait timed out: b50-link ring DMA");
                }
            }
        }
        for (auto & v : slot_ring) { v.clear(); }
    }
    // The pending ring DMAs into `slot` as SYCL events of the slot's own device context (completed ones are dropped: a
    // ticket polled 1 is complete or recycled, which the ring only does after its DMA completed). Same device only.
    void ring_deps(size_t slot, std::vector<sycl::event> & deps) {
        if (slot >= slot_ring.size() || slot_ring[slot].empty()) { return; }
        device_state & D = dv[device_of(slot)];
        auto & v = slot_ring[slot];
        if (!D.ring.ring) { v.clear(); return; }
        const auto & api = b50link();
        for (size_t i = 0; i < v.size();) {
            if (api.poll(D.ring.ring, v[i].ticket) != 0) { v.erase(v.begin() + long(i)); continue; }
#if defined(GGML_SYCL_SUPPORT_LEVEL_ZERO_API)
            deps.push_back(sycl::make_event<sycl::backend::ext_oneapi_level_zero>(
                { static_cast<ze_event_handle_t>(v[i].event), sycl::ext::oneapi::level_zero::ownership::keep }, D.cq->get_context()));
#endif
            ++i;
        }
    }
    // Before a kernel of device d reads these slots: an in-order barrier on its compute queue that waits for their
    // pending ring DMAs device-side (the host never waits).
    template <class Slots> void ring_barrier(int d, const Slots & slots) {
        if (!dv[d].ring.ring) { return; }
        std::vector<sycl::event> deps;
        for (int s : slots) { if (s >= 0 && device_of(size_t(s)) == d) { ring_deps(size_t(s), deps); } }
        if (deps.empty()) { return; }
        dv[d].cq->ext_oneapi_submit_barrier(deps);
        ++dv[d].ring_barriers; dv[d].ring_deps += deps.size();
    }
    void ring_report(const char * reason) {
        if (!dv[0].ring.ring && !dv[1].ring.ring) { return; }
        b50l_ring_stats_c s[2] = {};
        for (int d = 0; d < 2; ++d) { if (dv[d].ring.ring) { b50link().stats(dv[d].ring.ring, &s[d]); } }
        std::fprintf(stderr, "[ssd_sycl_tier] event=b50link_ring_report reason=%s dev0_ring=%d dev0_ring_uploads=%llu "
            "dev0_reuse_wait_spins=%llu dev0_dep_barriers=%llu dev0_dep_events=%llu dev1_ring=%d dev1_ring_uploads=%llu "
            "dev1_reuse_wait_spins=%llu dev1_dep_barriers=%llu dev1_dep_events=%llu\n", reason, dv[0].ring.ring != nullptr,
            (unsigned long long) s[0].uploads, (unsigned long long) s[0].reuse_wait_spins, (unsigned long long) dv[0].ring_barriers,
            (unsigned long long) dv[0].ring_deps, dv[1].ring.ring != nullptr, (unsigned long long) s[1].uploads,
            (unsigned long long) s[1].reuse_wait_spins, (unsigned long long) dv[1].ring_barriers, (unsigned long long) dv[1].ring_deps);
    }
    // Queues, engines and staging rings of every device, the upload thread, and the slot arenas, at the first decode
    // layer (after the graph reserved its memory).
    void initialize_format(const kimi_vram_request * r, const kimi_vram_expert_format & f) {
        adopt(*r, f);
        if (disabled) { return; }
        if (!format_mode) {
            if (!stride) {
                disabled = true;
                std::fprintf(stderr, "[ssd_sycl_tier] event=disabled reason=no_supported_format\n");
                return;
            }
            size_t chunk = 0;
            for (const auto & x : formats) { if (!x.unsupported) { for (size_t b : x.role_bytes) { chunk = std::max(chunk, b); } } }
            chunk = std::min<size_t>(chunk, size_t(8) << 20);
            for (int d = 0; d < 2; ++d) {
                device_state & D = dv[d];
                if (D.index < 0) { continue; }
                try {
                    D.cq = make_queue(D.index); D.uq = make_queue(D.index); D.dq = make_queue(D.index); D.mq = make_queue(D.index);
                    for (auto & x : formats) {
                        if (x.unsupported || x.engine[d]) { continue; }
                        x.engine[d] = std::make_unique<ssd_sycl::decode_engine>(D.cq.get(), latent, hidden, 16, x.weight_type,
                            x.down_type, stride, x.role_bytes);
                    }
                    D.sync_ring.init(*D.uq, chunk);
                    D.deferred_ring.init(*D.dq, chunk);
                } catch (const std::exception & e) {
                    if (d == 0) { throw; }
                    drop_pinned_device(e.what());
                }
            }
            create_rings(chunk);
            format_mode = true;
            upload_thread = std::thread([this] { upload_loop(); });
            place_threads();
        }
        if (table || disabled) { return; }
        for (int i = 0; i < 3; ++i) {
            if (r->role[i].bytes != now().payload[i]) { throw std::runtime_error("VRAM pack padding/shape mismatch"); }
        }
        allocate_arena(f);
    }
    // One USM allocation per block of at most min(max_mem_alloc_size, 4 GiB): the decode engine launches once per block
    // it touches. Returns the slots obtained (fewer than wanted when the device runs out).
    size_t allocate_blocks(device_state & D, size_t want) {
        const size_t max_alloc = D.cq->get_device().get_info<sycl::info::device::max_mem_alloc_size>();
        D.block_slots = std::max<size_t>(1, std::min<size_t>(max_alloc, size_t(4) << 30) / stride);
        size_t slots = 0;
        while (slots < want) {
            const size_t n = std::min(D.block_slots, want - slots);
            char * p = nullptr;
            try { p = static_cast<char *>(sycl::malloc_device(n * stride, *D.cq)); } catch (const sycl::exception &) { p = nullptr; }
            if (!p) { break; }
            D.blocks.push_back(p);
            slots += n;
        }
        D.slots = slots;
        return slots;
    }
    void allocate_arena(const kimi_vram_expert_format & f) {
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        size_t free_bytes = 0, total = 0;
        ggml_backend_sycl_get_device_memory(dv[0].index, &free_bytes, &total);
        // what stays free: vram.reserve_mib plus a margin for kernels, queues and the first graphs' late allocations
        const size_t margin = (configuration.reserve_mib + 256) << 20;
        const size_t logical_max = size_t(f.n_layers) * size_t(n_experts);
        const uint64_t avail = free_bytes > margin ? free_bytes - margin : 0;
        size_t want = size_t(std::min<uint64_t>(std::min<uint64_t>(configuration.budget, avail) / stride, logical_max));
        if (configuration.max_slots) { want = std::min(want, configuration.max_slots); }
        if (!want) {
            disabled = true;
            std::fprintf(stderr, "[ssd_sycl_tier] event=disabled reason=no_capacity free_mib=%zu margin_mib=%zu stride=%zu\n",
                free_bytes >> 20, margin >> 20, stride);
            return;
        }
        // the pinned hot tier on the second device: vram.budget_pinned (auto: its free memory less the same margin)
        size_t want1 = 0, free1 = 0;
        if (dv[1].index >= 0 && configuration.pinned_budget) {
            size_t total1 = 0;
            ggml_backend_sycl_get_device_memory(dv[1].index, &free1, &total1);
            const uint64_t avail1 = free1 > margin ? free1 - margin : 0;
            want1 = size_t(std::min<uint64_t>(std::min<uint64_t>(configuration.pinned_budget, avail1) / stride, logical_max));
            if (want + want1 > logical_max) {
                want = std::max<size_t>(1, logical_max - std::min(want1, logical_max - 1));
                want1 = logical_max - want;
            }
        }
        if (allocate_blocks(dv[0], want) == 0) {
            disabled = true;
            std::fprintf(stderr, "[ssd_sycl_tier] event=disabled reason=allocation_failed slots_wanted=%zu stride=%zu\n", want, stride);
            return;
        }
        if (want1) {
            allocate_blocks(dv[1], want1);
            if (!dv[1].slots) { std::fprintf(stderr, "[ssd_sycl_tier] event=pinned_allocation_failed device=%d slots_wanted=%zu\n", dv[1].index, want1); }
        }
        capacity_slots = dv[0].slots + dv[1].slots;
        slot_ring.assign(capacity_slots, {});
        const std::vector<int> priority(f.layers, f.layers + f.n_layers);
        table = std::make_unique<vram_slot_table>(capacity_slots, priority, true, 2.5, true, 16, 0, KIMI_VRAM_MAX_LAYERS - 1, n_experts);
        table->ram_holds = ram_holds;
        table->ram_holds_arg = ram_holds_arg;
        if (dv[1].slots) { table->pinned_from = dv[0].slots; }
        n_layers_declared_supported = 0;
        for (int i = 0; i < f.n_layers; ++i) {
            const expert_format * x = format_of(f.layers[i]);
            n_layers_declared_supported += x && !x->unsupported;
        }
        pinned_used = 0;
        std::fill(pinned_per_layer.begin(), pinned_per_layer.end(), 0);
        arena_epoch = epoch;
        table->next_token(); // prepare needs a token step; begin() has run for this token before the table existed
        std::fprintf(stderr, "[ssd_sycl_tier] event=allocated stride=%zu formats=%zu budget=%s dev0=%d dev0_role=refill dev0_slots=%zu "
            "dev0_blocks=%zu dev0_mib=%zu dev0_free_mib_before=%zu dev1=%d dev1_role=pinned dev1_slots=%zu dev1_blocks=%zu dev1_mib=%zu "
            "dev1_free_mib_before=%zu pinned_budget=%s warmup_tokens=%llu\n", stride, formats.size(),
            configuration.budget == automatic_budget ? "auto" : "fixed", dv[0].index, dv[0].slots, dv[0].blocks.size(),
            (dv[0].slots * stride) >> 20, free_bytes >> 20, dv[1].slots ? dv[1].index : -1, dv[1].slots, dv[1].blocks.size(),
            (dv[1].slots * stride) >> 20, free1 >> 20, configuration.pinned_budget == automatic_budget ? "auto" : "fixed",
            (unsigned long long) configuration.warmup_tokens);
    }
    void free_storage() {
        for (auto & D : dv) {
            for (char * b : D.blocks) { try { sycl::free(b, *D.cq); } catch (...) {} }
            D.blocks.clear();
            D.slots = 0;
        }
        capacity_slots = 0;
    }

    // ---- lifecycle -----------------------------------------------------------------------------------------------
    template <class P> void wait_for(std::unique_lock<std::mutex> & lock, const char * what, P && pred) {
        if (!cv.wait_for(lock, wait_deadline, pred)) { throw std::runtime_error(std::string("SYCL tier wait timed out: ") + what); }
    }
    void drain() {
        for (auto & c : calls) { if (c.active) { c.end.wait(); c.active = false; } }
        for (auto & p : batch_passes) { if (p.launched) { p.end.wait(); p.launched = false; } }
        for (auto & D : dv) { if (D.uq) { D.sync_ring.wait(); } }
    }
    // Waits until every deferred upload has reached the device or failed. Completed entries stay for collect.
    void drain_deferred() {
        std::unique_lock<std::mutex> lock(mutex);
        wait_for(lock, "deferred uploads", [&] {
            return std::all_of(deferred.begin(), deferred.end(), [](const deferred_job & d) { return d.completed; });
        });
    }
    void release() {
        drain();
        drain_migrations();
        if (format_mode) { drain_deferred(); drain_rings(); }
        {
            std::lock_guard<std::mutex> lock(mutex);
            deferred.clear();
        }
        {
            std::lock_guard<std::mutex> lock(lifecycle_mutex);
            if (table) { table->abort(); }
            for (auto & D : dv) { if (D.cq) { D.cq->wait(); } }
            for (char * b : mig_all) { try { sycl::free(b, *dv[1].mq); } catch (...) {} ssd::host::pinned_sub(stride); }
            mig_all.clear(); mig_free.clear();
            free_storage();
            table.reset();
            slot_ring.clear();
        }
        work.clear();
        batch_clear(); // table->abort() above unlocked every slot
        for (auto & c : calls) { c.active = false; c.rows.clear(); c.engine = nullptr; }
        std::fill(promote_slot, promote_slot + 16, -1);
        std::fill(promote_done, promote_done + 16, false);
        std::fill(pinned_per_layer.begin(), pinned_per_layer.end(), 0);
        pinned_used = 0;
        have_token = active = false;
        std::lock_guard<std::mutex> lock(mutex);
        failure.clear();
    }
    void begin(uint64_t e, uint64_t t, bool decode) {
        if (!decode) {
            // a prefill phase: the CPU computes every expert (stage A); finish the uploads so nothing is in flight
            if (format_mode) { drain(); drain_deferred(); drain_rings(); }
            have_token = false;
            active = false;
            migrate_ok = false;
            return;
        }
        if (table && arena_epoch != e) { release(); }
        const bool next_token = !have_token || epoch != e || token != t;
        migrate_ok = have_token && epoch == e && t == token + 1; // consecutive decode tokens only
        if (next_token) {
            if (table) { table->next_token(); }
            have_token = true;
        }
        epoch = e; token = t; active = true;
        if (next_token) {
            ++tokens;
            update_admission();
            if (tokens % 256 == 0) { report("periodic"); }
        }
    }
    // The measured costs that price decode's replacements: a miss costs what the sink measured on the CPU, a hit what
    // the engine measured here (as vram-tier.cpp update_admission).
    void update_admission() {
        if (!table || !table->count_decay) { return; }
        double ram = 0, drive = 0, hit = 0;
        {
            std::lock_guard<std::mutex> lock(mutex);
            ram = ram_us; drive = drive_us; hit = dv[0].resident_us_per_expert; // the refill cache's hits price its replacements
        }
        if (!(ram > 0) && !(drive > 0)) { return; }
        const bool ram_cache = ram > 0;
        if (!(ram > 0)) { ram = drive; }
        if (!(drive > 0)) { drive = ram; }
        table->ram_saving = std::max(0.0, ram - hit);
        table->drive_saving = std::max(0.0, drive - hit);
        table->candidate_saving = ram_cache ? table->ram_saving : table->drive_saving;
        if (++admission_updates == 1 || admission_updates % 256 == 0) {
            std::fprintf(stderr, "[ssd_sycl_admission] ram_us=%.1f drive_us=%.1f hit_us=%.1f upload_us=%.1f evictions=%llu updates=%llu\n",
                ram_us, drive_us, dv[0].resident_us_per_expert, upload_us_per_expert, (unsigned long long) table->evictions,
                (unsigned long long) admission_updates);
        }
    }

    // ---- decode --------------------------------------------------------------------------------------------------
    // Whether an expert the tier misses should be promoted to the pinned tier instead of admitted to the refill cache:
    // after the warm-up window, a decayed selection count of at least pin_min_count, a rank among its layer's top `quota`
    // experts (pinned slots / layers), room in the pinned region and in the layer's quota. Read before the layer's
    // prepare, so the counts are those of the tokens before this one.
    size_t pinned_quota() const {
        return std::max<size_t>(1, table->pinned_slots() / size_t(std::max(1, n_layers_declared_supported)));
    }
    // `hit`: the expert is a refill-cache hit of this layer (its counts include this token); else a miss (counts of the
    // tokens before). Misses alone cannot fill the pinned tier: the hot experts are the refill cache's hits.
    bool pin_check(const kimi_vram_request & r, bool hit) {
        if (!table || table->pinned_slots() == 0 || !now().engine[1]) { return false; }
        if (r.layer < 0 || size_t(r.layer) >= table->layers.size() || r.expert < 0 || r.expert >= n_experts) { return false; }
        if (!hit && table->holds(r.layer, r.expert)) { return false; }
        ++pin_seen;
        if (!migrate_ok) { ++rej_phase; return false; } // promotion and migration only on decode tokens
        if (tokens < configuration.warmup_tokens) { ++rej_warmup; return false; }
        if (pinned_used >= table->pinned_slots()) { ++rej_full; return false; }
        const size_t quota = pinned_quota();
        if (pinned_per_layer[size_t(r.layer)] >= quota) { ++rej_quota; return false; }
        const auto & counts = table->layers[size_t(r.layer)].counts;
        const double c = counts[size_t(r.expert)];
        if (c < configuration.pin_min_count) { ++rej_count; return false; }
        size_t greater = 0;
        for (double v : counts) { greater += v > c; }
        if (greater >= quota) { ++rej_quota; return false; }
        return true;
    }
    void prepare_format(const kimi_vram_request * r, int count, const kimi_vram_expert_format * f, int * slots) {
        if (count < 0 || count > 16 || (count && (!r || !slots)) || !f) { throw std::runtime_error("VRAM request count"); }
        if (count) { std::fill(slots, slots + count, -1); }
        if (!active || !count) { return; }
        initialize_format(r, *f);
        // a format the SYCL kernels do not serve, or a tier that could not be allocated: the CPU sink computes it
        if (disabled || !table || !now().engine[0]) { cpu_requests += size_t(count); return; }
        poll_migrations();
        for (int j = 0; j < count; ++j) {
            if (!std::isfinite(r[j].weight) || r[j].weight < 0) { throw std::runtime_error("VRAM routing weight"); }
            for (int i = 0; i < 3; ++i) { if (r[j].role[i].bytes != now().payload[i]) { throw std::runtime_error("VRAM role bytes changed"); } }
        }
        std::fill(promote_slot, promote_slot + 16, -1);
        std::fill(promote_done, promote_done + 16, false);
        migrating.clear();
        uint32_t no_admit = 0;
        if (table->pinned_slots() && now().engine[1]) {
            for (int j = 0; j < count; ++j) { if (pin_check(r[j], false)) { no_admit |= 1u << j; } }
        }
        table->prepare(r, count, UINT32_MAX, no_admit);
        std::copy(table->hits.begin(), table->hits.end(), slots);
        for (int j = 0; j < count; ++j) {
            const int slot = table->hits[size_t(j)];
            if (slot >= 0) {
                ++gpu_hits; ++dv[device_of(size_t(slot))].hits;
                // a hot refill-cache hit moves to the pinned tier (copied dev0 -> host -> dev1 at finish, while its slot is
                // still leased); at most two a layer keep the copies off the decode's critical path
                if (device_of(size_t(slot)) == 0 && migrating.size() < max_per_call && inflight.size() + migrating.size() < max_inflight && table->pinned_slots() && pin_check(r[j], true)) {
                    const int ps = table->reserve_pinned(r[j], true);
                    if (ps >= 0) {
                        migrating.push_back({ size_t(j), slot, ps });
                        ++pinned_per_layer[size_t(r[j].layer)];
                        ++pinned_used;
                    }
                }
                continue;
            }
            ++cpu_requests;
            // a promotion: reserve its pinned slot now, fill it when the sink offers the payload (admit), else release at finish
            if (no_admit & (1u << j)) {
                const int ps = table->reserve_pinned(r[j]);
                if (ps >= 0) {
                    promote_slot[j] = ps;
                    ++pinned_per_layer[size_t(r[j].layer)];
                    ++pinned_used;
                }
            }
        }
    }
    void launch_activation(const void * q, size_t bytes, const kimi_vram_activation * a) {
        if (!active || !table || !table->in_flight) { return; }
        if (!format_mode || !q || !a) { throw std::runtime_error("explicit-format VRAM launch without its format"); }
        if (bytes != size_t(latent) * sizeof(float)) { throw std::runtime_error("VRAM input bytes"); }
        for (auto & c : calls) { if (c.active) { throw std::runtime_error("GPU job already outstanding"); } }
        {
            std::lock_guard<std::mutex> lock(mutex);
            failure.clear();
        }
        // hits sorted by global slot: refill-cache slots come first, then pinned ones; within a device, slots of one arena
        // block are adjacent, which the engine launches as one run
        std::vector<std::pair<int, size_t>> hits;
        for (size_t j = 0; j < table->hits.size(); ++j) { if (table->hits[j] >= 0) { hits.push_back({ table->hits[j], j }); } }
        activation = *a;
        verify_this = verify && verify_done < verify_layers && !hits.empty();
        if (verify_this) { verify_input.assign(static_cast<const float *>(q), static_cast<const float *>(q) + latent); }
        if (hits.empty()) { return; }
        std::sort(hits.begin(), hits.end());
        // Both devices' calls are queued before either is waited on, so the pinned tier computes while the refill cache
        // does; each call stages the input row to its own device (latent floats).
        for (int d = 0; d < 2; ++d) {
            decode_call & c = calls[d];
            c.rows.clear();
            c.slots.clear();
            work.clear();
            for (const auto & h : hits) {
                if (device_of(size_t(h.first)) != d) { continue; }
                const size_t local = size_t(h.first) - (d ? dv[0].slots : 0);
                work.push_back({ dv[d].blocks[local / dv[d].block_slots], int32_t(local % dv[d].block_slots) });
                c.rows.push_back(h.second);
                c.slots.push_back(h.first);
            }
            if (work.empty()) { continue; }
            c.dev = d;
            c.engine = now().engine[d].get();
            if (!c.engine) { throw std::runtime_error("VRAM resident on a device without an engine"); }
            c.count = int(work.size());
            ring_barrier(d, c.slots); // b50-link ring: this device's pending uploads into these slots, device-side
            c.launched = clock_type::now();
            c.engine->launch(work.data(), c.count, q, bytes, activation, c.start, c.end);
            c.active = true;
            ++dv[d].launches;
            if (!dv[d].logged_first_hit) {
                dv[d].logged_first_hit = true;
                std::fprintf(stderr, "[ssd_sycl_tier] event=first_gpu_launch device=%d role=%s layer=%d experts=%d format=%s/%s\n",
                    dv[d].index, d ? "pinned" : "refill", table->requests[0].layer, c.count, ggml_type_name(ggml_type(now().weight_type)),
                    ggml_type_name(ggml_type(now().down_type)));
            }
        }
        work.clear();
    }
    // The call's time on the device, from the queue's profiling info (host wall time if the queue gives none).
    static double call_us(const decode_call & c) {
        try {
            const double ns = double(c.end.get_profiling_info<sycl::info::event_profiling::command_end>() -
                c.start.get_profiling_info<sycl::info::event_profiling::command_start>());
            return ns / 1e3;
        } catch (const sycl::exception &) {
            return micros(c.launched);
        }
    }
    // The activation of the engine's kernel, on the host.
    static float activate_ref(float u, float g, const kimi_vram_activation & a) {
        if (a.kind == KIMI_VRAM_ACTIVATION_SWIGLU) { return g / (1.0f + std::exp(-g)) * u; }
        if (a.kind == KIMI_VRAM_ACTIVATION_SWIGLU_CLAMP) {
            const float gc = std::min(g, a.swiglu_limit), uc = std::max(std::min(u, a.swiglu_limit), -a.swiglu_limit);
            return gc / (1.0f + std::exp(-gc)) * uc;
        }
        const float act = (a.situ_beta * std::tanh(g / a.situ_beta)) / (1.0f + std::exp(-g));
        const float uu = a.situ_linear_beta > 0.0f ? a.situ_linear_beta * std::tanh(u / a.situ_linear_beta) : u;
        return act * uu;
    }
    // The reference of SSD_SYCL_TIER_VERIFY: the expert's three roles read back from the device slot, dequantized on the host,
    // the activations rounded through Q8_0 (the same 32-wide blocks the SYCL kernels quantize to), all in float / double.
    void verify_call(const decode_call & c) {
        std::vector<const float *> inputs(c.slots.size(), verify_input.data());
        std::vector<int32_t> experts;
        for (size_t row : c.rows) { experts.push_back(table->requests[row].expert); }
        verify_hits(c.dev, c.engine->host_rows(), c.slots, inputs, experts, table->requests[0].layer, "decode");
    }
    // Hit i (expert experts[i] in global slot slots[i] of device dev) against its input row inputs[i]; gpu holds the
    // device's unweighted down rows, [hits][latent]. VBATCH.md step 5: a decode batch's pass gives each hit its own row.
    void verify_hits(int dev, const float * gpu, const std::vector<int> & hit_slots, const std::vector<const float *> & inputs,
            const std::vector<int32_t> & experts, int layer, const char * path) {
        const expert_format & F = now();
        const auto * tw = ggml_get_type_traits(ggml_type(F.weight_type));
        const auto * td = ggml_get_type_traits(ggml_type(F.down_type));
        const auto * tq = ggml_get_type_traits(GGML_TYPE_Q8_0);
        if (!tw->to_float || !td->to_float || !tq->from_float_ref || !tq->to_float || latent % 32 || hidden % 32) {
            std::fprintf(stderr, "[ssd_sycl_tier] verify skipped: no host dequantizer for %s/%s\n",
                ggml_type_name(ggml_type(F.weight_type)), ggml_type_name(ggml_type(F.down_type)));
            return;
        }
        const size_t n = size_t(std::max(latent, hidden));
        std::vector<float> xq(static_cast<size_t>(latent)), tmp(n), act(static_cast<size_t>(hidden)), actq(static_cast<size_t>(hidden));
        std::vector<char> q8(ggml_row_size(GGML_TYPE_Q8_0, int64_t(n))), slot(F.bytes);
        const size_t row_up = ggml_row_size(ggml_type(F.weight_type), latent), row_dn = ggml_row_size(ggml_type(F.down_type), hidden);
        for (size_t i = 0; i < hit_slots.size(); ++i) {
            tq->from_float_ref(inputs[i], q8.data(), latent);
            tq->to_float(q8.data(), xq.data(), latent);
            dv[dev].cq->memcpy(slot.data(), slot_base(size_t(hit_slots[i])), F.bytes).wait();
            const char * up_b = slot.data(), * gate_b = slot.data() + F.role_bytes[0], * down_b = gate_b + F.role_bytes[1];
            for (int r = 0; r < hidden; ++r) {
                tw->to_float(up_b + size_t(r) * row_up, tmp.data(), latent);
                double u = 0, g = 0;
                for (int k = 0; k < latent; ++k) { u += double(tmp[size_t(k)]) * xq[size_t(k)]; }
                tw->to_float(gate_b + size_t(r) * row_up, tmp.data(), latent);
                for (int k = 0; k < latent; ++k) { g += double(tmp[size_t(k)]) * xq[size_t(k)]; }
                act[size_t(r)] = activate_ref(float(u), float(g), path[0] == 'b' ? batch_activation : activation);
            }
            tq->from_float_ref(act.data(), q8.data(), hidden);
            tq->to_float(q8.data(), actq.data(), hidden);
            double max_abs = 0, err2 = 0, ref2 = 0;
            for (int r = 0; r < latent; ++r) {
                td->to_float(down_b + size_t(r) * row_dn, tmp.data(), hidden);
                double v = 0;
                for (int k = 0; k < hidden; ++k) { v += double(tmp[size_t(k)]) * actq[size_t(k)]; }
                const double d = double(gpu[i * size_t(latent) + size_t(r)]) - v;
                max_abs = std::max(max_abs, std::fabs(d));
                err2 += d * d;
                ref2 += v * v;
            }
            std::fprintf(stderr, "[ssd_sycl_tier] verify layer=%d expert=%d fmt=%s/%s dev=%d max_abs=%.6g rel=%.6g ref_norm=%.6g path=%s\n",
                layer, experts[i], ggml_type_name(ggml_type(F.weight_type)),
                ggml_type_name(ggml_type(F.down_type)), dv[dev].index, max_abs, ref2 > 0 ? std::sqrt(err2 / ref2) : std::sqrt(err2),
                std::sqrt(ref2), path);
        }
    }
    // Each hit's request row is served by exactly one device, so the two devices' partial results land in disjoint
    // output rows (the sink reduces rows in order): a row is written, never added to.
    void finish(float * output, size_t row_stride) {
        if (!active || !table || !table->in_flight) { return; }
        bool any = false;
        for (auto & c : calls) {
            if (!c.active) { continue; }
            any = true;
            c.end.wait();
            c.active = false;
            const double us = call_us(c), per = us / double(c.count);
            device_state & D = dv[c.dev];
            std::lock_guard<std::mutex> lock(mutex);
            D.compute_us += us;
            D.resident_us_per_expert = D.resident_us_per_expert > 0 ? 0.9 * D.resident_us_per_expert + 0.1 * per : per;
            if (configuration.timing) {
                std::fprintf(stderr, "[ssd_sycl_tier] event=decode_call device=%d role=%s layer=%d experts=%d device_us=%.1f\n",
                    D.index, c.dev ? "pinned" : "refill", table->requests[0].layer, c.count, us);
            }
        }
        for (auto & D : dv) { if (D.cq) { D.cq->throw_asynchronous(); } }
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!failure.empty()) { throw std::runtime_error(failure); }
        }
        if (any && (!output || row_stride < size_t(latent))) { throw std::runtime_error("VRAM output geometry"); }
        if (verify_this) {
            for (auto & c : calls) { if (c.engine) { verify_call(c); } }
            verify_this = false;
            ++verify_done;
        }
        for (auto & c : calls) {
            const float * rows = c.engine ? c.engine->host_rows() : nullptr;
            for (size_t i = 0; i < c.rows.size(); ++i) {
                const size_t row = c.rows[i];
                const float weight = table->requests[row].weight;
                for (int col = 0; col < latent; ++col) {
                    volatile float scaled = rows[i * size_t(latent) + size_t(col)] * weight; // the weight multiply rounds on its own
                    output[row * row_stride + size_t(col)] = scaled;
                }
            }
            c.rows.clear();
            c.engine = nullptr;
        }
        // hot hits moving to the pinned tier: start stage 1 of each (asynchronous; their dev0 slots are leased now and
        // stay protected, as uploading, until the migration completes)
        for (const auto & m : migrating) { start_migration(m); }
        migrating.clear();
        // promotions the sink offered no payload for: give their pinned slots back
        for (int j = 0; j < 16; ++j) {
            if (promote_slot[j] < 0 || promote_done[j]) { continue; }
            table->cancel_upload(size_t(promote_slot[j]), table->requests[size_t(j)]);
            --pinned_per_layer[size_t(table->requests[size_t(j)].layer)];
            --pinned_used;
            ++pinned_cancelled;
        }
        std::fill(promote_slot, promote_slot + 16, -1);
        std::fill(promote_done, promote_done + 16, false);
        work.clear();
        table->finish();
    }
    // ---- decode batches (VBATCH.md step 5) ------------------------------------------------------------------------
    // Ported from vram-tier.cpp's grouped-prefill job (prepare_prefill / lane / launch_prefill / finish_prefill /
    // cancel_prefill and run_prefill_worker's vector engine, a call of the layer's residents a token): here the
    // decode phase only, for the CPU sink's decode batches (MTP verify batches, cpu-sink.cpp stream_hybrid with
    // decode_batch), on the SYCL decode engine's multi-row call; no transients, no seeds, no batched engine.
    void batch_clear() noexcept {
        batch_prepared = false; batch_layer = -1; batch_ntokens = 0; batch_row_floats = 0;
        batch_slots.clear(); batch_pins.clear(); batch_pairs.clear(); batch_passes.clear(); batch_input.clear();
        batch_rows.clear(); batch_row_of.clear(); batch_post_norm.clear();
    }
    void batch_unpin() noexcept {
        if (table) {
            for (int s : batch_pins) { if (s >= 0 && size_t(s) < table->slots.size()) { table->slots[size_t(s)].locked = false; } }
        }
        batch_pins.clear();
    }
    // Whether this layer runs on the lane: the decode phase, inside the sink's decode prepare of the layer (its first
    // row), a format the engines serve.
    bool batch_lane_open() const {
        return active && format_mode && !disabled && table && table->in_flight && !formats.empty() && now().engine[0];
    }
    // The union of a decode batch's layer (every request distinct): each resident is pinned read-only and gets its
    // global slot, the rest -1 (the CPU's). Outside the decode phase every slot is -1: prefill stays on the CPU.
    void prepare_batch(const kimi_vram_request * r, int count, const kimi_vram_expert_format * f, int * slots) {
        if (count < 0 || (count && (!r || !slots)) || !f || f->n_experts <= 0 || count > f->n_experts) {
            throw std::runtime_error("invalid decode-batch request union");
        }
        if (count) { std::fill(slots, slots + count, -1); }
        if (batch_prepared) { throw std::runtime_error("decode-batch prepare with a batch outstanding"); }
        if (!count) { return; }
        if (!active) { cpu_requests += size_t(count); return; } // prefill: NONE, the CPU computes every expert
        if (!batch_lane_open()) {
            if (table && !table->in_flight && format_mode && !disabled) {
                throw std::runtime_error("decode-batch prepare outside the decode prepare of its layer");
            }
            cpu_requests += size_t(count);
            return;
        }
        if (table->requests.empty() || table->requests[0].layer != r[0].layer) {
            throw std::runtime_error("decode-batch prepare for another layer than its decode prepare");
        }
        adopt(r[0], *f);
        if (!now().engine[0]) { cpu_requests += size_t(count); return; }
        for (int j = 0; j < count; ++j) {
            if (r[j].layer != r[0].layer || r[j].expert < 0 || r[j].expert >= n_experts) { throw std::runtime_error("invalid decode-batch expert key"); }
            for (int i = 0; i < 3; ++i) { if (r[j].role[i].bytes != now().payload[i]) { throw std::runtime_error("decode-batch role bytes changed"); } }
            for (int k = 0; k < j; ++k) { if (vram_slot_table::same(r[k], r[j])) { throw std::runtime_error("decode-batch union has a duplicate"); } }
        }
        batch_slots.assign(size_t(count), -1);
        for (int j = 0; j < count; ++j) {
            const int slot = table->find(r[j], [](const vram_slot_table::entry & e) { return e.valid; });
            if (slot < 0 || !now().engine[device_of(size_t(slot))]) { ++cpu_requests; continue; }
            auto & e = table->slots[size_t(slot)];
            // the first row's hits are locked by its decode prepare until the decode finish; pin the others
            if (!e.locked) {
                e.locked = true;
                batch_pins.push_back(slot);
                ++gpu_hits; ++dv[device_of(size_t(slot))].hits; ++batch_pinned;
            }
            batch_slots[size_t(j)] = slot;
            slots[j] = slot;
        }
        // no resident: the sink launches nothing for the layer (and finishes nothing), so nothing stays prepared
        if (std::none_of(batch_slots.begin(), batch_slots.end(), [](int slot) { return slot >= 0; })) { batch_clear(); return; }
        batch_prepared = true;
        batch_layer = r[0].layer;
    }
    void batch_lane(kimi_vram_prefill_lane & l) const {
        l = {};
        if (!batch_lane_open()) { return; }
        l.engine = KIMI_VRAM_PREFILL_ENGINE_BATCHED;
        l.vector_tokens = batch_vector_tokens; // every pass is a vector-engine pass (no batched engine here)
        l.in_place = 0;
        l.post_norm = 1;
    }
    ssd_sycl::decode_engine & batch_engine(int d) {
        auto & x = formats.at(cur);
        if (!x.batch_engine[d]) {
            x.batch_engine[d] = std::make_unique<ssd_sycl::decode_engine>(dv[d].cq.get(), latent, hidden, batch_max_pairs,
                x.weight_type, x.down_type, stride, x.role_bytes, true);
        }
        return *x.batch_engine[d];
    }
    void launch_batch_pass(batch_pass & p) {
        work.clear(); batch_row_of.clear();
        for (size_t i : p.pairs) {
            const auto & q = batch_pairs[i];
            const size_t local = size_t(q.slot) - (p.dev ? dv[0].slots : 0);
            work.push_back({ dv[p.dev].blocks[local / dv[p.dev].block_slots], int32_t(local % dv[p.dev].block_slots) });
            batch_row_of.push_back(q.token);
        }
        {
            std::vector<int> slots;
            for (size_t i : p.pairs) { slots.push_back(batch_pairs[i].slot); }
            ring_barrier(p.dev, slots);
        }
        p.at = clock_type::now();
        batch_engine(p.dev).launch_rows(work.data(), batch_row_of.data(), int(work.size()), batch_input.data(), batch_row_floats,
            batch_ntokens, batch_activation, p.start, p.end);
        p.launched = true;
        ++dv[p.dev].launches; ++batch_pass_count;
        work.clear();
    }
    // route_request_index [ntokens][nslots] indexes the prepared union; the pairs of resident requests run on the GPU.
    // At most 4 x 16 routes a batch, no transients. The first pass of each device is queued here; finish runs the rest.
    void launch_batch(const void * q, size_t input_stride, const int32_t * routes, const float * weights, int nslots, int ntokens,
            const kimi_vram_prefill_transient * transient, int transient_count, const kimi_vram_prefill_launch * options) {
        if (transient_count) { throw std::runtime_error("SYCL decode-batch lane takes no transient uploads"); }
        (void) transient;
        if (!batch_prepared) { throw std::runtime_error("SYCL VRAM tier has no grouped prefill: decode-batch launch without its prepare"); }
        if (!q || !routes || !weights || !options || nslots < 1 || nslots > 16 || ntokens < 1 ||
                ntokens * nslots > batch_vector_tokens * 16 || input_stride < size_t(latent) * sizeof(float) ||
                input_stride % sizeof(float)) {
            throw std::runtime_error("invalid decode-batch launch");
        }
        for (const auto & p : batch_passes) { if (p.launched) { throw std::runtime_error("GPU job already outstanding"); } }
        const kimi_vram_activation & a = options->activation;
        if (a.kind != KIMI_VRAM_ACTIVATION_SITU && a.kind != KIMI_VRAM_ACTIVATION_SWIGLU_CLAMP && a.kind != KIMI_VRAM_ACTIVATION_SWIGLU) {
            throw std::runtime_error("decode-batch activation");
        }
        if (options->post_norm && (!std::isfinite(options->post_norm_eps) || options->post_norm_eps <= 0)) {
            throw std::runtime_error("invalid decode-batch post norm");
        }
        const size_t route_count = size_t(nslots) * size_t(ntokens);
        batch_pairs.clear();
        for (size_t i = 0; i < route_count; ++i) {
            if (routes[i] < -1 || (routes[i] >= 0 && size_t(routes[i]) >= batch_slots.size()) || !std::isfinite(weights[i]) || weights[i] < 0) {
                throw std::runtime_error("invalid decode-batch route");
            }
            if (routes[i] < 0 || batch_slots[size_t(routes[i])] < 0) { continue; }
            batch_pairs.push_back({ int32_t(i), int32_t(i / size_t(nslots)), batch_slots[size_t(routes[i])], weights[i] });
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            failure.clear();
        }
        batch_activation = a;
        if (options->post_norm) {
            batch_post_norm.assign(options->post_norm, options->post_norm + latent);
            batch_post_norm_eps = options->post_norm_eps;
        } else { batch_post_norm.clear(); }
        batch_ntokens = ntokens;
        batch_row_floats = input_stride / sizeof(float);
        const float * in = static_cast<const float *>(q);
        batch_input.assign(in, in + (size_t(ntokens) - 1) * batch_row_floats + size_t(latent));
        batch_passes.clear();
        if (batch_pairs.empty()) { return; }
        // passes in route order, per device, at most 32 pairs each
        for (int d = 0; d < n_dev(); ++d) {
            batch_pass p; p.dev = d;
            for (size_t i = 0; i < batch_pairs.size(); ++i) {
                if (device_of(size_t(batch_pairs[i].slot)) != d) { continue; }
                p.pairs.push_back(i);
                if (p.pairs.size() == size_t(batch_max_pairs)) { batch_passes.push_back(std::move(p)); p = batch_pass(); p.dev = d; }
            }
            if (!p.pairs.empty()) { batch_passes.push_back(std::move(p)); }
        }
        // both devices compute at once: each one's first pass is queued before any wait
        for (int d = 0; d < 2; ++d) {
            for (auto & p : batch_passes) { if (p.dev == d) { launch_batch_pass(p); break; } }
        }
        ++batch_layers; batch_routes += batch_pairs.size();
        if (!batch_logged) {
            batch_logged = true;
            std::fprintf(stderr, "[ssd_sycl_tier] event=first_batch_launch layer=%d tokens=%d slots=%d pairs=%zu passes=%zu pinned=%zu format=%s/%s\n",
                batch_layer, ntokens, nslots, batch_pairs.size(), batch_passes.size(), batch_pins.size(),
                ggml_type_name(ggml_type(now().weight_type)), ggml_type_name(ggml_type(now().down_type)));
        }
    }
    // Same as kimi_cpu_sink_normalize_expert (cpu-sink-internal.h), the decode path's post norm of a tier row.
    static void normalize_row(float * values, int rows, const float * norm, float eps) {
        double sum = 0.0;
        for (int row = 0; row < rows; ++row) {
            values[row] *= norm[row];
            sum += double(values[row] * values[row]);
        }
        const float scale = 1.0f / std::sqrt(float(sum / rows) + eps);
        for (int row = 0; row < rows; ++row) { values[row] *= scale; }
    }
    // Waits for every pass (a device's later passes run one after another on its engine), then adds each pair's
    // weighted row into output[token] in route order (the separately rounded weight multiply, as decode's finish) and
    // unpins. The layer's decode finish follows.
    void finish_batch(float * output, size_t output_stride, kimi_vram_prefill_stats * stats) {
        if (stats) { *stats = {}; }
        if (!batch_prepared) { return; }
        const auto t0 = clock_type::now();
        batch_rows.assign(batch_pairs.size() * size_t(latent), 0.0f);
        double gpu_us = 0;
        bool verify_batch = verify && verify_done < verify_layers && !batch_pairs.empty();
        for (int d = 0; d < 2; ++d) {
            for (auto & p : batch_passes) {
                if (p.dev != d) { continue; }
                if (!p.launched) { launch_batch_pass(p); }
                p.end.wait();
                p.launched = false;
                double us = 0;
                try {
                    us = double(p.end.get_profiling_info<sycl::info::event_profiling::command_end>() -
                        p.start.get_profiling_info<sycl::info::event_profiling::command_start>()) / 1e3;
                } catch (const sycl::exception &) { us = micros(p.at); }
                gpu_us += us;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    dv[d].compute_us += us;
                }
                const float * rows = batch_engine(d).host_rows();
                for (size_t k = 0; k < p.pairs.size(); ++k) {
                    std::copy(rows + k * size_t(latent), rows + (k + 1) * size_t(latent), batch_rows.begin() + long(p.pairs[k] * size_t(latent)));
                }
                if (verify_batch) {
                    std::vector<int> hit_slots; std::vector<const float *> inputs; std::vector<int32_t> experts;
                    for (size_t i : p.pairs) {
                        hit_slots.push_back(batch_pairs[i].slot);
                        inputs.push_back(batch_input.data() + size_t(batch_pairs[i].token) * batch_row_floats);
                        experts.push_back(table->slots[size_t(batch_pairs[i].slot)].key.expert);
                    }
                    verify_hits(d, rows, hit_slots, inputs, experts, batch_layer, "batch");
                }
            }
        }
        if (verify_batch) { ++verify_done; }
        for (auto & D : dv) { if (D.cq) { D.cq->throw_asynchronous(); } }
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!failure.empty()) { throw std::runtime_error(failure); }
        }
        if (!batch_pairs.empty() && (!output || output_stride < size_t(latent))) { throw std::runtime_error("decode-batch output geometry"); }
        const auto add_start = clock_type::now();
        batch_scratch.resize(size_t(latent));
        for (size_t i = 0; i < batch_pairs.size(); ++i) {
            const auto & q = batch_pairs[i];
            const float * row = batch_rows.data() + i * size_t(latent);
            if (!batch_post_norm.empty()) {
                std::copy(row, row + latent, batch_scratch.begin());
                normalize_row(batch_scratch.data(), latent, batch_post_norm.data(), batch_post_norm_eps);
                row = batch_scratch.data();
            }
            float * destination = output + size_t(q.token) * output_stride;
            for (int col = 0; col < latent; ++col) {
                volatile float scaled = row[col] * q.weight; // the weight multiply rounds on its own
                destination[col] += scaled;
            }
        }
        if (stats) {
            std::vector<int> distinct;
            for (const auto & q : batch_pairs) { if (std::find(distinct.begin(), distinct.end(), q.slot) == distinct.end()) { distinct.push_back(q.slot); } }
            stats->resident_experts = distinct.size();
            stats->resident_routes = batch_pairs.size();
            stats->gpu_fit_us = gpu_us;
            stats->output_add_us = micros(add_start);
            stats->total_worker_us = micros(t0);
        }
        batch_us += micros(t0);
        batch_unpin();
        batch_clear();
    }
    void cancel_batch() {
        if (!batch_prepared) { return; }
        for (auto & p : batch_passes) { if (p.launched) { p.end.wait(); p.launched = false; } }
        batch_unpin();
        batch_clear();
    }
    // The roles go to the slot reserved for them through a pinned staging slot (a ring source cannot outlive the call,
    // so a synchronous copy completes here; a RAM-cache source may take the deferred path instead).
    // A source holds a role's payload only (its read window ends within 4 KiB of it): copy that, step by the padded
    // room; the padding's stale bytes are never read (the kernels read rows x row size).
    // b50-link ring (device d has one): each role's chunks go through b50l_ring_upload, which copies the source into a
    // pinned slot before it returns (so the source may go) and queues the DMA; nothing waits. The DMAs land in *ups; a
    // consumer of the slot depends on them (ring_barrier / ring_deps). Without a ring: the staging ring, host-waited.
    void upload_roles(int d, sycl::queue & q, staging_ring & ring, char * dst, const void * const * data, const expert_format & F,
            std::vector<ring_upload> & ups) {
        upload_ring & R = dv[d].ring;
        if (R.ring) {
            const auto & api = b50link();
            for (int i = 0; i < 3; ++i) {
                const char * src = static_cast<const char *>(data[i]);
                for (size_t off = 0; off < F.payload[i];) {
                    const size_t len = std::min(R.slot_bytes, F.payload[i] - off);
                    void * ev = nullptr;
                    const int64_t t = api.upload(R.ring, dst + off, src + off, len, &ev);
                    if (t <= 0 || !ev) {
                        ring_issued(R, ups);
                        throw std::runtime_error("b50-link ring upload failed rc=" + std::to_string(t));
                    }
                    ups.push_back({ t, ev });
                    off += len;
                }
                dst += F.role_bytes[i];
            }
            ring_issued(R, ups);
            return;
        }
        for (int i = 0; i < 3; ++i) {
            ring.upload(q, dst, static_cast<const char *>(data[i]), F.payload[i]);
            dst += F.role_bytes[i];
        }
        ring.wait();
    }
    // Before a new upload into `slot`: an earlier ring DMA into it still in flight is waited out (rare: the slot was refilled
    // right after its last upload). The ring's command list is not created in-order, so two DMAs to one destination
    // must not overlap. Sink thread (admit / admit_deferred, before the upload is queued).
    void ring_settle(size_t slot) {
        if (slot >= slot_ring.size() || slot_ring[slot].empty()) { return; }
        device_state & D = dv[device_of(slot)];
        if (D.ring.ring) {
            for (const auto & u : slot_ring[slot]) {
                if (b50link().wait(D.ring.ring, u.ticket, uint64_t(std::chrono::nanoseconds(wait_deadline).count())) == 0) {
                    throw std::runtime_error("SYCL tier wait timed out: b50-link ring DMA of a refilled slot");
                }
            }
        }
        slot_ring[slot].clear();
    }
    // A published slot's ring DMAs: its consumers depend on them.
    void slot_uploaded(size_t slot, std::vector<ring_upload> & ups) {
        if (ups.empty() || slot >= slot_ring.size()) { return; }
        auto & v = slot_ring[slot];
        v.insert(v.end(), ups.begin(), ups.end());
    }
    // Stage 1 of a migration: dev0 slot -> pinned host buffer, queued on dev0's copy queue; nothing waits.
    void start_migration(const migration & m) {
        if (mig_free.empty()) {
            if (mig_all.size() >= max_inflight) { cancel_reservation(m); return; }
            char * b = sycl::malloc_host<char>(stride, *dv[1].mq);
            if (!b) { cancel_reservation(m); return; }
            ssd::host::pinned_add(stride);
            mig_all.push_back(b);
            mig_free.push_back(b);
        }
        char * buf = mig_free.back();
        mig_free.pop_back();
        table->pin_source(size_t(m.src));
        inflight_migration x{ m.src, m.dst, 1, table->requests[m.row], buf, {}, {}, clock_type::now(), now().bytes };
        std::vector<sycl::event> deps;
        ring_deps(size_t(m.src), deps); // dev0's ring into a dev0 slot, read on dev0's queue
        x.e0 = dv[0].mq->memcpy(buf, slot_base(size_t(m.src)), now().bytes, deps);
        inflight.push_back(std::move(x));
        inflight_max = std::max(inflight_max, inflight.size());
    }
    void cancel_reservation(const migration & m) {
        table->cancel_upload(size_t(m.dst), table->requests[m.row]);
        --pinned_per_layer[size_t(table->requests[m.row].layer)];
        --pinned_used;
        ++pinned_cancelled;
    }
    static bool done(const sycl::event & e) {
        return e.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
    }
    // Advances the migrations whose copies completed (each prepare, outside a layer's lease): stage 1 done -> submit stage 2
    // on dev1's copy queue; stage 2 done -> publish the pinned slot and release the dev0 slot.
    void poll_migrations() {
        for (size_t i = 0; i < inflight.size();) {
            auto & x = inflight[i];
            if (x.stage == 1 && done(x.e0)) {
                x.e1 = dv[1].mq->memcpy(slot_base(size_t(x.dst)), x.buf, x.bytes);
                x.stage = 2;
            }
            if (x.stage == 2 && done(x.e1)) {
                const bool intact = table->slots[size_t(x.src)].valid && table->slots[size_t(x.src)].uploading &&
                    vram_slot_table::same(table->slots[size_t(x.src)].key, x.key);
                if (intact) {
                    table->publish_pinned(size_t(x.dst), x.key);
                    table->release_slot(size_t(x.src)); // lookups find the pinned copy; the dev0 slot is free for refills
                    account_upload(1, micros(x.started), x.bytes);
                    ++pinned_promotions; ++migrations; ++offers_received;
                } else {
                    table->cancel_upload(size_t(x.dst), x.key);
                    --pinned_per_layer[size_t(x.key.layer)]; --pinned_used; ++pinned_cancelled;
                }
                mig_free.push_back(x.buf);
                inflight.erase(inflight.begin() + long(i));
                continue;
            }
            ++i;
        }
    }
    // Waits out every migration (release/destroy only): the one place a host wait on them exists.
    void drain_migrations() {
        const auto t = clock_type::now();
        for (auto & x : inflight) {
            try { x.e0.wait(); if (x.stage == 2) { x.e1.wait(); } } catch (...) {}
        }
        for (auto & x : inflight) { mig_free.push_back(x.buf); }
        inflight.clear();
        migrate_wait_us += micros(t);
    }
    void account_upload(int d, double us, size_t bytes) {
        device_state & D = dv[d];
        D.upload_us += us; ++D.uploads; D.upload_bytes += bytes;
        if (d == 0) { upload_us_per_expert = upload_us_per_expert > 0 ? 0.9 * upload_us_per_expert + 0.1 * us : us; }
    }
    void admit(const kimi_vram_request & r, const void * const * data, bool) {
        if (!active || !table || !table->in_flight) { return; }
        for (size_t j = 0; j < table->requests.size() && j < 16; ++j) {
            if (!vram_slot_table::same(r, table->requests[j])) { continue; }
            if (promote_slot[j] >= 0 && !promote_done[j]) {
                // a promotion: copied once into its pinned slot on the second device, published at once
                for (int i = 0; i < 3; ++i) { if (!data[i]) { throw std::runtime_error("null VRAM admission source"); } }
                const auto t = clock_type::now();
                device_state & D = dv[1];
                std::vector<ring_upload> ups;
                ring_settle(size_t(promote_slot[j]));
                upload_roles(1, *D.uq, D.sync_ring, slot_base(size_t(promote_slot[j])), data, now(), ups);
                slot_uploaded(size_t(promote_slot[j]), ups);
                table->publish_pinned(size_t(promote_slot[j]), table->requests[j]);
                promote_done[j] = true;
                ++offers_received; ++pinned_promotions;
                account_upload(1, micros(t), now().bytes);
                return;
            }
            const int slot = table->admissions[j];
            if (slot < 0 || table->slots[size_t(slot)].valid || table->slots[size_t(slot)].uploading) { continue; }
            for (int i = 0; i < 3; ++i) { if (!data[i]) { throw std::runtime_error("null VRAM admission source"); } }
            const auto t = clock_type::now();
            std::vector<ring_upload> ups;
            ring_settle(size_t(slot));
            upload_roles(0, *dv[0].uq, dv[0].sync_ring, slot_base(size_t(slot)), data, now(), ups);
            slot_uploaded(size_t(slot), ups);
            table->publish(j);
            account_upload(0, micros(t), now().bytes);
            return;
        }
    }

    // ---- deferred uploads ----------------------------------------------------------------------------------------
    void upload_loop() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            auto next = deferred.end();
            upload_cv.wait(lock, [&] {
                if (stopping) { return true; }
                next = std::find_if(deferred.begin(), deferred.end(), [](const deferred_job & d) { return !d.started; });
                return next != deferred.end();
            });
            if (stopping) { return; }
            next->started = true;
            const uint64_t id = next->id;
            const int slot = next->slot;
            const void * data[3] = { next->data[0], next->data[1], next->data[2] };
            const expert_format & F = *next->format;
            lock.unlock();
            const auto t = clock_type::now();
            const int d = device_of(size_t(slot));
            std::string error_text;
            std::vector<ring_upload> ups;
            try {
                upload_roles(d, *dv[d].dq, dv[d].deferred_ring, slot_base(size_t(slot)), data, F, ups);
            } catch (const std::exception & e) { error_text = e.what(); }
            lock.lock();
            const auto job = std::find_if(deferred.begin(), deferred.end(), [&](const deferred_job & x) { return x.id == id; });
            // with the ring, completed = the source is consumed and the DMAs are queued (their events gate the consumers)
            if (job != deferred.end()) { job->completed = true; job->ring_uploads = std::move(ups); }
            if (error_text.empty()) { account_upload(d, micros(t), F.bytes); }
            else if (failure.empty()) { failure = error_text; }
            cv.notify_all();
        }
    }
    void admit_deferred(const kimi_vram_request & r, const void * const * data, int * queued) {
        if (!queued) { throw std::runtime_error("null deferred VRAM admission result"); }
        *queued = 0;
        if (!active || !table || !table->in_flight) { return; }
        for (size_t j = 0; j < table->admissions.size() && j < 16; ++j) {
            if (!vram_slot_table::same(r, table->requests[j])) { continue; }
            // a promotion's pinned slot was reserved (uploading) at prepare; a refill takes the victim prepare reserved
            const bool promotion = promote_slot[j] >= 0 && !promote_done[j];
            const int slot = promotion ? promote_slot[j] : table->admissions[j];
            if (slot < 0 || (!promotion && (table->slots[size_t(slot)].valid || table->slots[size_t(slot)].uploading))) { continue; }
            for (int i = 0; i < 3; ++i) { if (!data[i]) { throw std::runtime_error("null VRAM admission source"); } }
            ring_settle(size_t(slot));
            {
                std::unique_lock<std::mutex> lock(mutex);
                if (!failure.empty()) { throw std::runtime_error(failure); }
                const auto copying = [&] {
                    return size_t(std::count_if(deferred.begin(), deferred.end(), [](const deferred_job & d) { return !d.completed; }));
                };
                if (copying() >= deferred_capacity) {
                    wait_for(lock, "deferred capacity", [&] { return !failure.empty() || copying() < deferred_capacity; });
                    if (!failure.empty()) { throw std::runtime_error(failure); }
                }
                if (promotion) { promote_done[j] = true; ++offers_received; ++pinned_promotions; } else { table->reserve_upload(j); }
                deferred.push_back({ ++deferred_sequence, slot, table->requests[j], { data[0], data[1], data[2] }, false, false, false, &now() });
            }
            upload_cv.notify_one();
            *queued = 1;
            break;
        }
    }
    void collect(int32_t wait_layer, kimi_vram_request * out, int32_t * aborted, int capacity, int * count) {
        if (!count || capacity < 0 || (capacity && (!out || !aborted)) || wait_layer < KIMI_VRAM_COLLECT_IF_IDLE) {
            throw std::runtime_error("invalid deferred VRAM collect");
        }
        *count = 0;
        if (table && (table->in_flight || table->lease_generation)) {
            if (wait_layer == KIMI_VRAM_COLLECT_IF_IDLE) { return; }
            throw std::runtime_error("deferred VRAM collect inside a layer or a residency lease");
        }
        std::unique_lock<std::mutex> lock(mutex);
        const auto copying = [&] {
            return std::any_of(deferred.begin(), deferred.end(), [&](const deferred_job & d) {
                return !d.completed && (wait_layer == KIMI_VRAM_COLLECT_ALL || d.key.layer == wait_layer);
            });
        };
        if ((wait_layer >= 0 || wait_layer == KIMI_VRAM_COLLECT_ALL) && copying()) {
            wait_for(lock, "deferred collect", [&] { return !copying(); });
        }
        if (!failure.empty()) { throw std::runtime_error(failure); }
        for (auto it = deferred.begin(); it != deferred.end() && *count < capacity;) {
            if (!it->completed) { ++it; continue; }
            if (!it->aborted) {
                if (!table) { throw std::runtime_error("deferred VRAM upload without a slot table"); }
                table->publish_upload(size_t(it->slot), it->key);
                slot_uploaded(size_t(it->slot), it->ring_uploads);
            }
            aborted[*count] = it->aborted;
            out[(*count)++] = it->key;
            it = deferred.erase(it);
        }
    }
    void wait_deferred() {
        if (format_mode) { drain_deferred(); }
        std::lock_guard<std::mutex> lock(mutex);
        if (!failure.empty()) { throw std::runtime_error(failure); }
    }
    void held(int32_t layer, const int32_t * experts, int count, uint8_t * out) {
        std::lock_guard<std::mutex> lock(lifecycle_mutex);
        for (int i = 0; i < count; ++i) { out[i] = table && table->holds(layer, experts[i]); }
    }
    // The upload thread runs on the CPUs the sink gives it (set_thread_cpus), off its coordinator's.
    void place_threads() {
        if (!upload_thread.joinable() || thread_cpus.empty()) { return; }
        if (!ssd::platform::pin_thread(upload_thread.native_handle(), thread_cpus)) {
            throw std::runtime_error("GPU tier thread could not be placed on the CPUs the sink gave it");
        }
        std::fprintf(stderr, "[ssd_sycl_tier] event=threads cpus=%zu first_cpu=%d\n", thread_cpus.size(), thread_cpus.front());
    }
};

// ---- C ABI tables the CPU sink consumes (same shapes as the CUDA tier's) ---------------------------------------------
int fail(tier * t, char * error, size_t size, const std::exception & e) {
    if (size) { std::snprintf(error, size, "%s", e.what()); }
    try { t->release(); }
    catch (const std::exception & drain_error) { std::fprintf(stderr, "[ssd_sycl_tier] cannot drain after %s: %s\n", e.what(), drain_error.what()); std::abort(); }
    return 1;
}
int unsupported(void * p, char * error, size_t size, const char * message) noexcept {
    if (error && size) { std::snprintf(error, size, "%s", message); }
    if (p) {
        try { static_cast<tier *>(p)->release(); }
        catch (const std::exception & e) { std::fprintf(stderr, "[ssd_sycl_tier] cannot drain after %s: %s\n", message, e.what()); std::abort(); }
    }
    return 1;
}
#define GUARD(t, e, n, ...) do { try { __VA_ARGS__; return 0; } catch (const std::exception & x) { return fail(t, e, n, x); } } while (0)

void * api_create(uint64_t, char * error, size_t size) noexcept {
    if (error && size) { std::snprintf(error, size, "GPU tier creation requires typed settings"); }
    return nullptr;
}
void api_destroy(void * p) { delete static_cast<tier *>(p); }
int api_begin(void * p, uint64_t epoch, uint64_t token, int decode, char * e, size_t n) {
    auto * t = static_cast<tier *>(p); GUARD(t, e, n, t->begin(epoch, token, decode != 0));
}
int api_prepare(void * p, const kimi_vram_request *, int, int, int, int *, char * e, size_t n) {
    return unsupported(p, e, n, "implicit expert format retired; use explicit-format prepare");
}
int api_launch(void * p, const void *, size_t, float, float, char * e, size_t n) {
    return unsupported(p, e, n, "implicit expert format retired; use explicit-format launch");
}
int api_admit(void * p, const kimi_vram_request * r, const void * up, const void * gate, const void * down, int borrow, char * e, size_t n) {
    auto * t = static_cast<tier *>(p);
    GUARD(t, e, n, { const void * data[] = { up, gate, down }; t->admit(*r, data, borrow != 0); });
}
int api_finish(void * p, float * output, size_t stride, char * e, size_t n) {
    auto * t = static_cast<tier *>(p); GUARD(t, e, n, t->finish(output, stride));
}
int api_cancel(void * p, char * e, size_t n) {
    auto * t = static_cast<tier *>(p);
    try { t->release(); return 0; } catch (const std::exception & x) { if (n) { std::snprintf(e, n, "%s", x.what()); } return 1; }
}
int deferred_admit(void * p, const kimi_vram_request * r, const void * up, const void * gate, const void * down, int * queued, char * e, size_t n) {
    auto * t = static_cast<tier *>(p);
    GUARD(t, e, n, { if (!r) { throw std::runtime_error("null deferred VRAM admission"); } const void * data[] = { up, gate, down }; t->admit_deferred(*r, data, queued); });
}
int deferred_collect(void * p, int32_t wait_layer, kimi_vram_request * out, int32_t * aborted, int capacity, int * count, char * e, size_t n) {
    auto * t = static_cast<tier *>(p); GUARD(t, e, n, t->collect(wait_layer, out, aborted, capacity, count));
}
int deferred_wait(void * p, char * e, size_t n) { auto * t = static_cast<tier *>(p); GUARD(t, e, n, t->wait_deferred()); }
int format_prepare(void * p, const kimi_vram_request * r, int count, const kimi_vram_expert_format * f, int * slots, char * e, size_t n) {
    auto * t = static_cast<tier *>(p); GUARD(t, e, n, t->prepare_format(r, count, f, slots));
}
int format_launch(void * p, const void * q, size_t bytes, const kimi_vram_activation * a, char * e, size_t n) {
    auto * t = static_cast<tier *>(p); GUARD(t, e, n, t->launch_activation(q, bytes, a));
}
void residency_held(void * p, int32_t layer, const int32_t * experts, int count, uint8_t * out) {
    if (!out || count <= 0) { return; }
    std::fill(out, out + count, uint8_t(0));
    if (p && experts) { static_cast<tier *>(p)->held(layer, experts, count, out); }
}
// Grouped prefill is not served on SYCL (stage A): in the prefill phase lane() reports NONE and prepare leaves every
// slot at -1, so the sink keeps every prefill expert on the CPU (cpu-sink-vram.inc: "prefill_lane.engine ==
// KIMI_VRAM_PREFILL_ENGINE_NONE" returns before any launch). autoengine (VBATCH.md step 5): in the decode phase the
// same entries are the decode-batch lane (prepare_batch .. cancel_batch above), BATCHED with vector_tokens = 4.
int prefill_prepare(void * p, const kimi_vram_request * r, int count, const kimi_vram_expert_format * f, int * slots, char * e, size_t n) {
    auto * t = static_cast<tier *>(p); GUARD(t, e, n, t->prepare_batch(r, count, f, slots));
}
int prefill_transient_available(void *) { return 0; }
int prefill_launch(void * p, const void * q, size_t stride, const int32_t * routes, const float * weights, int nslots, int ntokens,
        const kimi_vram_prefill_transient * transient, int transient_count, const kimi_vram_prefill_launch * options, char * e, size_t n) {
    auto * t = static_cast<tier *>(p);
    GUARD(t, e, n, t->launch_batch(q, stride, routes, weights, nslots, ntokens, transient, transient_count, options));
}
int prefill_finish(void * p, float * output, size_t stride, kimi_vram_prefill_stats * stats, char * e, size_t n) {
    auto * t = static_cast<tier *>(p);
    GUARD(t, e, n, t->finish_batch(output, stride, stats));
}
int prefill_cancel(void * p, char * e, size_t n) {
    auto * t = static_cast<tier *>(p);
    if (!t) { return 0; }
    try { t->cancel_batch(); return 0; } catch (const std::exception & x) { return fail(t, e, n, x); }
}
int prefill_cold_admission_active(void *) { return 0; }
int prefill_admit_cold(void * p, const kimi_vram_request *, const void *, const void *, const void *, int * admitted, char * e, size_t n) {
    if (admitted) { *admitted = 0; }
    return unsupported(p, e, n, "Q2 cold admission retired; use ordinary explicit-format prefill");
}
void prefill_lane(void * p, kimi_vram_prefill_lane * lane) {
    if (!lane) { return; }
    *lane = {};
    if (p) { static_cast<tier *>(p)->batch_lane(*lane); } // NONE outside the decode phase
}
int prefill_seed_routes(void *, const int32_t *, int, char *, size_t) { return 0; }
int prefill_seed_host(void *, int32_t, const void *, const void *, const void *, char *, size_t) { return 0; }
int prefill_seed_wait(void *, int32_t, char *, size_t) { return 0; }

void policy_set_miss_cost(void * p, double ram_us, double drive_us) {
    auto * t = static_cast<tier *>(p);
    if (!t) { return; }
    const auto smooth = [](double & value, double us) { if (std::isfinite(us) && us > 0) { value = value > 0 ? 0.9 * value + 0.1 * us : us; } };
    std::lock_guard<std::mutex> lock(t->mutex);
    smooth(t->ram_us, ram_us);
    smooth(t->drive_us, drive_us);
}
void policy_set_host_demand(void *, uint64_t) {}
void policy_set_host_floor(void *, uint64_t) {}
int policy_reclaim_host(void *, uint64_t) { return 0; } // discrete device: the tier holds no host DRAM the ledger needs back
uint64_t policy_host_bytes(void *) { return 0; }
int policy_set_thread_cpus(void * p, const int * cpus, int count, char * e, size_t n) {
    auto * t = static_cast<tier *>(p);
    if (!t || !cpus || count < 1) { if (n) { std::snprintf(e, n, "invalid GPU tier thread CPUs"); } return 1; }
    try { t->thread_cpus.assign(cpus, cpus + count); t->place_threads(); return 0; }
    catch (const std::exception & x) { if (n) { std::snprintf(e, n, "%s", x.what()); } return 1; }
}
void policy_set_ram_holds(void * p, int (*holds)(void *, int32_t, int32_t), void * arg) {
    auto * t = static_cast<tier *>(p);
    if (!t) { return; }
    t->ram_holds = holds; t->ram_holds_arg = arg;
    if (t->table) { t->table->ram_holds = holds; t->table->ram_holds_arg = arg; }
}

void * create_configured_tier(const ssd::settings::snapshot * input, const ssd::runtime_services * services,
        char * error, size_t size) noexcept {
    try {
        if (!input) { throw std::runtime_error("missing typed GPU tier settings"); }
        if (!services) { throw std::runtime_error("missing runtime services"); }
        if (services->gpu_device < 0 || services->gpu_device >= ggml_sycl_info().device_count) {
            throw std::runtime_error("invalid configured SYCL device");
        }
        const auto settings = *input;
        const auto * budget = settings.vram_budget();
        const auto * reserve = settings.integer("vram.reserve_mib");
        const auto * slots = settings.integer("vram.max_slots");
        if (!budget || !reserve || !slots || *reserve > 8192) { throw std::runtime_error("invalid typed GPU tier budget or reserve"); }
        tier_config c;
        c.budget = budget->automatic ? automatic_budget : budget->bytes;
        if (!c.budget || (c.budget != automatic_budget && c.budget > (64ull << 30))) {
            throw std::runtime_error("GPU tier requires a nonzero typed vram.budget");
        }
        // the pinned hot tier on a second SYCL device (stage C): vram.budget_pinned, absent or 0 = off, auto = its free memory
        const auto * pinned = settings.find("vram.budget_pinned");
        const auto * pinned_budget = pinned ? std::get_if<ssd::settings::budget>(&pinned->data) : nullptr;
        c.pinned_budget = pinned_budget ? (pinned_budget->automatic ? automatic_budget : pinned_budget->bytes) : 0;
        if (c.pinned_budget != automatic_budget && c.pinned_budget > (64ull << 30)) { throw std::runtime_error("invalid vram.budget_pinned"); }
        int pinned_device = -1;
        if (c.pinned_budget) {
            for (int d = 0; d < ggml_sycl_info().device_count; ++d) { if (d != services->gpu_device) { pinned_device = d; break; } }
        }
        c.reserve_mib = size_t(*reserve);
        c.max_slots = size_t(*slots);
        if (services->debug) { c.timing = services->debug->profile; }
        std::fprintf(stderr, "[ssd_sycl_tier] event=create device=%d budget=%s reserve_mib=%zu max_slots=%zu stage=C decode_only=1 "
            "pinned_device=%d pinned_budget=%s\n", services->gpu_device, c.budget == automatic_budget ? "auto" : "fixed", c.reserve_mib,
            c.max_slots, pinned_device, !c.pinned_budget ? "0" : c.pinned_budget == automatic_budget ? "auto" : "fixed");
        return new tier(c, services->gpu_device, pinned_device);
    } catch (const std::exception & e) {
        if (error && size) { std::snprintf(error, size, "%s", e.what()); }
        return nullptr;
    }
}
} // namespace

// The tables the provider (provider.cpp) hands the sink.
namespace ssd_sycl {
const kimi_vram_tier_api * tier_api() {
    static const kimi_vram_tier_api api = { 2, sizeof(kimi_vram_tier_api), api_create, api_destroy, api_begin, api_prepare,
        api_launch, api_admit, api_finish, api_cancel };
    return &api;
}
const kimi_vram_residency_api * residency_api() {
    static const kimi_vram_residency_api api = { 3, sizeof(kimi_vram_residency_api), residency_held };
    return &api;
}
const kimi_vram_deferred_api * deferred_api() {
    static const kimi_vram_deferred_api api = { 3, sizeof(kimi_vram_deferred_api), deferred_admit, deferred_collect, deferred_wait };
    return &api;
}
const kimi_vram_format_api * format_api() {
    static const kimi_vram_format_api api = { 2, sizeof(kimi_vram_format_api), format_prepare, format_launch };
    return &api;
}
const kimi_vram_prefill_api * prefill_api() {
    static const kimi_vram_prefill_api api = { 10, sizeof(kimi_vram_prefill_api), prefill_prepare, prefill_transient_available,
        prefill_launch, prefill_finish, prefill_cancel, prefill_cold_admission_active, prefill_admit_cold, prefill_lane,
        prefill_seed_routes, prefill_seed_host, prefill_seed_wait };
    return &api;
}
const kimi_vram_policy_api * policy_api() {
    static const kimi_vram_policy_api api = { 5, sizeof(kimi_vram_policy_api), policy_set_miss_cost, policy_set_host_demand,
        policy_set_host_floor, policy_reclaim_host, policy_host_bytes, policy_set_thread_cpus, policy_set_ram_holds };
    return &api;
}
const ssd::gpu::settings_api * settings_api() {
    static const ssd::gpu::settings_api api = { 2, sizeof(ssd::gpu::settings_api), sizeof(ssd::runtime_services), create_configured_tier };
    return &api;
}
} // namespace ssd_sycl
