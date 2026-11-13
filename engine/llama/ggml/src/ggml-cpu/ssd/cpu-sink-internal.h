#pragma once

#include "cpu-sink.h"
#include <cmath>
#include <cstdint>
#include <functional>
#include "ggml-ssd/telemetry/telemetry.h"

// Matches mul(weight) followed by ggml_rms_norm, which squares in float and sums in double, then route scaling.
inline void kimi_cpu_sink_normalize_expert(float * values, int rows, const float * norm, float eps) {
    double sum = 0.0;
    for (int row = 0; row < rows; ++row) {
        values[row] *= norm[row];
        sum += double(values[row] * values[row]);
    }
    const float scale = 1.0f / std::sqrt(float(sum / rows) + eps);
    for (int row = 0; row < rows; ++row) { values[row] *= scale; }
}


// Private executor hooks. The stream serializes all accesses to the shared
// decode ring and compute phases. Call parallel only from the stream consumer,
// and parallel_last only from the caller of a stream that returned, as the
// open call's last phase; callbacks must not recursively enter either executor
// or allocate/throw.
// Streaming is a prefill operation: it disables decode cache (normally releases
// it; optional cross-request retention checks the same memory guard) and
// always uses ring targets. Cache admission requires a subsequent decode begin.
using kimi_cpu_sink_parallel_fn = void (*)(void * userdata, int ith, int nth);
using kimi_cpu_sink_consumer_fn = void (*)(void * userdata, size_t expert,
        const void * up, const void * gate, const void * down);

struct kimi_cpu_sink_prefill_batch {
    const float * f32_input;
    size_t f32_stride;
    const int32_t * route_request_index;
    const float * weights;
    int nslots;
    int ntokens;
    struct kimi_cpu_sink_activation activation;
    float * output;
    uint64_t gpu_experts;
    uint64_t gpu_routes;
    uint64_t gpu_transient_experts;
    uint64_t gpu_transient_routes;
    uint64_t gpu_transient_upload_bytes;
    double gpu_transient_upload_us;
    uint64_t gpu_ssd_transient_candidates;
    uint64_t gpu_ssd_transient_experts;
    uint64_t gpu_ssd_transient_routes;
    uint64_t gpu_ssd_transient_upload_bytes;
    double gpu_ssd_transient_upload_us;
    double gpu_worker_us;
    double gpu_expert_us;    // the GPU's time in its expert chains
    double gpu_read_wait_us; // the GPU worker's wait for streamed SSD reads
    uint64_t ram_experts;
    uint64_t ram_routes;
    uint64_t ram_bytes;
    uint64_t ssd_experts;
    uint64_t ssd_routes;
    uint64_t ssd_bytes;
    // autoengine (VBATCH.md step 3): a decode batch (an MTP verify) instead of a prefill pass: no prefill-phase
    // switches; the RAM cache's decode prepare (lookups, admission, union_rows[u] selections per union member u); the
    // tier's decode prepare of row 0 (heat, hits, admissions) and its decode-phase batched lane for the union's other
    // residents. The GPU routes come back one row each: gpu_route[route] = its row in gpu_rows ([ntokens*nslots][latent],
    // weighted, post-normed), -1 for a CPU route; the caller sums every route in slot order, as decode does.
    int decode_batch;
    const uint8_t * union_rows;
    int32_t * gpu_route;
    float * gpu_rows;
};

void kimi_cpu_sink_parallel(struct kimi_cpu_sink * sink,
        kimi_cpu_sink_parallel_fn function, void * userdata);
// Runs grow, which allocates and first touches `bytes` of host memory outside the caches, under a ticket of the sink's
// host-memory context: the ledger makes room for them (the RAM cache gives slots back) and refuses only what the
// envelope cannot hold, as the sink's own scratch is priced. Throws the refusal; call outside a run.
void kimi_cpu_sink_host_grow(struct kimi_cpu_sink * sink, uint64_t bytes, const std::function<void()> & grow);
void kimi_cpu_sink_parallel_last(struct kimi_cpu_sink * sink,
        kimi_cpu_sink_parallel_fn function, void * userdata);
bool kimi_cpu_sink_stream_hybrid(struct kimi_cpu_sink * sink,
        const struct ggml_tensor * up, const struct ggml_tensor * gate,
        const struct ggml_tensor * down, const int32_t * ids, int nexperts,
        struct kimi_cpu_sink_prefill_batch * batch,
        kimi_cpu_sink_consumer_fn consumer, void * userdata,
        struct kimi_cpu_sink_stats * stats, char * error, size_t error_size);

// Borrowed immutable selection; the prefill owner never outlives its sink.
const ssd::telemetry::debug_channels & kimi_cpu_sink_debug(const kimi_cpu_sink * sink) noexcept;
