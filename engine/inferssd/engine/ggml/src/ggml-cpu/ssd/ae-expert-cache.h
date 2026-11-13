// SPDX-License-Identifier: MIT
#pragma once
// autoengine expert cache (Rust, rust/expert-cache): C ABI the sink calls. Without GGML_AE_EXPERT_CACHE every call is a
// no-op. The routing trace is enabled at run time by AE_EXPERT_TRACE=<file> (otherwise one atomic load per call).
#include <cstdint>

#ifdef GGML_AE_EXPERT_CACHE
extern "C" {
void aec_trace_begin(uint64_t epoch, uint64_t token, bool decode);
void aec_trace_route(int32_t layer, const int32_t * ids, int32_t n);
void aec_trace_prefill(int32_t layer, const int32_t * ids, int32_t ntokens, int32_t k);
void aec_trace_flush(void);
// hot-expert ranking (AE_EXPERT_RANKING=<tsv>); the SYCL tier resolves these with dlsym
uint32_t aec_rank_size(void);
int64_t aec_rank_of(int32_t layer, int32_t expert);
bool aec_rank_at(uint32_t i, int32_t * layer, int32_t * expert);
// RAM cache policy override: count_decay2 half-life in tokens (AE_RAM_HALF_LIFE), 0 = unset
double aec_ram_half_life(void);
// prefetch hint input (AE_PREFETCH_HINT): 1 = nextmix (qwen4exp resolves it with dlsym), 0 = default
int aec_prefetch_hint_mode(void);
}
#else
inline void aec_trace_begin(uint64_t, uint64_t, bool) {}
inline void aec_trace_route(int32_t, const int32_t *, int32_t) {}
inline void aec_trace_prefill(int32_t, const int32_t *, int32_t, int32_t) {}
inline void aec_trace_flush(void) {}
inline uint32_t aec_rank_size(void) { return 0; }
inline int64_t aec_rank_of(int32_t, int32_t) { return -1; }
inline bool aec_rank_at(uint32_t, int32_t *, int32_t *) { return false; }
inline double aec_ram_half_life(void) { return 0; }
inline int aec_prefetch_hint_mode(void) { return 0; }
#endif
