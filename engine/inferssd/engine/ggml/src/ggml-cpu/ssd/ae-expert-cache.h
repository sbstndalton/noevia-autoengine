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
}
#else
inline void aec_trace_begin(uint64_t, uint64_t, bool) {}
inline void aec_trace_route(int32_t, const int32_t *, int32_t) {}
inline void aec_trace_prefill(int32_t, const int32_t *, int32_t, int32_t) {}
inline void aec_trace_flush(void) {}
#endif
