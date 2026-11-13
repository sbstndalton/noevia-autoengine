// SPDX-License-Identifier: MIT
// InferSSD port glue (SSD-PORT.md) and autoengine verify batches (VBATCH.md): which ubatch is one logical decode token
// of the SSD sink's caches and VRAM tier, and that token's id. Header-only so that tests/ssd can check it without a
// model (tests/ssd/test-ae-verify-batch.cpp).
#pragma once
#include "llama-batch.h"
#include "llama-graph.h"
#include <cstdint>

// The context's own decode graphs. combo's llama_context::decode builds LLM_GRAPH_TYPE_DEFAULT for a default context
// (ctx_type_to_graph_type), where InferSSD's builds LLM_GRAPH_TYPE_DECODER: both are decode. An encoder pass or an MTP
// draft graph is not.
inline bool llama_ssd_decoder_graph(llm_graph_type gtype) {
    return gtype == LLM_GRAPH_TYPE_DEFAULT || gtype == LLM_GRAPH_TYPE_DECODER;
}

// A ubatch of the decode phase is one decode token of the sink when its graph is a decoder graph with sink nodes and
// it has 1..max_rows rows (max_rows > 1: an MTP verify batch) of one sequence, at nonnegative positions.
inline bool llama_ssd_decode_token(llm_graph_type gtype, bool sink_nodes, const llama_ubatch & ubatch, uint32_t max_rows) {
    if (!llama_ssd_decoder_graph(gtype) || !sink_nodes || ubatch.n_tokens < 1 || ubatch.n_tokens > max_rows ||
            ubatch.n_seqs_unq != 1) {
        return false;
    }
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.n_seq_id[i] != 1 || ubatch.seq_id[i][0] != ubatch.seq_id[0][0] || ubatch.pos[i] < 0) { return false; }
    }
    return true;
}

// The token id the sink's begin gets. max_rows <= 1 (one-token decode, InferSSD semantics): the position. With verify
// batches a step counter: every decode token of the run is the next one (a verify advances the position by its accepted
// rows, a replay moves it back, and the caches release on a token that is not the next), restarting from the position
// after any batch that is not a decode token.
inline uint64_t llama_ssd_decode_token_id(bool decode, int64_t pos0, uint32_t max_rows, bool & valid, uint64_t & step) {
    uint64_t token = decode ? static_cast<uint64_t>(pos0) : 0;
    if (max_rows > 1) {
        if (decode) {
            token = valid ? step + 1 : static_cast<uint64_t>(pos0);
            step = token;
        }
        valid = decode;
    }
    return token;
}
