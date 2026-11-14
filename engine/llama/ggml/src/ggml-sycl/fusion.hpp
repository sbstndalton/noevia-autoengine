#ifndef GGML_SYCL_FUSION_HPP
#define GGML_SYCL_FUSION_HPP

#include <initializer_list>

#include "common.hpp"

// Backend-side fusability test. `ops` names a candidate op sequence starting at cgraph node
// `node_idx`, and `unary_ops` the GGML_UNARY_OP each GGML_OP_UNARY in `ops` must carry, in
// order; the result is true only if ggml considers that subgraph fusable *and* the SYCL
// kernel which would service it accepts the tensors involved (types, shapes, contiguity).
//
// Lives in its own translation unit because it grows a branch per supported op sequence.
bool ggml_sycl_can_fuse(const ggml_cgraph * cgraph, int node_idx, std::initializer_list<enum ggml_op> ops,
                        std::initializer_list<enum ggml_unary_op> unary_ops);

// GGML_SYCL_FUSE_RESID2: {ADD, RMS_NORM, MUL} at `node_idx` where the ADD also has consumers
// outside the chain (the residual stream). Same kernel as the single-use match.
bool ggml_sycl_can_fuse_add_rms_norm_mul_resid2(const ggml_cgraph * cgraph, int node_idx);

// GGML_SYCL_FUSE_GATED_NORM: {RMS_NORM, MUL(w), UNARY(silu, z), MUL} from `node_idx`, with only views
// between them. Fills `idxs` with the four node indices and returns the nodes to skip (0 = no match).
int ggml_sycl_can_fuse_gated_norm(const ggml_cgraph * cgraph, int node_idx, int idxs[4]);

#endif  // GGML_SYCL_FUSION_HPP
