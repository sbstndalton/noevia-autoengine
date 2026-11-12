// SPDX-License-Identifier: MIT
// DeepSeek-V4 (general.architecture = "deepseek4"), ported from the combo tree's llama_model_deepseek4::graph
// (src/models/deepseek4.cpp). The fork already carries the V4 / V4.1 compressed KV cache, graph inputs and the
// V4.1 builder; this adds what V4 does differently from V4.1:
//  - the hyper-connection coefficients are not lagged: each sublayer collapses the stream with its own mix;
//  - a learned hyper-connection head (output_hc_*) collapses the copies before the output norm;
//  - every layer with a compress ratio owns its compressor: ratio 4 (CSA: overlapping groups, with a second,
//    indexer compressor feeding the lightning indexer) or ratio 128 (HCA: plain groups, no indexer);
//  - the query is normalized again after wq_b;
//  - the first dsv4_hash_layer_count layers route by token id (tid2eid) instead of by the top-k of the gate.
// The indexer score and top-k mask are the V4.1 builder's build_indexer_mask (the same tiled computation as upstream's
// unfused path, which V4 and V4.1 share). No MTP layers (the GGUF has none).
#include "models.h"

#include "llama-impl.h"
#include "llama-kv-cache-dsv4.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {

constexpr int64_t DSV4_CSA_RATIO = 4;
constexpr int64_t DSV4_HCA_RATIO = 128;

ggml_tensor * dsv4_view_1d(ggml_context * ctx, ggml_tensor * t, int64_t ne0, int64_t i0) {
    return ggml_view_1d(ctx, t, ne0, ggml_row_size(t->type, i0));
}

ggml_tensor * dsv4_append_zero_row(ggml_context * ctx, ggml_tensor * t, bool neg_inf) {
    ggml_tensor * row = ggml_view_1d(ctx, t, t->ne[0], 0);
    row = neg_inf ? ggml_scale_bias(ctx, row, 0.0f, -INFINITY) : ggml_scale(ctx, row, 0.0f);
    row = ggml_reshape_2d(ctx, row, t->ne[0], 1);

    return ggml_concat(ctx, t, row, 1);
}

float dsv4_rope_attn_factor(float freq_scale, float ext_factor) {
    if (ext_factor == 0.0f) {
        return 1.0f;
    }
    return 1.0f / (1.0f + 0.1f*logf(1.0f/freq_scale));
}

struct dsv4_state_tensors {
    ggml_tensor * kv    = nullptr;
    ggml_tensor * score = nullptr;
};

dsv4_state_tensors dsv4_build_state_restore(
        ggml_context * ctx,
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_dsv4_comp_state * state,
        int32_t il) {
    dsv4_state_tensors restored = { state->get_kv_all(ctx, il), state->get_score_all(ctx, il) };

    if (inp.state_restore_src_idxs == nullptr || inp.state_restore_dst_idxs == nullptr) {
        return restored;
    }

    ggml_tensor * kv_rows = ggml_get_rows(ctx, restored.kv, inp.state_restore_src_idxs);
    restored.kv = state->cpy_kv(ctx, kv_rows, inp.state_restore_dst_idxs, il);

    ggml_tensor * score_rows = ggml_get_rows(ctx, restored.score, inp.state_restore_src_idxs);
    restored.score = state->cpy_score(ctx, score_rows, inp.state_restore_dst_idxs, il);

    return restored;
}

dsv4_state_tensors dsv4_build_state_snapshot(
        ggml_context * ctx,
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_dsv4_comp_state * state,
        ggml_tensor * source_kv,
        ggml_tensor * source_score,
        int32_t il) {
    if (inp.state_snapshot_src_idxs == nullptr || inp.state_snapshot_dst_idxs == nullptr ||
            source_kv == nullptr || source_score == nullptr) {
        return {};
    }

    ggml_tensor * kv_rows = ggml_get_rows(ctx, source_kv, inp.state_snapshot_src_idxs);
    ggml_tensor * kv = state->cpy_kv(ctx, kv_rows, inp.state_snapshot_dst_idxs, il);

    ggml_tensor * score_rows = ggml_get_rows(ctx, source_score, inp.state_snapshot_src_idxs);
    ggml_tensor * score = state->cpy_score(ctx, score_rows, inp.state_snapshot_dst_idxs, il);

    return { kv, score };
}

} // namespace

// the learned head that collapses the hyper-connection copies before the output norm
ggml_tensor * llm_build_deepseek4::build_hc_head(
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base) const {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc*n_embd;
    const int64_t nt     = x->ne[2];

    ggml_tensor * flat = ggml_reshape_2d(ctx0, x, hc_dim, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx0, flat, norm_rms_eps);
    ggml_tensor * mixes = ggml_mul_mat(ctx0, hc_fn, flat_norm);
    cb(mixes, "hc_head_mixes", -1);

    ggml_tensor * pre = ggml_add(ctx0, ggml_mul(ctx0, mixes, hc_scale), hc_base);
    pre = ggml_sigmoid(ctx0, pre);
    pre = ggml_scale_bias(ctx0, pre, 1.0f, hparams.dsv4_hc_eps);
    cb(pre, "hc_head_pre", -1);

    return build_hc_pre(x, pre, -1);
}

// CSA / indexer pooling: each group of `ratio` rows is pooled together with the previous group (the state holds 2x
// width rows: the first half belongs to the previous group, the second to the current one).
ggml_tensor * llm_build_deepseek4::build_overlap_compressed_kv_from_state(
        ggml_tensor * kv_state,
        ggml_tensor * score_state,
        ggml_tensor * state_read_idxs,
        ggml_tensor * comp_pos,
        ggml_tensor * norm,
        int64_t ratio,
        int64_t n_embd_head,
        const char * name,
        int il) const {
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;
    const int64_t n_blocks         = comp_pos ? comp_pos->ne[0] : 0;

    GGML_ASSERT(n_blocks > 0);
    GGML_ASSERT(state_read_idxs);
    GGML_ASSERT(state_read_idxs->ne[0] == 2*ratio*n_blocks);
    GGML_ASSERT(kv_state->ne[0] == 2*n_embd_head);
    GGML_ASSERT(score_state->ne[0] == 2*n_embd_head);
    GGML_ASSERT(n_embd_head >= n_embd_head_rope);

    kv_state    = dsv4_append_zero_row(ctx0, kv_state,    false);
    score_state = dsv4_append_zero_row(ctx0, score_state, true);

    const int64_t n_read = ratio*n_blocks;

    ggml_tensor * kv_rows    = ggml_get_rows(ctx0, kv_state, state_read_idxs);
    ggml_tensor * score_rows = ggml_get_rows(ctx0, score_state, state_read_idxs);

    ggml_tensor * kv_prev = ggml_cont(ctx0, ggml_view_2d(ctx0, kv_rows, n_embd_head, n_read, kv_rows->nb[1], 0));
    kv_prev = ggml_reshape_3d(ctx0, kv_prev, n_embd_head, ratio, n_blocks);
    cb(kv_prev, name, il);

    ggml_tensor * score_prev = ggml_cont(ctx0, ggml_view_2d(ctx0, score_rows, n_embd_head, n_read, score_rows->nb[1], 0));
    score_prev = ggml_reshape_3d(ctx0, score_prev, n_embd_head, ratio, n_blocks);
    cb(score_prev, name, il);

    ggml_tensor * kv_cur = ggml_cont(ctx0,
            ggml_view_2d(ctx0, kv_rows, n_embd_head, n_read, kv_rows->nb[1],
                n_read*kv_rows->nb[1] + ggml_row_size(kv_rows->type, n_embd_head)));
    kv_cur = ggml_reshape_3d(ctx0, kv_cur, n_embd_head, ratio, n_blocks);

    ggml_tensor * score_cur = ggml_cont(ctx0,
            ggml_view_2d(ctx0, score_rows, n_embd_head, n_read, score_rows->nb[1],
                n_read*score_rows->nb[1] + ggml_row_size(score_rows->type, n_embd_head)));
    score_cur = ggml_reshape_3d(ctx0, score_cur, n_embd_head, ratio, n_blocks);

    ggml_tensor * values = ggml_concat(ctx0, kv_prev, kv_cur, 1);
    ggml_tensor * scores = ggml_concat(ctx0, score_prev, score_cur, 1);

    values = ggml_cont(ctx0, ggml_permute(ctx0, values, 1, 0, 2, 3));
    scores = ggml_cont(ctx0, ggml_permute(ctx0, scores, 1, 0, 2, 3));

    ggml_tensor * weights = ggml_soft_max(ctx0, scores);
    ggml_tensor * comp = ggml_mul(ctx0, values, weights);
    comp = ggml_sum_rows(ctx0, comp);
    comp = ggml_cont(ctx0, ggml_permute(ctx0, comp, 1, 0, 2, 3));
    cb(comp, name, il);

    comp = build_norm(comp, norm, nullptr, LLM_NORM_RMS, il);
    cb(comp, name, il);

    comp = ggml_rope_ext(ctx0, comp, comp_pos, nullptr, n_embd_head_rope, rope_type, n_ctx_orig,
            hparams.dsv4_compress_rope_base, freq_scale, ext_factor,
            dsv4_rope_attn_factor(freq_scale, ext_factor), beta_fast, beta_slow);
    comp = ggml_rope_set_offset(comp, n_embd_head_nope);
    cb(comp, name, il);

    return comp;
}

void llm_build_deepseek4::build_compressor(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_dsv4_comp_state * state,
        const llama_kv_cache_dsv4_comp_context * cache,
        ggml_tensor * cur,
        ggml_tensor * wkv,
        ggml_tensor * wgate,
        ggml_tensor * ape,
        ggml_tensor * norm,
        int64_t ratio,
        int64_t head_dim,
        const char * name,
        int il) const {
    GGML_ASSERT(inp.state_pos);

    ggml_tensor * state_kv = build_lora_mm(wkv, cur);
    cb(state_kv, name, il);

    ggml_tensor * state_score = build_lora_mm(wgate, cur);
    state_score = ggml_add(ctx0, state_score, ggml_get_rows(ctx0, ape, inp.state_pos));
    cb(state_score, name, il);

    const dsv4_state_tensors restored = dsv4_build_state_restore(ctx0, inp, state, il);

    ggml_tensor * base_kv = ggml_view_2d(ctx0, restored.kv, restored.kv->ne[0], state->get_n_rows(),
            restored.kv->nb[1], 0);
    ggml_tensor * base_score = ggml_view_2d(ctx0, restored.score, restored.score->ne[0], state->get_n_rows(),
            restored.score->nb[1], 0);

    ggml_tensor * source_kv    = ggml_concat(ctx0, base_kv,    state_kv,    1);
    ggml_tensor * source_score = ggml_concat(ctx0, base_score, state_score, 1);

    if (inp.state_write_idxs) {
        // rows completed by this ubatch go to the cache, rotated as the cache stores them
        ggml_tensor * pooled = ratio == DSV4_CSA_RATIO
            ? build_overlap_compressed_kv_from_state(source_kv, source_score, inp.state_read_idxs, inp.state_write_pos,
                    norm, ratio, head_dim, name, il)
            : build_compressed_kv_from_state(source_kv, source_score, inp.state_read_idxs, inp.state_write_pos,
                    norm, ratio, head_dim, name, il, nullptr);

        if (inp.k_rot) {
            pooled = llama_mul_mat_hadamard(ctx0, pooled, inp.k_rot);
            cb(pooled, name, il);
        }

        ggml_build_forward_expand(gf, cache->cpy_k(ctx0, pooled, inp.state_write_idxs, il));
    }

    // carry whatever did not complete a row into the next ubatch
    ggml_tensor * snapshot_kv    = ggml_concat(ctx0, restored.kv,    state_kv,    1);
    ggml_tensor * snapshot_score = ggml_concat(ctx0, restored.score, state_score, 1);

    const dsv4_state_tensors snapshot = dsv4_build_state_snapshot(ctx0, inp, state, snapshot_kv, snapshot_score, il);
    if (snapshot.kv != nullptr) {
        ggml_build_forward_expand(gf, snapshot.kv);
    }
    if (snapshot.score != nullptr) {
        ggml_build_forward_expand(gf, snapshot.score);
    }

    ggml_tensor * persist_kv    = ggml_get_rows(ctx0, state_kv,    inp.state_persist_src_idxs);
    ggml_tensor * persist_score = ggml_get_rows(ctx0, state_score, inp.state_persist_src_idxs);

    ggml_build_forward_expand(gf, state->cpy_kv(ctx0, persist_kv, inp.state_persist_dst_idxs, il));
    ggml_build_forward_expand(gf, state->cpy_score(ctx0, persist_score, inp.state_persist_dst_idxs, il));
}

ggml_tensor * llm_build_deepseek4::build_attention_v4(
        llm_graph_input_dsv4 * inp_dsv4,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int il) const {
    const auto & layer = model.layers[il];
    llm_graph_input_dsv4_raw * inp_attn = inp_dsv4->get_raw();

    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t nt               = cur->ne[1];
    const int64_t ratio            = hparams.dsv4_compress_ratios[il];

    GGML_ASSERT(n_embd_head == n_embd_head_v);
    GGML_ASSERT(n_head % hparams.dsv4_o_group_count == 0);

    const rope_cfg rc = layer_rope_cfg(il);

    ggml_tensor * qr = build_lora_mm(layer.wq_a, cur);
    qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(qr, "qr", il);

    ggml_tensor * q = build_lora_mm(layer.wq_b, qr);
    q = ggml_reshape_3d(ctx0, q, n_embd_head, n_head, nt);
    q = ggml_rms_norm(ctx0, q, norm_rms_eps); // V4 normalizes the full query again; V4.1 does not
    cb(q, "q_norm", il);
    q = ggml_rope_ext(ctx0, q, inp_pos, nullptr, n_embd_head_rope, rope_type, rc.n_ctx_orig,
            rc.base, rc.scale, rc.ext_factor, rc.attn_factor, rc.beta_fast, rc.beta_slow);
    q = ggml_rope_set_offset(q, n_embd_head - n_embd_head_rope);
    cb(q, "q", il);

    ggml_tensor * kv = build_lora_mm(layer.wkv, cur);
    kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
    kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, nt);
    kv = ggml_rope_ext(ctx0, kv, inp_pos, nullptr, n_embd_head_rope, rope_type, rc.n_ctx_orig,
            rc.base, rc.scale, rc.ext_factor, rc.attn_factor, rc.beta_fast, rc.beta_slow);
    kv = ggml_rope_set_offset(kv, n_embd_head - n_embd_head_rope);
    cb(kv, "kv", il);

    const float kq_scale = 1.0f/sqrtf(float(n_embd_head));

    if (ratio == 0) {
        ggml_tensor * out = build_raw_attention(inp_attn, q, kv, layer.attn_sinks, kq_scale, il);
        return build_attention_tail(out, inp_pos, nt, il);
    }

    GGML_ASSERT(ratio == DSV4_CSA_RATIO || ratio == DSV4_HCA_RATIO);
    const bool use_csa = ratio == DSV4_CSA_RATIO;

    const auto & inp_comp = use_csa ? inp_dsv4->get_csa() : inp_dsv4->get_hca();
    const llama_kv_cache_dsv4_comp_context * comp_cache = use_csa ? inp_dsv4->mctx->get_csa() : inp_dsv4->mctx->get_hca();
    const llama_dsv4_comp_state * comp_state = use_csa ? inp_dsv4->mctx->get_csa_state() : inp_dsv4->mctx->get_hca_state();

    GGML_ASSERT(inp_comp.kq_mask && "a compressed layer needs a plan for its ratio");

    if (inp_comp.state_pos) {
        build_compressor(inp_comp, comp_state, comp_cache, cur,
                layer.attn_comp_wkv, layer.attn_comp_wgate, layer.attn_comp_ape, layer.attn_comp_norm,
                ratio, n_embd_head, use_csa ? "csa_state_compress" : "hca_state_compress", il);

        if (use_csa) {
            // the CSA layers' indexer keeps its own compressed keys
            GGML_ASSERT(inp_dsv4->get_lid().state_pos);
            build_compressor(inp_dsv4->get_lid(), inp_dsv4->mctx->get_lid_state(), inp_dsv4->mctx->get_lid(), cur,
                    layer.indexer_comp_wkv, layer.indexer_comp_wgate, layer.indexer_comp_ape, layer.indexer_comp_norm,
                    ratio, hparams.indexer_head_size, "lid_state_compress", il);
        }
    }

    // CSA picks the compressed positions with the lightning indexer; HCA reads them all
    ggml_tensor * top_k_mask = nullptr;
    int64_t n_top_k = 0;
    if (use_csa) {
        top_k_mask = build_indexer_mask(inp_dsv4, inp_comp, qr, cur, inp_pos, &n_top_k, il);
    }

    ggml_tensor * k_rot = inp_attn->self_k_rot;
    if (k_rot) {
        q  = llama_mul_mat_hadamard(ctx0, q, k_rot);
        kv = llama_mul_mat_hadamard(ctx0, kv, k_rot);
    }

    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, kv);

    const llama_kv_cache_dsv4_raw_context * mctx_raw = inp_attn->mctx;

    ggml_build_forward_expand(gf, mctx_raw->cpy_k(ctx0, kv, inp_attn->get_k_idxs(), il));

    ggml_tensor * raw_k = mctx_raw->get_k(ctx0, il);
    cb(raw_k, "raw_k", il);

    ggml_tensor * comp_k = comp_cache->get_k(ctx0, il);

    const int64_t n_comp = inp_comp.kq_mask->ne[0];
    GGML_ASSERT(n_comp > 0);
    GGML_ASSERT(n_comp <= comp_k->ne[2]);

    comp_k = ggml_view_4d(ctx0, comp_k,
            comp_k->ne[0], comp_k->ne[1], n_comp, comp_k->ne[3],
            comp_k->nb[1], comp_k->nb[2], comp_k->nb[3], 0);
    cb(comp_k, "comp_k", il);

    ggml_tensor * k_all = ggml_concat(ctx0, raw_k, comp_k, 2);
    cb(k_all, "k_all", il);

    ggml_tensor * raw_mask  = inp_attn->get_kq_mask();
    ggml_tensor * comp_mask = top_k_mask ? top_k_mask : inp_comp.kq_mask;

    ggml_tensor * kq_mask = ggml_concat(ctx0, raw_mask, comp_mask, 0);
    cb(kq_mask, "kq_mask", il);

    const int64_t n_kv_max = top_k_mask ? std::min<int64_t>(raw_mask->ne[0], hparams.n_swa) + n_top_k : 0;

    ggml_tensor * out = build_attn_mha(q, k_all, k_all, nullptr, kq_mask, layer.attn_sinks, nullptr, n_kv_max, kq_scale, il);
    if (k_rot) {
        out = llama_mul_mat_hadamard(ctx0, out, k_rot);
    }
    cb(out, use_csa ? "attn_csa_lid" : "attn_hca", il);

    return build_attention_tail(out, inp_pos, nt, il);
}

llm_build_deepseek4::llm_build_deepseek4(const llama_model & model, const llm_graph_params & params) :
    llm_build_deepseek41(model, params, no_build{}) {
    ggml_tensor * cur;

    ggml_tensor * inp = build_inp_embd(model.tok_embd);
    ggml_tensor * inp_pos = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    llm_graph_input_dsv4 * inp_dsv4 = build_inp_dsv4();
    llm_graph_input_dsv4_raw * inp_attn = inp_dsv4->get_raw();
    ggml_build_forward_expand(gf, inp_attn->self_kq_mask);

    const int64_t hc = hparams.dsv4_hc_mult;
    ggml_tensor * inpL = ggml_reshape_3d(ctx0, inp, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        // attention sublayer: its own mix collapses the stream (V4.1 lags this by one sublayer)
        ggml_tensor * residual = inpL;
        ggml_tensor * pre = nullptr, * post = nullptr, * comb = nullptr;
        build_hc_mixes(inpL, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, &pre, &post, &comb, il);

        cur = build_hc_pre(inpL, pre, il);
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = build_attention_v4(inp_dsv4, cur, inp_pos, il);

        inpL = build_hc_post(cur, residual, post, comb, il);
        cb(inpL, "hc_attn_post", il);

        // FFN sublayer
        residual = inpL;
        build_hc_mixes(inpL, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, &pre, &post, &comb, il);

        cur = build_hc_pre(inpL, pre, il);
        cb(cur, "hc_ffn_pre", il);
        ggml_tensor * ffn_pre = cur;

        ggml_build_forward_expand(gf, residual);
        ggml_build_forward_expand(gf, post);
        ggml_build_forward_expand(gf, comb);

        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * selected_experts = nullptr;
        ggml_tensor * exp_probs_b = layer.ffn_exp_probs_b;

        if (ubatch.embd != nullptr) {
            // an embedding batch (mtmd) routes with the vision bias when the file has one
            if (layer.ffn_exp_probs_b_vl) {
                exp_probs_b = layer.ffn_exp_probs_b_vl;
            }
        } else if ((uint32_t) il < hparams.dsv4_hash_layer_count) {
            // hash-routed layer: the experts come from the token id, the weights from the gate
            selected_experts = ggml_get_rows(ctx0, layer.ffn_gate_tid2eid, res->t_inp_tokens);
            exp_probs_b = nullptr;
        }

        // the next layer's router is predicted for the SSD sink's prefetch, unless it hashes
        if (il + 1 < n_layer && (uint32_t) (il + 1) >= hparams.dsv4_hash_layer_count) {
            const auto & next = model.layers[il + 1];
            cpu_sink_prefetch_hint = build_moe_prefetch_hint(ffn_pre, next.ffn_norm, next.ffn_gate_inp,
                next.ffn_exp_probs_b, (llama_expert_gating_func_type) hparams.expert_gating_func, n_expert, il);
        }

        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                exp_probs_b,
                n_expert, n_expert_used,
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                0, 0.0f, 0, nullptr, 1e-5f,
                selected_experts);
        cb(moe_out, "ffn_moe_out", il);
        cpu_sink_prefetch_hint = nullptr;

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp,   nullptr, nullptr,
                layer.ffn_gate_shexp, nullptr, nullptr,
                layer.ffn_down_shexp, nullptr, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, post, comb, il);
        inpL = build_cvec(inpL, il);
        cb(inpL, "l_last", il);
    }

    if (inp_out_ids) {
        ggml_tensor * flat = ggml_reshape_2d(ctx0, inpL, n_embd*hc, n_tokens);
        inpL = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, flat, inp_out_ids), n_embd, hc, n_outputs);
    }

    cur = build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
    cb(cur, "hc_head", -1);

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = ggml_mul_mat(ctx0, model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
