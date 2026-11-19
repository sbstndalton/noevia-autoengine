#pragma once

// autoengine (HOTX.md): static hot-expert GPU pin for MoE layers whose experts stay in host memory (--n-cpu-moe).
// The ranked experts of each such layer are copied once into a device tensor; build_moe_ffn then computes the routed
// experts in two MUL_MAT_ID passes, the hot ones on the device copy and the cold ones on the host tensor, each reading
// the other's experts as id -1 (a zero row). Off unless AE_HOT_EXPERTS names a ranking file.

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

struct llama_model;

// the model file range of each expert tensor, recorded at load while AE_HOT_EXPERTS is set: the pin copies the
// experts from the file when the host tensor's layout is not the file's (a repacked CPU buffer)
struct llama_hot_experts_source {
    std::vector<int> fds; // duplicated descriptors of the model files, closed by the destructor
    std::unordered_map<const ggml_tensor *, std::pair<int, size_t>> where; // expert tensor -> (fds index, data offset)

    llama_hot_experts_source() = default;
    llama_hot_experts_source(const llama_hot_experts_source &) = delete;
    llama_hot_experts_source & operator=(const llama_hot_experts_source &) = delete;
    ~llama_hot_experts_source();
};

class llama_hot_experts {
public:
    struct layer {
        int32_t n_hot = 0;
        ggml_tensor * hot_map  = nullptr; // I32 [1, n_expert] on the device: the slot of a hot expert, -1 for a cold one
        ggml_tensor * cold_map = nullptr; // I32 [1, n_expert] in host memory: e for a cold expert e, -1 for a hot one

        // expert tiers (research/EXPERT-TIERS.md, AE_EXPERT_TIERS=1): tier 0 on the main GPU, tier 1 on the second,
        // the rest on the host; the slots of a tier are re-filled by heat while decoding, the maps follow
        int32_t       n_tier_slots[2] = { 0, 0 };
        ggml_tensor * tier_map[2]     = { nullptr, nullptr }; // I32 [1, n_expert] on the tier device: slot, or -1
        void        * tier_op         = nullptr; // userdata of llama_xtier_cold_op (the host map and the heat)
    };

    // the hot experts of layer il, nullptr if the layer has none
    const layer * get_layer(int32_t il) const;

    // the device copy of the hot experts of host expert tensor w, nullptr if w has none
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // the slots of tier t (0 = main GPU, 1 = second GPU) of host expert tensor w, nullptr if none
    ggml_tensor * get_tier_experts(const ggml_tensor * w, int t) const;

    // expert tiers mode (AE_EXPERT_TIERS=1)
    bool tiers() const;

    // once per batch of the default context, before its graph is built: lands finished uploads (maps flip), counts
    // the tokens and every AE_EXPERT_RERANK_TOKENS tokens re-ranks the experts by decayed heat and queues the moves
    // (uploaded by a worker thread into free slots, so decode never waits for them). No-op outside tiers mode.
    void tiers_step(int64_t n_tokens, ggml_backend_sched_t sched);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    int32_t n_layers() const { return n_layers_hot; }

    struct impl;
    std::unique_ptr<impl> pimpl;
    int32_t n_layers_hot = 0;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> experts;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> tier_experts[2];

    llama_hot_experts();
    ~llama_hot_experts();
};

// AE_HOT_EXPERTS names a ranking file, or AE_EXPERT_TIERS=1 (the ranking is then optional: it seeds the heat)
bool llama_hot_experts_enabled();

// the graph op of a tiered layer (ggml_map_custom1 on the CPU): the cold pass ids from the host map, and the heat count
void llama_xtier_cold_op(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata);

// creates model.hot_experts from AE_HOT_EXPERTS once per model (the first default context does it, after its
// worst-case graphs are reserved, so the budget sees the dense weights, the KV cache and the compute buffers).
// backends: the context's backends; used: the bytes the context holds per buffer type (model, KV, compute).
// Returns true if this call pinned experts: the caller must reserve its graphs again.
// Errors in the ranking or the environment are logged and leave the pin off; they never fail the context.
bool llama_hot_experts_init(
        const llama_model & model,
        const std::vector<ggml_backend_t> & backends,
        const std::map<ggml_backend_buffer_type_t, size_t> & used);
