#pragma once

// autoengine (HOTX.md): static hot-expert GPU pin, the model-free part: the ranked hot.tsv and the budget plan.
// No ggml or llama dependencies, so tests/test-hot-experts.cpp links it directly.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// one line of the ranked hot.tsv: "layer expert [count [share]]", in rank order (the best first)
struct llama_hot_rank_entry {
    int32_t layer;
    int32_t expert;
    double  count; // routes of the expert in the trace, 0 if the file has no count column
};

// parses the ranking text; blank lines and lines starting with '#' are skipped
// throws std::runtime_error naming the line on a malformed line
std::vector<llama_hot_rank_entry> llama_hot_experts_parse(const std::string & text);

// what the plan needs to know about one layer
struct llama_hot_plan_layer {
    bool    eligible     = false; // all expert tensors of the layer are CPU-resident and can be pinned
    int32_t n_expert     = 0;
    int32_t device       = -1;    // index into the budgets, -1 = not pinned
    size_t  expert_bytes = 0;     // device bytes of one expert over all expert tensors of the layer
    size_t  overhead     = 0;     // device bytes paid once when the layer gets its first hot expert
};

struct llama_hot_plan {
    std::vector<std::vector<int32_t>> hot; // [n_layer] hot experts in rank order, the slot of an expert is its index
    std::vector<size_t> used;              // [n_device] device bytes of the plan
    size_t n_invalid    = 0; // entries with a layer/expert out of range or repeated
    size_t n_ineligible = 0; // entries of a layer that cannot be pinned
    size_t n_over_k     = 0; // entries past the per-layer cap
    size_t n_over_budget = 0; // entries that did not fit the device budget
    size_t n_dropped_min_k = 0; // experts of layers dropped for having fewer than k_min
};

// greedy in rank order: an entry is taken if its layer is eligible, has fewer than k_max (0 = no cap) hot experts,
// and its bytes (+ the layer overhead for its first expert) fit the remaining budget of the layer's device.
// Afterwards, layers with fewer than k_min hot experts are dropped (their bytes are returned to the budget).
llama_hot_plan llama_hot_experts_plan(
        const std::vector<llama_hot_rank_entry> & ranking,
        const std::vector<llama_hot_plan_layer> & layers,
        const std::vector<size_t>               & budgets,
        int32_t k_max,
        int32_t k_min);

// parses a per-layer device map "a-b:d,c:d" (inclusive layer ranges) over a default device for the other layers
// throws std::runtime_error on a malformed spec or a device out of [0, n_device)
std::vector<int32_t> llama_hot_experts_parse_device_map(const std::string & spec, int32_t n_layer, int32_t def, int32_t n_device);
