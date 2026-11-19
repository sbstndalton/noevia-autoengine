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

// ---------------------------------------------------------------------------------------------------------------------
// autoengine (research/EXPERT-TIERS.md): tiered hot/cold expert placement, the model-free part.
// Tier 0 = the main GPU (the hottest experts of a layer), tier 1 = the second GPU (the next hottest), host = the rest
// (computed by the CPU in parallel with the device passes; the passes read each other's experts as id -1 and are summed).

// where the experts of one layer live and what is in flight
struct llama_xtier_layer_state {
    int32_t n_expert = 0;
    int32_t cap[2]   = { 0, 0 };   // resident experts a tier may hold (its slots less the spare slots)
    std::vector<int8_t> tier;      // [n_expert] -1 = host, 0 / 1 = resident in that tier
    std::vector<int8_t> pending;   // [n_expert] 0 = none, 1 = upload in flight, 2 = chosen as a victim of one
    int32_t n_resident[2] = { 0, 0 };
    int32_t n_pending[2]  = { 0, 0 }; // uploads in flight into the tier
    int32_t n_victim[2]   = { 0, 0 }; // residents of the tier that leave when an upload lands
    int32_t free_slots[2] = { 0, 0 }; // physical slots of the tier holding nothing (the caller keeps a list of them)

    void init(int32_t n_expert, int32_t cap0, int32_t cap1, int32_t slots0, int32_t slots1);
};

// one planned move: upload expert into tier `to`; when it lands, victim (if >= 0, resident in `to`) goes to the host
struct llama_xtier_move {
    int32_t expert;
    int8_t  to;
    int32_t victim;
};

// re-rank one layer by heat (higher = hotter; ties by expert index): tier 0 should hold the hottest cap[0] experts
// with heat > 0, tier 1 the next cap[1]. Fills (a free capacity slot, no victim) are planned first, up to max_fill;
// swaps only when the candidate's heat > (1 + hyst) * the victim's heat (the coldest resident not wanted in the
// tier), up to max_swap. Experts with a pending flag are skipped. Marks the planned moves in st.pending / n_pending.
std::vector<llama_xtier_move> llama_xtier_rerank(
        const float * heat, llama_xtier_layer_state & st, int32_t max_fill, int32_t max_swap, float hyst);

// applies a landed move to the state (the tier and resident counts, clears its pending flags)
// returns the tier the expert left (-1 = host) so the caller can free its old slot there
int8_t llama_xtier_apply(llama_xtier_layer_state & st, const llama_xtier_move & m);

// undoes a planned move that will not land (upload failed): pending flags, counts and its slot are returned
void llama_xtier_cancel(llama_xtier_layer_state & st, const llama_xtier_move & m);

// the cold pass ids and the heat count, the body of the graph's CPU custom op:
// out[i] = cold_map[ids[i]] (the expert if host-resident, -1 if on a device); heat[ids[i]] += 1;
// routes[0..2] += routes served by tier 0, tier 1, host (tier_of may be null: no route counts)
void llama_xtier_cold_ids(const int32_t * ids, int32_t * out, int64_t n, const int32_t * cold_map, int32_t n_expert,
        float * heat, const int8_t * tier_of, uint64_t * routes);

// AE_EXPERT_MAIN_GPU: "0", "1", ... a fixed GPU, or "auto": with host-to-device bandwidths (GB/s, one per GPU, from
// the probe) the main tier (the stable hottest set) goes to the slowest link and the fast link takes the refill
// traffic of the second tier; without bandwidths, the GPU with the largest budget is main.
// Returns the main GPU index; *why gets a short reason. Throws std::runtime_error on a bad value.
int32_t llama_xtier_pick_main(const std::string & mode, const std::vector<double> & gbs,
        const std::vector<size_t> & budgets, std::string * why);

// parses "a,b,..." of non-negative numbers (empty = none)
std::vector<double> llama_xtier_parse_list(const std::string & spec);
