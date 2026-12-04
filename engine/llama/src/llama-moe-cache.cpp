#include "llama-moe-cache.h"

#include "llama-ext.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <sstream>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    std::vector<uint8_t> pinned;  // [n_slots] 1 if resident-pinned (never evicted)
    int32_t n_filled = 0;         // slots that hold an expert
    int32_t n_pinned = 0;         // slots pinned at warm-seed

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    bool is_cached(int32_t s) const {
        return s >= 0 && s < n_slots;
    }

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots, bool use_neg_slot = false) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = use_neg_slot ? -1 : n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        pinned.assign(n_slots, 0);
        n_filled = 0;
        n_pinned = 0;
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // warm-seed one expert into the next empty slot, optionally pinning it resident
    bool seed_slot(int32_t il, int32_t e, float init_crf, bool pin, int32_t & out_slot) {
        if (il < 0 || il >= (int32_t) slot_map.size() || slot_map[il] == nullptr) {
            return false;
        }
        if (e < 0 || e >= n_expert || is_cached(slot_map[il][e]) || n_filled >= n_slots) {
            return false;
        }
        const int32_t s = head[0];
        if (s < 0 || key_of[s] >= 0) {
            return false;
        }
        const int32_t key = make_key(il, e);
        key_of[s]       = key;
        slot_map[il][e] = s;
        crf[key]        = std::max(1.0f, init_crf);
        last_use[key]   = 0;
        n_filled++;
        if (pin) {
            pinned[s] = 1;
            n_pinned++;
        }
        move(s, class_of(key));
        out_slot = s;
        return true;
    }

    void clear_pins() {
        std::fill(pinned.begin(), pinned.end(), 0);
        n_pinned = 0;
    }

    // replace slot s with (new_il, new_e), evicting whatever was in s
    void replace_slot(int32_t s, int32_t new_il, int32_t new_e, float new_crf, bool pin) {
        GGML_ASSERT(s >= 0 && s < n_slots);
        if (key_of[s] >= 0) {
            const int32_t old_key = key_of[s];
            slot_map[key_layer(old_key)][key_expert(old_key)] = empty;
        } else {
            n_filled++;
        }
        if (pinned[s]) {
            pinned[s] = 0;
            n_pinned--;
        }
        const int32_t new_key = make_key(new_il, new_e);
        key_of[s]               = new_key;
        slot_map[new_il][new_e] = s;
        crf[new_key]            = std::max(1.0f, new_crf);
        last_use[new_key]       = clock[new_il];
        if (pin) {
            pinned[s] = 1;
            n_pinned++;
        }
        move(s, class_of(new_key));
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!pinned[s] && !is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    // tick (Unsloth #421): advance the clock of layer il, false for the later visits of a looped layer in the same ubatch
    bool plan(int32_t il, bool tick, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, bool use_neg_slot,
            int32_t adapt_swaps, float adapt_gain, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (is_cached(slots[e])) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            // Periodic adaptive promotion (XeMaya-style): even when cpu_share==1.0, promote up to adapt_swaps
            // hot misses whose CRF beats the coldest unpinned victim by adapt_gain.
            if (adapt_swaps > 0 && n_pinned < n_slots) {
                const int32_t v = victim(il);
                if (v >= 0 && key_of[v] >= 0) {
                    const int32_t vk = key_of[v];
                    const float v_crf = decayed_crf(key_layer(vk), vk);
                    int32_t promoted = 0;
                    while (n_c > 0 && promoted < adapt_swaps) {
                        const int32_t hot_e = misses[n_c - 1];
                        if (crf[make_key(il, hot_e)] >= adapt_gain * v_crf) {
                            n_c--;
                            promoted++;
                        } else {
                            break;
                        }
                    }
                }
            }
            if (use_neg_slot) {
                for (size_t i = 0; i < n_c; ++i) {
                    const int32_t e = misses[i];
                    slots[e] = -1;
                    cpu.push_back({ e, -1 });
                }
                misses.erase(misses.begin(), misses.begin() + n_c);
            } else {
                GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
                token_zero.assign(n_tokens, 0);
                size_t n_keep = n_c;
                for (size_t i = 0; i < n_keep; ) {
                    const int32_t e = misses[i];
                    uint64_t used = 0;
                    for (int64_t it = 0; it < n_tokens; ++it) {
                        for (int32_t k = 0; k < n_used; ++k) {
                            if (ids[it*n_used + k] == e) {
                                used |= token_zero[it];
                            }
                        }
                    }
                    int32_t z = 0;
                    while (z < 64 && (used >> z & 1)) {
                        z++;
                    }
                    if (z >= n_zero) {
                        std::swap(misses[i], misses[--n_keep]);
                        continue;
                    }
                    for (int64_t it = 0; it < n_tokens; ++it) {
                        for (int32_t k = 0; k < n_used; ++k) {
                            if (ids[it*n_used + k] == e) {
                                token_zero[it] |= 1ull << z;
                            }
                        }
                    }
                    slots[e] = n_slots + z;
                    cpu.push_back({ e, n_slots + z });
                    i++;
                }
                misses.erase(misses.begin(), misses.begin() + n_keep);
            }
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        if (tick) {
            clock[il] += n_tokens;
        }
        return true;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// Unsloth #421: the weight whose data t reads: t itself, or the weight it views whole (a later visit of a looped layer can hold such a view)
static const ggml_tensor * llama_moe_cache_weight_of(const ggml_tensor * t) {
    while (t->view_src != nullptr && t->view_offs == 0 && t->view_src->type == t->type &&
            ggml_are_same_shape(t, t->view_src) && ggml_are_same_stride(t, t->view_src)) {
        t = t->view_src;
    }
    return t;
}

// Unsloth #421: the layers that read the same expert weights (looped layers) share one cache entry per expert.
// Default OFF on this fork (upstream pin default ON): UNSLOTH_MOE_CACHE_DEDUPE=1 enables it, LLAMA_MOE_CACHE_DEDUPE=0 forces it off.
static bool llama_moe_cache_dedupe() {
    const char * u = getenv("UNSLOTH_MOE_CACHE_DEDUPE");
    if (u == nullptr || *u == '\0' || strcmp(u, "0") == 0) {
        return false;
    }
    const char * env = getenv("LLAMA_MOE_CACHE_DEDUPE");
    return env == nullptr || strcmp(env, "0") != 0;
}

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches, the experts shared by several layers counted once
        bool   shared     = false; // some of its layers read the experts of another layer (Unsloth #421)
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_owners = 0;             // layers with their own experts, the others read the experts of an earlier layer
        int32_t n_slots = 0;
        moe_cache_lru lru;
        bool prompt_dirty = false;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        int32_t owner = -1;                 // the layer whose cache entry it reads: itself, or the first layer with the same experts
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int64_t  adapt_step = 0;
        std::vector<uint32_t> prompt_counts;
        uint64_t prompt_tokens = 0;
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
        size_t lookups      = 0; // (layer, ubatch) lookups
        size_t miss_lookups = 0; // lookups with at least one miss (upload or CPU)
        size_t cpu_lookups  = 0; // lookups with at least one expert computed on the CPU
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches
    size_t live_log_calls = 0;
    size_t live_log_every = 0;

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group
    bool     use_neg_slot = false;
    bool     has_cpu_maps = false;
    int32_t  adapt_every  = 0;
    int32_t  adapt_swaps  = 2;
    bool     prompt_warm  = false;
    int32_t  prompt_warm_min_tokens = 256;
    float    prompt_warm_frac = 1.0f;
    bool     prompt_warm_unpin = true;
    float    adapt_gain   = 1.5f;

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // Basalt-style resident warm-seeding, host prefetch, and periodic telemetry
    bool   prefetch_enabled = false;
    int32_t telemetry_layer = -1;
    size_t  telemetry_calls = 0;
    size_t  total_seeded    = 0;
    size_t  total_pinned    = 0;
    std::vector<std::vector<int32_t>> prefetch_candidates; // [n_layer] top uncached hot experts

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, const std::string & dev_mib_override_arg, const std::string & seed_path_arg) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        const bool dedupe = llama_moe_cache_dedupe();

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            // a layer that reads the same expert weights as an earlier layer of the group (a looped layer) shares its slots:
            // one cache entry and one upload per expert, its experts are counted once in the host bytes and the budget split
            int32_t owner = (int32_t) il;
            for (size_t j = 0; dedupe && j < it->layers.size() && owner == (int32_t) il; ++j) {
                const int32_t jl = it->layers[j];
                if (layers[jl].owner != jl) {
                    continue;
                }
                const auto ref = llama_moe_cache_layer_experts(model.layers[jl]);
                bool same = ref.size() == experts.size();
                for (size_t ip = 0; ip < experts.size() && same; ++ip) {
                    same = llama_moe_cache_weight_of(experts[ip]) == llama_moe_cache_weight_of(ref[ip]);
                }
                if (same) {
                    owner = jl;
                }
            }
            layers[il].owner = owner;
            it->layers.push_back(il);
            if (owner == (int32_t) il) {
                it->n_owners++;
                it->n_scalar += n_scalar;
                for (size_t ip = 0; ip < experts.size(); ++ip) {
                    const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                    it->host_bytes         += bytes;
                    devices[id].host_bytes += bytes;
                }
            } else {
                devices[id].shared = true;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        if (const char * ns = getenv("LLAMA_MOE_CACHE_NEG_SLOT"); ns != nullptr && std::atoi(ns) != 0) {
            use_neg_slot = true;
        }
        if (const char * ae = getenv("LLAMA_MOE_CACHE_ADAPT_EVERY"); ae != nullptr && *ae != '\0') {
            adapt_every = std::max(0, std::atoi(ae));
        }
        if (const char * as = getenv("LLAMA_MOE_CACHE_ADAPT_SWAPS"); as != nullptr && *as != '\0') {
            adapt_swaps = std::max(0, std::atoi(as));
        }
        if (const char * ag = getenv("LLAMA_MOE_CACHE_ADAPT_GAIN"); ag != nullptr && *ag != '\0') {
            adapt_gain = std::max(1.0f, (float) std::atof(ag));
        }
        if (const char * v = getenv("LLAMA_MOE_CACHE_LOG_EVERY")) {
            live_log_every = (size_t) std::max(0, std::atoi(v));
        }
        if (const char * pw = getenv("LLAMA_MOE_CACHE_PROMPT_WARM"); pw != nullptr && std::atoi(pw) != 0) {
            prompt_warm = true;
        }
        if (const char * pm = getenv("LLAMA_MOE_CACHE_PROMPT_WARM_MIN_TOKENS"); pm != nullptr && *pm != '\0') {
            prompt_warm_min_tokens = std::max(1, std::atoi(pm));
        }
        if (const char * pf = getenv("LLAMA_MOE_CACHE_PROMPT_WARM_FRAC"); pf != nullptr && *pf != '\0') {
            const float x = (float) std::atof(pf);
            if (x > 0.0f && x <= 1.0f) {
                prompt_warm_frac = x;
            }
        }
        if (const char * pu = getenv("LLAMA_MOE_CACHE_PROMPT_WARM_UNPIN"); pu != nullptr && *pu != '\0') {
            prompt_warm_unpin = (std::atoi(pu) != 0);
        }
        if (use_neg_slot) {
            for (const group & g : groups) {
                for (const auto & rows : g.scale_rows) {
                    if (rows[LLAMA_MOE_CACHE_SCALE_WEIGHT] > 0 || rows[LLAMA_MOE_CACHE_SCALE_INPUT] > 0) {
                        use_neg_slot = false;
                    }
                }
            }
            if (!use_neg_slot) {
                LLAMA_LOG_WARN("llama_moe_cache: LLAMA_MOE_CACHE_NEG_SLOT ignored: the cached experts have per-expert scales\n");
            }
        }
        has_cpu_maps = cpu_share > 0.0f;
        n_zero = (has_cpu_maps && !use_neg_slot) ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        std::vector<int64_t> dev_mib_override(devices.size(), -1);
        const char * dm = !dev_mib_override_arg.empty() ? dev_mib_override_arg.c_str() : getenv("LLAMA_MOE_CACHE_DEV_MIB");
        if (dm != nullptr && *dm != '\0') {
            std::stringstream ss(dm);
            std::string tok;
            size_t idx = 0;
            while (std::getline(ss, tok, ',') && idx < devices.size()) {
                dev_mib_override[idx++] = std::max<int64_t>(0, std::atoll(tok.c_str()));
            }
            LLAMA_LOG_INFO("llama_moe_cache: per-device MiB override [%s]\n", dm);
        }
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  dev_budget = dev_mib_override[g.id] >= 0
                ? (size_t) dev_mib_override[g.id] * 1024ULL * 1024ULL
                : (size_t) ((double) size*d.split/split_sum);
            const size_t  budget    = (size_t) ((double) dev_budget*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.n_owners*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots, use_neg_slot);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_host  += g.layers.size()*(has_cpu_maps ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    if (l.owner != il) {
                        // Unsloth #421: the experts of the owner, which comes first in g.layers, and the host scale rows a fill uploads
                        bindings[l.experts[ip]] = bindings.at(layers[l.owner].experts[ip]);
                        l.scales[ip] = layers[l.owner].scales[ip];
                        continue;
                    }
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (has_cpu_maps) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        if (layers[il].owner == il) {
                            g.lru.slot_map[il] = slots; // the layers that share the slots of il upload this map
                        }
                        if (telemetry_layer < 0) {
                            telemetry_layer = il;
                        }
                    }
                }
            }
            if (const char * pf = getenv("LLAMA_MOE_CACHE_PREFETCH"); pf != nullptr && std::atoi(pf) != 0) {
                prefetch_enabled = true;
            }
            prefetch_candidates.resize(layers.size());
            if (const char * seed_path = (!seed_path_arg.empty() ? seed_path_arg.c_str() : getenv("LLAMA_MOE_CACHE_SEED")); seed_path != nullptr && *seed_path != '\0') {
                const auto t_seed0 = std::chrono::steady_clock::now();
                double pin_frac = 0.0;
                if (const char * pf = getenv("LLAMA_MOE_CACHE_PIN_FRAC"); pf != nullptr && *pf != '\0') {
                    pin_frac = std::clamp(std::atof(pf), 0.0, 0.9);
                }
                struct seed_cand { int32_t il; int32_t expert; float init_crf; bool want_pin; };
                struct seed_item { int32_t il; int32_t expert; int32_t slot; };
                std::vector<std::vector<seed_cand>> group_cands(groups.size());
                std::vector<std::vector<uint8_t>>   layer_picked(layers.size());
                std::vector<std::vector<seed_item>> group_seeds(groups.size());
                std::vector<int32_t> group_pin_cap(groups.size(), 0);
                std::vector<int32_t> group_pinned(groups.size(), 0);
                for (size_t ig = 0; ig < groups.size(); ++ig) {
                    const int32_t dyn_reserve = std::max<int32_t>(n_expert_used * 8, 64);
                    const int32_t max_pin = std::max<int32_t>(0, groups[ig].n_slots - dyn_reserve);
                    group_pin_cap[ig] = std::min<int32_t>(max_pin, (int32_t) std::lround(groups[ig].n_slots * pin_frac));
                }
                const bool sort_seed = (getenv("LLAMA_MOE_CACHE_SORT_SEED") == nullptr || std::atoi(getenv("LLAMA_MOE_CACHE_SORT_SEED")) != 0);
                std::ifstream in(seed_path);
                if (!in) {
                    LLAMA_LOG_WARN("llama_moe_cache: could not open seed file %s\n", seed_path);
                } else {
                    std::string line;
                    while (std::getline(in, line)) {
                        if (line.empty() || line[0] == '#') {
                            continue;
                        }
                        int32_t il = -1, ex = -1;
                        long long cnt = 0;
                        double prob = 0.0;
                        std::istringstream ls(line);
                        if (!(ls >> il >> ex)) {
                            continue;
                        }
                        ls >> cnt >> prob;
                        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
                            continue;
                        }
                        const int32_t ig = layers[il].ig;
                        group & g = groups[ig];
                        if (ex < 0 || ex >= g.lru.n_expert) {
                            continue;
                        }
                        if (layer_picked[il].empty()) {
                            layer_picked[il].assign(g.lru.n_expert, 0);
                        }
                        if (layer_picked[il][ex]) {
                            continue;
                        }
                        if ((int32_t) group_cands[ig].size() < g.n_slots) {
                            layer_picked[il][ex] = 1;
                            const bool want_pin = group_pinned[ig] < group_pin_cap[ig];
                            const float init_crf = 1.0f + (float) std::clamp(prob * 64.0, 0.0, 64.0);
                            group_cands[ig].push_back({ il, ex, init_crf, want_pin });
                            if (want_pin) {
                                group_pinned[ig]++;
                            }
                        } else if (prefetch_enabled && prefetch_candidates[il].size() < 16) {
                            prefetch_candidates[il].push_back(ex);
                        }
                    }
                    size_t seed_bytes = 0;
                    for (size_t ig = 0; ig < groups.size(); ++ig) {
                        if (group_cands[ig].empty()) {
                            continue;
                        }
                        if (sort_seed) {
                            std::sort(group_cands[ig].begin(), group_cands[ig].end(), [](const seed_cand & a, const seed_cand & b) {
                                return a.il != b.il ? a.il < b.il : a.expert < b.expert;
                            });
                        }
                        group & g = groups[ig];
                        device & d = devices[g.id];
                        for (const auto & c : group_cands[ig]) {
                            int32_t slot = -1;
                            if (g.lru.seed_slot(c.il, c.expert, c.init_crf, c.want_pin, slot)) {
                                group_seeds[ig].push_back({ c.il, c.expert, slot });
                            }
                        }
                        // Coalesce consecutive (il, expert, slot) uploads into one async transfer
                        const auto & items = group_seeds[ig];
                        for (size_t i = 0; i < items.size(); ) {
                            size_t n = 1;
                            while (i + n < items.size() &&
                                   items[i + n].il == items[i].il &&
                                   items[i + n].expert == items[i].expert + (int32_t) n &&
                                   items[i + n].slot == items[i].slot + (int32_t) n) {
                                n++;
                            }
                            const layer & l = layers[items[i].il];
                            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                                const ggml_tensor * w = l.experts[ip];
                                ggml_tensor * bank = g.banks[ip];
                                const size_t esz = w->nb[2];
                                const uint8_t * hptr = (const uint8_t *) w->data + (size_t) items[i].expert * esz;
                                ggml_backend_tensor_set_async(d.backend, bank, hptr, (size_t) items[i].slot * esz, n * esz);
                                seed_bytes += n * esz;
                                seed_bytes += upload_scales(d.backend, g, l, ip, items[i].expert, items[i].slot, n);
                            }
                            i += n;
                        }
                        total_seeded += group_seeds[ig].size();
                        total_pinned += (size_t) group_pinned[ig];
                    }
                    for (device & d : devices) {
                        if (d.buf) {
                            ggml_backend_synchronize(d.backend);
                        }
                    }
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_seed0).count();
                    LLAMA_LOG_INFO("llama_moe_cache: [moe-cache-opt] neg_slot=%d sort_seed=%d adapt_every=%d adapt_swaps=%d adapt_gain=%.2f\n",
                                   use_neg_slot ? 1 : 0, sort_seed ? 1 : 0, adapt_every, adapt_swaps, adapt_gain);
        if (prompt_warm) {
            LLAMA_LOG_INFO("llama_moe_cache: [prompt-warm-cfg] enabled=1 min_tokens=%d frac=%.2f unpin=%d\n",
                prompt_warm_min_tokens, prompt_warm_frac, prompt_warm_unpin ? 1 : 0);
        }
                    LLAMA_LOG_INFO("llama_moe_cache: seeded %zu experts (%zu pinned, pin_frac=%.2f, prefetch=%d) across %zu groups (%.2f MiB) in %.1f ms\n",
                                   total_seeded, total_pinned, pin_frac, prefetch_enabled ? 1 : 0, groups.size(), seed_bytes / 1024.0 / 1024.0, ms);
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            size_t n_visits = 0;
            size_t n_owners = 0;
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2d layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.n_owners, ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.n_owners*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                    n_visits += g.layers.size();
                    n_owners += g.n_owners;
                }
            }
            if (d.shared) {
                LLAMA_LOG_INFO("%s: %zu layers read the experts of %zu layers, one cache entry per expert (UNSLOTH_MOE_CACHE_DEDUPE)\n",
                    __func__, n_visits, n_owners);
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", or "MCT2" if some layers share the experts of another layer, then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32; MCT2: u32 layer and u32 owner, the layer whose slots it shares),
    //            f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        const bool shared = std::any_of(devices.begin(), devices.end(), [](const device & d) { return d.shared; });
        fwrite(shared ? "MCT2" : "MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
                if (shared) {
                    u32(layers[il].owner);
                }
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || !g.lru.is_cached(slots[e])) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && g.lru.is_cached(slots[e + n]) && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];

        // Unsloth #268: a short run is uploaded with its neighbors: many small device copies can be slower than the bytes they save
        // (UNSLOTH_MOE_CACHE_MIN_COPY_MIB, default 0 = off on this fork; the pin uses 4 MiB)
        static const size_t min_copy_bytes = [] {
            const char * v = getenv("UNSLOTH_MOE_CACHE_MIN_COPY_MIB");
            return v != nullptr ? (size_t) std::max(0, atoi(v))*1024*1024 : (size_t) 0;
        }();
        if (min_copy_bytes > 0 && (size_t) n*w->nb[2] < min_copy_bytes) {
            return -n;
        }

        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    // the weight/input scale rows of n experts from expert e of bank ip, to the slots from slot (as the fill in copy() does)
    // returns the bytes uploaded
    size_t upload_scales(ggml_backend_t backend, const group & g, const layer & l, size_t ip, int64_t e, int64_t slot, size_t n) const {
        size_t bytes = 0;
        for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
            if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                const int64_t rows = g.scale_rows[ip][k];
                const size_t scale_size = rows*sizeof(float);
                ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + e*rows, slot*scale_size, n*scale_size);
                bytes += n*scale_size;
            }
        }
        return bytes;
    }

    void record_prompt_routes(const ggml_tensor * w, const int32_t * ids_data, const ggml_tensor * ids_t) {
        if (!prompt_warm || ids_data == nullptr || ids_t == nullptr) {
            return;
        }
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return;
        }
        const int32_t il = layers[it->second.il].owner >= 0 ? layers[it->second.il].owner : it->second.il;
        layer & l = layers[il];
        if (l.ig < 0) {
            return;
        }
        group & g = groups[l.ig];
        const int32_t n_exp = g.lru.n_expert;
        if ((int32_t) l.prompt_counts.size() != n_exp) {
            l.prompt_counts.assign(n_exp, 0);
        }
        const size_t s0 = ids_t->nb[0] / sizeof(int32_t);
        const size_t s1 = ids_t->nb[1] / sizeof(int32_t);
        for (int64_t i1 = 0; i1 < ids_t->ne[1]; ++i1) {
            for (int64_t i0 = 0; i0 < ids_t->ne[0]; ++i0) {
                const int32_t e = ids_data[i1 * s1 + i0 * s0];
                if (e >= 0 && e < n_exp) {
                    l.prompt_counts[e]++;
                }
            }
        }
        l.prompt_tokens += (uint64_t) ids_t->ne[1];
        g.prompt_dirty = true;
    }

    void warm_group_from_prompt(ggml_backend_t backend, size_t ig) {
        group & g = groups[ig];
        g.prompt_dirty = false;
        uint64_t max_tok = 0;
        for (int32_t il : g.layers) {
            max_tok = std::max(max_tok, layers[il].prompt_tokens);
        }
        if (max_tok < (uint64_t) prompt_warm_min_tokens || g.n_slots <= 0) {
            for (int32_t il : g.layers) {
                std::fill(layers[il].prompt_counts.begin(), layers[il].prompt_counts.end(), 0);
                layers[il].prompt_tokens = 0;
            }
            return;
        }

        const int64_t t0 = ggml_time_us();
        const int32_t n_exp = g.lru.n_expert;
        struct cand { uint32_t cnt; int32_t il; int32_t e; };
        std::vector<cand> cands;
        cands.reserve(g.layers.size() * (size_t) n_exp);
        uint32_t max_cnt = 1;
        for (int32_t il : g.layers) {
            const auto & pc = layers[il].prompt_counts;
            if ((int32_t) pc.size() != n_exp) {
                continue;
            }
            for (int32_t e = 0; e < n_exp; ++e) {
                if (pc[e] > 0) {
                    cands.push_back({ pc[e], il, e });
                    if (pc[e] > max_cnt) {
                        max_cnt = pc[e];
                    }
                }
            }
        }
        if (cands.empty()) {
            for (int32_t il : g.layers) {
                layers[il].prompt_tokens = 0;
            }
            return;
        }

        std::sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) {
            if (a.cnt != b.cnt) return a.cnt > b.cnt;
            if (a.il != b.il) return a.il < b.il;
            return a.e < b.e;
        });

        const size_t k_top = std::min(cands.size(), (size_t) g.n_slots);
        std::vector<uint8_t> desired(layers.size() * (size_t) n_exp, 0);
        for (size_t i = 0; i < k_top; ++i) {
            desired[(size_t) cands[i].il * (size_t) n_exp + (size_t) cands[i].e] = 1;
        }

        for (int32_t il : g.layers) {
            const auto & pc = layers[il].prompt_counts;
            for (int32_t e = 0; e < n_exp; ++e) {
                const int32_t key = g.lru.make_key(il, e);
                const uint32_t c = ((int32_t) pc.size() == n_exp) ? pc[e] : 0;
                g.lru.crf[key] = c > 0 ? (1.0f + 127.0f * ((float) c / (float) max_cnt)) : 0.5f;
                g.lru.last_use[key] = g.lru.clock[il];
            }
        }

        if (prompt_warm_unpin) {
            g.lru.clear_pins();
        }

        struct vic { uint32_t cnt; int32_t slot; };
        std::vector<vic> victims;
        victims.reserve((size_t) g.n_slots);
        for (int32_t s = 0; s < g.n_slots; ++s) {
            if (g.lru.pinned[s]) {
                continue;
            }
            const int32_t key = g.lru.key_of[s];
            if (key < 0) {
                victims.push_back({ 0, s });
                continue;
            }
            const int32_t vil = g.lru.key_layer(key);
            const int32_t ve  = g.lru.key_expert(key);
            if (!desired[(size_t) vil * (size_t) n_exp + (size_t) ve]) {
                const auto & pc = layers[vil].prompt_counts;
                const uint32_t vc = ((int32_t) pc.size() == n_exp) ? pc[ve] : 0;
                victims.push_back({ vc + 1, s });
            }
        }
        std::sort(victims.begin(), victims.end(), [](const vic & a, const vic & b) {
            if (a.cnt != b.cnt) return a.cnt < b.cnt;
            return a.slot < b.slot;
        });

        std::vector<cand> missing;
        missing.reserve(k_top);
        size_t already = 0;
        for (size_t i = 0; i < k_top; ++i) {
            const int32_t slot = g.lru.slot_map[cands[i].il][cands[i].e];
            if (g.lru.is_cached(slot)) {
                already++;
            } else {
                missing.push_back(cands[i]);
            }
        }

        const size_t cap_swaps = (size_t) std::max(0.0f, std::floor((float) g.n_slots * prompt_warm_frac + 0.5f));
        const size_t n_swap = std::min({ missing.size(), victims.size(), cap_swaps });

        struct up_item { int32_t il; int32_t e; int32_t slot; };
        std::vector<up_item> uploads;
        uploads.reserve(n_swap);
        for (size_t i = 0; i < n_swap; ++i) {
            const float init_crf = 1.0f + 127.0f * ((float) missing[i].cnt / (float) max_cnt);
            g.lru.replace_slot(victims[i].slot, missing[i].il, missing[i].e, init_crf, false);
            uploads.push_back({ missing[i].il, missing[i].e, victims[i].slot });
        }

        std::sort(uploads.begin(), uploads.end(), [](const up_item & a, const up_item & b) {
            if (a.il != b.il) return a.il < b.il;
            return a.e < b.e;
        });

        size_t bytes = 0;
        for (size_t i = 0; i < uploads.size(); ) {
            const int32_t il = uploads[i].il;
            size_t j = i + 1;
            while (j < uploads.size() && uploads[j].il == il) {
                j++;
            }
            const layer & l = layers[il];
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                ggml_tensor * bank = g.banks[ip];
                const size_t esz = w->nb[2];
                for (size_t k = i; k < j; ) {
                    size_t run = 1;
                    while (k + run < j && uploads[k + run].e == uploads[k].e + (int32_t) run && uploads[k + run].slot == uploads[k].slot + (int32_t) run) {
                        run++;
                    }
                    ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + (size_t) uploads[k].e * esz, (size_t) uploads[k].slot * esz, run * esz);
                    bytes += run * esz;
                    bytes += upload_scales(backend, g, l, ip, uploads[k].e, uploads[k].slot, run);
                    k += run;
                }
            }
            i = j;
        }

        for (int32_t il : g.layers) {
            std::fill(layers[il].prompt_counts.begin(), layers[il].prompt_counts.end(), 0);
            layers[il].prompt_tokens = 0;
        }

        const double ms = (ggml_time_us() - t0) / 1000.0;
        LLAMA_LOG_INFO("llama_moe_cache: [prompt-warm] group=%zu tokens=%llu swapped=%zu/%d (already=%zu, %.2f MiB) in %.1f ms\n",
            ig, (unsigned long long) max_tok, n_swap, g.n_slots, already, bytes / 1024.0 / 1024.0, ms);
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        if (prompt_warm && g.prompt_dirty) {
            warm_group_from_prompt(backend, (size_t) l.ig);
        }

        size_t n_hit = 0;
        const int32_t do_adapt = (has_cpu && g.lru.n_filled == g.lru.n_slots && adapt_every > 0 && (++l.adapt_step % adapt_every == 0)) ? adapt_swaps : 0;
        // a layer that shares the slots of its owner plans in its slot map, the owner's visit advances the clock once per ubatch
        if (!g.lru.plan(l.owner, l.owner == il, ids.data(), ids.size(), n_tokens, n_used, n_zero, use_neg_slot, do_adapt, adapt_gain, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            if (prefetch_enabled && ip + 1 < l.experts.size()) {
                const ggml_tensor * wn = l.experts[ip + 1];
                const size_t nsz = wn->nb[2];
                for (const auto & f : fills) {
                    const uint8_t * hp = (const uint8_t *) wn->data + (size_t) f.expert * nsz;
                    for (size_t off = 0; off < nsz; off += 4096) {
                        __builtin_prefetch(hp + off, 0, 1);
                    }
                }
            }
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }
        if (prefetch_enabled && il + 1 < (int32_t) layers.size() && !prefetch_candidates[il + 1].empty()) {
            const layer & ln = layers[il + 1];
            if (!ln.experts.empty()) {
                const ggml_tensor * w0 = ln.experts[0];
                const size_t esz = w0->nb[2];
                for (int32_t ex : prefetch_candidates[il + 1]) {
                    const uint8_t * hp = (const uint8_t *) w0->data + (size_t) ex * esz;
                    __builtin_prefetch(hp, 0, 1);
                    if (esz > 4096) {
                        __builtin_prefetch(hp + 4096, 0, 1);
                    }
                }
            }
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        if (live_log_every > 0 && &st == &stats_small && (++live_log_calls % live_log_every == 0)) { log_stats(); }
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;
        st.lookups      += 1;
        st.miss_lookups += (fills.size() + cpu.size()) > 0 ? 1 : 0;
        st.cpu_lookups  += cpu.size() > 0 ? 1 : 0;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.owner == il ? l.slot_map->data : g.lru.slot_map[l.owner], 0, ggml_nbytes(l.slot_map));

        if (il == telemetry_layer && ids.size() <= (size_t) 8*n_expert_used) {
            telemetry_calls++;
            if (telemetry_calls == 32 || telemetry_calls % 64 == 0) {
                log_stats();
            }
        }

        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            const size_t pcie_uploads = st.misses >= st.cpu ? (st.misses - st.cpu) : 0;
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit_rate = %.2f%%, pcie_share = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, 100.0*pcie_uploads/n, st.bytes/1024.0/1024.0);
            if (st.lookups > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: %s: miss_layers: lookups = %zu, with_miss = %zu (%.2f%%), with_cpu = %zu (%.2f%%)\n",
                    name, st.lookups, st.miss_lookups, 100.0*st.miss_lookups/st.lookups, st.cpu_lookups, 100.0*st.cpu_lookups/st.lookups);
            }
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, const std::string & dev_mib_override, const std::string & seed_path_override) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share, dev_mib_override, seed_path_override)) {
}

llama_moe_cache::~llama_moe_cache() = default;

// Unsloth #251: smallest budget that gives every group of host-resident expert layers on dev the slots for the experts of one token
static size_t llama_moe_cache_min_size_dev(const llama_model & model, ggml_backend_dev_t dev) {
    const int32_t n_expert_used = model.hparams.n_expert_used_max();
    const size_t  alignment     = ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(dev));

    // same grouping as the constructor, the budget is split by the size of the experts
    // the layers that read the same expert weights (looped layers) count them once when the cache dedupes them (Unsloth #421)
    const bool dedupe = llama_moe_cache_dedupe();
    auto weights_of = [](const std::vector<ggml_tensor *> & experts) {
        std::vector<const ggml_tensor *> res;
        for (const ggml_tensor * t : experts) {
            res.push_back(llama_moe_cache_weight_of(t));
        }
        return res;
    };
    std::vector<std::vector<ggml_tensor *>> refs;
    std::vector<size_t> group_bytes;
    std::vector<std::vector<const ggml_tensor *>> counted; // the expert weights already counted
    size_t host_bytes = 0;
    for (size_t il = 0; il < model.layers.size(); ++il) {
        auto experts = llama_moe_cache_layer_experts(model.layers[il]);
        if (experts.empty() || model.dev_layer(il) != dev ||
            !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
            continue;
        }
        auto it = std::find_if(refs.begin(), refs.end(), [&](const std::vector<ggml_tensor *> & ref) { return llama_moe_cache_same_layout(ref, experts); });
        if (it == refs.end()) {
            refs.push_back(experts);
            group_bytes.push_back(0);
            it = refs.end() - 1;
        }
        if (dedupe) {
            auto weights = weights_of(experts);
            if (std::find(counted.begin(), counted.end(), weights) != counted.end()) {
                continue;
            }
            counted.push_back(std::move(weights));
        }
        for (const ggml_tensor * t : experts) {
            group_bytes[it - refs.begin()] += ggml_nbytes(t);
            host_bytes                     += ggml_nbytes(t);
        }
    }

    size_t res = 0;
    for (size_t ig = 0; ig < refs.size(); ++ig) {
        if (group_bytes[ig] == 0) {
            continue;
        }
        size_t need = 0; // n_expert_used slots + the extra slot
        for (const ggml_tensor * t : refs[ig]) {
            need += GGML_PAD(t->nb[2]*(n_expert_used + 1), alignment);
        }
        res = std::max(res, (size_t) std::ceil((double) need*host_bytes/group_bytes[ig]) + 1);
    }
    return res;
}

size_t llama_model_moe_cache_min_size(const llama_model * model) {
    if (model->hparams.n_expert == 0 || model->hparams.n_expert_used_max() == 0 || model->devices.size() != 1 ||
            model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        return 0;
    }
    // same devices as the cache itself
    const auto dev_type = ggml_backend_dev_type(model->devices[0].dev);
    if (dev_type != GGML_BACKEND_DEVICE_TYPE_GPU && dev_type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
        return 0;
    }
    return llama_moe_cache_min_size_dev(*model, model->devices[0].dev);
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

void llama_moe_cache::record_prompt_routes(const ggml_tensor * w, const int32_t * ids_data, const ggml_tensor * ids) {
    pimpl->record_prompt_routes(w, ids_data, ids);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}
