#include "llama-hot-experts-plan.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

static bool hot_parse_int(const std::string & s, int64_t & out) {
    if (s.empty()) {
        return false;
    }
    errno = 0;
    char * end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') {
        return false;
    }
    out = v;
    return true;
}

std::vector<llama_hot_rank_entry> llama_hot_experts_parse(const std::string & text) {
    std::vector<llama_hot_rank_entry> res;
    std::istringstream in(text);
    std::string line;
    size_t line_no = 0;
    while (std::getline(in, line)) {
        line_no++;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const size_t first = line.find_first_not_of(" \t");
        if (first == std::string::npos || line[first] == '#') {
            continue;
        }
        std::istringstream fields(line);
        std::string f_layer;
        std::string f_expert;
        std::string f_count;
        fields >> f_layer >> f_expert >> f_count;
        int64_t layer  = 0;
        int64_t expert = 0;
        if (!hot_parse_int(f_layer, layer) || !hot_parse_int(f_expert, expert) || layer < 0 || expert < 0 ||
                layer > INT32_MAX || expert > INT32_MAX) {
            throw std::runtime_error("hot experts ranking line " + std::to_string(line_no) +
                ": expected \"layer expert [count ...]\" with non-negative integers, got \"" + line + "\"");
        }
        double count = 0.0;
        if (!f_count.empty()) {
            char * end = nullptr;
            count = std::strtod(f_count.c_str(), &end);
            if (end == f_count.c_str() || *end != '\0' || !(count >= 0.0)) {
                throw std::runtime_error("hot experts ranking line " + std::to_string(line_no) +
                    ": bad count \"" + f_count + "\"");
            }
        }
        res.push_back({ (int32_t) layer, (int32_t) expert, count });
    }
    return res;
}

llama_hot_plan llama_hot_experts_plan(
        const std::vector<llama_hot_rank_entry> & ranking,
        const std::vector<llama_hot_plan_layer> & layers,
        const std::vector<size_t>               & budgets,
        int32_t k_max,
        int32_t k_min) {
    llama_hot_plan res;
    res.hot.resize(layers.size());
    res.used.assign(budgets.size(), 0);

    std::set<std::pair<int32_t, int32_t>> seen;
    for (const auto & e : ranking) {
        if (e.layer < 0 || (size_t) e.layer >= layers.size()) {
            res.n_invalid++;
            continue;
        }
        const llama_hot_plan_layer & l = layers[e.layer];
        if (e.expert < 0 || e.expert >= l.n_expert || !seen.insert({ e.layer, e.expert }).second) {
            res.n_invalid++;
            continue;
        }
        if (!l.eligible || l.device < 0 || (size_t) l.device >= budgets.size() || l.expert_bytes == 0) {
            res.n_ineligible++;
            continue;
        }
        auto & hot = res.hot[e.layer];
        if (k_max > 0 && (int32_t) hot.size() >= k_max) {
            res.n_over_k++;
            continue;
        }
        const size_t cost = l.expert_bytes + (hot.empty() ? l.overhead : 0);
        if (res.used[l.device] + cost > budgets[l.device]) {
            res.n_over_budget++;
            continue;
        }
        res.used[l.device] += cost;
        hot.push_back(e.expert);
    }

    for (size_t il = 0; il < res.hot.size(); ++il) {
        auto & hot = res.hot[il];
        if (!hot.empty() && (int32_t) hot.size() < k_min) {
            const llama_hot_plan_layer & l = layers[il];
            res.used[l.device] -= hot.size()*l.expert_bytes + l.overhead;
            res.n_dropped_min_k += hot.size();
            hot.clear();
        }
    }

    return res;
}

std::vector<int32_t> llama_hot_experts_parse_device_map(const std::string & spec, int32_t n_layer, int32_t def, int32_t n_device) {
    std::vector<int32_t> res(std::max<int32_t>(n_layer, 0), def);
    std::istringstream in(spec);
    std::string item;
    while (std::getline(in, item, ',')) {
        if (item.find_first_not_of(" \t") == std::string::npos) {
            continue;
        }
        const size_t colon = item.find(':');
        auto bad = [&](const char * why) {
            return std::runtime_error(std::string("AE_HOT_EXPERTS_DEVICE_MAP item \"") + item + "\": " + why);
        };
        if (colon == std::string::npos) {
            throw bad("expected <layer>[-<layer>]:<device>");
        }
        const std::string range = item.substr(0, colon);
        int64_t lo = 0;
        int64_t hi = 0;
        int64_t dev = 0;
        const size_t dash = range.find('-');
        if (dash == std::string::npos) {
            if (!hot_parse_int(range, lo)) {
                throw bad("bad layer");
            }
            hi = lo;
        } else if (!hot_parse_int(range.substr(0, dash), lo) || !hot_parse_int(range.substr(dash + 1), hi)) {
            throw bad("bad layer range");
        }
        if (!hot_parse_int(item.substr(colon + 1), dev)) {
            throw bad("bad device");
        }
        if (lo < 0 || hi < lo) {
            throw bad("empty layer range");
        }
        if (dev < 0 || dev >= n_device) {
            throw bad("device out of range");
        }
        for (int64_t il = lo; il <= hi && il < n_layer; ++il) {
            res[il] = (int32_t) dev;
        }
    }
    return res;
}

// ---------------------------------------------------------------------------------------------------------------------
// expert tiers (research/EXPERT-TIERS.md)

void llama_xtier_layer_state::init(int32_t n_expert, int32_t cap0, int32_t cap1, int32_t slots0, int32_t slots1) {
    this->n_expert = n_expert;
    cap[0] = cap0;
    cap[1] = cap1;
    tier.assign(n_expert, -1);
    pending.assign(n_expert, 0);
    for (int t = 0; t < 2; ++t) {
        n_resident[t] = 0;
        n_pending[t]  = 0;
        n_victim[t]   = 0;
    }
    free_slots[0] = slots0;
    free_slots[1] = slots1;
}

std::vector<llama_xtier_move> llama_xtier_rerank(
        const float * heat, llama_xtier_layer_state & st, int32_t max_fill, int32_t max_swap, float hyst) {
    std::vector<llama_xtier_move> res;
    const int32_t n = st.n_expert;
    std::vector<int32_t> order(n);
    for (int32_t e = 0; e < n; ++e) {
        order[e] = e;
    }
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return heat[a] > heat[b]; });

    // the tier each expert should be in: the hottest cap[0] with heat > 0 in tier 0, the next cap[1] in tier 1
    std::vector<int8_t> want(n, -1);
    {
        int32_t k = 0;
        for (int8_t t = 0; t < 2; ++t) {
            for (int32_t c = 0; c < st.cap[t] && k < n && heat[order[k]] > 0.0f; ++c, ++k) {
                want[order[k]] = t;
            }
        }
    }

    int32_t n_fill = 0;
    int32_t n_swap = 0;
    for (int8_t t = 0; t < 2; ++t) {
        if (st.cap[t] <= 0) {
            continue;
        }
        // victims: residents of the tier that it should not hold, the coldest first
        std::vector<int32_t> victims;
        for (int32_t e = 0; e < n; ++e) {
            if (st.tier[e] == t && want[e] != t && st.pending[e] == 0) {
                victims.push_back(e);
            }
        }
        std::stable_sort(victims.begin(), victims.end(), [&](int32_t a, int32_t b) { return heat[a] < heat[b]; });
        size_t vi = 0;
        for (int32_t k = 0; k < n; ++k) {
            const int32_t e = order[k];
            if (want[e] != t || st.tier[e] == t || st.pending[e] != 0) {
                continue;
            }
            if (st.free_slots[t] <= 0) {
                break;
            }
            const int32_t occupied = st.n_resident[t] + st.n_pending[t] - st.n_victim[t];
            if (occupied < st.cap[t]) {
                if (n_fill >= max_fill) {
                    continue;
                }
                res.push_back({ e, t, -1 });
                n_fill++;
            } else {
                if (n_swap >= max_swap || vi >= victims.size()) {
                    break;
                }
                const int32_t v = victims[vi];
                if (!(heat[e] > (1.0f + hyst)*heat[v])) {
                    break; // the candidates only get colder and the victims only hotter
                }
                vi++;
                st.pending[v] = 2;
                st.n_victim[t]++;
                res.push_back({ e, t, v });
                n_swap++;
            }
            st.pending[e] = 1;
            st.n_pending[t]++;
            st.free_slots[t]--;
        }
    }
    return res;
}

int8_t llama_xtier_apply(llama_xtier_layer_state & st, const llama_xtier_move & m) {
    const int8_t from = st.tier[m.expert];
    if (from >= 0) {
        st.n_resident[from]--;
        st.free_slots[from]++;
    }
    st.tier[m.expert]    = m.to;
    st.pending[m.expert] = 0;
    st.n_resident[m.to]++;
    st.n_pending[m.to]--;
    if (m.victim >= 0) {
        if (st.tier[m.victim] == m.to) {
            st.tier[m.victim] = -1;
            st.n_resident[m.to]--;
            st.free_slots[m.to]++;
        }
        st.pending[m.victim] = 0;
        st.n_victim[m.to]--;
    }
    return from;
}

void llama_xtier_cancel(llama_xtier_layer_state & st, const llama_xtier_move & m) {
    st.pending[m.expert] = 0;
    st.n_pending[m.to]--;
    st.free_slots[m.to]++;
    if (m.victim >= 0) {
        st.pending[m.victim] = 0;
        st.n_victim[m.to]--;
    }
}

void llama_xtier_cold_ids(const int32_t * ids, int32_t * out, int64_t n, const int32_t * cold_map, int32_t n_expert,
        float * heat, const int8_t * tier_of, uint64_t * routes) {
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert) {
            out[i] = -1;
            continue;
        }
        out[i] = cold_map[e];
        if (heat != nullptr) {
            heat[e] += 1.0f;
        }
        if (tier_of != nullptr && routes != nullptr) {
            routes[tier_of[e] < 0 ? 2 : tier_of[e]]++;
        }
    }
}

std::vector<double> llama_xtier_parse_list(const std::string & spec) {
    std::vector<double> res;
    size_t pos = 0;
    while (pos < spec.size()) {
        size_t end = spec.find(',', pos);
        if (end == std::string::npos) {
            end = spec.size();
        }
        const std::string item = spec.substr(pos, end - pos);
        char * stop = nullptr;
        const double v = std::strtod(item.c_str(), &stop);
        if (item.empty() || stop == item.c_str() || *stop != '\0' || !(v >= 0.0)) {
            throw std::runtime_error("\"" + spec + "\" is not a comma list of non-negative numbers");
        }
        res.push_back(v);
        pos = end + 1;
    }
    return res;
}

int32_t llama_xtier_pick_main(const std::string & mode, const std::vector<double> & gbs,
        const std::vector<size_t> & budgets, std::string * why) {
    const int32_t n_gpu = (int32_t) budgets.size();
    if (n_gpu == 0) {
        throw std::runtime_error("no GPU");
    }
    if (mode.empty() || mode == "auto") {
        if (n_gpu >= 2 && (int32_t) gbs.size() >= n_gpu) {
            int32_t slow = 0;
            for (int32_t i = 1; i < n_gpu; ++i) {
                if (gbs[i] < gbs[slow]) {
                    slow = i;
                }
            }
            if (why) {
                char buf[192];
                snprintf(buf, sizeof(buf), "auto: GPU %d has the slowest link (%.1f GB/s), it holds the stable hottest set and the faster link takes the refills",
                    slow, gbs[slow]);
                *why = buf;
            }
            return slow;
        }
        int32_t big = 0;
        for (int32_t i = 1; i < n_gpu; ++i) {
            if (budgets[i] > budgets[big]) {
                big = i;
            }
        }
        if (why) {
            *why = "auto: no link bandwidths (AE_PCIE_GBS), GPU " + std::to_string(big) + " has the largest expert budget";
        }
        return big;
    }
    char * stop = nullptr;
    const long v = std::strtol(mode.c_str(), &stop, 10);
    if (stop == mode.c_str() || *stop != '\0' || v < 0 || v >= n_gpu) {
        throw std::runtime_error("AE_EXPERT_MAIN_GPU=\"" + mode + "\" is not \"auto\" or a GPU index below " + std::to_string(n_gpu));
    }
    if (why) {
        *why = "fixed by AE_EXPERT_MAIN_GPU";
    }
    return (int32_t) v;
}
