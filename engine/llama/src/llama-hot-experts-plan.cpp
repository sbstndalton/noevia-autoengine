#include "llama-hot-experts-plan.h"

#include <algorithm>
#include <cerrno>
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
