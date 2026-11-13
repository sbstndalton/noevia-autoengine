// SPDX-License-Identifier: MIT
#include "llama-model-loader.h"
#include "llama-hparams.h"
#include <algorithm>
#include <regex>
#include <stdexcept>
#include <cstdio>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#ifdef LLAMA_AE_VERIFY_BATCH
#include "ggml-backend.h"
#include "llama-impl.h"
#include "verify_batch.h"
#endif

void llama_coalesce_ranges(std::vector<llama_file_range> & ranges) {
    if (ranges.empty()) {
        return;
    }

    std::sort(ranges.begin(), ranges.end(), [] (const llama_file_range & a, const llama_file_range & b) {
        return a.first < b.first || (a.first == b.first && a.last < b.last);
    });

    std::vector<llama_file_range> merged;
    merged.reserve(ranges.size());
    for (const auto & range : ranges) {
        if (range.first >= range.last) {
            continue;
        }
        if (merged.empty() || range.first > merged.back().last) {
            merged.push_back(range);
        } else {
            merged.back().last = std::max(merged.back().last, range.last);
        }
    }
    ranges = std::move(merged);
}

bool llama_is_expert_tensor_name(const std::string & name, uint32_t & layer) {
    int parsed_layer = -1;
    if (sscanf(name.c_str(), "blk.%d.", &parsed_layer) != 1 || parsed_layer < 0) {
        return false;
    }

    static const std::regex expert_re(R"(^blk\.([0-9]+)\.ffn_(up|down|gate|gate_up)_(ch)?exps\.)");
    if (!std::regex_search(name, expert_re)) {
        return false;
    }

    layer = (uint32_t) parsed_layer;
    return true;
}

void llama_model_loader::build_expert_tensor_index(const llama_hparams & hparams) {
    expert_tensor_index = {};

    // combo port: n_layer is a method here; n_layer_all also covers the MTP (nextn) layers, whose experts are routed too
    if (hparams.n_layer_all == 0 || hparams.n_expert == 0 || files.empty()) {
        return;
    }

    expert_tensor_index.file_ranges.resize(files.size());

#ifdef LLAMA_AE_VERIFY_BATCH
    ae_mtp_place(hparams);
#endif
    size_t deferred_bytes = 0;
    for (const auto & it : weights_map) {
        const std::string & name = it.first;
        const llama_tensor_weight & weight = it.second;

        uint32_t layer = 0;
        if (!llama_is_expert_tensor_name(name, layer)) {
            continue;
        }
        if (layer >= hparams.n_layer_all) {
            throw std::runtime_error(format("expert tensor '%s' has invalid layer index %u", name.c_str(), layer));
        }
        if (layer >= ae_mtp_keep_from) {
            continue; // autoengine (VBATCH.md): a kept MTP expert loads as a weight, its pages are not dropped
        }
        if (weight.idx >= expert_tensor_index.file_ranges.size()) {
            throw std::runtime_error(format("expert tensor '%s' has invalid file index %u", name.c_str(), (unsigned) weight.idx));
        }

        const size_t tensor_bytes = ggml_nbytes(weight.tensor);
        deferred_bytes += tensor_bytes;
        expert_tensor_index.file_ranges[weight.idx].push_back({ weight.offs, weight.offs + tensor_bytes });
    }

    for (auto & ranges : expert_tensor_index.file_ranges) {
        llama_coalesce_ranges(ranges);
    }

    expert_tensor_index.deferred_bytes = deferred_bytes;
    expert_tensor_index.dense_bytes = n_bytes > deferred_bytes ? n_bytes - deferred_bytes : 0;
}

// combo port: mapping_range_encloses_experts (InferSSD's compact-Metal check) is not needed here: this tree's
// get_mapping_ranges already leaves out the ranges of tensors held by other contexts.

bool llama_model_loader::should_defer_expert_mmaps() const {
    return defer_experts && use_mmap && !no_alloc && !expert_tensor_index.empty();
}

void llama_model_loader::drop_mmap_expert_pages() const {
    if (!use_mmap || mappings.empty() || expert_tensor_index.file_ranges.empty()) {
        return;
    }

    const size_t n_range_sets = std::min(mappings.size(), expert_tensor_index.file_ranges.size());
    for (size_t idx = 0; idx < n_range_sets; ++idx) {
        for (const auto & range : expert_tensor_index.file_ranges[idx]) {
            mappings[idx]->dontneed_fragment(range.first, range.last);
        }
    }
}


#ifdef LLAMA_AE_VERIFY_BATCH
// autoengine (VBATCH.md, step 6): where the MTP (nextn) layers' routed experts go, for the draft context that has no
// SSD sink. Unset (or AE_MTP_EXPERTS=sink): deferred like the main layers (MUL_MAT_ID over the mapped experts, the
// InferSSD port's behaviour). A tensor override (-ot / --override-tensor) matching one of them, or
// AE_MTP_EXPERTS=vram|ram|auto, keeps them: vram = an ordinary weight on the layer's device (or the override's
// buffer type); ram = a plain CPU buffer (RAM-resident, never repacked); auto = aeb_mtp_policy over the free memory
// of the last GPU device and the host's MemAvailable.
void llama_model_loader::ae_mtp_place(const llama_hparams & hparams) {
    ae_mtp_keep_from = UINT32_MAX;
    ae_mtp_ram = false;
    const uint32_t first = hparams.n_layer();
    if (hparams.n_layer_nextn == 0 || first >= hparams.n_layer_all || hparams.n_expert == 0) { return; }
    uint64_t bytes = 0;
    bool overridden = false;
    for (const auto & it : weights_map) {
        uint32_t layer = 0;
        if (!llama_is_expert_tensor_name(it.first, layer) || layer < first) { continue; }
        bytes += ggml_nbytes(it.second.tensor);
        for (const auto * o = tensor_buft_overrides; o && o->pattern != nullptr && !overridden; ++o) {
            overridden = std::regex_search(it.first, std::regex(o->pattern));
        }
    }
    if (!bytes) { return; }
    const char * env = std::getenv("AE_MTP_EXPERTS");
    std::string mode = env && *env ? env : "sink";
    const uint64_t per_expert = bytes / hparams.n_expert / std::max<uint32_t>(1, hparams.n_layer_nextn);
    uint64_t vram_free = 0, ram_free = 0;
    if (mode == "auto") {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                size_t free = 0, total = 0;
                ggml_backend_dev_memory(dev, &free, &total);
                vram_free = free; // the last GPU: the nextn layers are the last ones of a layer split
            }
        }
        std::ifstream meminfo("/proc/meminfo");
        for (std::string key; meminfo >> key;) {
            uint64_t kib = 0;
            meminfo >> kib;
            if (key == "MemAvailable:") { ram_free = kib << 10; break; }
            std::string unit; meminfo >> unit;
        }
        const int policy = aeb_mtp_policy(vram_free, ram_free, per_expert, int(hparams.n_expert));
        mode = policy == AEB_MTP_VRAM ? "vram" : policy == AEB_MTP_RAM ? "ram" : "sink";
    }
    if (overridden && mode == "sink") { mode = "override"; }
    if (mode != "vram" && mode != "ram" && mode != "override") {
        if (mode != "sink") { LLAMA_LOG_WARN("[ae_mtp_experts] AE_MTP_EXPERTS=%s unknown, using sink\n", mode.c_str()); }
        LLAMA_LOG_INFO("[ae_mtp_experts] layers=%u.. bytes=%" PRIu64 " placement=sink (deferred)\n", first, bytes);
        return;
    }
    ae_mtp_keep_from = first;
    ae_mtp_ram = mode == "ram";
    LLAMA_LOG_INFO("[ae_mtp_experts] layers=%u.. bytes=%" PRIu64 " per_expert=%" PRIu64 " placement=%s%s"
        " vram_free=%" PRIu64 " ram_free=%" PRIu64 "\n", first, bytes, per_expert, mode.c_str(),
        env && std::strcmp(env, "auto") == 0 ? " (auto)" : "", vram_free, ram_free);
}
#endif
