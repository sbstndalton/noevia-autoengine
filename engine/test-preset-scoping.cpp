#include "preset.h"
#include "common.h"
#include "arg.h"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

int main() {
    const std::filesystem::path tmp_ini = "/tmp/test_preset_scoping.ini";
    {
        std::ofstream f(tmp_ini);
        f << "[*]\n"
          << "env.OMP_WAIT_POLICY = active\n"
          << "env.GGML_SYCL_FA_DPAS_F16 = 0\n"
          << "\n"
          << "[flash-next]\n"
          << "moe-cache-mib = 10600\n"
          << "moe-cache-dev-mib = 6800,3800\n"
          << "moe-cache-seed = /config/flashnext-0300-hot.tsv\n"
          << "mtp-draft-vocab = 98304\n"
          << "env.GGML_SYCL_FA_DPAS_F16 = 1\n"
          << "env.GGML_SYCL_MOE_FAST_V2 = 7\n"
          << "\n"
          << "[qwen38-27b]\n"
          << "kv-split-hot-cells = 176128\n"
          << "mtp-draft-vocab = 98304\n"
          << "env.GGML_KV_SPLIT_ASYNC_OVERLAP = 1\n"
          << "env.OMP_WAIT_POLICY =\n"
          << "\n"
          << "[qwen35-4b]\n"
          << "ctx-size = 65536\n";
    }

    common_preset_context ctx(LLAMA_EXAMPLE_SERVER);
    common_preset global;
    auto presets = ctx.load_from_ini(tmp_ini, global);

    assert(global.env_vars.size() == 2);
    assert(global.env_vars.at("OMP_WAIT_POLICY") == "active");
    assert(global.env_vars.at("GGML_SYCL_FA_DPAS_F16") == "0");

    // Apply cascading from [*] global into each model preset
    presets = ctx.cascade(global, presets);

    // 1. Flash-Next: has its own CLI args + env overrides, does NOT have kv_split_hot_cells
    common_params p_fn;
    presets.at("flash-next").apply_to_params(p_fn);
    assert(p_fn.moe_cache_size == 10600ull * 1024ull * 1024ull);
    assert(p_fn.moe_cache_dev_mib == "6800,3800");
    assert(p_fn.moe_cache_seed == "/config/flashnext-0300-hot.tsv");
    assert(p_fn.mtp_draft_vocab == 98304);
    assert(p_fn.kv_split_hot_cells == 0);
    assert(presets.at("flash-next").env_vars.at("GGML_SYCL_FA_DPAS_F16") == "1");
    assert(presets.at("flash-next").env_vars.at("GGML_SYCL_MOE_FAST_V2") == "7");
    assert(presets.at("flash-next").env_vars.at("OMP_WAIT_POLICY") == "active");

    // 2. 27B: has kv_split_hot_cells + empty unset for OMP_WAIT_POLICY, NO moe_cache overrides
    common_params p_27b;
    presets.at("qwen38-27b").apply_to_params(p_27b);
    assert(p_27b.kv_split_hot_cells == 176128);
    assert(p_27b.mtp_draft_vocab == 98304);
    assert(p_27b.moe_cache_dev_mib.empty());
    assert(p_27b.moe_cache_seed.empty());
    assert(presets.at("qwen38-27b").env_vars.at("GGML_KV_SPLIT_ASYNC_OVERLAP") == "1");
    assert(presets.at("qwen38-27b").env_vars.at("OMP_WAIT_POLICY").empty());

    // 3. Qwen3.5-4B: completely uncontaminated by Flash-Next or 27B flags!
    common_params p_4b;
    presets.at("qwen35-4b").apply_to_params(p_4b);
    assert(p_4b.kv_split_hot_cells == 0);
    assert(p_4b.mtp_draft_vocab == 0);
    assert(p_4b.moe_cache_dev_mib.empty());
    assert(p_4b.moe_cache_seed.empty());
    assert(presets.at("qwen35-4b").env_vars.find("GGML_SYCL_MOE_FAST_V2") == presets.at("qwen35-4b").env_vars.end());
    assert(presets.at("qwen35-4b").env_vars.at("GGML_SYCL_FA_DPAS_F16") == "0");

    // 4. Round-trip to_ini() preserves env.*
    const std::string ini_out = presets.at("flash-next").to_ini();
    assert(ini_out.find("env.GGML_SYCL_MOE_FAST_V2 = 7") != std::string::npos);

    // 5. Blocked env var (LD_PRELOAD) must throw
    const std::filesystem::path bad_ini = "/tmp/test_preset_scoping_bad.ini";
    {
        std::ofstream f(bad_ini);
        f << "[bad]\nenv.LD_PRELOAD = /tmp/evil.so\n";
    }
    bool threw_blocked = false;
    try {
        common_preset g2;
        ctx.load_from_ini(bad_ini, g2);
    } catch (const std::runtime_error &) {
        threw_blocked = true;
    }
    assert(threw_blocked);

    // 6. Remote preset (filter_allowed_keys = true) must reject env.*
    ctx.filter_allowed_keys = true;
    bool threw_remote = false;
    try {
        common_preset g3;
        ctx.load_from_ini(tmp_ini, g3);
    } catch (const std::runtime_error &) {
        threw_remote = true;
    }
    assert(threw_remote);

    std::filesystem::remove(tmp_ini);
    std::filesystem::remove(bad_ini);
    std::printf("test-preset-scoping: ALL PASS\n");
    return 0;
}
