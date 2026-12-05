// layer-cos: per-layer residual-stream redundancy probe. For every layer i it reports, averaged over a strided sample of the
// prompt tokens, cos(h_{i-1}, h_i) and ||h_i - h_{i-1}|| / ||h_{i-1}||, where h_i is the "l_out-i" tensor (the residual stream
// after layer i; "inp_embd" is h_{-1}). Layers with cosine ~1 and a tiny relative update are candidates to skip in draft passes
// or to give fewer bits. Read-only: one decode of the prompt, no sampling. Build only on the N5 (see weight-analysis report).
//   llama-layer-cos -m model.gguf -f prompt.txt -b 1024 -ub 512 -ngl 99 [--layer-cos-stride 16] [--layer-cos-out out.json]
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct lc_state {
    int stride = 16;
    std::vector<float> prev;                 // h_{i-1} of the current ubatch
    int64_t prev_rows = 0, prev_cols = 0;
    std::map<int, double> cos_sum, upd_sum;  // per layer
    std::map<int, double> cnt;
    std::vector<uint8_t> raw;
};

static lc_state g;

static bool cb_eval(struct ggml_tensor * t, bool ask, void * /*user*/) {
    const char * name = t->name;
    int layer = -2;
    if (std::strncmp(name, "l_out-", 6) == 0) {
        layer = std::atoi(name + 6);
    } else if (std::strcmp(name, "inp_embd") == 0) {
        layer = -1;
    } else {
        return false;
    }
    if (ask) {
        return true;
    }
    if (t->type != GGML_TYPE_F32) {
        return true;
    }
    const int64_t cols = t->ne[0];
    const int64_t rows = ggml_nelements(t) / cols;
    std::vector<float> cur((size_t) (cols * rows));
    ggml_backend_tensor_get(t, cur.data(), 0, cur.size() * sizeof(float));
    if (layer >= 0 && g.prev_rows == rows && g.prev_cols == cols) {
        double cs = 0, us = 0; int n = 0;
        for (int64_t r = 0; r < rows; r += g.stride) {
            const float * a = g.prev.data() + r * cols;
            const float * b = cur.data() + r * cols;
            double dot = 0, na = 0, nb = 0, nd = 0;
            for (int64_t c = 0; c < cols; ++c) {
                dot += (double) a[c] * b[c]; na += (double) a[c] * a[c]; nb += (double) b[c] * b[c];
                const double d = (double) b[c] - a[c]; nd += d * d;
            }
            if (na > 0 && nb > 0) { cs += dot / std::sqrt(na * nb); us += std::sqrt(nd / na); ++n; }
        }
        g.cos_sum[layer] += cs; g.upd_sum[layer] += us; g.cnt[layer] += n;
    }
    g.prev.swap(cur); g.prev_rows = rows; g.prev_cols = cols;
    return true;
}

int main(int argc, char ** argv) {
    std::string out = "layer-cos.json";
    std::vector<char *> av;
    for (int i = 0; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--layer-cos-stride") && i + 1 < argc) { g.stride = std::atoi(argv[++i]); }
        else if (!std::strcmp(argv[i], "--layer-cos-out") && i + 1 < argc) { out = argv[++i]; }
        else { av.push_back(argv[i]); }
    }
    common_params params;
    common_init();
    if (!common_params_parse((int) av.size(), av.data(), params, LLAMA_EXAMPLE_COMMON)) { return 1; }
    llama_backend_init();
    llama_numa_init(params.numa);
    params.cb_eval = cb_eval; params.cb_eval_user_data = nullptr; params.warmup = false;
    auto init = common_init_from_params(params);
    auto * model = init->model(); auto * ctx = init->context();
    if (!model || !ctx) { LOG_ERR("init failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> toks = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    LOG_INF("layer-cos: %zu tokens, stride %d\n", toks.size(), g.stride);
    const int nb = params.n_batch > 0 ? params.n_batch : 512;
    for (size_t i = 0; i < toks.size(); i += nb) {
        std::vector<llama_token> chunk(toks.begin() + i, toks.begin() + std::min(toks.size(), i + nb));
        common_batch batch = common_batch_get_one(ctx, chunk);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { LOG_ERR("decode failed at %zu\n", i); return 1; }
        g.prev_rows = 0;
    }
    FILE * f = std::fopen(out.c_str(), "w");
    std::fprintf(f, "{\"tokens\": %zu, \"stride\": %d, \"layers\": [\n", toks.size(), g.stride);
    bool first = true;
    for (auto & kv : g.cnt) {
        std::fprintf(f, "%s {\"layer\": %d, \"cos\": %.6f, \"rel_update\": %.6f, \"samples\": %.0f}", first ? "" : ",\n", kv.first, g.cos_sum[kv.first] / kv.second, g.upd_sum[kv.first] / kv.second, kv.second);
        first = false;
    }
    std::fprintf(f, "\n]}\n"); std::fclose(f);
    llama_backend_free();
    return 0;
}
