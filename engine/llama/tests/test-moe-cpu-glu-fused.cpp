// GGML_CPU_MMID_GLU_FUSED must not change a bit: gate MUL_MAT_ID + up MUL_MAT_ID + SWIGLU + down MUL_MAT_ID at Flash-Next
// shapes (512 experts, 10 used, 2560 -> 640 -> 2560), every Flash-Next expert type for gate/up, 1..8 tokens, ids with -1
// (experts served by the GPU cache, as the CPU-miss graphs of llama_moe_cache see them), both orders of the GLU inputs,
// 1 and 4 threads. The switch is read once per process, so the test runs itself twice and compares the outputs bytewise.

#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

static constexpr int N_EMBD = 2560, N_FF = 640, N_EXPERT = 512, N_USED = 10;

static const ggml_type TYPES[] = { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_Q2_0, GGML_TYPE_IQ4_NL };

static void fill_weights(ggml_tensor * w, std::mt19937_64 & rng) {
    const size_t wbytes = ggml_nbytes(w);
    uint8_t * wd = (uint8_t *) w->data;
    for (size_t i = 0; i + 8 <= wbytes; i += 8) { uint64_t v = rng(); memcpy(wd + i, &v, 8); }
    const size_t bsz = ggml_type_size(w->type);
    std::uniform_real_distribution<float> ud(0.001f, 0.02f);
    for (size_t off = 0; off + bsz <= wbytes; off += bsz) { ggml_fp16_t d = ggml_fp32_to_fp16(ud(rng)); memcpy(wd + off, &d, 2); }
}

static int child(const char * path) {
    FILE * f = fopen(path, "wb");
    if (!f) { perror(path); return 1; }
    for (ggml_type type : TYPES) {
        std::mt19937_64 rng(4321 + type);
        const ggml_type tdown = GGML_TYPE_IQ4_NL;
        const size_t wbytes = 2 * ggml_row_size(type, N_EMBD) * N_FF * N_EXPERT + ggml_row_size(tdown, N_FF) * N_EMBD * N_EXPERT;
        ggml_init_params ip { wbytes + (512u << 20), nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * wg = ggml_new_tensor_3d(ctx, type,  N_EMBD, N_FF, N_EXPERT);
        ggml_tensor * wu = ggml_new_tensor_3d(ctx, type,  N_EMBD, N_FF, N_EXPERT);
        ggml_tensor * wd = ggml_new_tensor_3d(ctx, tdown, N_FF, N_EMBD, N_EXPERT);
        fill_weights(wg, rng); fill_weights(wu, rng); fill_weights(wd, rng);

        for (int n_tok : {1, 2, 3, 4, 5, 6, 8}) {
            for (int idmode = 0; idmode < 3; ++idmode) { // 0 random, 1 ~80% of ids are -1 (GPU hits), 2 all -1
                ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_EMBD, 1, n_tok);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_USED, n_tok);
                std::normal_distribution<float> nd(0.f, 1.f);
                for (int64_t i = 0; i < ggml_nelements(x); ++i) ((float *) x->data)[i] = nd(rng);
                int32_t * id = (int32_t *) ids->data;
                for (int t = 0; t < n_tok; ++t) {
                    std::vector<int> row;
                    while ((int) row.size() < N_USED) {
                        const int e = (int) (rng() % N_EXPERT);
                        bool dup = false;
                        for (int v : row) dup |= v == e;
                        if (!dup) row.push_back(e);
                    }
                    for (int k = 0; k < N_USED; ++k) {
                        int v = row[k];
                        if (idmode == 1 && rng() % 5 != 0) v = -1;
                        if (idmode == 2) v = -1;
                        id[t * N_USED + k] = v;
                    }
                }
                for (int order = 0; order < 2; ++order) {
                    ggml_tensor * a = ggml_mul_mat_id(ctx, order ? wu : wg, x, ids);
                    ggml_tensor * b = ggml_mul_mat_id(ctx, order ? wg : wu, x, ids);
                    ggml_tensor * g = order ? ggml_swiglu_split(ctx, b, a) : ggml_swiglu_split(ctx, a, b);
                    ggml_tensor * d = ggml_mul_mat_id(ctx, wd, g, ids);
                    for (int nth : {1, 4}) {
                        ggml_cgraph * gf = ggml_new_graph(ctx);
                        ggml_build_forward_expand(gf, d);
                        for (ggml_tensor * t : {a, b, g, d}) memset(t->data, 0xA5, ggml_nbytes(t));
                        if (ggml_graph_compute_with_ctx(ctx, gf, nth) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); return 1; }
                        for (ggml_tensor * t : {a, b, g, d}) fwrite(t->data, 1, ggml_nbytes(t), f);
                    }
                }
            }
        }
        ggml_free(ctx);
    }
    fclose(f);
    return 0;
}

static std::vector<char> slurp(const std::string & p) {
    std::vector<char> v;
    FILE * f = fopen(p.c_str(), "rb");
    if (!f) return v;
    char buf[1 << 16];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) v.insert(v.end(), buf, buf + n);
    fclose(f);
    return v;
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::string(argv[1]) == "--child") {
        return child(argv[2]);
    }
    char tmpl[] = "/tmp/test-moe-cpu-glu-fused-XXXXXX";
    if (!mkdtemp(tmpl)) { perror("mkdtemp"); return 1; }
    const std::string dir = tmpl;
    std::string outs[2];
    for (int on = 0; on < 2; ++on) {
        outs[on] = dir + "/out" + std::to_string(on);
        const std::string cmd = "GGML_CPU_MMID_MULTIROW=1 GGML_CPU_MMID_GLU_FUSED=" + std::to_string(on) + " '" + argv[0] + "' --child '" + outs[on] + "'";
        if (system(cmd.c_str()) != 0) { fprintf(stderr, "child (switch %d) failed\n", on); return 1; }
    }
    const auto a = slurp(outs[0]), b = slurp(outs[1]);
    remove(outs[0].c_str()); remove(outs[1].c_str()); rmdir(dir.c_str());
    if (a.empty() || a.size() != b.size()) { fprintf(stderr, "FAIL: output sizes %zu vs %zu\n", a.size(), b.size()); return 1; }
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) diff += a[i] != b[i];
    if (diff) { printf("FAIL: %zu of %zu bytes differ between GGML_CPU_MMID_GLU_FUSED=0 and 1\n", diff, a.size()); return 1; }
    printf("OK: %zu bytes bitwise equal (gate/up/swiglu/down, 7 types x 1..8 tokens x 3 id modes incl. -1 x 2 orders x 1/4 threads)\n", a.size());
    return 0;
}
