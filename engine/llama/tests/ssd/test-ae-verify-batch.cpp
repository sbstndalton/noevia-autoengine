// SPDX-License-Identifier: Apache-2.0
// autoengine (engine/llama/VBATCH.md): model-free regression for MTP verify batches through the SSD CPU sink.
// The synthetic expert pack (fixture, make_synthetic, tensors) is adapted from InferSSD's
// tests/ssd/test-ssd-cpu-prefill.cpp (Apache-2.0, licenses/LICENSE-inferssd); everything else is new.
//
// A verify batch of 3 rows over two routed layers, run as the graph node runs it (step 2: kimi_cpu_sink_decode_rows
// before each one-token run, one RAM-cache token for the batch, the next layer's union hinted before the first row):
//   - every row's output is bit-identical to that token decoded alone on a fresh sink;
//   - each distinct expert of a layer misses the RAM cache once (cache misses = |union|, the rest are hits);
//   - control: without decode_rows the later rows get no RAM-cache hit (the per-token prepare skips them);
//   - kimi_cpu_sink_heat_correct accepts the rejected rows' selections.
// Step 3 (union mode, kimi_cpu_prefill_run_decode_batch, the union planned by aeb_plan when libverify_batch.a is
// linked): the same 3-row batch as one grouped run a layer:
//   - every row bit-identical to its single-token run;
//   - the drive reads each union expert once: ssd_experts = |union|, ssd_bytes = |union| x expert bytes (cold layer 1);
//   - the reads are admitted into the RAM cache: the next verify of the same rows reads nothing, still bit-identical,
//     and a one-token decode of row 0 then hits all K.
// Synthetic data only (random Q3_K experts in a temporary GGMLMOEPACKv1 file). Exit 77 = skipped (no finite cgroup
// v2 memory envelope or no O_DIRECT on TMPDIR).
#include "explicit-fixture-inputs.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "ssd/cpu-sink.h"
#include "ssd/cpu-prefill.h"
#ifdef AE_TEST_HAVE_AEB
#include "verify_batch.h"
#endif
#include "test-resources.h"
#include "ssd/decode-token.h" // src/: the context's decode-token rule (llama_context::process_ubatch)
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const std::string & what) { if (!ok) { throw std::runtime_error(what); } }
static size_t aligned(size_t n) { return (n + 4095) & ~size_t(4095); }
static std::string tensor_name(int layer, int role) {
    static const char * roles[] = { "up", "gate", "down" };
    return "blk." + std::to_string(layer) + ".ffn_" + roles[role] + "_exps.weight";
}

struct entry { uint64_t offset = 0; size_t raw_bytes = 0, read_bytes = 0; std::vector<uint8_t> data; };
using key = std::pair<std::string, int32_t>;
struct fixture {
    int latent = 256, hidden = 256, experts = 20, fd = -1;
    std::string path;
    std::map<key, entry> entries;
    ~fixture() { ssd::platform::close_fd(fd); if (!path.empty()) { test_resources::remove_file(path); } }
    static bool resolve(void * user, const char * name, int32_t id, kimi_cpu_sink_source * out) {
        auto & f = *static_cast<fixture *>(user);
        auto it = f.entries.find({ name, id });
        if (it == f.entries.end()) { return false; }
        out->fd_direct = f.fd; out->offset = it->second.offset; out->nbytes = it->second.read_bytes;
        return true;
    }
};

static void put_bytes(std::ofstream & f, const void * data, size_t n) {
    f.write(static_cast<const char *>(data), n); require(bool(f), "fixture write failed");
}

static void make_synthetic(fixture & f) {
    f.path = test_resources::temp_file("ae-verify-batch-test");
    std::mt19937 rng(20261113);
    std::normal_distribution<float> sample(0.0f, 0.06f);
    for (int layer : { 1, 2 }) {
        for (int role = 0; role < 3; ++role) {
            const int cols = role == 2 ? f.hidden : f.latent, rows = role == 2 ? f.latent : f.hidden;
            const size_t bytes = ggml_row_size(GGML_TYPE_Q3_K, cols) * rows;
            for (int e = 0; e < f.experts; ++e) {
                std::vector<float> values(size_t(cols) * rows);
                for (auto & v : values) { v = sample(rng); }
                entry item; item.raw_bytes = bytes; item.read_bytes = aligned(bytes); item.data.resize(bytes);
                require(ggml_quantize_chunk(GGML_TYPE_Q3_K, values.data(), item.data.data(), 0, rows, cols, nullptr) == bytes,
                        "Q3_K quantization bytes mismatch");
                f.entries[{ tensor_name(layer, role), e }] = std::move(item);
            }
        }
    }
    const uint64_t n = f.entries.size();
    uint64_t off = aligned(40 + n * 152), data_start = off;
    for (auto & kv : f.entries) { kv.second.offset = off; off += kv.second.read_bytes; }
    std::ofstream file(f.path, std::ios::binary | std::ios::trunc);
    char magic[16] = {}; std::memcpy(magic, "GGMLMOEPACKv1", 12); uint32_t version = 1, header_bytes = 40;
    put_bytes(file, magic, sizeof(magic)); put_bytes(file, &version, 4); put_bytes(file, &header_bytes, 4);
    put_bytes(file, &n, 8); put_bytes(file, &data_start, 8);
    for (const auto & kv : f.entries) {
        char label[128] = {}; std::snprintf(label, sizeof(label), "%s", kv.first.first.c_str());
        int32_t expert = kv.first.second; uint32_t reserved = 0; uint64_t raw_bytes = kv.second.raw_bytes;
        put_bytes(file, label, 128); put_bytes(file, &expert, 4); put_bytes(file, &reserved, 4);
        put_bytes(file, &kv.second.offset, 8); put_bytes(file, &raw_bytes, 8);
    }
    std::vector<char> zero(4096, 0);
    auto pad_to = [&](uint64_t target) {
        uint64_t here = static_cast<uint64_t>(file.tellp());
        while (here < target) { size_t c = std::min<uint64_t>(zero.size(), target - here); put_bytes(file, zero.data(), c); here += c; }
    };
    pad_to(data_start);
    for (const auto & kv : f.entries) {
        pad_to(kv.second.offset); put_bytes(file, kv.second.data.data(), kv.second.raw_bytes);
        pad_to(kv.second.offset + kv.second.read_bytes);
    }
    file.close(); require(bool(file), "fixture close failed");
    f.fd = test_resources::open_direct(f.path);
}

struct tensors {
    ggml_context * ctx = nullptr;
    ggml_tensor * role[3] = {};
    tensors(const fixture & f, int layer) {
        ctx = ggml_init({ ggml_tensor_overhead() * 4, nullptr, true }); require(ctx, "metadata context failed");
        for (int r = 0; r < 3; ++r) {
            role[r] = ggml_new_tensor_3d(ctx, GGML_TYPE_Q3_K, r == 2 ? f.hidden : f.latent, r == 2 ? f.latent : f.hidden, f.experts);
            ggml_set_name(role[r], tensor_name(layer, r).c_str());
        }
    }
    ~tensors() { ggml_free(ctx); }
};

constexpr int NTOK = 3, K = 4, THREADS = 3;
// rows of a verify batch: row 0 the last accepted token, rows 1-2 drafts; overlapping expert sets per layer
static const int32_t IDS[2][NTOK][K] = {
    { { 0, 3, 7, 11 }, { 3, 7, 12, 15 }, { 0, 12, 16, 19 } }, // layer 1: union 8 of 12 routes
    { { 2, 5, 9, 13 }, { 5, 9, 14, 1 },  { 2, 14, 17, 6 } },  // layer 2: union 8
};
static const int32_t WARM[2][K] = { { 1, 2, 4, 5 }, { 0, 3, 4, 7 } }; // disjoint from the unions above
static const kimi_cpu_sink_activation SWIGLU = { KIMI_CPU_SINK_ACTIVATION_SWIGLU, 0.0f, 0.0f, 0.0f, nullptr, 0.0f };

struct run_result { std::vector<float> out; kimi_cpu_sink_stats stats = {}; };

static fixture_inputs policy_inputs() {
    // the production policy (cpu-sink.cpp, configured): the ordered nonblocking scheduler, count_decay2 retention
    fixture_inputs inputs;
    for (const char * on : { "ready_first", "early_up_gate", "role_major", "nonblocking_down_sched", "dynamic_rows",
            "cache_keep", "cache_prefill_read", "cache_partial_reclaim", "cache_reclaimable_file" }) {
        inputs.set(on, "1");
    }
    inputs.set("dynamic_chunk_rows", "64");
    inputs.set("prefetch_depth", "8");
    inputs.set("cache_policy", "count_decay2");
    inputs.set("cache_allocation", "uniform");
    return inputs;
}

static sink_ptr make_sink(fixture & f, int64_t cache_unit) {
    auto inputs = policy_inputs();
    char error[512] = {};
    sink_ptr sink = inputs.create(THREADS, 2, fixture::resolve, &f, error, sizeof(error));
    require(bool(sink), std::string("sink create: ") + error);
    const std::vector<int32_t> layers = { 1, 2 };
    require(kimi_cpu_sink_cache_configure(sink.get(), uint64_t(cache_unit) * 64, layers.data(), 2, f.experts,
            error, sizeof(error)), std::string("cache configure: ") + error);
    return sink;
}

static void begin(kimi_cpu_sink * sink, uint64_t token) {
    char error[512] = {};
    require(kimi_cpu_sink_cache_begin(sink, 7, token, true, error, sizeof(error)), std::string("cache begin: ") + error);
}

static run_result run_row(fixture & f, kimi_cpu_sink * sink, int layer, const float * input, const int32_t * ids,
        const float * weights) {
    tensors meta(f, layer);
    run_result r; r.out.assign(size_t(f.latent), 0.0f);
    char error[512] = {};
    require(kimi_cpu_sink_run_activation(sink, meta.role[0], meta.role[1], meta.role[2], input, ids, weights, K,
            &SWIGLU, r.out.data(), &r.stats, error, sizeof(error)), std::string("run: ") + error);
    return r;
}

static size_t union_size(int li) {
    std::set<int32_t> u;
    for (int t = 0; t < NTOK; ++t) { for (int j = 0; j < K; ++j) { u.insert(IDS[li][t][j]); } }
    return u.size();
}

// The context's rule for which ubatch is a sink decode token, and its token id (src/ssd/decode-token.h). Regression for
// GPU run 019a: combo's decode graphs are LLM_GRAPH_TYPE_DEFAULT, which the ported check (DECODER only) refused, so
// the sink never began a decode token: no RAM-cache admission, no tier.
static int decode_token_rule_tests() {
    int failures = 0;
    auto expect = [&](bool ok, const char * what) { if (!ok) { ++failures; std::printf("FAIL: %s\n", what); } };
    llama_pos pos[4] = { 10, 11, 12, 13 };
    int32_t n_seq_id[4] = { 1, 1, 1, 1 };
    llama_seq_id seq0 = 0, seq1 = 1;
    llama_seq_id * seq_id[4] = { &seq0, &seq0, &seq0, &seq0 };
    llama_ubatch ub = {};
    ub.n_tokens = 1; ub.n_seqs_unq = 1; ub.pos = pos; ub.n_seq_id = n_seq_id; ub.seq_id = seq_id;
    expect(llama_ssd_decode_token(LLM_GRAPH_TYPE_DEFAULT, true, ub, 1), "1-token DEFAULT graph is a decode token");
    expect(llama_ssd_decode_token(LLM_GRAPH_TYPE_DECODER, true, ub, 1), "1-token DECODER graph is a decode token");
    expect(!llama_ssd_decode_token(LLM_GRAPH_TYPE_ENCODER, true, ub, 1), "encoder graph is not");
    expect(!llama_ssd_decode_token(LLM_GRAPH_TYPE_DECODER_MTP, true, ub, 1), "MTP draft graph is not");
    expect(!llama_ssd_decode_token(LLM_GRAPH_TYPE_DEFAULT, false, ub, 1), "graph without sink nodes is not");
    ub.n_tokens = 3;
    expect(!llama_ssd_decode_token(LLM_GRAPH_TYPE_DEFAULT, true, ub, 1), "3 rows without verify batches are not");
    expect(llama_ssd_decode_token(LLM_GRAPH_TYPE_DEFAULT, true, ub, 4), "3-row verify batch is");
    seq_id[2] = &seq1;
    expect(!llama_ssd_decode_token(LLM_GRAPH_TYPE_DEFAULT, true, ub, 4), "rows of two sequences are not");
    seq_id[2] = &seq0;
    // token ids: one-token decode keeps the positions; with verify batches a step counter that a non-decode resets
    bool valid = false; uint64_t step = 0;
    for (int i = 0; i < 3; ++i) {
        expect(llama_ssd_decode_token_id(true, 10 + i, 1, valid, step) == uint64_t(10 + i), "max 1: token = position");
    }
    valid = false;
    const uint64_t a = llama_ssd_decode_token_id(true, 10, 4, valid, step);
    const uint64_t b = llama_ssd_decode_token_id(true, 13, 4, valid, step); // a verify accepted 3 rows
    const uint64_t c = llama_ssd_decode_token_id(true, 12, 4, valid, step); // a replay moved back
    expect(a == 10 && b == 11 && c == 12, "max 4: consecutive step tokens across verify and replay");
    llama_ssd_decode_token_id(false, 0, 4, valid, step);
    expect(llama_ssd_decode_token_id(true, 40, 4, valid, step) == 40, "max 4: a non-decode batch restarts at the position");
    std::printf("case=decode_token_rule failures=%d\n", failures);
    return failures;
}

// A one-token decode sequence the way the context drives it (decode-token rule -> begin(token, decode) per token):
// the second token hits what the first admitted.
static int decode_sequence_tests(fixture & f, int64_t unit, const std::vector<float> & input,
        const std::vector<float> & weights) {
    int failures = 0;
    sink_ptr sink = make_sink(f, unit);
    llama_pos pos = 100; int32_t n_seq_id = 1; llama_seq_id seq = 0; llama_seq_id * seq_ids[1] = { &seq };
    llama_ubatch ub = {};
    ub.n_tokens = 1; ub.n_seqs_unq = 1; ub.pos = &pos; ub.n_seq_id = &n_seq_id; ub.seq_id = seq_ids;
    bool valid = false; uint64_t step = 0;
    for (int t = 0; t < 3; ++t, ++pos) {
        const bool decode = llama_ssd_decode_token(LLM_GRAPH_TYPE_DEFAULT, true, ub, 1);
        char error[512] = {};
        require(kimi_cpu_sink_cache_begin(sink.get(), 7, llama_ssd_decode_token_id(decode, pos, 1, valid, step), decode,
                error, sizeof(error)), std::string("cache begin: ") + error);
        const auto r = run_row(f, sink.get(), 1, input.data(), &IDS[0][0][0], weights.data());
        std::printf("case=decode_sequence token=%d decode=%d cache_hits=%llu cache_misses=%llu cache_admitted=%llu\n",
            t, decode ? 1 : 0, (unsigned long long) r.stats.cache_hits, (unsigned long long) r.stats.cache_misses,
            (unsigned long long) r.stats.cache_admitted);
        if (t == 0 && r.stats.cache_admitted != uint64_t(K)) { ++failures; std::printf("FAIL: first decode token admitted %llu of %d\n", (unsigned long long) r.stats.cache_admitted, K); }
        if (t > 0 && r.stats.cache_hits != uint64_t(K)) { ++failures; std::printf("FAIL: decode token %d hits %llu of %d\n", t, (unsigned long long) r.stats.cache_hits, K); }
    }
    return failures;
}

// The layer's union as the runtime plans it (aeb_plan; without the planner the same first-appearance order).
static int plan_union(int layer, const int32_t * ids, std::vector<int32_t> & uni, std::vector<int32_t> & route_idx,
        std::vector<uint8_t> & rows) {
    uni.assign(size_t(NTOK) * K, -1); route_idx.assign(size_t(NTOK) * K, -1); rows.assign(size_t(NTOK) * K, 0);
#ifdef AE_TEST_HAVE_AEB
    return aeb_plan(layer, ids, NTOK, K, nullptr, 0, uni.data(), route_idx.data(), rows.data());
#else
    (void) layer;
    int n = 0;
    for (int t = 0; t < NTOK; ++t) {
        for (int j = 0; j < K; ++j) {
            const int32_t e = ids[t * K + j];
            if (e < 0) { continue; }
            int u = int(std::find(uni.begin(), uni.begin() + n, e) - uni.begin());
            if (u == n) { uni[size_t(n++)] = e; }
            const bool row_seen = std::find(ids + t * K, ids + t * K + j, e) != ids + t * K + j;
            if (!row_seen) { ++rows[size_t(u)]; }
            route_idx[size_t(t * K + j)] = u;
        }
    }
    return n;
#endif
}

static int union_tests(fixture & f, int64_t unit, std::vector<float> * input, std::vector<float> * weights,
        std::vector<float> (*expected)[NTOK]) {
    int failures = 0;
    auto fail = [&](const std::string & what) { ++failures; std::printf("FAIL: %s\n", what.c_str()); };
    sink_ptr sink = make_sink(f, unit);
    char error[512] = {};
    kimi_cpu_prefill * grouped = kimi_cpu_prefill_create(sink.get(), error, sizeof(error));
    require(grouped, std::string("prefill create: ") + error);
    begin(sink.get(), 1);
    for (int li = 0; li < 2; ++li) { run_row(f, sink.get(), li + 1, input[li].data(), &WARM[li][0], weights[li].data()); }
    for (int pass = 0; pass < 2; ++pass) {
        begin(sink.get(), uint64_t(2 + pass)); // one RAM-cache token a verify batch
        for (int li = 0; li < 2; ++li) {
            const int layer = li + 1;
            std::vector<int32_t> uni, route_idx; std::vector<uint8_t> rows;
            const int n_uni = plan_union(layer, &IDS[li][0][0], uni, route_idx, rows);
            require(n_uni == int(union_size(li)), "planned union size");
            tensors meta(f, layer);
            std::vector<float> out(size_t(NTOK) * f.latent, 0.0f);
            kimi_cpu_prefill_stats st = {};
            require(kimi_cpu_prefill_run_decode_batch(grouped, meta.role[0], meta.role[1], meta.role[2], input[li].data(),
                    &IDS[li][0][0], weights[li].data(), K, NTOK, uni.data(), n_uni, route_idx.data(), rows.data(),
                    &SWIGLU, out.data(), &st, error, sizeof(error)), std::string("decode batch: ") + error);
            int identical = 0;
            for (int t = 0; t < NTOK; ++t) {
                identical += std::memcmp(out.data() + size_t(t) * f.latent, expected[li][t].data(), sizeof(float) * f.latent) == 0;
            }
            std::printf("case=union pass=%d layer=%d union=%d rows_bit_identical=%d/%d ssd_experts=%llu ssd_bytes=%llu"
                " ram_experts=%llu cache_admitted=%llu expected_union_bytes=%llu\n", pass, layer, n_uni, identical, NTOK,
                (unsigned long long) st.ssd_experts, (unsigned long long) st.ssd_bytes, (unsigned long long) st.ram_experts,
                (unsigned long long) st.stream.cache_admitted, (unsigned long long) (uint64_t(n_uni) * uint64_t(unit)));
            if (identical != NTOK) { fail("union layer " + std::to_string(layer) + " rows differ from single-token runs"); }
            if (st.ssd_experts + st.ram_experts != uint64_t(n_uni)) { fail("union: ssd + ram experts != union"); }
            if (st.ssd_bytes != st.ssd_experts * uint64_t(unit)) { fail("union: ssd bytes != ssd experts x expert bytes"); }
            if (pass == 0 && layer == 1 && (st.ssd_experts != uint64_t(n_uni) || st.ssd_bytes != uint64_t(n_uni) * uint64_t(unit))) {
                fail("union layer 1 (cold): ssd bytes != union bytes");
            }
            if (pass == 0 && st.stream.cache_admitted != st.ssd_experts) { fail("union: reads not admitted to the RAM cache"); }
            if (pass == 1 && st.ssd_experts != 0) { fail("union: the repeated verify read from the drive"); }
        }
    }
    begin(sink.get(), 4);
    const auto again = run_row(f, sink.get(), 1, input[0].data(), &IDS[0][0][0], weights[0].data());
    std::printf("case=union_next_token cache_hits=%llu bit_identical=%d\n", (unsigned long long) again.stats.cache_hits,
        std::memcmp(again.out.data(), expected[0][0].data(), sizeof(float) * f.latent) == 0);
    if (again.stats.cache_hits != uint64_t(K) || std::memcmp(again.out.data(), expected[0][0].data(), sizeof(float) * f.latent) != 0) {
        fail("one-token decode after the union verify");
    }
    kimi_cpu_prefill_destroy(grouped);
    return failures;
}

int main() {
    try {
        int rule_failures = decode_token_rule_tests();
        test_resources::finite_envelope();
        fixture f; make_synthetic(f);
        const int64_t unit = int64_t(aligned(f.entries.begin()->second.raw_bytes)) * 3;
        std::mt19937 rng(5);
        std::uniform_real_distribution<float> in_dist(-1.0f, 1.0f), w_dist(0.05f, 1.0f);
        std::vector<float> input[2], weights[2];
        for (int li = 0; li < 2; ++li) {
            input[li].resize(size_t(NTOK) * f.latent); weights[li].resize(size_t(NTOK) * K);
            for (auto & v : input[li]) { v = in_dist(rng); }
            for (auto & v : weights[li]) { v = w_dist(rng); }
        }
        // reference: each token decoded alone, on a fresh sink (cold caches), one cache token per row
        std::vector<float> expected[2][NTOK];
        for (int t = 0; t < NTOK; ++t) {
            sink_ptr ref = make_sink(f, unit);
            begin(ref.get(), 1);
            for (int li = 0; li < 2; ++li) {
                expected[li][t] = run_row(f, ref.get(), li + 1, input[li].data() + size_t(t) * f.latent,
                    &IDS[li][t][0], weights[li].data() + size_t(t) * K).out;
            }
        }
        int failures = rule_failures + decode_sequence_tests(f, unit, input[0], weights[0]);
        for (const bool rows_api : { true, false }) {
            sink_ptr sink = make_sink(f, unit);
            // a warm-up token with experts outside the batch's unions sizes both layers' RAM-cache slots (production
            // sizes them at load), so the hinted next-layer prefetch has slots to read into
            begin(sink.get(), 1);
            for (int li = 0; li < 2; ++li) {
                run_row(f, sink.get(), li + 1, input[li].data(), &WARM[li][0], weights[li].data());
            }
            begin(sink.get(), 2);
            for (int li = 0; li < 2; ++li) {
                const int layer = li + 1;
                uint64_t misses = 0, hits = 0, later_hits = 0;
                for (int t = 0; t < NTOK; ++t) {
                    if (rows_api) { kimi_cpu_sink_decode_rows(sink.get(), layer, t, NTOK); }
                    if (t == 0 && layer == 1) {
                        // the next layer's union, as aeb_prefetch ranks it (row order, first appearance)
                        std::vector<int32_t> next;
                        for (int r = 0; r < NTOK; ++r) {
                            for (int j = 0; j < K; ++j) {
                                if (std::find(next.begin(), next.end(), IDS[1][r][j]) == next.end()) { next.push_back(IDS[1][r][j]); }
                            }
                        }
                        kimi_cpu_sink_prefetch_hint(sink.get(), 2, next.data(), int(next.size()));
                    }
                    const auto r = run_row(f, sink.get(), layer, input[li].data() + size_t(t) * f.latent,
                        &IDS[li][t][0], weights[li].data() + size_t(t) * K);
                    misses += r.stats.cache_misses; hits += r.stats.cache_hits;
                    if (t > 0) { later_hits += r.stats.cache_hits; }
                    const bool same = std::memcmp(r.out.data(), expected[li][t].data(), sizeof(float) * f.latent) == 0;
                    std::printf("case=rows%d layer=%d row=%d bit_identical=%d cache_hits=%llu cache_misses=%llu"
                        " read_requests=%llu read_bytes=%llu\n", rows_api ? 1 : 0, layer, t, same ? 1 : 0,
                        (unsigned long long) r.stats.cache_hits, (unsigned long long) r.stats.cache_misses,
                        (unsigned long long) r.stats.read_requests, (unsigned long long) r.stats.read_bytes);
                    if (!same) { ++failures; std::printf("FAIL: rows%d layer %d row %d differs from its single-token run\n", rows_api, layer, t); }
                }
                if (rows_api) { kimi_cpu_sink_decode_rows(sink.get(), layer == 2 ? -1 : layer, 0, layer == 2 ? 0 : NTOK); }
                const size_t u = union_size(li);
                std::printf("case=rows%d layer=%d union=%zu routes=%d misses=%llu hits=%llu later_row_hits=%llu\n",
                    rows_api ? 1 : 0, layer, u, NTOK * K, (unsigned long long) misses, (unsigned long long) hits,
                    (unsigned long long) later_hits);
                if (rows_api) {
                    // every distinct expert missed at most once (layer 2: some may come from the hinted prefetch)
                    if (misses > u || hits + misses != uint64_t(NTOK * K)) {
                        ++failures; std::printf("FAIL: rows layer %d: misses %llu > union %zu or hits+misses != routes\n",
                            layer, (unsigned long long) misses, u);
                    }
                    if (layer == 1 && misses != u) { ++failures; std::printf("FAIL: rows layer 1 misses != union\n"); }
                    if (layer == 2) {
                        std::printf("measurement=rows_layer2_prefetch union=%zu misses=%llu (union - misses = experts the"
                            " hinted prefetch read during layer 1's rows; timing-dependent, not asserted)\n", u,
                            (unsigned long long) misses);
                    }
                } else if (later_hits != 0) {
                    ++failures; std::printf("FAIL: control run without decode_rows had later-row hits\n");
                }
            }
            if (rows_api) {
                // the drafts were rejected: their selections leave the heat (no observable result but no failure)
                std::vector<int32_t> layer_ids, experts; std::vector<uint32_t> counts;
                for (int li = 0; li < 2; ++li) {
                    for (int t = 1; t < NTOK; ++t) {
                        for (int j = 0; j < K; ++j) { layer_ids.push_back(li + 1); experts.push_back(IDS[li][t][j]); counts.push_back(1); }
                    }
                }
                kimi_cpu_sink_heat_correct(sink.get(), layer_ids.data(), experts.data(), counts.data(), int(counts.size()));
                // the next token still decodes bit-identically after the correction
                begin(sink.get(), 3);
                const auto again = run_row(f, sink.get(), 1, input[0].data(), &IDS[0][0][0], weights[0].data());
                if (std::memcmp(again.out.data(), expected[0][0].data(), sizeof(float) * f.latent) != 0 || again.stats.cache_hits != K) {
                    ++failures; std::printf("FAIL: next token after heat correction (hits %llu)\n", (unsigned long long) again.stats.cache_hits);
                }
            }
        }
        failures += union_tests(f, unit, input, weights, expected);
#ifdef AE_TEST_HAVE_AEB
        std::printf("planner=aeb_plan (libverify_batch.a)\n");
#else
        std::printf("planner=test first-appearance (libverify_batch.a not linked)\n");
#endif
        std::printf("test-ae-verify-batch: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
        return failures ? 1 : 0;
    } catch (const test_resources::unavailable & e) {
        std::printf("test-ae-verify-batch: SKIP %s\n", e.what());
        return 77;
    } catch (const std::exception & e) {
        std::printf("test-ae-verify-batch: ERROR %s\n", e.what());
        return 1;
    }
}
