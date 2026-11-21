#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr int width = 256;
constexpr int heads = 24;
constexpr int kv_heads = 4;
constexpr int kv_rows = 1024;
constexpr int output_width = 32;

static void check(bool ok) {
    if (!ok) std::abort();
}

static ggml_backend_meta_split_state split(const ggml_tensor * tensor, void *) {
    if (tensor->ne[1] == heads) {
        return {GGML_BACKEND_SPLIT_AXIS_1, {6, 18}, {1}, 1};
    }
    return {GGML_BACKEND_SPLIT_AXIS_0, {tensor->ne[0] / 4, tensor->ne[0] * 3 / 4}, {1}, 1};
}

static ggml_context * context() {
    return ggml_init({1 << 20, nullptr, true});
}

static std::vector<float> pattern(int size, int seed) {
    std::vector<float> data(size);
    for (int i = 0; i < size; i++) {
        data[i] = std::sin(float((i + seed) % 257) * 0.17f);
    }
    return data;
}

static void store(ggml_tensor * tensor, const std::vector<float>& data) {
    ggml_backend_tensor_set(tensor, data.data(), 0, data.size() * sizeof(float));
}

static void store_q8(ggml_tensor * tensor, int seed) {
    auto data = pattern(width * kv_heads * kv_rows, seed);
    std::vector<unsigned char> bytes(ggml_nbytes(tensor));
    check(ggml_quantize_chunk(GGML_TYPE_Q8_0, data.data(), bytes.data(), 0, kv_rows, width * kv_heads, nullptr) == bytes.size());
    ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
}

static std::vector<float> run(ggml_backend_t meta, ggml_backend_t cpu, int tokens, bool distributed) {
    auto * projections = context();
    auto * q = ggml_new_tensor_3d(projections, GGML_TYPE_F32, width, heads, tokens);
    auto * gate = ggml_new_tensor_2d(projections, GGML_TYPE_F32, width * heads, tokens);
    auto * k_new = ggml_new_tensor_2d(projections, GGML_TYPE_F32, width * kv_heads, tokens);
    auto * v_new = ggml_new_tensor_2d(projections, GGML_TYPE_F32, width * kv_heads, tokens);
    auto * output_weight = ggml_new_tensor_2d(projections, GGML_TYPE_F32, width * heads, output_width);
    auto * projection_buf = ggml_backend_alloc_ctx_tensors(projections, distributed ? meta : cpu);
    check(projection_buf);
    ggml_backend_buffer_set_usage(projection_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    store(output_weight, pattern(width * heads * output_width, 70));
    store(q, pattern(width * heads * tokens, 10));
    store(gate, pattern(width * heads * tokens, 20));
    store(k_new, pattern(width * kv_heads * tokens, 30));
    store(v_new, pattern(width * kv_heads * tokens, 40));

    auto * cache = context();
    auto * k = ggml_new_tensor_2d(cache, GGML_TYPE_Q8_0, width * kv_heads, kv_rows);
    auto * v = ggml_new_tensor_2d(cache, GGML_TYPE_Q8_0, width * kv_heads, kv_rows);
    auto * rows = ggml_new_tensor_1d(cache, GGML_TYPE_I64, tokens);
    auto * mask = ggml_new_tensor_2d(cache, GGML_TYPE_F16, kv_rows, tokens);
    auto * cache_buf = ggml_backend_alloc_ctx_tensors(cache, cpu);
    check(cache_buf);
    store_q8(k, 50);
    store_q8(v, 60);
    std::vector<int64_t> offsets(tokens);
    for (int i = 0; i < tokens; i++) offsets[i] = i;
    ggml_backend_tensor_set(rows, offsets.data(), 0, offsets.size() * sizeof(int64_t));
    std::vector<ggml_fp16_t> mask_data(kv_rows * tokens);
    for (int token = 0; token < tokens; token++) {
        const int valid = kv_rows - std::min(kv_rows / 2, (token + 1) * 17);
        for (int key = 0; key < kv_rows; key++) {
            mask_data[key + token * kv_rows] = ggml_fp32_to_fp16(key < valid ? 0.0f : -INFINITY);
        }
    }
    ggml_backend_tensor_set(mask, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));

    ggml_backend_t backends[] = {distributed ? meta : cpu, cpu};
    auto * sched = ggml_backend_sched_new(backends, nullptr, distributed ? 2 : 1, 1024, false, false);
    constexpr int batches = 2;
    const size_t values_per_batch = width * heads * tokens;
    std::vector<float> values(batches * values_per_batch);
    for (int batch = 0; batch < batches; ++batch) {
        const int active_rows = kv_rows * (batch + 1) / 2;
        auto * ctx = context();
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, ggml_set_rows(ctx, k, k_new, rows));
        ggml_build_forward_expand(graph, ggml_set_rows(ctx, v, v_new, rows));
        auto * projected_q = ggml_scale(ctx, q, 0.75f);
        ggml_backend_sched_set_tensor_backend(sched, projected_q, distributed ? meta : cpu);
        auto * host_q = ggml_cont(ctx, projected_q);
        ggml_backend_sched_set_tensor_backend(sched, host_q, cpu);
        host_q = ggml_permute(ctx, host_q, 0, 2, 1, 3);
        auto * k_heads = ggml_view_3d(ctx, k, width, active_rows, kv_heads, k->nb[1], ggml_row_size(k->type, width), 0);
        auto * v_heads = ggml_view_3d(ctx, v, width, active_rows, kv_heads, v->nb[1], ggml_row_size(v->type, width), 0);
        auto * batch_mask = ggml_view_2d(ctx, mask, active_rows, tokens, mask->nb[1], 0);
        batch_mask = ggml_cont(ctx, batch_mask);
        ggml_backend_sched_set_tensor_backend(sched, batch_mask, cpu);
        auto * attn = ggml_flash_attn_ext(ctx, host_q, k_heads, v_heads, batch_mask, 0.0625f, 0.0f, 0.0f);
        ggml_backend_sched_set_tensor_backend(sched, attn, cpu);
        auto * cont_gate = ggml_cont(ctx, gate);
        auto * sigmoid = ggml_sigmoid(ctx, cont_gate);
        auto * gated = ggml_mul(ctx, sigmoid, ggml_reshape_2d(ctx, attn, width * heads, tokens));
        if (distributed) {
            gated->flags |= GGML_TENSOR_FLAG_NO_INPLACE;
            ggml_backend_sched_set_tensor_backend(sched, cont_gate, meta);
            ggml_backend_sched_set_tensor_backend(sched, sigmoid, meta);
            ggml_backend_sched_set_tensor_backend(sched, gated, meta);
        }
        auto * out = ggml_mul_mat(ctx, output_weight, gated);
        ggml_set_output(gated);
        ggml_build_forward_expand(graph, out);
        check(ggml_backend_sched_alloc_graph(sched, graph));
        check(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(gated, values.data() + batch * values_per_batch, 0, values_per_batch * sizeof(float));
        ggml_backend_sched_reset(sched);
        ggml_free(ctx);
    }
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(cache_buf);
    ggml_free(cache);
    ggml_backend_buffer_free(projection_buf);
    ggml_free(projections);
    return values;
}

static void test_split_state_reuse(ggml_backend_t meta, ggml_backend_t cpu) {
    ggml_backend_t backends[] = {meta, cpu};
    auto * sched = ggml_backend_sched_new(backends, nullptr, 2, 1024, false, false);
    auto * inputs = context();
    auto * input = ggml_new_tensor_1d(inputs, GGML_TYPE_F32, width);
    auto * input_buf = ggml_backend_alloc_ctx_tensors(inputs, meta);
    check(input_buf);
    ggml_backend_buffer_set_usage(input_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    store(input, std::vector<float>(width, 1.0f));

    auto * ctx = context();
    for (int batch = 1; batch <= 2; ++batch) {
        auto * left = input;
        for (int depth = 0; depth < 512; ++depth) {
            left = ggml_scale(ctx, left, 1.0f);
        }
        // Change one branch while reusing tensor addresses from the first graph.
        auto * right = ggml_scale(ctx, input, float(batch));
        auto * output = ggml_add(ctx, left, right);
        auto * graph = ggml_new_graph_custom(ctx, 1024, false);
        ggml_build_forward_expand(graph, output);
        check(ggml_backend_sched_alloc_graph(sched, graph));
        check(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
        float values[width];
        ggml_backend_tensor_get(output, values, 0, sizeof(values));
        for (float value : values) {
            check(value == float(batch + 1));
        }
        ggml_backend_sched_reset(sched);
        ggml_reset(ctx);
    }

    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_buffer_free(input_buf);
    ggml_free(inputs);
}

int main() {
    auto * cpu = ggml_backend_cpu_init();
    // Simulate device-only buffers backed by CPU allocations.
    struct ggml_backend_buffer_type device_buft = *ggml_backend_cpu_buffer_type();
    struct ggml_backend_device device = *ggml_backend_get_device(cpu);
    device_buft.iface.is_host = [](ggml_backend_buffer_type_t) { return false; };
    device_buft.device = &device;
    device.context = &device_buft;
    device.iface.get_buffer_type = [](ggml_backend_dev_t dev) {
        return static_cast<ggml_backend_buffer_type_t>(dev->context);
    };
    ggml_backend_dev_t devs[] = {&device, &device};
    auto * meta = ggml_backend_dev_init(ggml_backend_meta_device(devs, 2, split, nullptr), nullptr);
    for (int tokens : {1, 3, 64}) {
        const auto want = run(meta, cpu, tokens, false);
        const auto actual = run(meta, cpu, tokens, true);
        float max_diff = 0.0f;
        for (size_t i = 0; i < actual.size(); i++) {
            check(std::isfinite(actual[i]));
            max_diff = std::max(max_diff, std::abs(want[i] - actual[i]));
        }
        std::printf("Qwen geometry with %d query rows: max error %.9g\n", tokens, max_diff);
        check(max_diff < 1e-6f);
    }
    for (int tokens : {1, 2, 3, 64}) {
        ggml_backend_cpu_set_use_ref(cpu, true);
        const auto reference = run(meta, cpu, tokens, false);
        ggml_backend_cpu_set_use_ref(cpu, false);
        const auto candidate = run(meta, cpu, tokens, false);
        float max_error = 0.0f;
        for (size_t i = 0; i < candidate.size(); i++) {
            check(std::isfinite(candidate[i]));
            max_error = std::max(max_error, std::abs(reference[i] - candidate[i]));
        }
        std::printf("CPU attention with %d query rows versus untiled reference: max error %.9g\n", tokens, max_error);
        check(max_error < 1e-5f);
    }

    test_split_state_reuse(meta, cpu);
    std::puts("Split-state cache reuse: exact output for both graphs");
    ggml_backend_free(meta);
    ggml_backend_free(cpu);
}
