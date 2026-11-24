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

#define check(ok) do { if (!(ok)) { std::fprintf(stderr, "CHECK FAILED line %d: %s\n", __LINE__, #ok); std::abort(); } } while (0)

static ggml_backend_meta_split_state split(const ggml_tensor * tensor, void *) {
    if (tensor->ne[1] == heads) {
        return {GGML_BACKEND_SPLIT_AXIS_1, {6, 18}, {1}, 1};
    }
    if (tensor->ne[1] == kv_heads && tensor->ne[0] == width) {
        return {GGML_BACKEND_SPLIT_AXIS_1, {kv_heads / 2, kv_heads / 2}, {1}, 1};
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

static void store_kv(ggml_tensor * tensor, ggml_type kv_type, int seed) {
    auto data = pattern(width * kv_heads * kv_rows, seed);
    std::vector<unsigned char> bytes(ggml_nbytes(tensor));
    if (kv_type == GGML_TYPE_F16) {
        ggml_fp16_t * dst = reinterpret_cast<ggml_fp16_t *>(bytes.data());
        for (size_t i = 0; i < data.size(); ++i) {
            dst[i] = ggml_fp32_to_fp16(data[i]);
        }
    } else if (kv_type == GGML_TYPE_F32) {
        float * dst = reinterpret_cast<float *>(bytes.data());
        for (size_t i = 0; i < data.size(); ++i) {
            dst[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(data[i]));
        }
    } else {
        check(ggml_quantize_chunk(kv_type, data.data(), bytes.data(), 0, kv_rows, width * kv_heads, nullptr) == bytes.size());
    }
    ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
}

static std::vector<float> run(ggml_backend_t meta, ggml_backend_t cpu, int tokens, bool distributed, ggml_type kv_type = GGML_TYPE_Q8_0, bool kcur_3d_view = false) {
    auto * projections = context();
    auto * q = ggml_new_tensor_3d(projections, GGML_TYPE_F32, width, heads, tokens);
    auto * gate = ggml_new_tensor_2d(projections, GGML_TYPE_F32, width * heads, tokens);
    auto * k_new = kcur_3d_view
        ? ggml_new_tensor_3d(projections, GGML_TYPE_F32, width, kv_heads, tokens)
        : ggml_new_tensor_2d(projections, GGML_TYPE_F32, width * kv_heads, tokens);
    auto * v_new = kcur_3d_view
        ? ggml_new_tensor_3d(projections, GGML_TYPE_F32, width, kv_heads, tokens)
        : ggml_new_tensor_2d(projections, GGML_TYPE_F32, width * kv_heads, tokens);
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
    auto * k = ggml_new_tensor_2d(cache, kv_type, width * kv_heads, kv_rows);
    auto * v = ggml_new_tensor_2d(cache, kv_type, width * kv_heads, kv_rows);
    auto * rows = ggml_new_tensor_1d(cache, GGML_TYPE_I64, tokens);
    auto * mask = ggml_new_tensor_2d(cache, GGML_TYPE_F16, kv_rows, tokens);
    auto * cache_buf = ggml_backend_alloc_ctx_tensors(cache, cpu);
    check(cache_buf);
    store_kv(k, kv_type, 50);
    store_kv(v, kv_type, 60);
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
        auto * k_src = kcur_3d_view ? ggml_view_2d(ctx, k_new, width * kv_heads, tokens, k_new->nb[2], 0) : k_new;
        auto * v_src = kcur_3d_view ? ggml_view_2d(ctx, v_new, width * kv_heads, tokens, v_new->nb[2], 0) : v_new;
        ggml_build_forward_expand(graph, ggml_set_rows(ctx, k, k_src, rows));
        ggml_build_forward_expand(graph, ggml_set_rows(ctx, v, v_src, rows));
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

    // F16 host-KV grouped decode + 3D Kcur view_2d odd-token Meta regression (27B f16 262K h=6)
    // Note: untiled F16 use_ref accumulates in VKQ16 (FP16, ~6e-3 error) and casts Q to F16,
    // whereas grouped F16 decode accumulates in VKQ32 (FP32) and keeps Q in F32 (more accurate).
    // Compare against F32-cast-from-F16 reference (exact FP32 math on identical F16 KV values) < 1e-5,
    // AND against VKQ16 ref < 1e-2, AND Meta distributed diff < 1e-6.
    for (int tokens : {1, 2, 3, 5, 64}) {
        ggml_backend_cpu_set_use_ref(cpu, true);
        const auto ref_vkq16 = run(meta, cpu, tokens, false, GGML_TYPE_F16, true);
        const auto ref_f32   = run(meta, cpu, tokens, false, GGML_TYPE_F32, true);
        ggml_backend_cpu_set_use_ref(cpu, false);
        const auto candidate = run(meta, cpu, tokens, false, GGML_TYPE_F16, true);
        const auto dist_out  = run(meta, cpu, tokens, true,  GGML_TYPE_F16, true);
        float max_err_vkq16 = 0.0f, max_err_f32 = 0.0f, max_err_meta = 0.0f;
        for (size_t i = 0; i < candidate.size(); i++) {
            check(std::isfinite(candidate[i]) && std::isfinite(dist_out[i]));
            max_err_vkq16 = std::max(max_err_vkq16, std::abs(ref_vkq16[i] - candidate[i]));
            max_err_f32   = std::max(max_err_f32,   std::abs(ref_f32[i]   - candidate[i]));
            max_err_meta  = std::max(max_err_meta,  std::abs(candidate[i] - dist_out[i]));
        }
        std::printf("F16 grouped decode + 3D-Kcur Meta (%d rows): vs f32-exact %.9g, vs vkq16 %.9g, Meta diff %.9g\n",
                    tokens, max_err_f32, max_err_vkq16, max_err_meta);
        std::fflush(stdout);
        check(max_err_f32 < 1e-5f);
        check(max_err_vkq16 < 1e-2f);
        check(max_err_meta < 1e-6f);
    }

    test_split_state_reuse(meta, cpu);
    std::puts("Split-state cache reuse: exact output for both graphs");
    ggml_backend_free(meta);
    ggml_backend_free(cpu);
}
