#include "llama-hot-experts.h"

#include "llama-hot-experts-plan.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>

#ifndef _WIN32
#include <unistd.h>
#endif

llama_hot_experts_source::~llama_hot_experts_source() {
#ifndef _WIN32
    for (int fd : fds) {
        if (fd >= 0) {
            close(fd);
        }
    }
#endif
}

struct llama_hot_experts::impl {
    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
};

llama_hot_experts::llama_hot_experts() : pimpl(std::make_unique<impl>()) {}
llama_hot_experts::~llama_hot_experts() = default;

const llama_hot_experts::layer * llama_hot_experts::get_layer(int32_t il) const {
    if (il < 0 || (size_t) il >= layers.size() || layers[il].n_hot == 0) {
        return nullptr;
    }
    return &layers[il];
}

ggml_tensor * llama_hot_experts::get_experts(const ggml_tensor * w, bool peer) const {
    const auto & copies = peer ? peer_experts : experts;
    const auto it = copies.find(w);
    return it == copies.end() ? nullptr : it->second;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_hot_experts::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & buf : pimpl->bufs) {
        res[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
    }
    return res;
}

namespace {

// the summary lines are logged as warnings so that llama-server prints them at its default verbosity (its INFO lines
// from libllama are not shown); the per-layer lines are INFO

std::mutex g_hot_experts_mutex;

// the routed expert tensors of a layer, as build_moe_ffn reads them
std::vector<ggml_tensor *> hot_layer_experts(const llama_layer & l) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { l.ffn_up_exps, l.ffn_gate_exps, l.ffn_down_exps, l.ffn_gate_up_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

bool hot_is_cpu_resident(const ggml_tensor * t) {
    if (t->buffer == nullptr) {
        return false;
    }
    if (ggml_backend_buffer_is_host(t->buffer)) {
        return true;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
    return dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
}

size_t hot_env_mib(const char * name, size_t def) {
    const char * v = getenv(name);
    if (v == nullptr || *v == '\0') {
        return def;
    }
    errno = 0;
    char * end = nullptr;
    const long long x = std::strtoll(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || x < 0) {
        throw std::runtime_error(std::string(name) + "=\"" + v + "\" is not a non-negative integer");
    }
    return (size_t) x;
}

double mib(size_t bytes) {
    return bytes/1024.0/1024.0;
}

struct hot_gpu {
    ggml_backend_dev_t         dev;
    ggml_backend_t             backend;
    ggml_backend_buffer_type_t buft;
};

// the device copy reads the same expert bytes as the host tensor: from the host tensor when its layout is the file's,
// from the model file otherwise (a repacked CPU buffer)
void hot_read_expert(const llama_model & model, const ggml_tensor * t, int32_t e, uint8_t * dst) {
    const size_t size = t->nb[2];
    if (ggml_backend_buffer_is_host(t->buffer)) {
        memcpy(dst, (const uint8_t *) t->data + (size_t) e*size, size);
        return;
    }
#ifndef _WIN32
    if (model.hot_experts_src) {
        const auto it = model.hot_experts_src->where.find(t);
        if (it != model.hot_experts_src->where.end()) {
            const int fd = model.hot_experts_src->fds[it->second.first];
            size_t done = 0;
            const size_t offs = it->second.second + (size_t) e*size;
            while (done < size) {
                const ssize_t n = pread(fd, dst + done, size - done, (off_t) (offs + done));
                if (n < 0 && errno == EINTR) {
                    continue;
                }
                if (n <= 0) {
                    throw std::runtime_error(std::string("failed to read expert ") + std::to_string(e) + " of " + t->name +
                        " from the model file: " + (n < 0 ? strerror(errno) : "unexpected end of file"));
                }
                done += (size_t) n;
            }
            return;
        }
    }
#endif
    throw std::runtime_error(std::string("no readable source for ") + t->name);
}

bool hot_readable(const llama_model & model, const ggml_tensor * t) {
    if (ggml_backend_buffer_is_host(t->buffer)) {
        return true;
    }
#ifndef _WIN32
    return model.hot_experts_src && model.hot_experts_src->where.count(t) > 0;
#else
    return false;
#endif
}

// whether backend runs the two-pass ops of a hot tensor for single-token decode and for a large batch
bool hot_supported(ggml_backend_t backend, ggml_tensor * hot, ggml_tensor * hot_map, int64_t n_used) {
    ggml_init_params params = {
        /*.mem_size   =*/ 16*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }
    for (int64_t n_tokens : { (int64_t) 1, (int64_t) 3, (int64_t) 512 }) {
        ggml_tensor * ids  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_used*n_tokens);
        ggml_tensor * slots = ggml_get_rows(ctx.get(), hot_map, ids);
        if (!ggml_backend_supports_op(backend, slots)) {
            return false;
        }
        ggml_tensor * b    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, hot->ne[0], n_used, n_tokens);
        ggml_tensor * ids2 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_used, n_tokens);
        ggml_tensor * mm   = ggml_mul_mat_id(ctx.get(), hot, b, ids2);
        if (!ggml_backend_supports_op(backend, mm)) {
            return false;
        }
    }
    return true;
}

// the ranking, read whole
std::string hot_read_file(const char * path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error(std::string("cannot open the ranking ") + path);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::shared_ptr<llama_hot_experts> hot_create(
        const llama_model & model,
        const std::vector<ggml_backend_t> & backends,
        const std::map<ggml_backend_buffer_type_t, size_t> & used,
        const char * path) {
    auto res = std::make_shared<llama_hot_experts>();
    const auto & hparams = model.hparams;
    const int32_t n_layer = (int32_t) model.layers.size();
    res->layers.resize(n_layer);

    if (model.no_alloc()) {
        LLAMA_LOG_INFO("llama_hot_experts: model loaded without data (no_alloc), hot-expert pin skipped\n");
        return res;
    }
    if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        throw std::runtime_error("tensor split mode is not supported");
    }
    if (hparams.n_expert == 0 || hparams.n_expert_used_max() == 0) {
        throw std::runtime_error("not a MoE model");
    }
    const int64_t n_used = hparams.n_expert_used_max();

    const auto ranking = llama_hot_experts_parse(hot_read_file(path));
    LLAMA_LOG_WARN("llama_hot_experts: ranking %s: %zu entries\n", path, ranking.size());

    // the GPUs of the context, in order: device index i of AE_HOT_EXPERTS_DEVICE is gpus[i]
    std::vector<hot_gpu> gpus;
    for (ggml_backend_t backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        const auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            gpus.push_back({ dev, backend, ggml_backend_dev_buffer_type(dev) });
        }
    }
    if (gpus.empty()) {
        throw std::runtime_error("no GPU backend");
    }
    const int32_t n_gpu = (int32_t) gpus.size();

    // the device of each layer's hot experts
    std::vector<int32_t> layer_dev;
    {
        const char * def = getenv("AE_HOT_EXPERTS_DEVICE");
        const bool by_layer = def != nullptr && strcmp(def, "layer") == 0;
        int32_t def_dev = 0;
        if (def != nullptr && *def != '\0' && !by_layer) {
            char * end = nullptr;
            const long v = std::strtol(def, &end, 10);
            if (end == def || *end != '\0' || v < 0 || v >= n_gpu) {
                throw std::runtime_error(std::string("AE_HOT_EXPERTS_DEVICE=\"") + def + "\" is not \"layer\" or a GPU index below " + std::to_string(n_gpu));
            }
            def_dev = (int32_t) v;
        }
        const char * map = getenv("AE_HOT_EXPERTS_DEVICE_MAP");
        // -1 marks the layers without an explicit map entry
        layer_dev = llama_hot_experts_parse_device_map(map ? map : "", n_layer, -1, n_gpu);
        for (int32_t il = 0; il < n_layer; ++il) {
            if (layer_dev[il] >= 0) {
                continue; // an explicit map entry wins
            }
            if (!by_layer) {
                layer_dev[il] = def_dev;
            } else {
                ggml_backend_dev_t dev = model.dev_layer(il);
                const auto it = std::find_if(gpus.begin(), gpus.end(), [&](const hot_gpu & g) { return g.dev == dev; });
                layer_dev[il] = it == gpus.end() ? -1 : (int32_t) (it - gpus.begin());
            }
        }
    }

    // the budget of each GPU: what this context leaves of it, less the margin, at most AE_HOT_EXPERTS_MIB
    const size_t margin = hot_env_mib("AE_HOT_EXPERTS_MARGIN_MIB", 1536)*1024*1024;
    const size_t cap    = hot_env_mib("AE_HOT_EXPERTS_MIB", 0)*1024*1024; // 0 = no cap
    std::vector<size_t> budgets(n_gpu, 0);
    for (int32_t id = 0; id < n_gpu; ++id) {
        size_t free  = 0;
        size_t total = 0;
        ggml_backend_dev_memory(gpus[id].dev, &free, &total);
        const auto it_used = used.find(gpus[id].buft);
        const size_t ours = it_used == used.end() ? 0 : it_used->second;
        // the reported free memory may not count allocations that were not written yet: also bound it by what is known
        size_t avail = free;
        if (total > 0) {
            avail = std::min(avail, total > ours ? total - ours : 0);
        }
        budgets[id] = avail > margin ? avail - margin : 0;
        if (cap > 0) {
            budgets[id] = std::min(budgets[id], cap);
        }
        LLAMA_LOG_WARN("llama_hot_experts: %s: budget %.0f MiB (free %.0f of %.0f MiB, this context %.0f MiB, margin %.0f MiB, cap %s)\n",
            ggml_backend_dev_name(gpus[id].dev), mib(budgets[id]), mib(free), mib(total), mib(ours), mib(margin),
            cap > 0 ? (std::to_string(cap >> 20) + " MiB").c_str() : "none");
    }

    // the layers that can be pinned: every routed expert tensor in host memory and readable in the file's layout
    std::vector<llama_hot_plan_layer> plan_layers(n_layer);
    for (int32_t il = 0; il < n_layer; ++il) {
        auto & pl = plan_layers[il];
        const auto ts = hot_layer_experts(model.layers[il]);
        pl.device = layer_dev[il];
        if (ts.empty()) {
            continue;
        }
        pl.n_expert = (int32_t) ts[0]->ne[2];
        pl.eligible = true;
        size_t n_tensors = 0;
        for (const ggml_tensor * t : ts) {
            if (t->ne[2] != pl.n_expert || t->ne[3] != 1 || !ggml_is_contiguous(t) || !hot_is_cpu_resident(t) ||
                    !hot_readable(model, t) || model.hdmd.rot.count(t) > 0) {
                pl.eligible = false;
                break;
            }
            pl.expert_bytes += t->nb[2];
            n_tensors++;
        }
        if (pl.device >= 0) {
            const size_t align = ggml_backend_buft_get_alignment(gpus[pl.device].buft);
            // padding of each tensor (alignment and the device's row padding), and the slot map
            pl.overhead = n_tensors*(align + 64*1024) + align + pl.n_expert*sizeof(int32_t);
        }
    }

    const int32_t k_max = (int32_t) hot_env_mib("AE_HOT_EXPERTS_K", 0);
    const int32_t k_min = std::max<int32_t>(1, (int32_t) hot_env_mib("AE_HOT_EXPERTS_MIN_K", 1));
    const auto plan = llama_hot_experts_plan(ranking, plan_layers, budgets, k_max, k_min);

    LLAMA_LOG_WARN("llama_hot_experts: skipped ranking entries: %zu invalid/repeated, %zu of layers not pinnable "
        "(experts not in host memory, or no device), %zu over AE_HOT_EXPERTS_K=%d, %zu over budget, %zu of layers below AE_HOT_EXPERTS_MIN_K=%d\n",
        plan.n_invalid, plan.n_ineligible, plan.n_over_k, k_max, plan.n_over_budget, plan.n_dropped_min_k, k_min);

    // the device tensors
    std::vector<size_t> n_tensors_dev(n_gpu, 0);
    size_t n_tensors_host = 0;
    for (int32_t il = 0; il < n_layer; ++il) {
        if (!plan.hot[il].empty()) {
            n_tensors_dev[plan_layers[il].device] += hot_layer_experts(model.layers[il]).size() + 1;
            n_tensors_host++;
        }
    }
    if (n_tensors_host == 0) {
        LLAMA_LOG_WARN("llama_hot_experts: no expert pinned (no CPU-resident MoE layer in the ranking, or no budget), hot-expert pin off\n");
        return res;
    }

    auto init_ctx = [](size_t n) {
        ggml_init_params params = {
            /*.mem_size   =*/ n*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            throw std::runtime_error("failed to create the hot experts context");
        }
        return ctx;
    };

    std::vector<ggml_context *> ctx_dev(n_gpu, nullptr);
    for (int32_t id = 0; id < n_gpu; ++id) {
        if (n_tensors_dev[id] > 0) {
            res->pimpl->ctxs.push_back(init_ctx(n_tensors_dev[id]));
            ctx_dev[id] = res->pimpl->ctxs.back().get();
        }
    }
    res->pimpl->ctxs.push_back(init_ctx(n_tensors_host));
    ggml_context * ctx_host = res->pimpl->ctxs.back().get();

    struct pin {
        const ggml_tensor * src;
        ggml_tensor * hot;
    };
    std::vector<std::vector<pin>> pins(n_layer);
    for (int32_t il = 0; il < n_layer; ++il) {
        const auto & hot = plan.hot[il];
        if (hot.empty()) {
            continue;
        }
        ggml_context * ctx = ctx_dev[plan_layers[il].device];
        for (ggml_tensor * t : hot_layer_experts(model.layers[il])) {
            ggml_tensor * h = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], (int64_t) hot.size());
            GGML_ASSERT(h->nb[2] == t->nb[2]);
            ggml_format_name(h, "hotx.%s", t->name);
            pins[il].push_back({ t, h });
        }
        auto & l = res->layers[il];
        l.n_hot   = (int32_t) hot.size();
        l.hot_map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, plan_layers[il].n_expert);
        ggml_format_name(l.hot_map, "hotx.hot_map-%d", il);
        l.cold_map = ggml_new_tensor_2d(ctx_host, GGML_TYPE_I32, 1, plan_layers[il].n_expert);
        ggml_format_name(l.cold_map, "hotx.cold_map-%d", il);
    }

    std::vector<size_t> buf_size_dev(n_gpu, 0);
    for (int32_t id = 0; id < n_gpu; ++id) {
        if (ctx_dev[id] == nullptr) {
            continue;
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev[id], gpus[id].buft);
        if (buf == nullptr) {
            throw std::runtime_error(std::string("failed to allocate ") + std::to_string(plan.used[id] >> 20) +
                " MiB of hot experts on " + ggml_backend_dev_name(gpus[id].dev) + " (lower AE_HOT_EXPERTS_MIB)");
        }
        ggml_backend_buffer_clear(buf, 0);
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        buf_size_dev[id] = ggml_backend_buffer_get_size(buf);
        res->pimpl->bufs.emplace_back(buf);
    }
    {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_host, ggml_backend_cpu_buffer_type());
        if (buf == nullptr) {
            throw std::runtime_error("failed to allocate the hot experts' host maps");
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        res->pimpl->bufs.emplace_back(buf);
    }

    // check the device runs the hot pass of each layer before any graph uses it
    for (int32_t il = 0; il < n_layer; ++il) {
        auto & l = res->layers[il];
        if (l.n_hot == 0) {
            continue;
        }
        for (const pin & p : pins[il]) {
            if (!hot_supported(gpus[plan_layers[il].device].backend, p.hot, l.hot_map, n_used)) {
                throw std::runtime_error(std::string(ggml_backend_dev_name(gpus[plan_layers[il].device].dev)) +
                    " does not run MUL_MAT_ID/GET_ROWS on " + ggml_type_name(p.hot->type) + " experts of layer " + std::to_string(il));
            }
        }
    }

    // copy the experts and fill the maps
    std::vector<uint8_t> stage;
    std::vector<int32_t> hot_map;
    std::vector<int32_t> cold_map;
    size_t n_pinned = 0;
    int32_t n_layers = 0;
    double routes_all = 0.0;    // ranked routes of the pinned layers
    double routes_pinned = 0.0; // of which on the device
    for (int32_t il = 0; il < n_layer; ++il) {
        auto & l = res->layers[il];
        if (l.n_hot == 0) {
            continue;
        }
        const auto & hot = plan.hot[il];
        for (const pin & p : pins[il]) {
            const size_t size = p.src->nb[2];
            stage.resize(size*hot.size());
            for (size_t s = 0; s < hot.size(); ++s) {
                hot_read_expert(model, p.src, hot[s], stage.data() + s*size);
            }
            ggml_backend_tensor_set(p.hot, stage.data(), 0, stage.size());
            res->experts[p.src] = p.hot;
        }
        const int32_t n_expert = plan_layers[il].n_expert;
        hot_map.assign(n_expert, -1);
        cold_map.resize(n_expert);
        for (int32_t e = 0; e < n_expert; ++e) {
            cold_map[e] = e;
        }
        for (size_t s = 0; s < hot.size(); ++s) {
            hot_map[hot[s]]  = (int32_t) s;
            cold_map[hot[s]] = -1;
        }
        ggml_backend_tensor_set(l.hot_map,  hot_map.data(),  0, ggml_nbytes(l.hot_map));
        ggml_backend_tensor_set(l.cold_map, cold_map.data(), 0, ggml_nbytes(l.cold_map));

        // the share of the layer's ranked routes now on the device (when the ranking has counts)
        double all = 0.0;
        double pinned = 0.0;
        for (const auto & e : ranking) {
            if (e.layer == il) {
                all += e.count;
            }
        }
        for (const auto & e : ranking) {
            if (e.layer == il && hot_map[e.expert] >= 0) {
                pinned += e.count;
            }
        }
        LLAMA_LOG_INFO("llama_hot_experts: layer %3d: %3d of %d experts on %s, %.1f%% of the layer's ranked routes\n",
            il, l.n_hot, n_expert, ggml_backend_dev_name(gpus[plan_layers[il].device].dev), all > 0.0 ? 100.0*pinned/all : 0.0);
        n_pinned += hot.size();
        n_layers++;
        routes_all    += all;
        routes_pinned += pinned;
    }
    res->n_layers_hot = n_layers;

    for (int32_t id = 0; id < n_gpu; ++id) {
        if (ctx_dev[id] != nullptr) {
            LLAMA_LOG_WARN("llama_hot_experts: %s: %.2f MiB of hot experts (plan %.2f MiB)\n", ggml_backend_dev_name(gpus[id].dev),
                mib(buf_size_dev[id]), mib(plan.used[id]));
        }
    }
    LLAMA_LOG_WARN("llama_hot_experts: pinned %zu experts of %d layers (%.1f%% of their ranked routes); "
        "these layers run their routed experts as a device pass plus a host pass\n",
        n_pinned, n_layers, routes_all > 0.0 ? 100.0*routes_pinned/routes_all : 0.0);
    return res;
}

// Flash-Next keeps its full expert bank on the host. Copy a disjoint subset to each
// GPU at startup, then send each route to its assigned device or the host.
std::shared_ptr<llama_hot_experts> split_create(
        const llama_model & model,
        const std::vector<ggml_backend_t> & backends,
        const std::map<ggml_backend_buffer_type_t, size_t> & used) {
    if (model.no_alloc() || model.arch != LLM_ARCH_QWEN4EXP) {
        throw std::runtime_error("static expert split needs a loaded Qwen3.8 Flash-Next model");
    }

    std::array<hot_gpu, 2> gpus{};
    for (auto backend : backends) {
        auto dev = ggml_backend_get_device(backend);
        if (!dev) {
            continue;
        }
        const std::string name = ggml_backend_dev_name(dev);
        for (int d = 0; d < 2; ++d) {
            if (name == "SYCL" + std::to_string(d)) {
                gpus[d] = { dev, backend, ggml_backend_dev_buffer_type(dev) };
            }
        }
    }
    if (!gpus[0].dev || !gpus[1].dev) {
        throw std::runtime_error("static expert split requires SYCL0 and SYCL1");
    }
    const size_t cap_mib = hot_env_mib("AE_STATIC_EXPERT_GPU0_MIB", 0);
    if (cap_mib == 0 || cap_mib > 10240) {
        throw std::runtime_error("set AE_STATIC_EXPERT_GPU0_MIB to the GPU0 process budget (1..10240 MiB)");
    }

    const int32_t n_layer = model.hparams.n_layer();
    const int32_t n_expert = model.hparams.n_expert;
    size_t bytes_per_expert = 0;
    size_t n_matrices = 0;
    std::vector<std::vector<ggml_tensor *>> weights;
    for (int32_t il = 0; il < n_layer; ++il) {
        auto tensors = hot_layer_experts(model.layers[il]);
        if (tensors.empty()) {
            throw std::runtime_error("static expert split needs routed expert weights at every trunk layer");
        }
        for (const auto * t : tensors) {
            if (t->ne[2] != n_expert || t->ne[3] != 1 || !ggml_is_contiguous(t) ||
                    !hot_is_cpu_resident(t) || !hot_readable(model, t) ||
                    model.hdmd.rot.count(t) > 0 || model.prec_policy.prec_src1.count(t) > 0) {
                throw std::runtime_error(std::string("static expert split requires ordinary CPU experts: ") + t->name);
            }
            bytes_per_expert += t->nb[2];
        }
        n_matrices += tensors.size();
        weights.push_back(std::move(tensors));
    }
    if (n_expert < 2 || bytes_per_expert == 0) {
        throw std::runtime_error("static expert split needs at least two experts");
    }

    constexpr size_t MiB = 1024 * 1024;
    std::array<size_t, 2> budget{};
    std::array<int32_t, 2> capacity{};
    for (int d = 0; d < 2; ++d) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(gpus[d].dev, &free, &total);
        const auto it = used.find(gpus[d].buft);
        const size_t ours = it == used.end() ? 0 : it->second;
        const size_t cap = d == 0 ? cap_mib * MiB : total;
        const size_t available = std::min(free, cap > ours ? cap - ours : 0);
        // Extra graph inputs, scratch, driver allocations and potential draft context.
        const size_t reserve = 1024 * MiB;
        budget[d] = available > reserve ? available - reserve : 0;
        capacity[d] = (int32_t) std::min<size_t>(n_expert, budget[d] / bytes_per_expert);
    }

    // Allow per-tensor alignment, padding and the slot maps in each fixed allocation.
    for (int d = 0; d < 2; ++d) {
        capacity[d] = std::max(0, capacity[d] - 1);
    }
    const int32_t total_slots = std::min(n_expert, capacity[0] + capacity[1]);
    const int32_t low = std::max(1, total_slots - capacity[1]);
    const int32_t high = std::min(total_slots - 1, capacity[0]);
    if (low > high) {
        throw std::runtime_error("static expert split needs room for expert slots on both devices");
    }
    const int32_t cut = std::clamp(total_slots / 2, low, high);
    const std::array<int32_t, 2> count = { cut, total_slots - cut };

    const char * path = getenv("AE_HOT_EXPERTS");
    if (path == nullptr || *path == '\0') {
        throw std::runtime_error("static expert split requires AE_HOT_EXPERTS with a route ranking");
    }
    std::vector<std::vector<int32_t>> rank(n_layer);
    std::vector<std::vector<bool>> seen(n_layer, std::vector<bool>(n_expert));
    for (const auto & entry : llama_hot_experts_parse(hot_read_file(path))) {
        if (entry.layer >= 0 && entry.layer < n_layer && entry.expert >= 0 && entry.expert < n_expert &&
                !seen[entry.layer][entry.expert]) {
            rank[entry.layer].push_back(entry.expert);
            seen[entry.layer][entry.expert] = true;
        }
    }

    std::vector<std::array<std::vector<int32_t>, 2>> assignments(n_layer);
    std::vector<std::vector<int32_t>> cold(n_layer, std::vector<int32_t>(n_expert));
    for (int32_t il = 0; il < n_layer; ++il) {
        if (rank[il].empty()) {
            throw std::runtime_error("missing route ranking for trunk layer " + std::to_string(il));
        }
        for (int32_t e = 0; e < n_expert; ++e) {
            cold[il][e] = e;
            if (!seen[il][e]) {
                rank[il].push_back(e);
            }
        }
        // Alternate the high-ranked routes in proportion to each card's capacity.
        for (int32_t i = 0; i < total_slots; ++i) {
            const int d = ((i + 1) * count[0] / total_slots > i * count[0] / total_slots) ? 0 : 1;
            const int32_t expert = rank[il][i];
            assignments[il][d].push_back(expert);
            cold[il][expert] = -1;
        }
    }

    auto res = std::make_shared<llama_hot_experts>();
    res->layers.resize(n_layer);
    if (total_slots < n_expert) {
        ggml_context_ptr ctx(ggml_init({ n_layer*ggml_tensor_overhead(), nullptr, true }));
        if (!ctx) {
            throw std::runtime_error("could not create the CPU expert map context");
        }
        for (int32_t il = 0; il < n_layer; ++il) {
            auto * map = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, n_expert);
            ggml_format_name(map, "speed.cold_map-%d", il);
            res->layers[il].cold_map = map;
        }
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        if (!buf) {
            throw std::runtime_error("could not allocate CPU expert maps");
        }
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int32_t il = 0; il < n_layer; ++il) {
            auto * map = res->layers[il].cold_map;
            ggml_backend_tensor_set(map, cold[il].data(), 0, ggml_nbytes(map));
        }
        res->pimpl->ctxs.emplace_back(std::move(ctx));
        res->pimpl->bufs.emplace_back(std::move(buf));
    }
    for (int d = 0; d < 2; ++d) {
        ggml_context_ptr ctx(ggml_init({ (n_matrices + n_layer)*ggml_tensor_overhead(), nullptr, true }));
        if (!ctx) {
            throw std::runtime_error("could not create static expert metadata context");
        }
        auto & copies = d == 0 ? res->experts : res->peer_experts;
        for (int32_t il = 0; il < n_layer; ++il) {
            auto & layer = res->layers[il];
            auto * map = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, n_expert);
            ggml_format_name(map, "speed.expert_map%d-%d", d, il);
            if (d == 0) {
                layer.n_hot = count[d];
                layer.hot_map = map;
            } else {
                layer.peer_map = map;
            }
            for (const auto * t : weights[il]) {
                auto * copy = ggml_new_tensor_3d(ctx.get(), t->type, t->ne[0], t->ne[1], count[d]);
                ggml_format_name(copy, "speed%d.%s", d, t->name);
                copies.emplace(t, copy);
            }
        }
        const size_t bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), gpus[d].buft);
        if (bytes > budget[d]) {
            throw std::runtime_error("static expert split exceeds the aligned buffer budget on SYCL" + std::to_string(d));
        }
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), gpus[d].buft));
        if (!buf) {
            throw std::runtime_error("could not allocate static experts on SYCL" + std::to_string(d));
        }
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<int32_t> remap(n_expert);
        std::vector<uint8_t> staging;
        for (int32_t il = 0; il < n_layer; ++il) {
            const auto & layer = res->layers[il];
            auto * map = d == 0 ? layer.hot_map : layer.peer_map;
            const auto & assigned = assignments[il][d];
            std::fill(remap.begin(), remap.end(), -1);
            for (int32_t s = 0; s < count[d]; ++s) {
                remap[assigned[s]] = s;
            }
            ggml_backend_tensor_set(map, remap.data(), 0, ggml_nbytes(map));
            for (const auto * t : weights[il]) {
                auto * copy = copies.at(t);
                if (!hot_supported(gpus[d].backend, copy, map, model.hparams.n_expert_used_max())) {
                    throw std::runtime_error(std::string("static split backend does not support ") + t->name);
                }
                const size_t stride = t->nb[2];
                staging.resize(count[d] * stride);
                for (int32_t s = 0; s < count[d]; ++s) {
                    hot_read_expert(model, t, assigned[s], staging.data() + s * stride);
                }
                ggml_backend_tensor_set(copy, staging.data(), 0, staging.size());
            }
        }

        res->pimpl->ctxs.emplace_back(std::move(ctx));
        res->pimpl->bufs.emplace_back(std::move(buf));
        LLAMA_LOG_WARN("llama_expert_split: SYCL%d %d slots per trunk layer, %.1f MiB\n", d, count[d], mib(bytes));
    }
    res->n_layers_hot = n_layer;
    LLAMA_LOG_WARN("llama_expert_split: active on %d trunk layers, partition GPU0/GPU1/CPU %d/%d/%d\n",
            n_layer, count[0], count[1], n_expert-total_slots);
    return res;
}

} // namespace

bool llama_hot_experts_enabled() {
    const char * path = getenv("AE_HOT_EXPERTS");
    const char * split = getenv("AE_STATIC_EXPERT_SPLIT");
    return (path != nullptr && *path != '\0') || (split != nullptr && strcmp(split, "1") == 0);
}

bool llama_hot_experts_init(
        const llama_model & model,
        const std::vector<ggml_backend_t> & backends,
        const std::map<ggml_backend_buffer_type_t, size_t> & used) {
    if (!llama_hot_experts_enabled()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_hot_experts_mutex);
    if (model.hot_experts) {
        return false; // another context of the model made it (or failed to)
    }
    try {
        const char * split = getenv("AE_STATIC_EXPERT_SPLIT");
        if (split != nullptr && strcmp(split, "1") == 0) {
            model.hot_experts = split_create(model, backends, used);
        } else {
            model.hot_experts = hot_create(model, backends, used, getenv("AE_HOT_EXPERTS"));
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("llama_hot_experts: %s; hot-expert pin disabled\n", err.what());
        model.hot_experts = std::make_shared<llama_hot_experts>();
        return false;
    }
    return model.hot_experts->n_layers() > 0;
}
