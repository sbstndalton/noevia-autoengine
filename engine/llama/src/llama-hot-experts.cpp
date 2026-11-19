#include "llama-hot-experts.h"

#include "llama-hot-experts-plan.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <thread>
#include <tuple>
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

// ---------------------------------------------------------------------------------------------------------------------
// expert tiers (research/EXPERT-TIERS.md): runtime state

namespace {

struct xtier_op_data {
    const int32_t * cold_map = nullptr;
    float         * heat     = nullptr;
    const int8_t  * tier_of  = nullptr;
    uint64_t      * routes   = nullptr;
    int32_t         n_expert = 0;
};

struct xtier_layer {
    int32_t il = -1;
    llama_xtier_layer_state st;
    std::vector<int32_t> cold_map;     // host: e if the expert is on the host, -1 if resident in a tier
    std::vector<float>   heat;         // decayed route counts
    std::vector<int32_t> map[2];       // host mirror of the tier maps
    std::vector<int32_t> slot_of[2];   // [n_expert] slot of the expert in the tier, -1
    std::vector<int32_t> free_list[2]; // free slots of the tier
    std::vector<std::pair<const ggml_tensor *, ggml_tensor *>> tensors[2]; // (host expert tensor, its tier slots)
    bool dirty[2] = { false, false };
    int32_t unmapped[2] = { -1, -1 }; // the map value of an expert not in the tier: -1, or the zero slot (AE_EXPERT_ZERO_SLOT=1)
    uint64_t routes[3] = { 0, 0, 0 };  // routes served by tier 0, tier 1, host (counted by the graph op)
    xtier_op_data op;
};

struct xtier_job {
    xtier_layer * layer;
    llama_xtier_move m;
    int32_t slot;
};

} // namespace

struct llama_xtier_runtime {
    const llama_model * model = nullptr;
    std::vector<std::unique_ptr<xtier_layer>> layers; // the tiered layers
    std::string dev_name[2];

    // settings
    int64_t rerank_tokens = 8;
    double  half_life     = 256.0;
    int32_t max_fill      = 512;
    int32_t max_swap      = 32;
    float   hyst          = 0.25f;
    int64_t report_tokens = 4096;
    std::string dump_path;

    // counters (main thread)
    int64_t since_rerank = 0;
    int64_t since_report = 0;
    int64_t tokens       = 0;
    size_t  rr_layer     = 0; // the layer the next re-rank starts at (fair share of the move caps)
    uint64_t n_landed    = 0;
    uint64_t n_failed    = 0;
    uint64_t n_queued    = 0;

    // worker
    std::thread worker;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<xtier_job> todo;
    std::vector<xtier_job> landed;
    std::vector<xtier_job> failed;
    bool stop = false;
    uint64_t upload_bytes = 0; // under mu
    double   upload_s     = 0.0;

    void run();
    ~llama_xtier_runtime() {
        {
            std::lock_guard<std::mutex> lock(mu);
            stop = true;
        }
        cv.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
    }
};

struct llama_hot_experts::impl {
    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
    std::unique_ptr<llama_xtier_runtime> xt; // after bufs: its worker stops before the buffers are freed
};

llama_hot_experts::llama_hot_experts() : pimpl(std::make_unique<impl>()) {}
llama_hot_experts::~llama_hot_experts() = default;

const llama_hot_experts::layer * llama_hot_experts::get_layer(int32_t il) const {
    if (il < 0 || (size_t) il >= layers.size() || (layers[il].n_hot == 0 && layers[il].tier_op == nullptr)) {
        return nullptr;
    }
    return &layers[il];
}

ggml_tensor * llama_hot_experts::get_experts(const ggml_tensor * w) const {
    const auto it = experts.find(w);
    return it == experts.end() ? nullptr : it->second;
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

// ---------------------------------------------------------------------------------------------------------------------
// expert tiers (research/EXPERT-TIERS.md)

double xtier_env_f(const char * name, double def) {
    const char * v = getenv(name);
    if (v == nullptr || *v == '\0') {
        return def;
    }
    char * end = nullptr;
    const double x = std::strtod(v, &end);
    if (end == v || *end != '\0' || !(x >= 0.0)) {
        throw std::runtime_error(std::string(name) + "=\"" + v + "\" is not a non-negative number");
    }
    return x;
}

std::string xtier_env_s(const char * name) {
    const char * v = getenv(name);
    return v ? std::string(v) : std::string();
}

std::shared_ptr<llama_hot_experts> hot_create_tiers(
        const llama_model & model,
        const std::vector<ggml_backend_t> & backends,
        const std::map<ggml_backend_buffer_type_t, size_t> & used,
        const char * seed_path) {
    auto res = std::make_shared<llama_hot_experts>();
    const auto & hparams = model.hparams;
    const int32_t n_layer = (int32_t) model.layers.size();
    res->layers.resize(n_layer);

    if (model.no_alloc()) {
        LLAMA_LOG_INFO("llama_expert_tiers: model loaded without data (no_alloc), skipped\n");
        return res;
    }
    if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        throw std::runtime_error("tensor split mode is not supported");
    }
    if (hparams.n_expert == 0 || hparams.n_expert_used_max() == 0) {
        throw std::runtime_error("not a MoE model");
    }
    const int64_t n_used = hparams.n_expert_used_max();
    {
        // the upload worker submits copies to the device queue while a graph runs: a recorded SYCL graph would take them in
        const char * g = getenv("GGML_SYCL_ENABLE_GRAPH");
        if (g != nullptr && atoi(g) != 0) {
            throw std::runtime_error("expert tiers do not run with GGML_SYCL_ENABLE_GRAPH set");
        }
    }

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

    // budgets: what this context leaves of each GPU less the margin, at most AE_HOT_EXPERTS_MIB, and with
    // AE_EXPERT_GPU_TOTAL_MIB (per GPU, 0 = none) this process's whole use of the GPU stays under that total
    // (ladder/gpu2.sh: GPU0 is production's card, the research share is GPU2_GPU0_BUDGET_MIB)
    const size_t margin = hot_env_mib("AE_HOT_EXPERTS_MARGIN_MIB", 1536)*1024*1024;
    const size_t cap    = hot_env_mib("AE_HOT_EXPERTS_MIB", 0)*1024*1024;
    const auto totals   = llama_xtier_parse_list(xtier_env_s("AE_EXPERT_GPU_TOTAL_MIB"));
    const size_t reserve_total = hot_env_mib("AE_EXPERT_TOTAL_RESERVE_MIB", 512)*1024*1024; // driver, late buffers
    std::vector<size_t> budgets(n_gpu, 0);
    for (int32_t id = 0; id < n_gpu; ++id) {
        size_t free  = 0;
        size_t total = 0;
        ggml_backend_dev_memory(gpus[id].dev, &free, &total);
        const auto it_used = used.find(gpus[id].buft);
        const size_t ours = it_used == used.end() ? 0 : it_used->second;
        size_t avail = free;
        if (total > 0) {
            avail = std::min(avail, total > ours ? total - ours : 0);
        }
        budgets[id] = avail > margin ? avail - margin : 0;
        if (cap > 0) {
            budgets[id] = std::min(budgets[id], cap);
        }
        size_t tot_cap = 0;
        if ((size_t) id < totals.size() && totals[id] > 0.0) {
            tot_cap = (size_t) (totals[id]*1024*1024);
            const size_t lim = tot_cap > ours + reserve_total ? tot_cap - ours - reserve_total : 0;
            budgets[id] = std::min(budgets[id], lim);
        }
        LLAMA_LOG_WARN("llama_expert_tiers: %s: budget %.0f MiB (free %.0f of %.0f MiB, this context %.0f MiB, margin %.0f MiB, cap %s, process total %s)\n",
            ggml_backend_dev_name(gpus[id].dev), mib(budgets[id]), mib(free), mib(total), mib(ours), mib(margin),
            cap > 0 ? (std::to_string(cap >> 20) + " MiB").c_str() : "none",
            tot_cap > 0 ? (std::to_string(tot_cap >> 20) + " MiB").c_str() : "none");
    }

    std::string why;
    const int32_t main_gpu = llama_xtier_pick_main(xtier_env_s("AE_EXPERT_MAIN_GPU"),
        llama_xtier_parse_list(xtier_env_s("AE_PCIE_GBS")), budgets, &why);
    int32_t tier_dev[2] = { main_gpu, -1 };
    for (int32_t id = 0; id < n_gpu; ++id) {
        if (id != main_gpu && (tier_dev[1] < 0 || budgets[id] > budgets[tier_dev[1]])) {
            tier_dev[1] = id;
        }
    }

    // the tiered layers: every routed expert tensor in host memory and readable in the file's layout
    struct el_layer {
        int32_t il;
        int32_t n_expert;
        size_t  expert_bytes;
        std::vector<ggml_tensor *> ts;
    };
    std::vector<el_layer> el;
    size_t max_expert_bytes = 0;
    int32_t n_expert_max = 0;
    for (int32_t il = 0; il < n_layer; ++il) {
        const auto ts = hot_layer_experts(model.layers[il]);
        if (ts.empty()) {
            continue;
        }
        el_layer l = { il, (int32_t) ts[0]->ne[2], 0, ts };
        bool ok = true;
        for (const ggml_tensor * t : ts) {
            if (t->ne[2] != l.n_expert || t->ne[3] != 1 || !ggml_is_contiguous(t) || !hot_is_cpu_resident(t) ||
                    !hot_readable(model, t) || model.hdmd.rot.count(t) > 0) {
                ok = false;
                break;
            }
            l.expert_bytes += t->nb[2];
        }
        if (ok) {
            max_expert_bytes = std::max(max_expert_bytes, l.expert_bytes);
            n_expert_max = std::max(n_expert_max, l.n_expert);
            el.push_back(std::move(l));
        }
    }
    if (el.empty()) {
        LLAMA_LOG_WARN("llama_expert_tiers: no MoE layer has all its routed experts in host memory (use --cpu-moe or --n-cpu-moe), off\n");
        return res;
    }
    const int32_t n_el = (int32_t) el.size();

    // AE_EXPERT_LAYOUT=layer: each layer uses only the tier on the GPU that runs the layer (no cross-GPU activation
    // copies; the budget of a GPU is spread over its own layers). Default "tiers": every layer uses both tiers.
    const std::string layout = xtier_env_s("AE_EXPERT_LAYOUT");
    if (!layout.empty() && layout != "tiers" && layout != "layer") {
        throw std::runtime_error("AE_EXPERT_LAYOUT=\"" + layout + "\" is not \"tiers\" or \"layer\"");
    }
    const bool by_layer = layout == "layer";
    // AE_EXPERT_ZERO_SLOT=1: experts not in a tier read an all-zero slot instead of id -1 (for device MUL_MAT_ID
    // paths that do not write a zero row for id -1)
    const bool zero_slot = hot_env_mib("AE_EXPERT_ZERO_SLOT", 0) != 0;
    std::vector<std::array<bool, 2>> use(n_el, std::array<bool, 2>{ true, true });
    int32_t n_on[2] = { tier_dev[0] >= 0 ? n_el : 0, tier_dev[1] >= 0 ? n_el : 0 };
    if (by_layer) {
        n_on[0] = n_on[1] = 0;
        for (int32_t k = 0; k < n_el; ++k) {
            ggml_backend_dev_t dev = model.dev_layer(el[k].il);
            for (int t = 0; t < 2; ++t) {
                use[k][t] = tier_dev[t] >= 0 && gpus[tier_dev[t]].dev == dev;
                n_on[t] += use[k][t];
            }
        }
    }

    // slots per layer and tier: the budget spread evenly over the tiered layers (heat moves experts within a layer)
    const int32_t spare = std::max<int32_t>(1, (int32_t) hot_env_mib("AE_EXPERT_SPARE", 2));
    int32_t slots[2] = { 0, 0 };
    int32_t caps[2]  = { 0, 0 };
    const auto forced = llama_xtier_parse_list(xtier_env_s("AE_EXPERT_TIER_SLOTS"));
    for (int t = 0; t < 2; ++t) {
        if (tier_dev[t] < 0) {
            continue;
        }
        const size_t align = ggml_backend_buft_get_alignment(gpus[tier_dev[t]].buft);
        const size_t overhead = 4*(align + 64*1024) + 2*align + n_expert_max*sizeof(int32_t);
        if (n_on[t] == 0) {
            continue;
        }
        const size_t per_layer = budgets[tier_dev[t]]/n_on[t];
        int32_t s = per_layer > overhead ? (int32_t) ((per_layer - overhead)/max_expert_bytes) : 0;
        if ((size_t) t < forced.size()) {
            s = std::min(s, (int32_t) forced[t]);
        }
        s = std::min(s, n_expert_max);
        if (s <= spare) {
            s = 0;
        }
        slots[t] = s;
        caps[t]  = s > 0 ? s - spare : 0;
    }
    if (!by_layer && caps[0] + caps[1] > n_expert_max) {
        caps[1] = std::max(0, n_expert_max - caps[0]);
        slots[1] = caps[1] > 0 ? caps[1] + spare : 0;
        if (slots[1] == 0) {
            caps[1] = 0;
        }
    }
    if (slots[0] == 0 && slots[1] == 0) {
        LLAMA_LOG_WARN("llama_expert_tiers: no GPU budget for a single expert per layer, off\n");
        return res;
    }

    // allocation: the slots of each tier in one buffer (written by the worker only), the maps in another (main thread)
    auto init_ctx = [](size_t n) {
        ggml_init_params params = { n*ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            throw std::runtime_error("failed to create the expert tiers context");
        }
        return ctx;
    };
    auto rt = std::make_unique<llama_xtier_runtime>();
    rt->model = &model;
    ggml_context * ctx_slots[2] = { nullptr, nullptr };
    ggml_context * ctx_maps[2]  = { nullptr, nullptr };
    for (int t = 0; t < 2; ++t) {
        if (slots[t] == 0) {
            continue;
        }
        res->pimpl->ctxs.push_back(init_ctx(4*n_el + 1));
        ctx_slots[t] = res->pimpl->ctxs.back().get();
        res->pimpl->ctxs.push_back(init_ctx(n_el + 1));
        ctx_maps[t] = res->pimpl->ctxs.back().get();
        rt->dev_name[t] = ggml_backend_dev_name(gpus[tier_dev[t]].dev);
    }
    for (int32_t k = 0; k < n_el; ++k) {
        const auto & l = el[k];
        if (!(use[k][0] && slots[0] > 0) && !(use[k][1] && slots[1] > 0)) {
            continue; // by layer: the layer runs on a GPU without a tier (or on the CPU)
        }
        auto xl = std::make_unique<xtier_layer>();
        xl->il = l.il;
        auto & hl = res->layers[l.il];
        for (int t = 0; t < 2; ++t) {
            if (slots[t] == 0 || !use[k][t]) {
                continue;
            }
            for (ggml_tensor * w : l.ts) {
                ggml_tensor * h = ggml_new_tensor_3d(ctx_slots[t], w->type, w->ne[0], w->ne[1], slots[t] + (zero_slot ? 1 : 0));
                GGML_ASSERT(h->nb[2] == w->nb[2]);
                ggml_format_name(h, "xtier%d.%s", t, w->name);
                xl->tensors[t].push_back({ w, h });
                res->tier_experts[t][w] = h;
            }
            hl.n_tier_slots[t] = slots[t];
            hl.tier_map[t] = ggml_new_tensor_2d(ctx_maps[t], GGML_TYPE_I32, 1, l.n_expert);
            ggml_format_name(hl.tier_map[t], "xtier%d.map-%d", t, l.il);
        }
        rt->layers.push_back(std::move(xl));
    }
    if (rt->layers.empty()) {
        LLAMA_LOG_WARN("llama_expert_tiers: no tiered layer runs on a GPU with a tier budget, off\n");
        return res;
    }
    size_t buf_bytes[2] = { 0, 0 };
    for (int t = 0; t < 2; ++t) {
        for (ggml_context * ctx : { ctx_slots[t], ctx_maps[t] }) {
            if (ctx == nullptr || ggml_get_first_tensor(ctx) == nullptr) {
                continue; // no layer uses the tier (layout layer)
            }
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, gpus[tier_dev[t]].buft);
            if (buf == nullptr) {
                throw std::runtime_error(std::string("failed to allocate the expert tier on ") + rt->dev_name[t] +
                    " (lower AE_HOT_EXPERTS_MIB or AE_EXPERT_GPU_TOTAL_MIB)");
            }
            ggml_backend_buffer_clear(buf, 0); // free slots hold zeros, never stale bytes
            // ggml-sycl reorders MoE expert weights in place at their first MUL_MAT_ID (per-expert SoA layout, flag in
            // tensor->extra). Slots are re-uploaded in the file layout later, which a reordered tensor would misread:
            // without an extra the backend keeps the plain layout for these tensors (first GPU run: garbage output)
            // Q8_0 keeps its extra (the fast reordered kernels): the worker then uploads in the reordered layout
            // (xtier_sycl_reordered, xtier_q8_0_soa); other types lose it and stay in the plain layout
            if (ctx == ctx_slots[t] && strncmp(ggml_backend_buft_name(gpus[tier_dev[t]].buft), "SYCL", 4) == 0) {
                const bool keep_q8 = hot_env_mib("AE_EXPERT_SYCL_REORDER", 1) != 0;
                for (ggml_tensor * h = ggml_get_first_tensor(ctx); h != nullptr; h = ggml_get_next_tensor(ctx, h)) {
                    if (!(keep_q8 && h->type == GGML_TYPE_Q8_0)) {
                        h->extra = nullptr;
                    }
                }
            }
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            buf_bytes[t] += ggml_backend_buffer_get_size(buf);
            res->pimpl->bufs.emplace_back(buf);
        }
    }

    // the tier devices must run the device passes
    for (const auto & xl : rt->layers) {
        for (int t = 0; t < 2; ++t) {
            for (const auto & [w, h] : xl->tensors[t]) {
                if (!hot_supported(gpus[tier_dev[t]].backend, h, res->layers[xl->il].tier_map[t], n_used)) {
                    throw std::runtime_error(rt->dev_name[t] + " does not run MUL_MAT_ID/GET_ROWS on " +
                        ggml_type_name(h->type) + " experts of layer " + std::to_string(xl->il));
                }
            }
        }
    }

    // the seed heat: an optional ranking (hot.tsv: counts, or rank order when it has none)
    std::vector<llama_hot_rank_entry> seed;
    if (seed_path != nullptr && *seed_path != '\0') {
        seed = llama_hot_experts_parse(hot_read_file(seed_path));
    }

    // initial state: everything on the host, all slots free, maps -1
    for (auto & xl : rt->layers) {
        auto & hl = res->layers[xl->il];
        const int32_t n_expert = (int32_t) xl->tensors[!xl->tensors[0].empty() ? 0 : 1][0].first->ne[2];
        const int32_t ls[2] = { hl.n_tier_slots[0], hl.n_tier_slots[1] };
        xl->st.init(n_expert, ls[0] > 0 ? caps[0] : 0, ls[1] > 0 ? caps[1] : 0, ls[0], ls[1]);
        xl->cold_map.resize(n_expert);
        for (int32_t e = 0; e < n_expert; ++e) {
            xl->cold_map[e] = e;
        }
        xl->heat.assign(n_expert, 0.0f);
        for (int t = 0; t < 2; ++t) {
            xl->unmapped[t] = zero_slot && ls[t] > 0 ? ls[t] : -1; // the zero slot is the one after the last
            xl->map[t].assign(n_expert, xl->unmapped[t]);
            xl->slot_of[t].assign(n_expert, -1);
            xl->free_list[t].clear();
            for (int32_t s = ls[t] - 1; s >= 0; --s) {
                xl->free_list[t].push_back(s);
            }
            if (hl.tier_map[t] != nullptr) {
                ggml_backend_tensor_set(hl.tier_map[t], xl->map[t].data(), 0, ggml_nbytes(hl.tier_map[t]));
            }
        }
        xl->op.cold_map = xl->cold_map.data();
        xl->op.heat     = xl->heat.data();
        xl->op.tier_of  = xl->st.tier.data();
        xl->op.routes   = xl->routes;
        xl->op.n_expert = n_expert;
        hl.tier_op = &xl->op;
    }
    size_t n_seeded = 0;
    for (size_t r = 0; r < seed.size(); ++r) {
        for (auto & xl : rt->layers) {
            if (xl->il == seed[r].layer && seed[r].expert >= 0 && seed[r].expert < xl->st.n_expert) {
                xl->heat[seed[r].expert] = seed[r].count > 0.0 ? (float) seed[r].count : (float) (seed.size() - r);
                n_seeded++;
            }
        }
    }

    rt->rerank_tokens = std::max<int64_t>(1, (int64_t) hot_env_mib("AE_EXPERT_RERANK_TOKENS", 8));
    rt->half_life     = xtier_env_f("AE_EXPERT_HALF_LIFE", 256.0);
    rt->max_fill      = (int32_t) hot_env_mib("AE_EXPERT_FILL_MAX", 512);
    rt->max_swap      = (int32_t) hot_env_mib("AE_EXPERT_SWAP_MAX", 32);
    rt->hyst          = (float) xtier_env_f("AE_EXPERT_HYST", 0.25);
    rt->report_tokens = std::max<int64_t>(1, (int64_t) hot_env_mib("AE_EXPERT_REPORT_TOKENS", 4096));
    rt->dump_path     = xtier_env_s("AE_EXPERT_DUMP");

    res->n_layers_hot = (int32_t) rt->layers.size();
    LLAMA_LOG_WARN("llama_expert_tiers: main GPU %s (%s)\n", ggml_backend_dev_name(gpus[main_gpu].dev), why.c_str());
    for (int t = 0; t < 2; ++t) {
        if (slots[t] > 0) {
            LLAMA_LOG_WARN("llama_expert_tiers: tier %d on %s: %d slots per layer (%d resident + %d spare) x %d layers, %.0f MiB%s\n",
                t, rt->dev_name[t].c_str(), slots[t], caps[t], spare, n_on[t], mib(buf_bytes[t]),
                by_layer ? " (layout layer: only the layers this GPU runs)" : "");
        }
    }
    LLAMA_LOG_WARN("llama_expert_tiers: %d tiered layers of %d experts; rerank every %lld tokens, heat half-life %.0f tokens, "
        "per rerank at most %d fills and %d swaps (hysteresis %.2f); seed %s (%zu entries); the rest of each layer runs on the CPU\n",
        n_el, n_expert_max, (long long) rt->rerank_tokens, rt->half_life, rt->max_fill, rt->max_swap, rt->hyst,
        seed_path && *seed_path ? seed_path : "none", n_seeded);

    rt->worker = std::thread([r = rt.get()] { r->run(); });
    res->pimpl->xt = std::move(rt);
    if (n_seeded > 0) {
        res->pimpl->xt->since_rerank = res->pimpl->xt->rerank_tokens; // place the seed at the first step
    }
    return res;
}

} // namespace

// whether ggml-sycl has reordered tensor h in place (ggml_tensor_extra_gpu::optimized_feature.reorder, after
// data_device[48] and events[48][8]: ggml-sycl.h GGML_SYCL_MAX_DEVICES, presets.hpp GGML_SYCL_MAX_STREAMS).
// -1 if the byte is neither 0 nor 1 (layout changed: do not guess)
static int xtier_sycl_reordered(const ggml_tensor * h) {
    if (h->extra == nullptr) {
        return 0;
    }
    const uint8_t v = ((const uint8_t *) h->extra)[48*sizeof(void *) + 48*8*sizeof(void *)];
    return v <= 1 ? (int) v : -1;
}

// the per-expert SoA layout of ggml-sycl reorder_qw_q8_0_moe: all qs (32 B per block), then all d (fp16)
static void xtier_q8_0_soa(uint8_t * data, size_t size, std::vector<uint8_t> & tmp) {
    const size_t bs = 2 + 32;
    const size_t nb = size/bs;
    tmp.assign(data, data + size);
    for (size_t ib = 0; ib < nb; ++ib) {
        memcpy(data + ib*32, tmp.data() + ib*bs + 2, 32);
        memcpy(data + nb*32 + ib*2, tmp.data() + ib*bs, 2);
    }
}

void llama_xtier_runtime::run() {
    std::vector<uint8_t> tmp;
    std::vector<uint8_t> stage;
    for (;;) {
        xtier_job job;
        {
            std::unique_lock<std::mutex> lock(mu);
            cv.wait(lock, [&] { return stop || !todo.empty(); });
            if (stop) {
                return;
            }
            job = todo.front();
            todo.pop_front();
        }
        const auto t0 = std::chrono::steady_clock::now();
        bool ok = true;
        size_t bytes = 0;
        try {
            ggml_tensor * last = nullptr;
            size_t last_size = 0;
            for (const auto & [w, h] : job.layer->tensors[job.m.to]) {
                const size_t size = w->nb[2];
                stage.resize(size);
                hot_read_expert(*model, w, job.m.expert, stage.data());
                const int ro = xtier_sycl_reordered(h);
                if (ro < 0 || (ro == 1 && h->type != GGML_TYPE_Q8_0)) {
                    throw std::runtime_error(std::string("unknown device layout of ") + h->name);
                }
                if (ro == 1) {
                    xtier_q8_0_soa(stage.data(), size, tmp);
                }
                ggml_backend_tensor_set(h, stage.data(), (size_t) job.slot*size, size);
                last = h;
                last_size = size;
                bytes += size;
            }
            // the uploads are queued on the device's in-order queue: a read back of one byte waits for them, so the
            // slot is complete before the main thread maps it
            if (last != nullptr) {
                uint8_t b = 0;
                ggml_backend_tensor_get(last, &b, (size_t) job.slot*last_size + last_size - 1, 1);
            }
        } catch (const std::exception & err) {
            LLAMA_LOG_ERROR("llama_expert_tiers: upload of expert %d of layer %d failed: %s\n", job.m.expert, job.layer->il, err.what());
            ok = false;
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::lock_guard<std::mutex> lock(mu);
        (ok ? landed : failed).push_back(job);
        upload_bytes += bytes;
        upload_s     += s;
    }
}

ggml_tensor * llama_hot_experts::get_tier_experts(const ggml_tensor * w, int t) const {
    if (t < 0 || t > 1) {
        return nullptr;
    }
    const auto it = tier_experts[t].find(w);
    return it == tier_experts[t].end() ? nullptr : it->second;
}

bool llama_hot_experts::tiers() const {
    return pimpl->xt != nullptr;
}

void llama_hot_experts::tiers_step(int64_t n_tokens, ggml_backend_sched_t sched) {
    llama_xtier_runtime * rt = pimpl->xt.get();
    if (rt == nullptr) {
        return;
    }
    std::vector<xtier_job> landed;
    std::vector<xtier_job> failed;
    size_t queued = 0;
    {
        std::lock_guard<std::mutex> lock(rt->mu);
        landed.swap(rt->landed);
        failed.swap(rt->failed);
        queued = rt->todo.size();
    }
    rt->tokens       += n_tokens;
    rt->since_rerank += n_tokens;
    rt->since_report += n_tokens;
    const bool rerank = rt->since_rerank >= rt->rerank_tokens;
    if (landed.empty() && failed.empty() && !rerank) {
        return;
    }
    // no graph may run while the maps flip or the heat is read (the CPU op writes it)
    ggml_backend_sched_synchronize(sched);

    for (const auto & job : landed) {
        xtier_layer & L = *job.layer;
        const int8_t to = job.m.to;
        const int32_t e = job.m.expert;
        const int8_t from = llama_xtier_apply(L.st, job.m);
        if (from >= 0) {
            const int32_t s = L.slot_of[from][e];
            L.map[from][e] = L.unmapped[from];
            L.slot_of[from][e] = -1;
            if (s >= 0) {
                L.free_list[from].push_back(s);
            }
            L.dirty[from] = true;
        }
        L.slot_of[to][e] = job.slot;
        L.map[to][e]     = job.slot;
        L.cold_map[e]    = -1;
        L.dirty[to]      = true;
        const int32_t v = job.m.victim;
        if (v >= 0 && L.st.tier[v] < 0 && L.slot_of[to][v] >= 0) {
            L.free_list[to].push_back(L.slot_of[to][v]);
            L.slot_of[to][v] = -1;
            L.map[to][v]     = L.unmapped[to];
            L.cold_map[v]    = v;
        }
        rt->n_landed++;
    }
    for (const auto & job : failed) {
        llama_xtier_cancel(job.layer->st, job.m);
        job.layer->free_list[job.m.to].push_back(job.slot);
        rt->n_failed++;
    }
    for (auto & xl : rt->layers) {
        for (int t = 0; t < 2; ++t) {
            if (xl->dirty[t]) {
                ggml_tensor * m = layers[xl->il].tier_map[t];
                ggml_backend_tensor_set(m, xl->map[t].data(), 0, ggml_nbytes(m));
                xl->dirty[t] = false;
            }
        }
    }

    if (rerank) {
        const float decay = (float) std::exp2(-(double) rt->since_rerank/std::max(1.0, rt->half_life));
        rt->since_rerank = 0;
        int32_t fill_left = rt->max_fill;
        int32_t swap_left = rt->max_swap;
        std::vector<xtier_job> jobs;
        const size_t n = rt->layers.size();
        for (size_t k = 0; k < n; ++k) {
            xtier_layer & L = *rt->layers[(rt->rr_layer + k) % n];
            for (float & h : L.heat) {
                h *= decay;
            }
            if (fill_left <= 0 && swap_left <= 0) {
                continue;
            }
            const auto moves = llama_xtier_rerank(L.heat.data(), L.st, fill_left, swap_left, rt->hyst);
            for (const auto & m : moves) {
                (m.victim < 0 ? fill_left : swap_left)--;
                GGML_ASSERT(!L.free_list[m.to].empty());
                const int32_t slot = L.free_list[m.to].back();
                L.free_list[m.to].pop_back();
                jobs.push_back({ &L, m, slot });
            }
        }
        rt->rr_layer = (rt->rr_layer + 1) % std::max<size_t>(1, n);
        if (!jobs.empty()) {
            {
                std::lock_guard<std::mutex> lock(rt->mu);
                for (const auto & j : jobs) {
                    rt->todo.push_back(j);
                }
            }
            rt->cv.notify_one();
            rt->n_queued += jobs.size();
        }
    }

    if (rt->since_report >= rt->report_tokens) {
        rt->since_report = 0;
        uint64_t routes[3] = { 0, 0, 0 };
        int64_t resident[2] = { 0, 0 };
        for (auto & xl : rt->layers) {
            for (int i = 0; i < 3; ++i) {
                routes[i] += xl->routes[i];
                xl->routes[i] = 0;
            }
            resident[0] += xl->st.n_resident[0];
            resident[1] += xl->st.n_resident[1];
        }
        const double all = std::max<uint64_t>(1, routes[0] + routes[1] + routes[2]);
        uint64_t bytes = 0;
        double secs = 0.0;
        {
            std::lock_guard<std::mutex> lock(rt->mu);
            bytes = rt->upload_bytes;
            secs  = rt->upload_s;
        }
        LLAMA_LOG_WARN("llama_expert_tiers: report tokens=%lld routes tier0=%.1f%% tier1=%.1f%% host=%.1f%% resident tier0=%lld tier1=%lld "
            "moves queued=%llu landed=%llu failed=%llu in_queue=%zu uploaded=%.0f MiB in %.2f s\n",
            (long long) rt->tokens, 100.0*routes[0]/all, 100.0*routes[1]/all, 100.0*routes[2]/all,
            (long long) resident[0], (long long) resident[1], (unsigned long long) rt->n_queued,
            (unsigned long long) rt->n_landed, (unsigned long long) rt->n_failed, queued, bytes/1048576.0, secs);
        if (!rt->dump_path.empty()) {
            // the decayed heat as a hot.tsv ranking (rust/hot-experts format), for a static pin (AE_HOT_EXPERTS)
            std::vector<std::tuple<float, int32_t, int32_t>> all_e;
            for (auto & xl : rt->layers) {
                for (int32_t e = 0; e < xl->st.n_expert; ++e) {
                    if (xl->heat[e] > 0.0f) {
                        all_e.emplace_back(xl->heat[e], xl->il, e);
                    }
                }
            }
            std::stable_sort(all_e.begin(), all_e.end(), [](const auto & a, const auto & b) { return std::get<0>(a) > std::get<0>(b); });
            const std::string tmp = rt->dump_path + ".tmp";
            FILE * f = fopen(tmp.c_str(), "w");
            if (f != nullptr) {
                fprintf(f, "# expert tiers heat dump, tokens=%lld, half-life %.0f\n", (long long) rt->tokens, rt->half_life);
                for (const auto & [h, il, e] : all_e) {
                    fprintf(f, "%d\t%d\t%.3f\n", il, e, h);
                }
                fclose(f);
                rename(tmp.c_str(), rt->dump_path.c_str());
            }
        }
    }
}

void llama_xtier_cold_op(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    GGML_ASSERT(a->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_I32 && ggml_is_contiguous(a) && ggml_is_contiguous(dst));
    const auto * d = (const xtier_op_data *) userdata;
    llama_xtier_cold_ids((const int32_t *) a->data, (int32_t *) dst->data, ggml_nelements(a), d->cold_map, d->n_expert,
        d->heat, d->tier_of, d->routes);
}

bool llama_hot_experts_enabled() {
    const char * path  = getenv("AE_HOT_EXPERTS");
    const char * tiers = getenv("AE_EXPERT_TIERS");
    return (path != nullptr && *path != '\0') || (tiers != nullptr && strcmp(tiers, "1") == 0);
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
        const char * tiers = getenv("AE_EXPERT_TIERS");
        if (tiers != nullptr && strcmp(tiers, "1") == 0) {
            model.hot_experts = hot_create_tiers(model, backends, used, getenv("AE_HOT_EXPERTS"));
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
