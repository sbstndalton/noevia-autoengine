#!/usr/bin/env python3
"""sycl/tools/q36_split.py - the hand edits of the strata-q36 SYCL port, applied to q36_port.py's output:

  * the layer split over several GPUs (--layer-split K[,K2..]: layers [0, K) on device 0, [K, ..) on device 1, the
    MTP block and the output head on the last device): each device has its own set of activation buffers, queue and
    GEMM (Engine::use_dev swaps them), every layer's weights, experts, recurrent state and K / V live on its device,
    and the residual / normed rows hop between the devices through host memory at a stage boundary;
  * the eager mode forced (no CUDA graphs in the port).

    python3 sycl/tools/q36_split.py sycl/src/qwen35/q36_engine.dp.cpp   (in place)
Every edit asserts that its anchor exists exactly once, so an upstream change that moves an anchor fails loudly.
"""
import sys

p = sys.argv[1]
s = open(p).read()


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (n, old[:120])
    s = s.replace(old, new)


# ---- the model: a device per state index, the embeddings on every device that embeds
rep("""    const uint8_t* embd = nullptr;
    int embd_type = -1;""", """    const uint8_t* embd = nullptr;
    int embd_type = -1;
    // SYCL port: the layer split.  ldev[li] = the device of state index li (the layers, then the MTP block); the head
    // and the final norm on the last layer's device; embd_on[d] = the embeddings on device d (the first layer's, and
    // the MTP block's when it embeds its own tokens there)
    std::vector<int> ldev;
    const uint8_t* embd_on[8] = {};
    int dev_of(int64_t li) const { return ldev.empty() ? 0 : ldev[(size_t) li]; }
    int dev_last() const { return ldev.empty() ? 0 : ldev.back(); }""")

# load(): every layer's tensors on its device
rep("""        const bool is_mtp = l == g.n_layers;
        Layer& y = is_mtp ? m.mtp : m.layers[(size_t) l];""", """        const bool is_mtp = l == g.n_layers;
        q36s::set_device(m.dev_of(l));
        Layer& y = is_mtp ? m.mtp : m.layers[(size_t) l];""")
rep("""    if (m.has_mtp) {
        const int64_t l = g.n_layers;
        m.eh_proj = mat(L(l, "nextn.eh_proj.weight"));""", """    q36s::set_device(m.dev_last());
    if (m.has_mtp) {
        const int64_t l = g.n_layers;
        m.eh_proj = mat(L(l, "nextn.eh_proj.weight"));""")
rep("""        const uint64_t nb = strata::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
        m.embd = d;
        bytes += nb;""", """        const uint64_t nb = strata::tensor_payload_bytes(*t);
        // on the first layer's device and on the last (the MTP block embeds its tokens there)
        for (int d : {m.dev_of(0), m.dev_last()}) {
            if (m.embd_on[d]) continue;
            q36s::set_device(d);
            uint8_t* dp = nullptr;
            CK(cudaMalloc(&dp, nb));
            CK(cudaMemcpy(dp, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
            m.embd_on[d] = dp;
            bytes += nb;
        }
        m.embd = m.embd_on[m.dev_of(0)];
        q36s::set_device(0);""")

# ---- the engine: per-device buffer sets
rep("""    strata::prefill::Gemm gemm;
    cublasHandle_t blas = nullptr;""", """    strata::prefill::Gemm* gemm = nullptr;   // SYCL port: one per device (Engine::use_dev)
    cublasHandle_t blas = nullptr;""")
rep("if (!gemm.init(st, big, gerr)) {", "gemm = new strata::prefill::Gemm();\n            if (!gemm->init(st, big, gerr)) {")
rep("if (T > kGemmT) gemm.native(", "if (T > kGemmT) gemm->native(")

DEVBUFS = ("st x h y qkv hc z alpha beta gdn_y qg kx vx q gate att logits_r eparts moe_out sg su shh sy sgate ewts "
           "logits hmain q8 xq escr ids grp_start n_groups ent_dst ent_tok tok pos0 pick hpin grp_ptr pacc pm pl amv "
           "ami mtp_cat hmtp logits_m tok_m pos0_m pick_m gemm blas att_s sk_part att_p16 k16 v16 q16 x16 d_delta "
           "rcnt rcur rbounds rmax ident rinv mq_x mq_hq mq_gu mq_h").split()

rep("""    void alloc_session(Sess& ss) const {
        const auto& g = m->g;
        const size_t C = (size_t) g.ssm_conv_channels;
        for (const Layer& L : m->layers) {
            if (L.attn) {""", """    // ---- SYCL port: the layer split.  Each device has its own copy of the members below (activations, scratch, queue,
    // GEMM, the device scalars); use_dev(d) makes device d's the engine's.  A forward starts on the first layer's device,
    // hops at every stage boundary (the residual and the normed rows through host memory) and ends on the last device,
    // where the head, the MTP block, hlast and the outputs the callers read live.
    int n_dev = 1, cdev = 0;
    std::vector<std::vector<void*>> dsave;
    std::vector<uint8_t> hop_buf;
    long long n_hops = 0;
    void save_dev(int d) {
        if ((int) dsave.size() <= d) dsave.resize((size_t) d + 1);
        auto& v = dsave[(size_t) d];
        v.clear();
#define Q36_SV(f) { void* p_; static_assert(sizeof(f) == sizeof(void*)); std::memcpy(&p_, &f, sizeof(void*)); v.push_back(p_); }
        %s
#undef Q36_SV
    }
    void load_dev(int d) {
        const auto& v = dsave[(size_t) d];
        size_t i = 0;
#define Q36_LD(f) { std::memcpy(&f, &v[i++], sizeof(void*)); }
        %s
#undef Q36_LD
    }
    void use_dev(int d) {
        if (n_dev <= 1 || d == cdev) return;
        save_dev(cdev);
        load_dev(d);
        cdev = d;
        q36s::set_device(d);
    }
    /// The residual x and the normed rows h of T rows to device d (host staging; the source's work done first).
    void hop(int T, int d) {
        const size_t n = (size_t) T * m->g.n_embd * 4;
        if (hop_buf.size() < 2 * n) hop_buf.resize(2 * n);
        st->memcpy(hop_buf.data(), x, n);
        st->memcpy(hop_buf.data() + n, h, n);
        st->wait_and_throw();
        use_dev(d);
        st->memcpy(x, hop_buf.data(), n);
        st->memcpy(h, hop_buf.data() + n, n);
        st->wait_and_throw();
        xq_ready = false;   // the next layer quantizes h itself (the same bits as the fused quantizer)
        ++n_hops;
    }
    /// What the callers staged on the current device for a forward: the tokens to the first layer's device, the position
    /// (p0) into every device's pos0.
    void stage_forward(int T, int64_t p0) {
        if (n_dev <= 1) return;
        std::vector<int32_t> ht((size_t) T);
        st->memcpy(ht.data(), tok, (size_t) T * 4).wait();
        const int32_t pv = (int32_t) p0;
        for (int d = 0; d < n_dev; ++d) {
            use_dev(d);
            st->memcpy(pos0, &pv, 4).wait();
        }
        use_dev(m->dev_of(0));
        st->memcpy(tok, ht.data(), (size_t) T * 4).wait();
    }

    void alloc_session(Sess& ss) const {
        const auto& g = m->g;
        const size_t C = (size_t) g.ssm_conv_channels;
        size_t li_ = 0;
        for (const Layer& L : m->layers) {
            q36s::set_device(m->dev_of((int64_t) li_++));
            if (L.attn) {""" % (" ".join("Q36_SV(%s)" % f for f in DEVBUFS), " ".join("Q36_LD(%s)" % f for f in DEVBUFS)))
rep("""        if (m->has_mtp) {   // the MTP block's own K / V (an attention layer at index n_layers)
            ss.conv.push_back(nullptr);""", """        q36s::set_device(m->dev_last());
        if (m->has_mtp) {   // the MTP block's own K / V (an attention layer at index n_layers)
            ss.conv.push_back(nullptr);""")
rep("""        ss.hlast = dalloc((size_t) g.n_embd);
    }""", """        ss.hlast = dalloc((size_t) g.n_embd);
        q36s::set_device(cdev);
    }""")

# set_delta: every device's scalar
rep("""        hpin[60] = d;
        CK(cudaMemcpyAsync(d_delta, hpin + 60, 4, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));   // (the pinned word is reused)""", """        const int home = cdev;
        for (int dv = 0; dv < n_dev; ++dv) {
            use_dev(dv);
            hpin[60] = d;
            CK(cudaMemcpyAsync(d_delta, hpin + 60, 4, cudaMemcpyHostToDevice, st));
            CK(cudaStreamSynchronize(st));   // (the pinned word is reused)
        }
        use_dev(home);""")

# init(): the per-device buffers in a loop over the devices
rep("""        const size_t C = (size_t) g.ssm_conv_channels;
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));""", """        const size_t C = (size_t) g.ssm_conv_channels;
        n_dev = 1;
        for (int d : m->ldev) n_dev = std::max(n_dev, d + 1);
        use_graph = false;   // SYCL port: no CUDA graphs
      for (int dv = n_dev - 1; dv >= 0; --dv) {   // SYCL port: each device's buffers (device 0's left current)
        q36s::set_device(dv);
        cdev = dv;
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));""")
rep("""        pl = dalloc((size_t) att_rows * n_chunk);
        for (const Layer& L : m->layers) {   // the verify windows' GDN inputs (one set, whichever session runs)
            if (L.attn) {""", """        pl = dalloc((size_t) att_rows * n_chunk);
        if (m->has_mtp) {
            mtp_cat = dalloc(T * 2 * N);
            hmtp = dalloc(T * N);
            logits_m = dalloc((size_t) g.n_vocab);
            tok_m = dalloc_t<int32_t>(T);
            pos0_m = dalloc_t<int32_t>(1);
            pick_m = dalloc_t<int32_t>(1);
        }
        d_delta = dalloc_t<int32_t>(1);
        save_dev(dv);
      }
        size_t li_v = 0;
        for (const Layer& L : m->layers) {   // the verify windows' GDN inputs (one set, whichever session runs)
            q36s::set_device(m->dev_of((int64_t) li_v++));
            if (L.attn) {""")
rep("""        if (m->has_mtp) {
            mtp_cat = dalloc(T * 2 * N);
            hmtp = dalloc(T * N);
            logits_m = dalloc((size_t) g.n_vocab);
            tok_m = dalloc_t<int32_t>(T);
            pos0_m = dalloc_t<int32_t>(1);
            pick_m = dalloc_t<int32_t>(1);
        }
        sess.resize((size_t) n_sess);""", """        q36s::set_device(cdev);
        sess.resize((size_t) n_sess);""")
rep("""        d_delta = dalloc_t<int32_t>(1);
        cur = 0;
        load_cur();""", """        cur = 0;
        load_cur();""")

# reset(): each layer's state on its device; hlast on the last
rep("""        for (size_t l = 0; l < conv.size(); ++l) {
            if (conv[l]) CK(cudaMemsetAsync(conv[l], 0, (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4, st));
            if (S[l]) CK(cudaMemsetAsync(S[l], 0, (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4, st));
        }
        CK(cudaMemsetAsync(hlast, 0, (size_t) g.n_embd * 4, st));""", """        for (size_t l = 0; l < conv.size(); ++l) {
            use_dev(m->dev_of((int64_t) l));
            if (conv[l]) CK(cudaMemsetAsync(conv[l], 0, (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4, st));
            if (S[l]) CK(cudaMemsetAsync(S[l], 0, (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4, st));
            CK(cudaStreamSynchronize(st));
        }
        use_dev(m->dev_last());
        CK(cudaMemsetAsync(hlast, 0, (size_t) g.n_embd * 4, st));""")

# forward(): start on the first layer's device, hop at the boundaries, end on the last
rep("""        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok, T, N, x, st);
        if (map_on)""", """        stage_forward(T, p0);
        K::iq_embed_rows(m->embd_type, m->embd_on[cdev], m->embd_row, tok, T, N, x, st);
        if (map_on)""")
rep("""            const bool last = l + 1 == m->layers.size();
            layer(m->layers[l], l, T, p0, pos0, graph_mode, verify, last ? m->out_norm : m->layers[l + 1].attn_norm,""", """            const bool last = l + 1 == m->layers.size();
            if (m->dev_of((int64_t) l) != cdev) hop(T, m->dev_of((int64_t) l));
            layer(m->layers[l], l, T, p0, pos0, graph_mode, verify, last ? m->out_norm : m->layers[l + 1].attn_norm,""")
rep("""        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok_m, T, N, y, st);
        if (map_on) Q36_LAUNCH""", """        if (cdev != m->dev_last()) {
            std::fprintf(stderr, "strata-q36: the MTP block ran off its device\\n");
            std::exit(1);
        }
        K::iq_embed_rows(m->embd_type, m->embd_on[cdev], m->embd_row, tok_m, T, N, y, st);
        if (map_on) Q36_LAUNCH""")
rep("K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok_m, T, N, y, st);",
    "K::iq_embed_rows(m->embd_type, m->embd_on[cdev], m->embd_row, tok_m, T, N, y, st);")

# commit(): each GDN layer on its device, then back to the last
rep("""            const Layer& L = m->layers[l];
            if (L.attn) continue;
            Q36_LAUNCH(st, C / 128, 128, (k_conv_seq), conv[l]""", """            const Layer& L = m->layers[l];
            if (L.attn) continue;
            use_dev(m->dev_of((int64_t) l));
            Q36_LAUNCH(st, C / 128, 128, (k_conv_seq), conv[l]""")
rep("""                                                   nullptr, HK, HV, n_keep, true);
        }
    }""", """                                                   nullptr, HK, HV, n_keep, true);
        }
        use_dev(m->dev_last());
    }""")

# place_experts: with a split every expert of each layer on the layer's device (no hybrid, no give-back)
rep("""    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    const size_t reserve = (size_t) 768 << 20;""", """    if (E.n_dev > 1) {   // SYCL port: the layer split - every layer's experts on its device, refused where they do not fit
        std::vector<size_t> need((size_t) E.n_dev, 0);
        for (size_t li = 0; li < all.size(); ++li) need[(size_t) m.dev_of((int64_t) li)] += all[li]->stride * (size_t) ne + kMmqTail;
        for (int d = 0; d < E.n_dev; ++d) {
            q36s::set_device(d);
            size_t f = 0, t = 0;
            CK(cudaMemGetInfo(&f, &t));
            const size_t keep = (size_t) 1 << 30;   // >= 1 GiB left on each card (the xe driver spills silently past it)
            std::fprintf(stderr, "strata-q36: device %d: experts %.2f GiB, %.2f GiB free before them (%.2f GiB total)\\n", d,
                         (double) need[(size_t) d] / (1 << 30), (double) f / (1 << 30), (double) t / (1 << 30));
            if (need[(size_t) d] + keep > f) {
                err = "device " + std::to_string(d) + ": the experts of its layers (" + std::to_string(need[(size_t) d] >> 20) +
                      " MiB) do not fit with 1 GiB to spare (" + std::to_string(f >> 20) + " MiB free): move the --layer-split";
                return false;
            }
        }
        std::vector<uint8_t> blob;
        for (size_t li = 0; li < all.size(); ++li) {
            Layer* L = all[li];
            q36s::set_device(m.dev_of((int64_t) li));
            CK(cudaMalloc(&L->blobs, L->stride * (size_t) ne + kMmqTail));
            CK(cudaMemset(L->blobs, 0, L->stride * (size_t) ne + kMmqTail));
            std::vector<uint8_t> host(L->stride * (size_t) ne, 0);
            for (int64_t e = 0; e < ne; ++e) expert_blob(*L, e, host.data() + (size_t) e * L->stride);
            CK(cudaMemcpy(L->blobs, host.data(), host.size(), cudaMemcpyHostToDevice));
            L->n_slots = (int) ne;
        }
        q36s::set_device(E.cdev);
        std::fprintf(stderr, "strata-q36: every routed expert in VRAM over %d devices (%.2f GiB) in %.1f s\\n", E.n_dev,
                     (double) total / (1 << 30), ms_since(t0) / 1000.0);
        return true;
    }
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    const size_t reserve = (size_t) 768 << 20;""")

# run(): --layer-split K[,K2..] and --devices N
rep("""    bool serve_mode = false, graph = true, vision = false, batch_mtp = false;""",
    """    bool serve_mode = false, graph = true, vision = false, batch_mtp = false;
    std::vector<int> split_at;   // SYCL port: --layer-split K[,K2..] (the first layer of each next device)""")
rep("""        else if (a == "--hybrid-rows") hybrid_rows = std::atoi(next().c_str());""",
    """        else if (a == "--hybrid-rows") hybrid_rows = std::atoi(next().c_str());
        else if (a == "--layer-split") {
            const std::string v = next();
            for (size_t q = 0; q < v.size();) {
                const size_t e = v.find(',', q);
                split_at.push_back(std::atoi(v.substr(q, e == std::string::npos ? std::string::npos : e - q).c_str()));
                if (e == std::string::npos) break;
                q = e + 1;
            }
        }""")
rep("""    Model m;
    std::string err;
    try {""", """    Model m;
    std::string err;
    {   // SYCL port: the devices of the layers (the GGUF's block count is read again by load)
        const int nd = q36s::n_devices();
        if ((int) split_at.size() + 1 > nd) {
            std::fprintf(stderr, "strata-q36: --layer-split needs %zu devices, %d visible\\n", split_at.size() + 1, nd);
            return 2;
        }
        if (!split_at.empty()) {
            if (batch > 1) { std::fprintf(stderr, "strata-q36: --batch with --layer-split is not in the SYCL port\\n"); return 2; }
            auto gm = strata::GgufModel::open(model);
            const strata::MetaValue* bc = gm.meta().get("qwen35moe.block_count");
            const int64_t nl = bc ? (int64_t) bc->num() : 0;
            const strata::MetaValue* nm = gm.meta().get("qwen35moe.nextn_predict_layers");
            const int64_t nmtp = nm ? (int64_t) nm->num() : 0;
            const int64_t n_main = nl - nmtp;   // block_count counts the MTP block
            for (int64_t l = 0; l <= n_main; ++l) {
                int d = 0;
                for (int k : split_at) d += l >= k ? 1 : 0;
                m.ldev.push_back(l == n_main ? (int) split_at.size() : d);   // the MTP block on the last device
            }
            std::fprintf(stderr, "strata-q36: layer split over %zu devices at", split_at.size() + 1);
            for (int k : split_at) std::fprintf(stderr, " %d", k);
            std::fprintf(stderr, " (%lld main layers; the head and the MTP block on device %zu)\\n", (long long) n_main,
                         split_at.size());
        }
    }
    try {""")

# chunk auto-pick: with a split, a fixed 512 (the rule reads one card) unless STRATA_Q36_CHUNK
rep("""    if (chunk == 0) {
        // auto:""", """    if (chunk == 0 && !m.ldev.empty()) chunk = std::getenv("STRATA_Q36_CHUNK") ? std::atoi(std::getenv("STRATA_Q36_CHUNK")) : 512;
    if (chunk == 0) {
        // auto:""")
rep("""            std::printf("bench %d: pp%d %.1f tok/s, tg%d %.1f tok/s\\n", rep, (int) toks.size(),""",
    """            std::printf("bench %d: pp%d %.1f tok/s, tg%d %.1f tok/s\\n", rep, (int) toks.size(),""")
open(p, "w").write(s)
print("split edits applied")

# ---- the router: the SYCL kernel library has Flash-Next's 512 x 10 top-k only; upstream's route_topk<256, 8> ported here
s = open(p).read()
rep("""// ------------------------------------------------------------------------------------------------ the model
struct Mat {""", """/// SYCL port: upstream native_router.cu's route_topk<NE, K> (softmax over NE logits, the top K by value, the lowest
/// index on ties, the weights renormalised over the picks) - one warp per token, 8 tokens per block.
template <int NE, int KK>
__global__ void k_route_topk(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok) {
    constexpr int V = NE / 32;
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * NE; ids += (size_t) tk * KK; weights += (size_t) tk * KK;
    const int lane = threadIdx.x;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < V; ++i) maximum = fmaxf(maximum, values[i]);
    for (int o = 16; o > 0; o >>= 1) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, o));
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float reciprocal = 1.0f / sum;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < KK; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i)
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < V; ++i)
                if (i == expert / 32) values[i] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    for (int o = 16; o > 0; o >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, o);
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < KK) weights[lane] = selected * inverse_selected_sum;
}
void q36_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, cudaStream_t st) {
    if (n_expert != 256 || k != 8) {
        std::fprintf(stderr, "strata-q36: the SYCL port routes 256 experts / top 8 only (%d / %d)\\n", n_expert, k);
        std::exit(1);
    }
    Q36_LAUNCH(st, (unsigned) ((n_tok + 7) / 8), dim3(32, 8), (k_route_topk<256, 8>), logits, ids, weights, n_tok);
}

// ------------------------------------------------------------------------------------------------ the model
struct Mat {""")
s = s.replace("K::native_router_topk(", "q36_router_topk(")
open(p, "w").write(s)
print("router edits applied")

# ---- STRATA_Q36_TRACE=1: a wait and a log line after the embedding and after every layer (hang hunting)
s = open(p).read()
rep("""            if (m->dev_of((int64_t) l) != cdev) hop(T, m->dev_of((int64_t) l));""", """            static const bool trace = std::getenv("STRATA_Q36_TRACE") != nullptr;
            if (trace) { st->wait_and_throw(); std::fprintf(stderr, "trace: T %d layer %zu start (dev %d)\\n", T, l, cdev); }
            if (m->dev_of((int64_t) l) != cdev) hop(T, m->dev_of((int64_t) l));""")
open(p, "w").write(s)

# ---- the stage boundary: the layer before it must not read the next layer's attn_norm (it lives on the next device:
# DEVICE_LOST on the first split run).  It ends without the next norm; after the hop the norm runs on the new device.
s = open(p).read()
rep("""            if (m->dev_of((int64_t) l) != cdev) hop(T, m->dev_of((int64_t) l));
            layer(m->layers[l], l, T, p0, pos0, graph_mode, verify, last ? m->out_norm : m->layers[l + 1].attn_norm,""",
    """            if (m->dev_of((int64_t) l) != cdev) {
                hop(T, m->dev_of((int64_t) l));
                Q36_LAUNCH(st, T, kThreads, (k_rms), x, m->layers[l].attn_norm, h, N, m->eps);
            }
            const bool boundary = !last && m->dev_of((int64_t) l + 1) != m->dev_of((int64_t) l);
            layer(m->layers[l], l, T, p0, pos0, graph_mode, verify, last ? m->out_norm : boundary ? nullptr : m->layers[l + 1].attn_norm,""")
open(p, "w").write(s)
