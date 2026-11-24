import sys
p = sys.argv[1]
s = open(p).read()

# 1) profiler state + helpers, before ggml_graph_compute_thread
anchor = "static thread_ret_t ggml_graph_compute_thread(void * data) {"
assert s.count(anchor) == 1
helpers = r'''// GGML_CPU_OP_PROF=N (default off): thread 0 times every node of small CPU graphs (<= 64 nodes: the CPU splits of a
// decode pass), compute plus the barrier after it, and logs per-op totals every N such graphs. Host clock only, no syncs.
static int      ggml_cpu_prof_every = -1;
static uint64_t ggml_cpu_prof_ns[GGML_OP_COUNT + 1];
static uint64_t ggml_cpu_prof_cnt[GGML_OP_COUNT + 1];
static uint64_t ggml_cpu_prof_graph_ns;   // whole ggml_graph_compute call (fork/join included)
static uint64_t ggml_cpu_prof_first_ns;   // call start -> thread 0 starts node 0
static uint64_t ggml_cpu_prof_graphs;
static uint64_t ggml_cpu_prof_nodes;

static inline uint64_t ggml_cpu_prof_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

static inline bool ggml_cpu_prof_on(const struct ggml_cgraph * g) {
    if (ggml_cpu_prof_every < 0) {
        const char * v = getenv("GGML_CPU_OP_PROF");
        ggml_cpu_prof_every = v ? atoi(v) : 0;
    }
    return ggml_cpu_prof_every > 0 && g->n_nodes <= 64;
}

static uint64_t ggml_cpu_prof_call_t0;

static void ggml_cpu_prof_report(void) {
    char line[4096];
    int n = snprintf(line, sizeof(line), "cpu_op_prof: graphs=%llu nodes/graph=%.1f graph_us=%.1f first_node_us=%.1f |",
        (unsigned long long) ggml_cpu_prof_graphs, (double) ggml_cpu_prof_nodes / ggml_cpu_prof_graphs,
        ggml_cpu_prof_graph_ns / 1e3 / ggml_cpu_prof_graphs, ggml_cpu_prof_first_ns / 1e3 / ggml_cpu_prof_graphs);
    for (int op = 0; op <= GGML_OP_COUNT && n < (int) sizeof(line) - 96; ++op) {
        if (ggml_cpu_prof_cnt[op] == 0) {
            continue;
        }
        const char * name = op < GGML_OP_COUNT ? ggml_op_name((enum ggml_op) op) : "FUSED";
        n += snprintf(line + n, sizeof(line) - n, " %s:%.1fus/graph(n=%.2f)", name,
            ggml_cpu_prof_ns[op] / 1e3 / ggml_cpu_prof_graphs, (double) ggml_cpu_prof_cnt[op] / ggml_cpu_prof_graphs);
    }
    GGML_LOG_INFO("%s\n", line);
    memset(ggml_cpu_prof_ns, 0, sizeof(ggml_cpu_prof_ns));
    memset(ggml_cpu_prof_cnt, 0, sizeof(ggml_cpu_prof_cnt));
    ggml_cpu_prof_graph_ns = ggml_cpu_prof_first_ns = ggml_cpu_prof_graphs = ggml_cpu_prof_nodes = 0;
}

'''
s = s.replace(anchor, helpers + anchor)

# 2) per-node timing in the thread loop (thread 0 only)
a = '''    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];

        if (ggml_op_is_empty(node->op)) {'''
b = '''    const bool prof = state->ith == 0 && ggml_cpu_prof_on(cgraph);
    bool prof_first = prof;
    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];

        if (ggml_op_is_empty(node->op)) {'''
assert s.count(a) == 1; s = s.replace(a, b)

a = '''        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (n_fused > 0) {
            node_n += n_fused;
        } else {
            ggml_compute_forward(&params, node);
        }
'''
b = '''        const uint64_t prof_t0 = prof ? ggml_cpu_prof_now() : 0;
        if (prof_first) {
            prof_first = false;
            ggml_cpu_prof_first_ns += prof_t0 - ggml_cpu_prof_call_t0;
        }
        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (n_fused > 0) {
            node_n += n_fused;
        } else {
            ggml_compute_forward(&params, node);
        }
        const int prof_op = n_fused > 0 ? GGML_OP_COUNT : (int) node->op;
'''
assert s.count(a) == 1; s = s.replace(a, b)

a = '''        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }
    }
'''
b = '''        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }
        if (prof) {
            ggml_cpu_prof_ns[prof_op]  += ggml_cpu_prof_now() - prof_t0;
            ggml_cpu_prof_cnt[prof_op] += 1;
            ggml_cpu_prof_nodes        += 1;
        }
    }
'''
assert s.count(a) == 1; s = s.replace(a, b)

# 3) whole-call timing in ggml_graph_compute
a = '''    int n_threads                               = cplan->n_threads;
    struct ggml_threadpool * threadpool = cplan->threadpool;

    bool disposable_threadpool = false;
'''
b = '''    int n_threads                               = cplan->n_threads;
    struct ggml_threadpool * threadpool = cplan->threadpool;

    const bool prof_call = ggml_cpu_prof_on(cgraph);
    if (prof_call) {
        ggml_cpu_prof_call_t0 = ggml_cpu_prof_now();
    }

    bool disposable_threadpool = false;
'''
assert s.count(a) == 1; s = s.replace(a, b)
open(p + ".new", "w").write(s)
print("patched; now add the call-end hook")

s = open(p + ".new").read()
a = '''    enum ggml_status ret = threadpool->ec;

    if (disposable_threadpool) {'''
b = '''    enum ggml_status ret = threadpool->ec;

    if (prof_call) {
        ggml_cpu_prof_graph_ns += ggml_cpu_prof_now() - ggml_cpu_prof_call_t0;
        if (++ggml_cpu_prof_graphs >= (uint64_t) ggml_cpu_prof_every) {
            ggml_cpu_prof_report();
        }
    }

    if (disposable_threadpool) {'''
assert s.count(a) == 1; s = s.replace(a, b)
open(p + ".new", "w").write(s)
print("done")
