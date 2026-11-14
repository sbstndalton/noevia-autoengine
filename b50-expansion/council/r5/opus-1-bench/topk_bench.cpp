// Council r5 opus-1: host sampler cost per row at n_vocab = 248320 (Qwen3.8).
// Emulates common_sampler::set_logits (fill llama_token_data for the whole vocab)
// followed by llama_sampler_top_k_impl (std::partial_sort, k <= 128), and compares it
// with a one-pass threshold top-k over the raw float logits. CPU only, no model.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

struct tok { int id; float logit; float p; };

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// today's path: fill + partial_sort (same comparator as llama-sampler.cpp)
static void path_today(const float * logits, int n, int k, std::vector<tok> & cur, std::vector<tok> & out) {
    cur.resize(n);
    for (int i = 0; i < n; ++i) cur[i] = tok{i, logits[i], 0.0f};
    std::partial_sort(cur.begin(), cur.begin() + k, cur.end(),
                      [](const tok & a, const tok & b) { return a.logit > b.logit; });
    out.assign(cur.begin(), cur.begin() + k);
}

// one pass: keep k best in a small sorted buffer; skip anything <= the current k-th value
static void path_fast(const float * logits, int n, int k, std::vector<tok> & out) {
    out.clear();
    out.reserve(k + 1);
    float thr = -INFINITY;
    for (int i = 0; i < n; ++i) {
        const float v = logits[i];
        if ((int) out.size() == k && !(v > thr)) continue;
        // insert keeping descending order; ties keep the lower id first (stable)
        auto it = std::upper_bound(out.begin(), out.end(), v, [](float x, const tok & t) { return x > t.logit; });
        out.insert(it, tok{i, v, 0.0f});
        if ((int) out.size() > k) out.pop_back();
        if ((int) out.size() == k) thr = out.back().logit;
    }
}

int main(int argc, char ** argv) {
    const int n = 248320;
    const int rows = argc > 1 ? atoi(argv[1]) : 400;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 2.5f);
    std::vector<std::vector<float>> L(16, std::vector<float>(n));
    for (auto & l : L) {
        for (auto & v : l) v = nd(rng);
        for (int j = 0; j < 20; ++j) l[rng() % n] += 12.0f + j * 0.37f; // a few peaked candidates
    }
    std::vector<tok> cur, a, b;
    for (int k : {10, 20, 40}) {
        double t0 = 0, t1 = 0; int mismatch = 0;
        for (int r = 0; r < rows; ++r) {
            const float * l = L[r % L.size()].data();
            double s = now_us(); path_today(l, n, k, cur, a); t0 += now_us() - s;
            s = now_us(); path_fast(l, n, k, b); t1 += now_us() - s;
            for (int i = 0; i < k; ++i) if (a[i].id != b[i].id || a[i].logit != b[i].logit) { ++mismatch; break; }
        }
        printf("k=%d rows=%d today(fill+partial_sort) %.1f us/row  one-pass %.1f us/row  rows differing %d\n",
               k, rows, t0 / rows, t1 / rows, mismatch);
    }
    return 0;
}
