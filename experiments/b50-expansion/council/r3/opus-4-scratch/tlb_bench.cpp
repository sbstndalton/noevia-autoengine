// Same cached file pages, two mappings: PTE (4 KiB) vs MADV_HUGEPAGE (PMD where folios are 2 MiB).
// N threads each read random expert-sized slices (default 0.66 MiB, the Flash-Next IQ3_S gate expert) and sum
// them with AVX2-width loads: a proxy for the CPU-expert mat-vec's weight streaming.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <random>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <immintrin.h>
static double run(const unsigned char * m, size_t n, int th, size_t slice, int reps) {
    std::vector<std::thread> ts; std::atomic<unsigned long long> tot{0};
    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < th; ++t) ts.emplace_back([=, &tot] {
        std::mt19937_64 rng(t * 7919 + 1); __m256i acc = _mm256_setzero_si256(); size_t nsl = n / slice;
        for (int r = 0; r < reps; ++r) {
            const unsigned char * p = m + (rng() % nsl) * slice;
            for (size_t i = 0; i < slice; i += 32) acc = _mm256_add_epi64(acc, _mm256_loadu_si256((const __m256i *) (p + i)));
        }
        tot += _mm256_extract_epi64(acc, 0);
    });
    for (auto & t : ts) t.join();
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return (double) th * reps * slice / dt / 1e9;
}
int main(int argc, char ** argv) {
    int fd = open(argv[1], O_RDONLY); size_t n = lseek(fd, 0, SEEK_END);
    int th = atoi(argv[2]); size_t slice = argc > 3 ? atol(argv[3]) : 692224; int reps = 4000;
    unsigned char * a = (unsigned char *) mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
    unsigned char * b = (unsigned char *) mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
    madvise(b, n, MADV_HUGEPAGE);
    volatile unsigned long s = 0; for (size_t i = 0; i < n; i += 4096) s += a[i] + b[i];  // fault both in
    for (int k = 0; k < 3; ++k) printf("threads %d slice %zu KiB: 4K-PTE %.2f GB/s | PMD %.2f GB/s\n", th, slice >> 10,
                                       run(a, n, th, slice, reps), run(b, n, th, slice, reps));
}
