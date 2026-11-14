// CPU-only replay of ggml-cpu repack_iq4_nl_to_iq4_nl_8_bl (repack.cpp:4007-4060, MIT) on real Flash-Next
// IQ4_NL expert tensors, read through a fresh read-only mmap of the GGUF (page cache warm, like a warm load).
// Variants: threads x (dst 4K pages | dst MADV_HUGEPAGE). Output checksum must match across variants.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>
#define QK4_NL 32
struct block_iq4_nl { uint16_t d; uint8_t qs[QK4_NL / 2]; };
struct block_iq4_nlx8 { uint16_t d[8]; uint8_t qs[QK4_NL * 4]; };
static block_iq4_nlx8 make8(const block_iq4_nl * in) {
    block_iq4_nlx8 out;
    for (int i = 0; i < 8; i++) out.d[i] = in[i].d;
    const int end = QK4_NL * 4 / 8;
    for (int i = 0; i < end; ++i) memcpy(&out.qs[i * 8], &in[i % 8].qs[(i / 8) * 8], 8);
    return out;
}
static void repack_rows(const block_iq4_nl * src0, block_iq4_nlx8 * dst0, int nblocks, int64_t g0, int64_t g1) {
    block_iq4_nl tmp[8];
    for (int64_t g = g0; g < g1; ++g) {
        const block_iq4_nl * src = src0 + g * 8 * nblocks;
        block_iq4_nlx8 * dst = dst0 + g * nblocks;
        for (int x = 0; x < nblocks; x++) { for (int i = 0; i < 8; i++) tmp[i] = src[x + i * nblocks]; dst[x] = make8(tmp); }
    }
}
int main(int argc, char ** argv) {
    const char * path = argv[1]; std::vector<long> offs; for (int i = 4; i < argc; ++i) offs.push_back(atol(argv[i]));
    const long nbytes = atol(argv[2]); const int ne0 = atoi(argv[3]); const int nblocks = ne0 / QK4_NL;
    const int64_t nrow = nbytes / (nblocks * (long) sizeof(block_iq4_nl)); const int64_t ngroups = nrow / 8;
    int fd = open(path, O_RDONLY); const long pg = sysconf(_SC_PAGESIZE);
    { std::vector<char> b(8 << 20); for (long o : offs) for (long p = o; p < o + nbytes; p += b.size()) if (pread(fd, b.data(), b.size(), p) < 0) return 1; }
    struct V { int th; bool thp; } vs[] = {{1, false}, {1, true}, {8, false}, {8, true}, {16, true}, {1, false}};
    for (auto v : vs) {
        double secs = 0; uint64_t sum = 0;
        for (long o : offs) {
            long a = o & ~(pg - 1); long lead = o - a;
            void * m = mmap(nullptr, nbytes + lead, PROT_READ, MAP_SHARED, fd, a);
            void * dst = nullptr; if (posix_memalign(&dst, 64, nbytes)) return 1;  // like ggml_aligned_malloc
            if (v.thp) madvise((void *) (((uintptr_t) dst + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)), nbytes - (2 << 20), MADV_HUGEPAGE);
            auto t0 = std::chrono::steady_clock::now();
            const block_iq4_nl * src = (const block_iq4_nl *) ((char *) m + lead);
            std::vector<std::thread> ts;
            for (int t = 0; t < v.th; ++t) ts.emplace_back(repack_rows, src, (block_iq4_nlx8 *) dst, nblocks, ngroups * t / v.th, ngroups * (t + 1) / v.th);
            for (auto & t : ts) t.join();
            secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            for (long i = 0; i < nbytes / 8; i += 4099) sum += ((uint64_t *) dst)[i];
            munmap(m, nbytes + lead); free(dst);
        }
        printf("threads %2d dst_thp %d: %.3f s for %.2f GiB = %.2f GiB/s (check %llx)\n", v.th, v.thp, secs,
               offs.size() * nbytes / 1073741824.0, offs.size() * nbytes / 1073741824.0 / secs, (unsigned long long) sum);
    }
}
