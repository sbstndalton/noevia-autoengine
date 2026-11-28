// Host-only probe: does a read-only file mapping get PMD (2 MiB) page-cache mappings when the VMA has
// MADV_HUGEPAGE? Drops ONLY the probe file's own pages, faults it in, prints FilePmdMapped for the VMA and timing.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
static long smaps_field(void * addr, const char * field) {
    FILE * f = fopen("/proc/self/smaps", "r"); char line[512]; bool in = false; long v = -1;
    unsigned long a = (unsigned long) addr;
    while (fgets(line, sizeof line, f)) {
        unsigned long lo, hi;
        if (sscanf(line, "%lx-%lx ", &lo, &hi) == 2 && strchr(line, '-') == line + strspn(line, "0123456789abcdef")) { in = (a >= lo && a < hi); continue; }
        if (in && !strncmp(line, field, strlen(field))) { sscanf(line + strlen(field), "%ld", &v); break; }
    }
    fclose(f); return v;
}
int main(int argc, char ** argv) {
    const char * path = argv[1]; const int huge = atoi(argv[2]);
    int fd = open(path, O_RDONLY); off_t n = lseek(fd, 0, SEEK_END);
    posix_fadvise(fd, 0, n, POSIX_FADV_DONTNEED);
    void * m = mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
    if (huge) madvise(m, n, MADV_HUGEPAGE);
    auto t0 = std::chrono::steady_clock::now(); volatile unsigned long s = 0;
    for (off_t i = 0; i < n; i += 4096) s += ((unsigned char *) m)[i];
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("madv_hugepage=%d addr=%p size=%ld MiB fault-in %.3f s (%.2f GB/s) FilePmdMapped=%ld kB Rss=%ld kB\n", huge, m,
           (long) (n >> 20), dt, n / dt / 1e9, smaps_field(m, "FilePmdMapped:"), smaps_field(m, "Rss:"));
}
