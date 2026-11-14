// autoengine b50-ssd: two-disk striped reads (ggml-ssd/io/stripe.h, AE_SSD_STRIPE in fallback-ring.h).
// Layout cases shared with rust/stripe-read (the reference), a split property check, then end to end: a source, its
// side file and an AESTRIPE1 manifest in a scratch dir (argv[1], else TMPDIR, else /tmp), read through the read ring
// (io_uring and pool) striped, compared with plain pread. Exit 77 = skipped (no O_DIRECT in the scratch dir).
#include "ggml-ssd/io/fallback-ring.h"
#include "ggml-ssd/io/stripe.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace ssd::io;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); if (++failures >= 20) { std::exit(1); } } } while (0)

static uint64_t xs(uint64_t & x) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; }

static stripe::layout ratio(uint64_t unit, unsigned a, unsigned b) {
    std::vector<uint8_t> p;
    const unsigned n = a + b;
    for (unsigned i = 0; i < n; ++i) { p.push_back(uint8_t((i + 1) * b / n > i * b / n)); }
    stripe::layout l;
    stripe::make_layout(unit, p, l);
    return l;
}

static void layout_cases() {
    stripe::layout l;
    CHECK(!stripe::make_layout(1000, {0, 1}, l));
    CHECK(!stripe::make_layout(4096, {0, 2}, l));
    CHECK(stripe::make_layout(4096, {0, 1, 1}, l));
    CHECK(stripe::side_len(l, 0) == 0);
    CHECK(stripe::side_len(l, 4096) == 0);
    CHECK(stripe::side_len(l, 4097) == 4096);
    CHECK(stripe::side_len(l, 3 * 4096 + 1) == 2 * 4096);
    CHECK(stripe::side_len(l, 5 * 4096) == 3 * 4096);
    const auto r = ratio(131072, 4, 3);
    std::string pat;
    for (auto d : r.pattern) { pat += char('0' + d); }
    CHECK(pat == "0010101");
    // the merge case of layout.rs split_merges_contiguous_units
    CHECK(stripe::make_layout(4096, {0, 0, 1, 1}, l));
    stripe::piece ps[8];
    CHECK(stripe::split(l, 10, 20, 0, 8 * 4096, ps, 8) == 4);
    CHECK(ps[0].fd == 10 && ps[0].offset == 0 && ps[0].nbytes == 8192 && ps[0].buf == 0);
    CHECK(ps[1].fd == 20 && ps[1].offset == 0 && ps[1].nbytes == 8192 && ps[1].buf == 8192);
    CHECK(ps[2].fd == 10 && ps[2].offset == 4 * 4096 && ps[2].nbytes == 8192 && ps[2].buf == 4 * 4096);
    CHECK(ps[3].fd == 20 && ps[3].offset == 8192 && ps[3].nbytes == 8192 && ps[3].buf == 6 * 4096);
    CHECK(stripe::split(l, 10, 20, 0, 8 * 4096, ps, 2) == 4);  // count even when out is short
}

static void split_property() {
    const auto l = ratio(16384, 4, 3);
    uint64_t x = 0x123456789abcdef0ull;
    stripe::piece ps[64];
    for (int it = 0; it < 2000; ++it) {
        const uint64_t off = xs(x) % (10u << 20), len = 1 + (xs(x) >> 20) % (300 * 1024);
        const size_t n = stripe::split(l, 0, 1, off, size_t(len), ps, 64);
        CHECK(n <= 64);
        uint64_t covered = 0;
        for (size_t i = 0; i < n; ++i) {
            CHECK(ps[i].buf == covered);
            // every byte lands where the unit map says
            const uint64_t at = off + ps[i].buf, u = at / l.unit, slot = u % l.pattern.size();
            CHECK(ps[i].fd == int(l.pattern[slot]));
            covered += ps[i].nbytes;
        }
        CHECK(covered == len);
    }
}

static bool write_file(const std::string & path, const std::vector<uint8_t> & data) {
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) { return false; }
    const bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
    return std::fclose(f) == 0 && ok;
}

static void * aligned(size_t n) {
    void * p = nullptr;
    return posix_memalign(&p, 4096, n) == 0 ? p : nullptr;
}

// Reads `offs` windows of `len` through `ring`, `depth` at a time, into per-window buffers; checks against `want`.
static void ring_reads(fallback_ring & ring, int fd, const std::vector<uint8_t> & want, const std::vector<uint64_t> & offs, size_t len, unsigned depth) {
    std::vector<void *> bufs(offs.size());
    for (auto & b : bufs) { b = aligned(len); std::memset(b, 0xAB, len); }
    size_t next = 0, done = 0;
    unsigned inflight = 0;
    while (done < offs.size()) {
        unsigned q = 0;
        for (; next < offs.size() && inflight + q < depth; ++next, ++q) {
            auto qr = ring.queue({ fd, offs[next], len }, bufs[next], next, false);
            if (!qr) { std::fprintf(stderr, "FAIL queue: %s\n", qr.error.c_str()); std::exit(1); }
        }
        if (q) { CHECK(bool(ring.submit(q))); inflight += q; }
        completion c;
        auto p = ring.pop(c);
        CHECK(bool(p));
        if (!p.value) { CHECK(bool(ring.wait())); p = ring.pop(c); CHECK(bool(p) && p.value); }
        while (p.value) {
            --inflight; ++done;
            const uint64_t o = offs[size_t(c.user_data)];
            const size_t exist = size_t(std::min<uint64_t>(len, want.size() > o ? want.size() - o : 0));
            CHECK(c.res == int32_t(exist));
            CHECK(std::memcmp(bufs[size_t(c.user_data)], want.data() + o, exist) == 0);
            p = ring.pop(c);
            CHECK(bool(p));
        }
    }
    CHECK(ring.pending() == 0);
    for (auto b : bufs) { std::free(b); }
}

int main(int argc, char ** argv) {
    layout_cases();
    split_property();
    const char * tmp = argc > 1 ? argv[1] : (std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp");
    const std::string dir = std::string(tmp) + "/ae-ssd-stripe-" + std::to_string(getpid());
    if (mkdir(dir.c_str(), 0755) != 0) { std::fprintf(stderr, "mkdir %s: %s\n", dir.c_str(), std::strerror(errno)); return 1; }
    const std::string src = dir + "/src.bin", side = dir + "/src.side", man = dir + "/src.stripe";
    const size_t size = (6u << 20) + 12288 + 777;  // ragged tail
    std::vector<uint8_t> data(size);
    uint64_t x = 0x9e3779b97f4a7c15ull;
    for (auto & b : data) { b = uint8_t(xs(x) >> 24); }
    const auto l = ratio(16384, 4, 3);
    std::vector<uint8_t> sd;
    for (uint64_t u = 0; u * l.unit < size; ++u) {
        if (!l.pattern[u % l.pattern.size()]) { continue; }
        for (uint64_t i = 0; i < l.unit; ++i) { const uint64_t at = u * l.unit + i; sd.push_back(at < size ? data[at] : 0); }
    }
    CHECK(sd.size() == stripe::side_len(l, size));
    CHECK(write_file(src, data) && write_file(side, sd));
    struct stat s{};
    stat(src.c_str(), &s);
    std::string pat;
    for (auto d : l.pattern) { pat += char('0' + d); }
    const std::string text = "AESTRIPE1\nsrc=" + src + "\nsrc_size=" + std::to_string(size) + "\nsrc_dev=" + std::to_string(uint64_t(s.st_dev)) +
        "\nsrc_ino=" + std::to_string(uint64_t(s.st_ino)) + "\nsrc_mtime_ns=" + std::to_string(int64_t(s.st_mtim.tv_sec) * 1000000000 + s.st_mtim.tv_nsec) +
        "\nside=" + side + "\nside_size=" + std::to_string(sd.size()) + "\nunit=16384\npattern=" + pat + "\n";
    std::vector<uint8_t> tv(text.begin(), text.end());
    CHECK(write_file(man, tv));
    stripe::map parsed;
    std::string why;
    CHECK(stripe::parse_manifest(text, parsed, &why));
    // a second, unstriped file goes through the striped ring as single pieces
    const std::string other = dir + "/other.bin";
    CHECK(write_file(other, data));

    setenv("AE_SSD_STRIPE", ("/nonexistent.stripe:" + man).c_str(), 1);
    const int fd = ::open(src.c_str(), O_RDONLY | O_DIRECT), ofd = ::open(other.c_str(), O_RDONLY | O_DIRECT);
    int rc = 0;
    if (fd < 0 || ofd < 0) {
        std::fprintf(stderr, "O_DIRECT open in %s failed (%s): skipped\n", dir.c_str(), std::strerror(errno));
        rc = 77;
    } else {
        CHECK(stripe::enabled());
        const stripe::map * m = stripe::lookup(fd);
        CHECK(m != nullptr);
        CHECK(stripe::lookup(ofd) == nullptr);
        std::vector<uint64_t> offs;
        for (int i = 0; i < 300; ++i) { offs.push_back((xs(x) % (size + 8192)) / 4096 * 4096); }
        for (const char * mode : { "io_uring", "pool" }) {
            setenv("SSD_READ_RING", mode, 1);
            fallback_ring ring;
            auto in = ring.init(24, true);
            if (!in && std::strcmp(mode, "io_uring") == 0) { std::fprintf(stderr, "io_uring unavailable here: %s\n", in.error.c_str()); continue; }
            CHECK(bool(in));
            CHECK(ring.is_striped());
            CHECK(!ring.read_fixed());
            for (size_t len : { size_t(4096), size_t(16384), size_t(192 * 1024), size_t(1 << 20) }) {
                for (unsigned depth : { 1u, 8u, 24u }) {
                    ring_reads(ring, fd, data, offs, len, depth);
                    ring_reads(ring, ofd, data, offs, len, depth);
                }
            }
            CHECK(ring.completed() == 2 * 4 * 3 * offs.size());
            // drain delivers caller reads, not pieces
            void * b = aligned(1 << 20);
            CHECK(bool(ring.queue({ fd, 0, 1 << 20 }, b, 7, false)));
            CHECK(bool(ring.submit(1)));
            int got = 0;
            CHECK(bool(ring.drain(&got, [](void * u, const completion & c) { CHECK(c.user_data == 7 && c.res == 1 << 20); ++*static_cast<int *>(u); })));
            CHECK(got == 1 && ring.pending() == 0);
            std::free(b);
            ring.close_ring();
            std::fprintf(stderr, "%s: striped reads match\n", mode);
        }
    }
    if (fd >= 0) { ::close(fd); }
    if (ofd >= 0) { ::close(ofd); }
    for (const auto & f : { src, side, man, other }) { unlink(f.c_str()); }
    rmdir(dir.c_str());
    if (failures) { std::fprintf(stderr, "%d check(s) failed\n", failures); return 1; }
    std::fprintf(stderr, "test-ae-ssd-stripe: %s\n", rc == 77 ? "layout checks passed, ring part skipped" : "all checks passed");
    return rc;
}
