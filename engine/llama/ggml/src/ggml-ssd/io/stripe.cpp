// SPDX-License-Identifier: Apache-2.0
#include "stripe.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace ssd { namespace io { namespace stripe {

bool make_layout(uint64_t unit, const std::vector<uint8_t> & pattern, layout & out) {
    if (!unit || unit % 4096 || pattern.empty()) { return false; }
    out = layout{};
    out.unit = unit;
    out.pattern = pattern;
    for (uint8_t d : pattern) {
        if (d > 1) { return false; }
        out.side_rank.push_back(out.side_per_cycle);
        out.side_per_cycle += d;
    }
    return true;
}

uint64_t side_len(const layout & l, uint64_t src_size) {
    const uint64_t units = (src_size + l.unit - 1) / l.unit, p = l.pattern.size();
    uint64_t tail = 0;
    for (uint64_t i = 0; i < units % p; ++i) { tail += l.pattern[i]; }
    return ((units / p) * l.side_per_cycle + tail) * l.unit;
}

size_t split(const layout & l, int src_fd, int side_fd, uint64_t offset, size_t nbytes, piece * out, size_t max) {
    const uint64_t p = l.pattern.size(), end = offset + nbytes;
    size_t n = 0;
    piece last{};
    bool have = false;
    for (uint64_t at = offset; at < end;) {
        const uint64_t u = at / l.unit, len = std::min((u + 1) * l.unit, end) - at;
        const size_t slot = size_t(u % p);
        const bool side = l.pattern[slot] != 0;
        const int fd = side ? side_fd : src_fd;
        const uint64_t phys = side ? ((u / p) * l.side_per_cycle + l.side_rank[slot]) * l.unit + at % l.unit : at;
        const size_t buf = size_t(at - offset);
        if (have && last.fd == fd && last.offset + last.nbytes == phys && last.buf + last.nbytes == buf) {
            last.nbytes += size_t(len);
        } else {
            if (have) { if (n < max) { out[n] = last; } ++n; }
            last = piece{ fd, phys, size_t(len), buf };
            have = true;
        }
        at += len;
    }
    if (have) { if (n < max) { out[n] = last; } ++n; }
    return n;
}

bool parse_manifest(const std::string & text, map & out, std::string * error) {
    auto fail = [&](const std::string & why) { if (error) { *error = why; } return false; };
    std::istringstream in(text);
    std::string line;
    if (!std::getline(in, line) || line != "AESTRIPE1") { return fail("not an AESTRIPE1 manifest"); }
    std::map<std::string, std::string> kv;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') { continue; }
        const size_t eq = line.find('=');
        if (eq == std::string::npos) { return fail("bad line: " + line); }
        kv[line.substr(0, eq)] = line.substr(eq + 1);
    }
    for (const char * k : { "src", "src_size", "src_dev", "src_ino", "src_mtime_ns", "side", "side_size", "unit", "pattern" }) {
        if (!kv.count(k)) { return fail(std::string("manifest lacks ") + k); }
    }
    std::vector<uint8_t> pattern;
    for (char c : kv["pattern"]) {
        if (c != '0' && c != '1') { return fail("bad pattern"); }
        pattern.push_back(uint8_t(c - '0'));
    }
    try {
        out.src = kv["src"];
        out.side = kv["side"];
        out.src_size = std::stoull(kv["src_size"]);
        out.src_dev = std::stoull(kv["src_dev"]);
        out.src_ino = std::stoull(kv["src_ino"]);
        out.src_mtime_ns = std::stoll(kv["src_mtime_ns"]);
        out.side_size = std::stoull(kv["side_size"]);
        if (!make_layout(std::stoull(kv["unit"]), pattern, out.lay)) { return fail("bad unit or pattern"); }
    } catch (const std::exception &) {
        return fail("bad number");
    }
    if (side_len(out.lay, out.src_size) != out.side_size) { return fail("side_size does not match the layout"); }
    return true;
}

namespace {
const char * flag() noexcept {
    static const char * v = [] { const char * e = std::getenv("AE_SSD_STRIPE"); return (e && *e) ? e : nullptr; }();
    return v;
}

struct registry {
    std::vector<std::unique_ptr<map>> maps;
    registry() {
        std::string list = flag() ? flag() : "";
        size_t at = 0;
        while (at <= list.size()) {
            const size_t colon = std::min(list.find(':', at), list.size());
            const std::string path = list.substr(at, colon - at);
            at = colon + 1;
            if (path.empty()) { continue; }
            std::ifstream f(path);
            std::stringstream text;
            text << f.rdbuf();
            auto m = std::make_unique<map>();
            std::string why;
            if (!f) { why = "cannot read"; }
            if (!f || !parse_manifest(text.str(), *m, &why)) {
                std::fprintf(stderr, "[ssd_stripe] %s: %s: plain reads\n", path.c_str(), why.c_str());
                continue;
            }
            struct stat s{}, side{};
            if (stat(m->src.c_str(), &s) != 0 || uint64_t(s.st_size) != m->src_size || uint64_t(s.st_dev) != m->src_dev ||
                    uint64_t(s.st_ino) != m->src_ino ||
                    int64_t(s.st_mtim.tv_sec) * 1000000000 + s.st_mtim.tv_nsec != m->src_mtime_ns) {
                std::fprintf(stderr, "[ssd_stripe] %s: source %s changed or missing: plain reads\n", path.c_str(), m->src.c_str());
                continue;
            }
            if (stat(m->side.c_str(), &side) != 0 || uint64_t(side.st_size) != m->side_size) {
                std::fprintf(stderr, "[ssd_stripe] %s: side %s missing or wrong size: plain reads\n", path.c_str(), m->side.c_str());
                continue;
            }
            m->side_fd = ::open(m->side.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
            if (m->side_fd < 0) {
                std::fprintf(stderr, "[ssd_stripe] %s: open %s: %s: plain reads\n", path.c_str(), m->side.c_str(), std::strerror(errno));
                continue;
            }
            std::string pat;
            for (uint8_t d : m->lay.pattern) { pat += char('0' + d); }
            std::fprintf(stderr, "[ssd_stripe] striped: %s + %s (unit %llu, pattern %s)\n", m->src.c_str(), m->side.c_str(),
                         (unsigned long long) m->lay.unit, pat.c_str());
            maps.push_back(std::move(m));
        }
    }
    // the side descriptors live as long as the process: rings may hold reads on them until exit
};

const registry & reg() {
    static registry r;
    return r;
}
} // namespace

bool enabled() noexcept { return flag() != nullptr; }

const map * lookup(int fd) noexcept {
    if (!enabled() || fd < 0) { return nullptr; }
    const registry & r = reg();
    if (r.maps.empty()) { return nullptr; }
    struct stat s{};
    if (fstat(fd, &s) != 0) { return nullptr; }
    for (const auto & m : r.maps) {
        if (uint64_t(s.st_dev) == m->src_dev && uint64_t(s.st_ino) == m->src_ino) { return m.get(); }
    }
    return nullptr;
}

}}} // namespace ssd::io::stripe
