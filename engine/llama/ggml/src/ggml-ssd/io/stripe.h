// SPDX-License-Identifier: Apache-2.0
#pragma once
// Two-disk striped direct reads (autoengine b50-ssd, li78 route 1). Opt-in: AE_SSD_STRIPE names one or more
// `:`-separated AESTRIPE1 manifests written by rust/stripe-read's stripe-copy. A manifest pairs a source file
// (left whole on its disk; disk 0, identity offsets) with a dense side file on a second disk holding the units its
// pattern assigns to disk 1. The read ring splits a read of a striped source into pieces on both disks.
//
// The layout math mirrors rust/stripe-read/src/layout.rs (the reference; test-ssd-stripe checks the two agree on
// golden vectors). A manifest is used only while the source's size, device, inode and mtime and the side file's
// size match it; otherwise reads stay plain and one line on stderr says why.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ssd { namespace io { namespace stripe {

struct layout {
    uint64_t unit = 0;
    std::vector<uint8_t> pattern;   // disk per unit of one cycle (0 = source, 1 = side)
    std::vector<uint64_t> side_rank; // disk-1 slots before each slot of the cycle
    uint64_t side_per_cycle = 0;
};

// One physical read of a logical read: fd, offset in that file, bytes, offset into the caller's buffer.
struct piece { int fd; uint64_t offset; size_t nbytes; size_t buf; };

struct map {
    layout lay;
    int src_fd = -1;  // unused by split(): the caller's own fd reads disk 0
    int side_fd = -1;
    uint64_t src_size = 0, src_dev = 0, src_ino = 0, side_size = 0;
    int64_t src_mtime_ns = 0;
    std::string src, side;
};

// False when unit is not a non-zero multiple of 4096 or pattern has a value other than 0/1.
bool make_layout(uint64_t unit, const std::vector<uint8_t> & pattern, layout & out);
// Side-file bytes for a source of src_size bytes (whole units, last one padded).
uint64_t side_len(const layout & l, uint64_t src_size);
// Splits [offset, offset + nbytes) into pieces in buffer order, merging contiguous same-disk units. Returns the
// piece count; when it exceeds max only the first max are written (call again with more room).
size_t split(const layout & l, int src_fd, int side_fd, uint64_t offset, size_t nbytes, piece * out, size_t max);
// Parses AESTRIPE1 text; false with *error set on a bad manifest.
bool parse_manifest(const std::string & text, map & out, std::string * error);

// AE_SSD_STRIPE is set and non-empty (read once).
bool enabled() noexcept;
// The stripe for a direct descriptor of a striped source, or nullptr (no flag, no manifest, stale manifest).
// Matches by device + inode, so a reused descriptor number never picks up another file's stripe. Thread-safe.
const map * lookup(int fd) noexcept;

}}} // namespace ssd::io::stripe
