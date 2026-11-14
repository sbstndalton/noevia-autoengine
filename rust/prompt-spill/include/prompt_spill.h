// prompt-spill C ABI (rust/prompt-spill, council r3 item 6): a disk tier under llama-server's prompt cache.
// Functions accept a NULL cache and return the "nothing" value. Not thread-safe across spill_open/spill_close;
// every other call may come from any thread.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct spill_cache spill_cache;

typedef struct {
    const void * data;
    uint64_t     len;
    uint64_t     tag[4]; // opaque to the crate (the server stores section kind and checkpoint positions here)
} spill_section;

typedef struct {
    uint64_t len;
    uint64_t tag[4];
} spill_section_info;

typedef struct {
    uint64_t id;
    uint64_t n_tokens;
    uint64_t lcp;   // common prefix with the query tokens
    uint64_t bytes; // on disk
    uint32_t n_sections;
} spill_entry;

typedef void (*spill_done_fn)(void * user, int32_t ok);

// compat: every fact that makes a state loadable (model, n_ctx, cache types, image tag ...); any mismatch is a miss.
// NULL on error (bad args, directory locked by another process, I/O).
spill_cache * spill_open(const char * dir, uint64_t budget_bytes, const char * compat);
void          spill_close(spill_cache * c); // finishes queued writes

// 0 = queued: done(user, ok) runs exactly once on the spill thread (possibly before spill_put returns) and the
// section memory must stay valid until then. 1 = covered by an existing entry, 2 = no room (budget, or 4 GiB of
// writes already queued), -1 = bad args: done is not called. Superseded entries (whose tokens are a prefix of these)
// are removed.
int32_t spill_put(const spill_cache * c, const int32_t * tokens, uint64_t n_tokens,
                  const spill_section * sections, uint32_t n_sections,
                  spill_done_fn done, void * user, uint64_t * id_out);

// Compatible entries, most recent first. Returns the total count (may exceed cap).
uint64_t spill_list(const spill_cache * c, const int32_t * query, uint64_t n_query, spill_entry * out, uint64_t cap);

// Count (may exceed cap) or -1 for an unknown id.
int64_t spill_sections(const spill_cache * c, uint64_t id, spill_section_info * out, uint32_t cap);
int64_t spill_tokens  (const spill_cache * c, uint64_t id, int32_t * out, uint64_t cap);

// 0 = ok, 1 = not found, 2 = corrupt (deleted; a miss), -1 = buffer sizes differ from spill_sections.
// Waits for an in-flight write of the same entry.
int32_t spill_get(const spill_cache * c, uint64_t id, void * const * dst, const uint64_t * dst_len, uint32_t n);

int32_t  spill_remove(const spill_cache * c, uint64_t id);
uint64_t spill_bytes (const spill_cache * c);
int32_t  spill_flush (const spill_cache * c, uint64_t timeout_ms); // 1 = no write in flight

#ifdef __cplusplus
}
#endif
