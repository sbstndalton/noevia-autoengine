/* b50-link C ABI (step 2a): event-ordered card-to-card exchange for the two Arc Pro B50s.
 * Implemented in Rust (libb50link.so). The ggml-sycl tensor-split allreduce calls this behind
 * GGML_SYCL_B50LINK=1 so the enqueue thread never host-waits on the cross-device D2H copies.
 *
 * Per exchange (nbytes each way), the C++ wiring does, on each card's in-order SYCL queue:
 *   b50l_xchg_slot -> slot + go events + staging ; b50l_xchg_arm(slot)
 *   D2H out[i] <- src_i ; host_task { b50l_d2h_done(slot, i) }
 *   H2D dst_i <- in[i], depends_on make_event(go[i])
 * When both cards' host_tasks have reported, b50l_d2h_done cross-copies the pinned staging
 * (out[1]->in[0], out[0]->in[1]) and host-signals both go events, releasing the two H2Ds. Each card waits
 * only on an event in ITS OWN context; no native-command / interop_handle; go events are reused (no #556 leak).
 */
#ifndef B50LINK_H
#define B50LINK_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct b50l_link b50l_link;

/* ze_event_handle_t go[i] (for make_event) and host USM staging pointers (this card's context). */
typedef struct {
    void *go0, *go1;
    void *out0, *out1; /* D2H destination on q0,q1 */
    void *in0,  *in1;  /* H2D source on q0,q1 */
} b50l_slot;

typedef struct {
    uint64_t n_xchg, memcpy_ns, second_side_late;
} b50l_stats;

/* Create a relay over the two backends' native L0 (context, device) handles
 * (sycl::get_native<backend::ext_oneapi_level_zero>). Returns NULL on failure -> use the legacy exchange. */
b50l_link *b50l_link_new(void *ze_ctx0, void *ze_dev0, void *ze_ctx1, void *ze_dev1);
void       b50l_link_free(b50l_link *);

/* Grow staging to nbytes per buffer (waits out in-flight exchanges first). 0 on success. */
int32_t b50l_link_reserve(b50l_link *, size_t nbytes);

/* Take the next ring slot; fills *out. Returns the slot index (>=0) or <0 on error. */
int32_t b50l_xchg_slot(b50l_link *, size_t nbytes, b50l_slot *out);
/* Enqueue thread, at the start of the exchange: host-reset this slot's go events and re-arm its counter. */
void    b50l_xchg_arm(b50l_link *, int32_t slot, size_t nbytes);
/* From the host_task of card `side`'s D2H. When both cards report, cross-copy + signal both go events. */
void    b50l_d2h_done(b50l_link *, int32_t slot, uint32_t side);

void b50l_link_stats(b50l_link *, b50l_stats *out);

/* ---- step 2e: SSD -> pinned -> GPU upload ring (same device) --------------------------------------------
 * Replaces the tier's blocking staging_ring::upload. The caller thread never host-waits on completion; the
 * consuming decode/batch kernel depends on the returned event device-side (wrap it with sycl::make_event in
 * the tier's own context). poll/wait are for slot-reuse bookkeeping only. Logic is in libb50link.so (Rust).
 */
typedef struct b50l_ring b50l_ring;

typedef struct {
    uint64_t uploads, reuse_wait_spins, fd_reads;
} b50l_ring_stats_t;

/* Create a ring on the tier's device: n_slots pinned staging buffers of slot_bytes each + an async in-order
 * immediate command list on copy_ordinal (pass the device's copy-only queue-group ordinal for engine overlap;
 * 0 is valid). ctx/dev are get_native<ext_oneapi_level_zero> of the tier's SYCL queue. NULL on failure. */
b50l_ring *b50l_ring_new(void *ze_ctx, void *ze_dev, uint32_t n_slots, size_t slot_bytes, uint32_t copy_ordinal);
void       b50l_ring_free(b50l_ring *);

/* Fill the next pinned slot from a host buffer (upload) or by pread'ing an fd straight into it (upload_fd,
 * saves the pageable->pinned copy for SSD misses), then DMA it to dst (device USM). Writes the slot's
 * completion ze_event_handle_t to *out_event (make_event it; the consumer depends on it). Returns a ticket
 * (>0) or <0 on error (n>slot_bytes, null dst, a stuck prior DMA, or a short read). n must be <= slot_bytes. */
int64_t b50l_ring_upload(b50l_ring *, void *dst, const void *src, size_t n, void **out_event);
int64_t b50l_ring_upload_fd(b50l_ring *, void *dst, int fd, int64_t off, size_t n, void **out_event);

/* Slot-reuse bookkeeping (NOT the hot path): 1 = this ticket's DMA completed (or its slot was recycled),
 * 0 = pending, <0 = bad ticket. wait() bounds the poll with a deadline (ns). */
int32_t b50l_ring_poll(b50l_ring *, int64_t ticket);
int32_t b50l_ring_wait(b50l_ring *, int64_t ticket, uint64_t deadline_ns);

void b50l_ring_stats(b50l_ring *, b50l_ring_stats_t *out);

#ifdef __cplusplus
}
#endif
#endif /* B50LINK_H */
