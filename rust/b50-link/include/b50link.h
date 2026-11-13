/* b50-link C ABI (step 2a): event-ordered card-to-card exchange relay for the two Arc Pro B50s.
 * Implemented in Rust (libb50link.so). The ggml-sycl tensor-split allreduce calls this behind
 * GGML_SYCL_B50LINK=1 so the enqueue thread never host-waits on the cross-device D2H copies.
 *
 * Model (per exchange, nbytes each way), on each card's in-order SYCL queue, the caller enqueues:
 *   D2H out[i] <- src_i ; b50l_append_signal(cmdlist, d2h[i]) ;
 *   b50l_append_wait(cmdlist, go[i]) ; H2D dst_i <- in[i] ;
 *   b50l_append_reset(cmdlist, d2h[i]) ; b50l_append_reset(cmdlist, go[i])
 * and never host-waits. The relay thread waits d2h[0],d2h[1] (host-side), copies out[1]->in[0] and
 * out[0]->in[1], then host-signals go[0],go[1]. Each card waits only on an event in ITS OWN context.
 */
#ifndef B50LINK_H
#define B50LINK_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct b50l_link b50l_link;

/* Per-exchange handles and staging pointers (opaque ze_event_handle_t / host USM pointers). */
typedef struct {
    void *d2h0, *d2h1; /* signal after D2H on q0,q1 */
    void *go0,  *go1;  /* wait before H2D on q0,q1 */
    void *out0, *out1; /* D2H destination on q0,q1 (this card's context) */
    void *in0,  *in1;  /* H2D source on q0,q1 (this card's context) */
} b50l_slot;

typedef struct {
    uint64_t n_xchg, relay_wait_ns, relay_memcpy_ns, relay_timeouts;
} b50l_stats;

/* Create a relay over the two backends' native L0 (context, device) handles
 * (sycl::get_native<backend::ext_oneapi_level_zero>). Returns NULL on any failure -> use legacy exchange. */
b50l_link *b50l_link_new(void *ze_ctx0, void *ze_dev0, void *ze_ctx1, void *ze_dev1);
void       b50l_link_free(b50l_link *);

/* Grow staging to nbytes per buffer (drains the relay first). 0 on success. */
int32_t b50l_link_reserve(b50l_link *, size_t nbytes);

/* Take the next ring slot; fills *out. Returns the slot index (>=0) or <0 on error. */
int32_t b50l_xchg_slot(b50l_link *, size_t nbytes, b50l_slot *out);
/* Hand the slot to the relay (after the two D2H+signal are enqueued). */
void    b50l_xchg_commit(b50l_link *, int32_t slot, size_t nbytes);

/* Append one L0 command to a native command list; call from inside
 * handler::ext_codeplay_enqueue_native_command with interop_handle::get_native_command_list().
 * 0 on success, -1 on failure. */
int32_t b50l_append_signal(void *ze_cmdlist, void *ze_event);
int32_t b50l_append_wait(void *ze_cmdlist, void *ze_event);
int32_t b50l_append_reset(void *ze_cmdlist, void *ze_event);

void b50l_link_stats(b50l_link *, b50l_stats *out);

#ifdef __cplusplus
}
#endif
#endif /* B50LINK_H */
