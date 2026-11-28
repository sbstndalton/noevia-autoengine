/* verify_batch.h: C ABI of rust/verify-batch (autoengine, MIT). Design: research/VERIFY-BATCH-PLAN.md.
 *
 * MTP verify batches through the InferSSD SSD sink. A verify batch is ntok consecutive decode rows (row 0 = the last
 * accepted token, rows 1.. = drafts). Per MoE layer the sink loads the union of the rows' experts once, then computes
 * every (expert, row) pair. Link libverify_batch.a (staticlib, panic=abort; every entry point validates its input and
 * returns a negative AEB_E* code instead of aborting).
 *
 * Array layout: ids/hint/route_idx are row-major [ntok][k], route r = t*k + j. Negative expert ids are unused slots.
 * Limits: 1 <= ntok <= AEB_MAX_NTOK, 1 <= k <= AEB_MAX_K.
 *
 * Thread safety: aeb_plan/reserve/passes/prefetch/mtp_policy are pure apart from aeb_plan recording into the open
 * batch; the batch/correction/counter state and the acceptance prior are process-global and internally locked.
 */
#ifndef AE_VERIFY_BATCH_H
#define AE_VERIFY_BATCH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AEB_EINVAL (-1) /* null pointer, ntok/k out of range, negative count */
#define AEB_ERANGE (-2) /* expert id >= n_held, or route index >= n_uni */
#define AEB_ESTATE (-3) /* aeb_commit: epoch is not the open batch */

#define AEB_MAX_NTOK 64
#define AEB_MAX_K 64
#define AEB_MAX_PASS_PAIRS 32 /* (expert, row) pairs per decode_engine pass */
#define AEB_MAX_PREFETCH 64

/* held[expert] codes, one byte per expert of the layer. Any other value counts as AEB_HELD_NONE (read from SSD). */
#define AEB_HELD_NONE 0
#define AEB_HELD_RAM 1
#define AEB_HELD_VRAM 2

/* aeb_mtp_policy results */
#define AEB_MTP_VRAM 0 /* whole MTP expert block in VRAM (tensor override) */
#define AEB_MTP_RAM 1  /* whole block resident in host RAM */
#define AEB_MTP_SINK 2 /* through the SSD sink */
#define AEB_MTP_VRAM_MARGIN (3ull << 29) /* 1.5 GiB of VRAM always stays free */
#define AEB_MTP_RAM_RESERVE (18ull << 30) /* host RAM never drops below 18 GiB (default reserve) */

/* Union planning for one layer. Dedupes ids[ntok][k] (negative = skipped). Writes:
 *   uni[0..U)       distinct experts: VRAM-held first, then RAM-held, then the rest; first appearance within a tier
 *   mult[0..U)      number of distinct rows routing to uni[u] (a row listing an expert twice counts once)
 *   route_idx[r]    index into uni for route r, or -1 for an unused slot
 * Returns U (uni/mult need room for ntok*k). held may be NULL (nothing held); otherwise it has n_held entries and every
 * id must be < n_held (else AEB_ERANGE). layer is recorded, with the routes, into the open aeb_begin batch (if any). */
int aeb_plan(int32_t layer, const int32_t *ids, int ntok, int k, const uint8_t *held, int n_held,
             int32_t *uni, int32_t *route_idx, uint8_t *mult);

/* VRAM refill slot reservation: among the union members not VRAM-held, the free_slots with the highest multiplicity
 * (ties by union order, i.e. RAM-held before SSD) get take_slot[u] = 1, all others 0. Returns the number taken.
 * held as in aeb_plan (NULL = nothing held). */
int aeb_reserve(const int32_t *uni, int n, const uint8_t *mult, const uint8_t *held, int n_held, int free_slots,
                uint8_t *take_slot);

/* Engine pass split: gpu[u] != 0 marks union members computed on the GPU (VRAM-held or take_slot). Their routes are
 * packed into passes of at most max_pairs (<= 0 or > 32 means 32) (expert, row) pairs, an expert's rows kept in one
 * pass when they fit. Writes order[0..*n_pairs) (route indices in pass order) and pass_of[r] (pass id, -1 = not on
 * GPU). Returns the number of passes. order/pass_of need room for ntok*k. */
int aeb_passes(const int32_t *route_idx, int ntok, int k, const uint8_t *gpu, int n_uni, int max_pairs,
               int32_t *order, int32_t *pass_of, int32_t *n_pairs);

/* Next-layer prefetch: ranked union of hint[ntok][k]. weight(e) = sum over the distinct rows t hinting e of a^t
 * (a = acceptance prior; row 0 weight 1). Heaviest first, ties by first appearance, at most 64. Returns n written to
 * out (room for min(64, ntok*k)); next_layer < 0 returns 0. */
int aeb_prefetch(int32_t next_layer, const int32_t *hint, int ntok, int k, int32_t *out);

/* Per-draft acceptance prior for aeb_prefetch: default 0.7, clamped to [0, 1], NaN ignored. */
void aeb_set_acceptance(float a);
float aeb_get_acceptance(void);

/* Accepted-token accounting. Protocol per verify forward pass:
 *   aeb_begin(epoch, ntok)          open the batch (an uncommitted previous batch is abandoned, no correction)
 *   aeb_plan(...) per layer         routes of plans with the same ntok are recorded
 *   aeb_commit(epoch, n_accepted)   rows [0, n_accepted) are real (clamped to [0, ntok]); each route of a later row
 *                                   adds 1 to the pending correction of (layer, expert). Returns that route count,
 *                                   or AEB_ESTATE (state unchanged) if epoch is not the open batch.
 *   aeb_heat_correction(...)        drain: subtract count[i] from the heat of expert[i] in layer[i]
 * Tier token counters should advance by n_accepted (see aeb_get_counters: rows_accepted), not by ntok. */
int aeb_begin(uint64_t epoch, int ntok);
int aeb_commit(uint64_t epoch, int n_accepted);
/* Drains up to cap corrections ordered by (layer, expert); returns the number written. cap == 0 only returns the
 * number pending (pointers may be NULL). Corrections from several commits accumulate until drained. */
int aeb_heat_correction(int32_t *layer, int32_t *expert, uint32_t *count, int cap);

typedef struct aeb_counters {
    uint64_t batches;         /* committed batches */
    uint64_t rows_planned;    /* sum of ntok over committed batches */
    uint64_t rows_accepted;   /* sum of clamped n_accepted: the real decode tokens */
    uint64_t routes_rejected; /* all correction counts produced */
    uint64_t abandoned;       /* batches replaced by aeb_begin before aeb_commit */
    uint64_t mismatched;      /* aeb_plan calls whose ntok differed from the open batch (not recorded) */
} aeb_counters;

int aeb_get_counters(aeb_counters *out); /* 0, or AEB_EINVAL for NULL */
void aeb_reset(void);                /* drop open batch, corrections and counters (keeps the acceptance prior) */

/* MTP head placement for its routed-expert block (expert_bytes * n_experts):
 *   AEB_MTP_VRAM if vram_free >= block + 1.5 GiB, else AEB_MTP_RAM if ram_free >= block + reserve, else AEB_MTP_SINK.
 * Invalid input (n_experts <= 0, expert_bytes == 0, overflow) gives AEB_MTP_SINK. aeb_mtp_policy uses the 18 GiB
 * reserve; aeb_mtp_policy_ex takes it in bytes. */
int aeb_mtp_policy(uint64_t vram_free, uint64_t ram_free, uint64_t expert_bytes, int n_experts);
int aeb_mtp_policy_ex(uint64_t vram_free, uint64_t ram_free, uint64_t expert_bytes, int n_experts, uint64_t ram_reserve);

/* Verify path (AE_VERIFY_MODE, engine/llama/VBATCH.md): value NULL (unset), "" or "rows" gives AEB_MODE_ROWS (step 2,
 * the layer as ntok one-token sink runs); "union" gives AEB_MODE_UNION (step 3, one grouped run of the rows' union,
 * VRAM-held experts on the GPU for every row); case and blanks ignored; anything else AEB_EINVAL (keep rows). */
#define AEB_MODE_ROWS 0
#define AEB_MODE_UNION 1
int aeb_verify_mode(const char *value);

#ifdef __cplusplus
}
#endif

#endif /* AE_VERIFY_BATCH_H */
