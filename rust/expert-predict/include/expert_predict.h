/* expert_predict.h: C ABI of rust/expert-predict (autoengine, MIT). Design: research/EXPERT-PREDICTOR.md.
 *
 * Host-side next-layer expert predictor for the SSD sink's prefetch hint (Stage A), and the gate-1 scorer that
 * compares it with the graph's router hint. Link libexpert_predict.a (staticlib, panic=abort; every entry point
 * validates its input and returns -1 instead of aborting).
 *
 * Thread safety: none; one predictor handle per sequence, used from the sink's decode thread.
 */
#ifndef AE_EXPERT_PREDICT_H
#define AE_EXPERT_PREDICT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct aep_handle aep_handle;
typedef struct aep_score aep_score;

/* Load an AEP00001 table (expert-predict build ... --all). NULL on any error. */
aep_handle * aep_open(const char * path);
void aep_close(aep_handle * h);
/* New request: forget the previous token's experts. */
void aep_reset(aep_handle * h);
/* Record layer `layer`'s n routed ids and write up to m predicted experts of the next MoE layer to out (best first).
 * Returns the count written (0 at the last or an unknown MoE layer) or -1; *next_layer (may be NULL) gets the
 * predicted layer id or -1. */
int32_t aep_predict(aep_handle * h, int32_t layer, const int32_t * ids, int32_t n, int32_t * out, int32_t m,
                    int32_t * next_layer);

/* Gate-1 scorer: which = 0 router hint, 1 aep_predict; recall of the ranked list at 10/16/32/64. */
aep_score * aep_score_open(void);
int32_t aep_score_add(aep_score * s, int32_t which, const int32_t * ranked, int32_t n_ranked, const int32_t * actual,
                      int32_t n_actual);
/* Writes a two-line report into buf (len bytes, NUL-terminated, truncated) and frees s; returns the full length. */
int32_t aep_score_close(aep_score * s, char * buf, int32_t len);

#ifdef __cplusplus
}
#endif

#endif
