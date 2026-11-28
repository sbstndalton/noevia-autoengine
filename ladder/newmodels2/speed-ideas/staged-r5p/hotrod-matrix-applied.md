| D6 | Strata-HotRod | Stand-in experts (replace a missing expert by a resident one) | **REJECT (lossy)** | changes answers; exact re-check ~25% slower per their docs |
| D7 | Strata-HotRod | Probabilistic draft acceptance | **REJECT (lossy under greedy parity)** | accepts drafts the target would not pick |
| D8 | Strata-HotRod | Disjoint expert slots across two GPUs | **N/A** | `-sm layer`: each layer cached only on its own card, no duplicates |
| H1 | Strata-HotRod / arcint 0042 | Look-ahead async upload of predicted layer l+1 experts into GPU slots on a second queue | **CANDIDATE (after CPU-miss fix)** | their 1-layer guess covers 85-88% of off-card experts; sync uploads cancelled the 21e hit gain, async may not |
