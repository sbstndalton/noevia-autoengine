# COUNCIL-50TPS: Fable member (judgment and red team)

Written 2026-11-24 about 3:30 PM ET. Read-only review: no jobs run, no code changed. Sources are named per figure. "RN" = RESULT-neon.md, "CR" = CODE-READ/.
Figures marked (my estimate) are my arithmetic from logged sizes, not measurements.

## 1. Verdict in five lines

1. 50 tok/s exact, at 49K, with IQ3_XXS and a 262K f16 KV on 2x B50 is not a sensible near-term target. My odds: under 10% in two weeks, maybe 15% ever on this hardware under the current rules.
2. The right targets: 30-32 tok/s exact within days, 35-38 as the stretch. 50 is a hardware goal (about 48-64 GB of VRAM) or a clearly flagged lossy profile.
3. The Flash-Next "sweet spot at 23% GPU, 115 ms/pass" is a measurement artefact. In tok/s the cache split is flat. The decode-frac work (26a, 26d) is chasing it and should stop.
4. The biggest, best-evidenced win on the table is the 27B at 194K, not Flash-Next: the profile shows the cold-KV CPU path runs serially and at about a quarter of RAM bandwidth. 6.5 tok/s could become 12-20.
5. The team's own top-ranked engine item (fused CPU-miss op + doorbell, CR 00-TOP5 group A item 1) has not been built. Today went to roughly ten config sweeps with a net gain inside the noise.

## 2. Is 50 the right target?

### What a pass costs today
Champion 25j: 64 tokens in 20 passes (64 minus 44 accepted), 124.6 ms/pass including 14.8 ms draft (RN 25j). So real tokens per pass is 3.2, not 3.59 (3.59 is mean accepted length per non-empty draft).
Rows=5 verify breakdown, wall 116.1 ms: gpu_wait 70.2, cpu 22.0, launch 18.5 (RN 25k).
Moving ALL experts to the CPU (cache0, RN 25v) costs only about +8 ms/pass. So GPU expert work is only about 30-35 ms of the 70; the other 35-40 ms is GPU work that is not experts (attention over 49K for 5 rows, shared weights) (my estimate).

### What 50 needs
50 tok/s at 3.2 tokens/pass is 64 ms/pass in total. That means, at the same time: draft 14.8 -> about 8, launch 18.5 -> about 5, non-expert GPU 35-40 -> about 20, experts (GPU 30-35 + CPU 22) -> about 30 fully overlapped. Every part must drop 2-3x together. No single lever does it.

### Bandwidth floor (my estimate)
One token reads 4.4 GiB of weights (RESULT-weights.md row 4), of which about 0.77 GiB is experts (480 experts x 1.6 MiB; 11.2 GiB = 6,989 experts, RN 25f). A 5-row verify pass reads about 3.6 GiB shared + up to 3.8 GiB experts + 1.4 GiB of KV at 49K, so 8-9 GiB.
The two cards work one after the other (layer split), so the GPU side sees 224 GB/s, not 448: about 34 ms floor. The CPU share (36% of experts, about 1.3 GB) at 55-60 GB/s is about 23 ms, and it measures 22 ms: the CPU expert path is already at its bandwidth limit.
Perfect overlap, perfect kernels, zero launch: about 40 ms verify + 10 draft = 64 tok/s. That is the physical ceiling. Real low-bit kernels reach 50-60% of bandwidth, which gives 36-40 tok/s. 50 needs 75%+ efficiency everywhere with no overhead.

### The case for 50
- arcint reports IQ3_XXS at 30.6-37.9 tok/s on ONE B60 with a similar hit rate after its doorbell change (CR arcint.md M1.5).
- The floor arithmetic above says 50 is not physically excluded.
- A perfect drafter would give 5 tokens/pass instead of 3.2.

### The case against
- All-experts-resident (how HotRod gets 55-72) cannot be configured here. Experts are about 39.4 GiB; next to 7.7 GiB KV, 3.7 model, 3.4 draft and 2.4 compute (RN owner Q&A 07:45), 32 GiB leaves about 14.8 GiB. Not even a 1.75-bit quant fits beside a 262K f16 KV.
- Even a perfect drafter at today's pass cost gives 39 tok/s.
- Every external 50+ figure is at 2-4K context (section 4).

### Decision
Commit to 32 exact at 49K, stretch 38. Report 50 to the owner as: "needs about 2x 24-32 GB cards so 80-100% of expert bytes are resident, or a lossy opt-in (smaller quant, tail-skip)". On this box under the exactness and f16-262K rules, it is not a plan, it is a hope.

## 3. What the team is probably wrong or blind about

### 3.1 The U-curve is an artefact of ms/pass
ms/pass = decode time / (64 - accepted). A run that accepts fewer tokens makes more, narrower passes, and narrower passes are cheaper. In tok/s the sweep is flat:

| GPU share of experts | ms/pass | tok/s | accepted | job |
|---|---:|---:|---:|---|
| 79% | 134.6 | 22.29 | n/a | 25t |
| 64% | 124.6 | 25.28 | 44 | 25j |
| 49% | 123.8 | 24.23 | 43 | 25u |
| 37% | 126.2 | 24.96 | 44 | 25u |
| 23% | 115.1 | 23.80 | 41 | 25u |
| 0% | 132.7 | 22.61 | 43 | 25v |

The "sweet spot" arm is slower in tok/s than the champion. Same effect elsewhere: nmax3 117.2 ms/pass and pmin06 114.7 ms/pass were both rightly dropped on tok/s (RN 25r). The STATE block in RESUME-NEON.md still lists 115.08 as a result and decode-frac as "Next". 26a and 26d came back at 9.35 and 7.56 tok/s: a broken arm for a goal that is not real.

### 3.2 Single 64-token runs cannot resolve the deltas being kept
- One accepted token more or less changes the pass count by one in twenty: 4-5% tok/s.
- Same config, repeated: 137.8 / 131.3 / 132.7 ms/pass (25g y8-slmy4, 25f c11g-p60, 25e champ-y8). Earlier, three runs of one config gave 20.16 / 23.54 / 20.83 tok/s (RESUME-NEON.md, 07a).
- So anything under about 8% from one run is unproven. That covers K8 MMV_Y=8 (+3.0%), most of K10, and several DROPs (D20, D23, D26, D27). Some drops may have been good ideas.
- Early abort uses the median of the first 3 passes (tools/speed5-early-abort.py, --passes 3). Passes vary from 1 to 5 rows and 25k logged a one-off 105 ms stall in the first rounds. This rule can kill good arms.

### 3.3 "Exact" has no single reference
The same 49K prompt has produced four different outputs: 1439490f09b7, 5051ae388106, e083b74b5dce, 9a9617000341. Cache size alone moves it (25u: 7000 MiB -> 1439, 4800 -> 5051, 2800 -> e083). So GPU and CPU expert kernels do not sum in the same order, and output depends on which expert sits where. Each "64/64 exact" is against whichever earlier run happened to match. Two consequences: speed comparisons across different hashes compare different texts with different acceptance; and production output will change with cache state. The owner's exactness rule needs a definition: one named reference path, plus a logit-margin check proving each flip is a true near-tie.

### 3.4 Flash-Next at depth is an acceptance problem
49K: 44 accepted, 3.2 tokens/pass, 124.6 ms. 194K: 32 accepted, 2.0 tokens/pass, 158.7 ms (RN 25h). Of the 2.04x slowdown, 1.6x is lost acceptance and only 1.27x is pass cost. Nobody has asked why. It may be the prompt text, or the draft head (one layer, Q4_K_M, trimmed vocab) degrading with depth. Cannot know until measured on the same text at both depths.

### 3.5 The figures in the brief are stale
The champion config logs hit_rate 63.6-65.1% and 97.7-99.2% of layer lookups with a CPU expert (25j t8-adapt0 server.log), not 77-80% and 92-95%. Practically every layer pays the CPU hand-off. Hit rate cannot pay off while the cost is per layer and not per miss (CR strata-hotrod.md H4 says the same).

### 3.6 Nobody has profiled the non-expert GPU time
All Flash-Next work is on experts and cache. But about 35-40 ms of GPU time per pass is not experts, plus 18.5 ms launch. Shared weights are 3.6 GiB per pass, as many bytes as the experts, including 1.2 GiB of BF16 hc_* (RESULT-weights.md row 4).

### 3.7 27B at 194K: the "parallel" split-KV is serial and slow
Profile 26c (evals/logs/1200-speed5-26c-27b-f16-profile194k.log, rows=3 lines): wall 244 ms = cpu 163 + gpu_wait 37 + launch 31 + copies 9. The parts add up to the wall, so the CPU cold tier and GPU hot tier are not overlapping. Cold bytes: 38.9K tokens x 4 MiB per 1K per layer x 16 layers = 2.4 GiB (sizes from RN section 4, split-KV design). 2.4 GiB in 163 ms is about 16 GB/s; the design assumed 55-65 and kvhost measured 35. A rows=1 pass still costs 220 ms.
Also HOT_CELLS was cut to 155,648 only to fit scratch buffers, while pure VRAM holds 180K (RN 25a, 25b5). At 194K that is 38.9K cold tokens where 14K would do.

### 3.8 Quality gate
Needle recall tests retrieval only. IDEAS-INDEX.md line 311-312 records that IQ3_XXS "fails hard sometimes" on real tasks and that we have no quality benchmark beyond needles. The team may be tuning a file the owner will not want to use. Three exactness-relevant items add to this: trimmed draft vocab is draft-only (safe), but hash drift (3.3) is not covered by any gate.

### 3.9 Alternatives the team has not properly tried
- Doorbell / fused CPU-miss op: ranked first by the code read, not built. It is also the door to graph capture: with CPU splits in the scheduler, a whole-pass command list is impossible (CR strata-hotrod.md H6).
- Experts split across both cards inside one layer (both cards busy at once, 448 GB/s): dropped as N/A because of the layer split (CR H6); round 1 tried only a static version. Worth at most about 10 ms/pass (my estimate), after the doorbell.
- Pure-CPU experts: already answered by cache0 (22.6 tok/s). Dead end, the CPU is at its bandwidth limit.
- Attention on CPU: no. That is exactly what makes the 27B slow at 194K.
- Router lookahead prefetch: recall is weak (0.32, RESULT-weights.md) and HotRod found lead time, not recall, is the limit. Skip.
- Two-branch draft tree: positions 3-4 accept at 0.56 / 0.44 (RN 25m stats). Upside maybe +10%, costs rows. Later.
- Commit/draft overlap (HotRod H3): small, cheap, after the doorbell.

## 4. Are the external targets like-for-like? No.

| Claim | What it really is | Fair reading |
|---|---|---|
| arcint 53.8 tok/s | 4K context, one 32 GB B70, about 25 GB of expert slots, quant not stated beside the number (CR arcint.md "READ THIS FIRST") | Same source: 34.9 at 65K, 24.6 at 131K (IDEAS-INDEX.md line 285). The like-for-like figure near our 49K test is about 35, on a card with 2x our VRAM per card. KV type unknown. |
| HotRod 55-72 | 2K prompt, 2x B60 (48 GB), IQ2_XS, ALL experts resident, acceptance 71-98% (IDEAS-INDEX.md line 298) | Tells us nothing about 49K or partial residency. Their own partial-residency run (47% resident, B70) is where the useful numbers are. |
| 5090 at about 104 | 32 GB card, int8 KV, agentic workload, context not stated (IDEAS-INDEX.md lines 309-311) | A 5090 has roughly 8x the memory bandwidth of one B50 (my general knowledge, not in our files). Scaled, 104 there is about 13 here. We are already at 25. The same source says this quant fails hard sometimes. |

A fair comparison needs: same quant file, same prompt length (49K), same KV type, same MTP settings, same acceptance on the same text, and VRAM per card stated. None of the three provides that. Stop quoting them as targets; use arcint's 65K figure (about 35) as the only rough peer.

## 5. Decision: next two days

### Top five moves
1. Fix the yardstick (half a day, no GPU-heavy work). Report tok/s with accepted count, verify ms at fixed rows=5, and draft ms, over at least 256 tokens and 3 repeats; compare kernels on fixed-row pass cost only. Raise early-abort to 8+ passes of equal row count. Name one exactness reference and add a logit-margin check for flips. Until this exists, changes under 8% cannot be judged.
2. 27B at 194K cold-KV path. Make the CPU cold tier truly overlap the GPU hot tier, bring the CPU f16 attention toward 50 GB/s (unit bench on the N5 first), and shrink scratch so HOT_CELLS can rise toward 180K. Expected: 6.5 -> 12 tok/s from the kernel alone, up to about 20 with overlap (my estimate). Largest relative gain, clearest evidence.
3. Flash-Next doorbell (CR arcint M1 + HotRod H1). First the 200-round-trip ping-pong probe on a B50; abort if the median is over 30 microseconds. Then the fused per-layer CPU-miss op. Expected 124 -> 95-105 ms/pass, about 30-33 tok/s.
4. After 3: collapse host round trips (launch 18.5 ms, 49 splits) with a recorded whole-pass graph, and profile the non-expert GPU time by op class. This decides whether 35-38 is reachable.
5. One-off quality check of IQ3_XXS against a 4-bit reference at 49K or more (top-1 agreement / KL on logits, plus a small slice of the 54-task suite). Not a sweep: a single go/no-go on whether this file deserves more speed work.

### Stop
- Config sweeps (MMV_Y, SLM_Y, n_max, p_min, threads, cache sizes): about ten today, net result inside noise.
- DECODE_FRAC (26a, 26d) and any plan built on the 115 ms/pass figure. Correct the STATE block.
- Bigger expert cache and kv_stream for Flash-Next speed: 25f and 25t both showed no gain.
- ms/pass as a headline number.
- Keep/drop decisions on one 64-token run for deltas under 8%.
- Quoting 53.8, 55-72 and 104 as targets.

### The one measurement that would most change the plan
A per-op-class GPU time split of one rows=5 verify pass at 49K: attention, shared weights, GPU experts, idle waiting on the host. If non-expert GPU time is 40 ms or more, expert and doorbell work tops out near 30 tok/s and effort must move to attention and shared-weight kernels. If it is under 20 ms, the doorbell route can reach 35+. Runner-up: the doorbell ping-pong probe, which decides move 3 in minutes.

## 6. Confidence
- High (about 85-90%): the U-curve artefact, the noise floor, the hash drift, the serial 27B profile. All are arithmetic on the team's own logs.
- Medium (about 60%): 30-33 tok/s from the doorbell. It rests on other engines' numbers and on a probe not yet run on a B50.
- Medium-low: the bandwidth floor and the 30-35 / 35-40 ms GPU split. These are inferred from sizes and the cache0 arm, not measured.
- Low (under 10%): 50 exact on this hardware in two weeks.

Cannot know until measured:
- what the 70 ms of GPU wait consists of;
- whether the doorbell round trip is fast on a B50 (2.4 microseconds was measured on a B60);
- why acceptance falls at 194K;
- whether the CPU cold-KV attention can reach RAM bandwidth, or is limited by f16 conversion;
- whether IQ3_XXS is good enough for the owner's real work;
- B60/B70 bandwidth and the quant behind arcint's headline, which are not in our files.
