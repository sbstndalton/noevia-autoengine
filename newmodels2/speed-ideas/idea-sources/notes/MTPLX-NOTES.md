# MTPLX: what it does, what we already have, what we copied

Written 2026-11-17. Source: https://github.com/youssofal/MTPLX (Apache-2.0). MTPLX is a Python/MLX runtime for Apple Silicon. Its Metal kernels and MLX code cannot run on Intel Arc. Only its ideas can be copied.

Read for this note: README, docs/benchmarking.md, docs/concurrency/qwen35b-mtp-batch.md (first part), and the opening sections of mtplx/adaptive.py, adaptive_dtemp.py, draft_sampling.py, draft_lm_head.py, context_copy.py, loop_guard.py, prefill_plan.py and cli.py (tune options). Not read in full: generation.py (767 KB), cache_state.py, session_bank.py, a3b_mtp_batch.py. Rows that rest on the README only say so.

## 1. How our engine handles MTP drafts

Source: `git show 5f60181:engine/llama/...` in `~/noevia-work/autoengine-live`. Files: `tools/server/server-context.cpp`, `common/speculative.cpp`, `common/sampling.cpp`, `tools/server/server-common.cpp`, `tools/server/server-task.cpp`. Flags confirmed in `llama-server --help` of image `autoengine-llama:5f60181-master`.

**Two ways to accept a draft. Both exist in our engine.**

1. Greedy draft with exact match. This is the default. The head proposes its top token for each of up to K positions. The target scores all of them in one batch. At each position the target samples its own token with its normal sampler. If that token equals the draft token, the draft token is kept and the next position is checked. At the first position where they differ, the target's token is used and the rest of the draft is dropped. Code: `common_sampler_sample_and_accept_n`.
2. Probabilistic draft with rejection sampling. Off by default. Switch: `--spec-draft-sampling probabilistic`. It is used only when the request temperature is above 0. The head samples a token from its own distribution q (its top 10 tokens, at the target's temperature). The target accepts it if p >= q, else with probability p/q. On rejection the target samples from the remainder max(p - q, 0). This is the Leviathan-Chen rule that MTPLX uses. Code: `common_sampler_sample_and_accept_n_rejection`. At temperature 0 the engine falls back to way 1 (`use_spec_rejection` returns false).

**Bonus token.** Yes, in both ways. When all K draft tokens are accepted, the target samples one more token from the last row of the same batch. So a verify step gives between 1 and K+1 tokens.

**Is it exact?** By design, yes, in both ways. In way 1 every token that leaves the server is the token the target itself sampled. The draft only decides how many positions one batch can settle. In way 2 the accept and resample rule gives the target's distribution for any q. How I know: I read the code above. The engine tree also has a unit test for way 2 (`tests/test-speculative-rejection-sampling.cpp`). I did not run it.

**What is not proven.** Numbers. Plain decoding scores one token per pass. The verify pass scores K+1 tokens in one batch. Tiny rounding differences between the two can flip a near tie. If that happens the text differs even though the method is exact. Nobody had measured this on our hardware. The `mtptune` step now measures it (same text at temperature 0, see section 3).

**Does MTP change the output?**
- Temperature 0: it should not. Not measured yet (job 0445 is the first measurement).
- Temperature above 0, greedy draft: same distribution. The sampler draws once per position with or without drafting, so the same seed should give the same text. Expected from the code, not verified.
- Temperature above 0, probabilistic draft: same distribution, different random draws, so different text for the same seed.

**What the server reports.**
- Per request, in `timings`: `draft_n` (draft tokens generated) and `draft_n_accepted`. Present only when drafting happened.
- `/metrics`: `llamacpp:spec_decode_num_draft_tokens_total`, `..._accepted_tokens_total`, `..._num_drafts_total` (verify steps), and `..._accepted_tokens_per_pos_total{position="N"}`.
- Server log per request: `draft acceptance = ... mean len = ...`.

**Knobs (all confirmed in --help).**

| Flag | Default | What it does in the MTP path |
|---|---|---|
| `--spec-type draft-mtp` | none | turns MTP drafting on |
| `--spec-draft-model` / `--model-draft FILE` | unused | separate head file. Needed for Gemma 4 (head is its own file). Not needed when the head is inside the model file (Qwen3.5-4B, Qwen3.8-27B Q8) |
| `--spec-draft-n-max N` | 3 | draft depth. Heads with one layer per step clamp it to their layer count |
| `--spec-draft-n-min N` | 0 | a draft shorter than this is thrown away |
| `--spec-draft-p-min P` | 0.00 | stop drafting when the head's top probability is below P. A simple confidence gate |
| `--spec-draft-sampling greedy\|probabilistic` | greedy | the two ways above |
| `--spec-draft-backend-sampling` | on | draft sampling on the GPU |
| `--spec-draft-p-split P` | 0.10 | in --help. I found no use of it in `speculative.cpp`, so it does nothing for MTP |
| `-ctkd`, `-ctvd`, `-ngld`, `-devd`, `--spec-draft-n-ubatch` | f16, f16, auto, same as model, same as model | draft KV type, layers on GPU, device, batch size |
| `--spec-synth-len`, `--spec-synth-rates` | off | fake acceptance, for benchmarks only. Never use for real output |

Depth is a server start flag. I found no per-request override.

**Gaps in how we used it so far.** Depth was picked by hand (4 for Gemma, 2 for Qwen). The probabilistic mode was never switched on in any conf. Answer quality with drafting was never measured.

## 2. MTPLX ideas, one row each

"Gain" is marked M (measured by MTPLX on Apple Silicon, from their README or code comments) or E (my estimate for our hardware, not measured).

| # | MTPLX idea | What it is | Do we have it? | Can it be copied to llama.cpp on Intel Arc (SYCL)? | Effort | Expected gain | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | MTP self-drafting | The model's own MTP head drafts K tokens. One batched pass verifies them. No second model in memory | Yes. `--spec-type draft-mtp` | Already there | None | M: 1.6x to 2.7x decode on Macs. Ours, old runs: 33 to 48 tok/s on Bolt-E4B, 31 to 44 on Gemma E4B | Have it |
| 2 | Rejection sampling with residual (Leviathan-Chen) | Accept a sampled draft token with probability min(1, p/q), resample from the remainder on rejection. Exact at any temperature | Yes, but off. `--spec-draft-sampling probabilistic` | Already there | None. One flag | M: acceptance 97.6 / 95.2 / 88.1 / 75.6 % for depths 1 to 4 on a 27B at temperature 0.6. E: better acceptance than our greedy default whenever temperature is above 0, which is how chat runs | Build now. `mtptune` measures it (arms p1 to p4) |
| 3 | Bonus token | One extra target token when the whole draft is accepted | Yes | Already there | None | Part of row 1 | Have it |
| 4 | Depth tuner (`mtplx tune --retune`) | Run real decoding at each depth on this machine. Plain decoding is the baseline. Save a depth only if it wins | No, until now | Yes. It is a script around the server | Done | M: on a 16 GB Mac mini the tuner chose depth 1 for a 9B, 14.4 to 23.0 tok/s, where the default was 3. E: we picked depth by hand, so some confs are likely at the wrong depth | Built now: ladder step `mtptune` |
| 5 | Same-text check and sampled check | MTPLX compares 1,000 four-token samples from the fast path and the plain path by token id | Partly. The engine has a unit test for the sampler. Nothing checked whole runs | Yes, script only | Temperature-0 check: done. Sampled check: about half a day | Finds numeric drift. No speed gain | Built now (temperature 0, inside `mtptune`). Sampled check: later |
| 6 | Head must match the trunk | MTPLX refuses a head that was not trained against those exact weights | No rule. Our Bolt-E4B conf uses the Gemma E4B head | Yes. Policy plus the tuner | None | E: avoids a draft that costs more than it saves | Build now. `mtptune` shows acceptance for such a pair. `mtp-heads.tsv` marks it |
| 7 | Prompt-copy drafting (`context_copy.py`) | When the output starts to repeat a stretch of the prompt, propose that stretch as one block. Falls back to MTP when there is no match | Close. The engine has `ngram-simple`, `ngram-map-k`, `ngram-mod`, `ngram-cache`, and `--spec-type` takes a list | Already there as flags. Not tested together with MTP | Small. A new arm in the tuner and a copy-heavy test prompt | M: +46 to +71 % decode on edit-style coding work, about zero on free text | Later, next tuner addition |
| 8 | Confidence gate / adaptive depth (`adaptive.py`) | Change depth per cycle from recent acceptance, or stop a draft early when the next token is not worth its cost | Partly. `--spec-draft-p-min` stops a draft on low head confidence. No per-cycle controller | p-min: yes, flag only. Controller: needs an engine source change (C++ in `speculative.cpp`, no kernels) | p-min sweep: small. Controller: medium | E: a few percent at depths 3 and 4, where late positions are often rejected | Later. p-min sweep first, only if `mtptune` shows depths 3 and 4 losing to 2 |
| 9 | Draft temperature (`draft_sampling.py`, `adaptive_dtemp.py`) | Draft at another temperature than the target. A controller moves it with measured acceptance. Still exact, because only q changes | No. Our drafter copies the target temperature | Needs an engine source change (sampler code, no kernels) | Medium | M: +4 to +13 % in three of their four test cells, -11 % in one. That is why they ship it off by default | Later. Low priority |
| 10 | Quantised or shortened draft head (`draft_lm_head.py`) | The draft uses a lower-bit copy of the output layer, or a shortlist of the vocabulary | Partly. Our head files are already Q8_0, Q4_0 or Q4_K_M | Lower-bit head file: yes, with the normal quantise tool. Vocabulary shortlist: engine source change | Requant: small. Shortlist: medium | E: small. Matters most when the output layer is a large share of the draft cost | Later |
| 11 | Warm-prefix session bank in RAM | Keep the state of recent chats so the next turn does not re-read the prompt | Yes. Prompt cache (`--cache-prompt`, `--cache-ram`, context checkpoints) | Already there | None in the engine | M: an 18.5K-token prompt with 18.4K served from cache | Have it. Note: `--cache-ram` defaults to 8 GB, the setting behind the DaServer memory hang (#697) |
| 12 | SSD session cache across restarts | Save chat state to disk and load it after a restart | The mechanism, yes: `--slot-save-path` and slot save/restore. The saved file includes the draft state. Nothing calls it today | Engine: already there. The app or the model manager must call it | Medium, outside the engine | M: a 96,760-token chat restored in 8 ms. E: ours is limited by SSD read speed and KV size, so seconds, not milliseconds | Later. Belongs to the Noevia backend, not to this campaign |
| 13 | Chunked prefill for long prompts | Read a long prompt in pieces so memory stays bounded | Yes. `-b` and `-ub` | Already there | None | No new gain | Have it |
| 14 | "Why is it re-reading" notice (`prefill_plan.py`) | Before a long re-read, tell the user how much is cached and why the rest is not | No | Yes, from server timings (`cache_n`) in the app | Small, app side | No speed gain. Fewer "it hangs" reports | Later, app side |
| 15 | Loop guard (`loop_guard.py`) | Anti-repetition penalty that switches on only after a real loop is detected. Normal output is untouched | Partly. The engine has DRY and penalties, but always on, not armed by a detector | Needs an engine source change (sampler, no kernels) | Medium | Quality, not speed | Later, only if we see loops |
| 16 | Batched MTP for several requests (`a3b_mtp_batch.py`) | Up to 8 requests share one fixed-width MTP graph | The engine drafts for several slots already. We run one slot (`-np 1`) | Not needed | None | None for one user | Not applicable now |
| 17 | Compiled verify kernels, "Turbo" and "NAX" modes | Hand-built Metal and MLX kernels for the verify pass and for MoE layers | No | Not as code. The same goal on Arc means new SYCL kernels | Large | M: a big part of their 2x. E: unknown for us | Later, needs its own project (accelerator kernels) |
| 18 | n-gram table streamed from SSD (Flash-Next) | Keep the 32 GB table on disk and read rows on demand | Similar. Our engine has its own SSD tier for expert weights (`--ssd-*` flags). I did not check whether it covers the Flash-Next table | Our own design | None | None new | Have a version of it. Not checked in detail |
| 19 | Fan control and thermal modes | Pin fans at maximum for clean timing and long runs | No | No. Apple-only tool. MS02 is a desktop with fixed cooling | None | None | Not applicable. Our stand-in: one job at a time through evalq, and the closing baseline in `mtptune` that shows speed drift |
| 20 | Forge: train an MTP head for a model that has none | Convert, train an adapter, verify, publish | No | The training is separate from MLX in principle, but we have no training set-up | Large | Would give heads to Qwen3.5-9B and Gemma 4 12B, which have none on disk | Later, needs its own project. First check whether heads for those two are published |
| 21 | Acceptance by depth on a dashboard | Live acceptance per draft position | The numbers, yes (`/metrics`). No screen | Yes | Small | None directly | Later. `mtptune` already prints them per depth |
| 22 | Mac app, model catalogue, OpenCode and Hermes launchers | Product shell | Not relevant | Apple-only or product choices | None | None | Not applicable |

## 3. What was built from this

- `ladder/mtp-tune.sh` and `ladder/mtp-tune-report.py`: the depth tuner. Ladder step `mtptune` in `run-step.sh`. Budget row in `queue-model.sh`.
- `ladder/mtp-heads.tsv`: which head file goes with which conf.
- `ladder/mock-mtp-server.py`: fake server for testing the tuner with no GPU.
- `ladder/stream-timing.py`: three optional flags (`--question`, `--temperature`, `--full-answers`) and extra fields per row. The `timing` step is unchanged.

How the tuner decides: see the top of `mtp-tune-report.py` and the "MTP depth tuner" section in `STATUS.md`.

## 4. The three most useful ideas for us

1. The depth tuner with a plain-decoding baseline (row 4). Built.
2. Rejection sampling for sampled chat (row 2). The engine has it. It was never switched on or measured. The tuner measures it.
3. Prompt-copy drafting next to MTP for edit-style work (row 7). The engine has n-gram drafters. Needs one more tuner arm.

## 5. Limits of this note

- No MTPLX number was reproduced. Their numbers are from Apple Silicon and do not transfer.
- The gains marked E are guesses until `mtptune` results exist.
- The tuner uses one kind of task (a long prose report on mixed text). Acceptance is higher on code and copied text.
