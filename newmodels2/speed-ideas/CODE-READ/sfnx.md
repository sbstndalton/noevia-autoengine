# sfnx (johnfink8/sfnx, CUDA, 3x V100, Qwen3.8-Flash-Next + 27B) — code read 2026-11-23
Clone: .../code-read/sfnx. CUDA only; reads below are algorithms, not kernels.

## M1. Lookup-first, MTP-chain-second drafting in one verify window (up to 16 rows)
1. Code: `src/session.cpp` `lookup_drafts()` (l.377), `Session::generate()` (l.548-600). N-gram length LOOKUP_N=3 over the live context, scanned backward; match accepted only if the token after the match equals the MTP head's first draft d1 ("lookup must agree with the draft layer's first token", else no lookup); backward match extension m grows the block: k=min(lk, max(LOOKUP_MIN=3, m)), up to 15 tokens. If a lookup exists the MTP chain is NOT run (cost saved); else the MTP chain is drafted token by token, length `chain_len()` adaptive, every 4th chain one longer ("explore") so the position beyond the chosen length stays measured. The draft layer still reads kept rows either way so its cells stay current. Window cost is nearly flat in rows (~13 ms at 3 rows, ~16 at 5, ~28 at 16).
2. Ours: `common/speculative.cpp` `common_speculative_draft()` l.3106: impls tried in list order, first non-empty result wins -> `--spec-type ngram-mod,draft-mtp` already gives lookup-first. Lacking: (a) the d1-agreement gate, (b) block length by match extension, (c) per-position acceptance bookkeeping that adapts chain length (we have `--spec-draft-p-min`), (d) draft head catch-up when MTP is skipped (PORT-CANDIDATES #4 KV-only catch-up).
3. Port: in the ngram impl return len = ladder(ext); add a second impl param n_min_ext; keep MTP KV in sync (KV-only catch-up). ~150 lines of C++ in common/.
4. EXACT at greedy (verify by argmax); sampled path needs rejection rule (they do it).
5. Source numbers (V100x3, Flash-Next UD-Q4_K_XL): code edit 367-382 tok/s, new code 200-229, prose temp 1.0 139; draft acceptance 47% prose / 34% at T1.0; MTP chain accepts 59-63% on new code.
6. Early abort at 49K: offline replay: take a 49K prompt containing a file, run plain greedy for 256 tokens of "edit this file", count tokens covered by an n-gram(3) match with ext>=2 (Python, no GPU). If <20% covered, abort.

## M2. Per-lane draft planning DP (`src/batch_plan.hpp` `plan_rows`)
Exact DP over lanes and drafts: maximise expected tokens per ms given per-position "stood" probability `reach[j]` and a measured window cost curve (8 rows ~20 ms, 16 ~34 on Q4), including graph-capture cost. Single stream collapses to: choose depth d maximising (1+sum reach)/cost(d+1). +4..43% over any fixed draft count on mixed traffic; 5% under on 6 lanes of T1.0 prose. Port cost S for a single lane (see MTPLX CostModelDepthPolicy, same idea with probes). Exact.

## M3. Conversation cache (`session.hpp` ConvCache, `session.cpp` checkpoint())
Checkpoints at message boundaries (turn token), `keep=N` before trailing late notes, every 4096 tokens inside a long first message; conversations that leave a lane parked in 128 GiB host RAM, LRU. Ours already: `server-context.cpp` ~l.4590-4640 checkpoints at user-message starts (`spans.is_user_start`, `last_user_pos`), `--cache-ram`, InferSSD disk prompt cache (`use_dir`). Gap: none of substance (verify at 49K with MTP, matrix #5).

## M4. Split-every-layer over 3 cards with in-graph peer stores (sums via GPU threads writing into the next card's memory, ring)
Needs P2P/BAR (our B50s: "no verified P2P"). fp16 sums are NOT exact (their own KL 7.5e-4 > bar on 2 cards), fp32 costs 30%. Reject for exactness. Idea for later only: attention split by position in blocks of 4 round-robin with merged partials (exact online-softmax merge) = what our `FA_DPAS_SHARED_KV`/Meta split does.

## M5. n-gram table on disk (`FNX_NGRAM=disk`, `ple_io.cpp` `ngram_prefetch`)
The model's 28.8 GB per-layer hashed n-gram embedding table (our "PLE table, 26.8 GiB", W10) read-ahead from SSD for the NEXT window's tokens while the draft layer runs: ~1% decode cost, 7-12% cold prompt cost, logits unchanged. Gives back ~26 GB RAM. We keep it in RAM/mmap; relevant only if RAM becomes the limit at 262K (61 GB RAM host). Exact. Screen: none needed unless RSS pressure appears.
