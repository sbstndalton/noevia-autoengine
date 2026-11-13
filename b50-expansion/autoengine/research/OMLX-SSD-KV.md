# oMLX SSD-backed KV cache, mapped onto the B50 SYCL engine

Author: b50-haiku-omlx (research worker), 2026-11-13. Read-only. No builds, no model runs, no downloads.
Sources read: shallow clone of `jundot/omlx` at `624cff0e` (2026-11-13) in `~/noevia-work/research-src/omlx/`; `llama-upstream/wt-up` at `485af1ff` (our llama.cpp fork); existing notes in `autoengine/research/` and `agents/b50-lead.STATE.md`.

## 0. Which project

Searches for "oMLX" return several names: `jundot/omlx` (Apache-2.0, Apple-silicon MLX server, the one with an SSD KV tier, announced in ml-explore/mlx discussion #3203), plus forks/mirrors `sooth/omlx`, `docxology/omlx`, `v7idea/omlx` seen only in search results. I covered **`jundot/omlx`** only. Its own README says it is built on mlx-lm's BatchGenerator and began from vllm-mlx (README, search summary). Version: the repo's `pyproject.toml` names it `omlx`; I did not check the exact version.

Important caveat: oMLX is an MLX/Metal server. Nothing here runs on SYCL. Only the design ideas and the cache logic transfer.

## 1. How it works (what the code does)

**Tiers.** Three layers, per README "Tiered KV Cache" (`README.md:185-195`) and the architecture diagram (`README.md:409-411`):
- GPU paged blocks: `PagedCacheManager` (`omlx/cache/paged_cache.py:490`). vLLM-style fixed blocks, ref counts, copy-on-write (`_cow_copy_block` 1394, `fork_block_table` 1339).
- Hot tier in RAM: `BlockAwarePrefixCache` (`omlx/cache/prefix_cache.py:244`) keeps block tensors in memory. A process-wide byte budget is `SharedHotCacheBudget` (`omlx/cache/paged_ssd_cache.py:1597`).
- Cold tier on SSD: `PagedSSDCacheManager` (`omlx/cache/paged_ssd_cache.py:1756`), one safetensors file per block.

**Block size and hash chain.** Default block = 256 tokens (`paged_ssd_cache.py:87`). Block hash = SHA-256 over model name, parent hash (or `b"omlx-root"` for the first block), the token tuple, and optional extra keys such as VLM image hashes (`paged_cache.py:84-130`). Chaining means a block's hash depends on the whole prefix before it, like vLLM.

**Prefix matching.** `fetch_cache` (`prefix_cache.py:811`) walks blocks from the start, hashing as it goes, and stops at the first miss. `get_computed_blocks` (`paged_cache.py:994`) does the same against the GPU index. Matched blocks get their ref count raised, so they are shared, not copied. A separate `find_shared_prefix` (`paged_cache.py:1307`) serves in-batch sharing.

**What is kept hot.** Blocks that are referenced by a live request are protected. Unprotected hot-cache blocks are freed in LRU order by `process_memory_enforcer.py:1285` when memory pressure hits. Hot-tier size is set by `--hot-cache-max-size` (README:360, e.g. `20%`).

**Write path (hot → SSD).** When a hot block is evicted, `_enqueue_ssd_write` (`paged_ssd_cache.py:2112`) does three things in order: (1) park the tensors in a pending-write buffer so a concurrent read can hit RAM, (2) add the block to the SSD index so it is visible, (3) push onto a bounded `queue.Queue` (`:1985`). Queue depth is sized from RAM: target 10% and hard cap 30% of host RAM (`:68-69`, `_compute_max_pending_writes` `:103`). If the queue is full after a 1 s wait (`:72`), the caller writes inline (`:2170-2175`). A daemon thread `_writer_loop` (`:3426`) drains the queue. It writes with plain Python I/O, not MLX (`_write_block_file` `:3290`), to a temp file and then renames it.

**Durability.** Temp file, rename, then fsync of the parent directory (`_fsync_parent_dir` `:1017`, `_write_safetensors_no_mx` `:1051`).

**Read path (SSD → RAM).** `load_block` (`:4221`) checks the pending buffer first (no I/O), then reads the file, with a timeout so inference cannot deadlock (`:4225-4226`). I found **no separate prefetch thread** for KV blocks. The only "prefetch" grep hits are for model PLE/engram embeddings (`omlx/scheduler.py:4721-4745`). So I read the SSD tier as restore-on-prefix-match, not decode-time paging. This is my reading of the code, not a documented claim.

**Eviction on SSD.** `PagedSSDCacheIndex` is an `OrderedDict` LRU (`:1258`). `evict_until_size` pops the oldest entries until the total is under target (`:1357-1398`). Each entry's `last_access` is updated by `touch` (`:1327`). Default SSD cap `auto` = 50% of (free disk + existing cache files) (README:382). Fixed cap via `--paged-ssd-cache-max-size`.

**File format and layout.**
- One `.safetensors` file per block: `<cache_dir>/<first hex char>/<full hash hex>.safetensors` (`paged_ssd_cache.py:2313-2324`), 16 subdirs.
- Per-layer tensors stored as keys/values, with `layer_cache_types` and `layer_meta_states` for non-KV layers (`:1150-1212`).
- Metadata includes `block_hash`, `parent_hash`, `token_count`, `block_size`, `cache_signature`, `model_name` (`:1150-1212`). The signature gates reuse: a block written under another model, numerics, or quant is ignored (`_cache_compat_signature` `:294`, `cache_signature_for` `:449`).
- Restart survival: index rebuilt from the directory (`:2478-2483`).

**Batching and multiple sessions.** Continuous batching comes from mlx-lm's BatchGenerator (README, `omlx/scheduler.py`). Each request gets a `BlockTable` (`paged_cache.py:452`). Two requests with the same prefix share blocks by ref count. Divergence triggers copy-on-write of the tail block. Sessions do not share a single contiguous buffer, so sharing is per-block, not per-slot.

**Measured claims.** The author's post reports TTFT 30–90 s → 1–3 s on long coding-agent contexts (mlx discussion #3203, user-reported, not verified by me).

## 2. What llama.cpp already offers (our fork, `wt-up` @ `485af1ff`)

| Feature | Where | What it does |
|---|---|---|
| `--cache-ram N` (default 8192 MiB) | `common/arg.cpp:1687`, `common/common.h:657` | Host-RAM prompt cache. Stores whole-slot states of finished prompts. `-1` unlimited, `0` off. |
| prompt cache lookup | `tools/server/server-task.cpp:1838` `server_prompt_cache::load` | Picks the cached state with the longest common prefix. Skips entries where `f_keep < 0.25` ("don't trash large prompts"). |
| prompt cache eviction | `server-task.cpp:1923` `update()` | FIFO. Pops the oldest state when over MiB or token limit. No LRU touch on hit. |
| `--cache-idle-slots` (default on, needs cache-ram) | `arg.cpp` near 1706 | On a new task, saves idle slots to the RAM prompt cache and clears them. |
| `--cache-reuse N` | `arg.cpp:3612`; `server-context.cpp:4141-4175` | Reuses a matching **chunk** that is not at the same position, via KV shift (`seq_add`). Needs `llama_memory_can_shift`. Disabled for multimodal and some contexts (`:1412-1428`). Default 0. |
| `--kv-unified`, `--kv-offload / -nkvo` | `arg.cpp:1700`, `:2386-2387` | Unified KV across slots. `-nkvo` puts KV in host RAM. |
| slot save/restore | `--slot-save-path` (`arg.cpp:3644`); `server-context.cpp:6685` `handle_slots_save`, `:6721` `handle_slots_restore` | Writes one slot's KV state to a file via `llama_state_seq_save_file`. Whole-slot, not block-granular. |

Our own measurements (`autoengine/research/measured.md`):
- Qwen3.8-27B at **128K, layer split, f16 KV: 18.4 t/s decode, prefill 379 s** (`agents/b50-lead.STATE.md:89`). So 128K works on-card, but a cold 128K prompt costs ~6 min of prefill.
- Qwen3.8-27B **240K f16 or q8 KV on layer split FAILED** (connection closed, measured.md:112); `--no-kv-offload` passes but gets **0.41 t/s** at 240K (measured.md:126). So host-RAM KV at decode is the wrong direction (PCIe 4 x4 on D129, 6.8–6.9 GB/s, measured.md:124).
- KV size: Qwen3.8-27B f16 = **65,536 B/token** (ctx500k/REPORT.md, via measured.md:113). So **128K ≈ 8.0 GiB f16 KV**. Qwen3.6-35B = 20,480 B/token. Flash-Next: not in our notes; read `n_layer` / `n_head_kv` from GGUF before estimating (guess: small, it is a hybrid model, unverified).

## 3. Mapping onto our engine

Target box: 2× Arc B50 16 GB, 61 GB RAM with ≥18 GB kept free (so ~43 GB usable host RAM), NVMe. Owner rule: **KV offload before KV quantisation**.

Key point: **oMLX's SSD tier does not offload live decode KV.** It saves finished prefix blocks and reloads them when a new request shares that prefix. That is the lever we need for "multi-session prefix reuse" and for "don't re-prefill 128K after a restart". It does nothing for the 240K decode-time memory wall, which is a separate problem (we already measured that host-RAM KV kills decode speed).

Cost model (my arithmetic, to check):
- Re-prefill 128K on 27B = 379 s measured.
- Restore 128K f16 KV = 8 GiB read. At a plausible 2–3 GB/s NVMe read that is ~3–4 s (guess; measure the NVMe first).
- Multi-session at 128K each: 2 sessions = 16 GiB KV, which does not fit beside 17.6 GB of weights in 32 GB VRAM. Prefix sharing is the only way to keep 2+ sessions at 128K without quantising. So the SSD prefix store matters most for shared system/tool prompts across sessions.

### Options, ranked (per the brief: reuse llama.cpp first, new logic in Rust)

1. **Turn on what exists: `--cache-ram` + `--cache-idle-slots` (default on) for multi-session LCP reuse.** Expected gain: large on repeated prefixes across slots, no new code. Effort: S (flags + a test run). Reuse: `server-task.cpp:1838` LCP picker, already in our fork. Risk: RAM. The default 8 GiB counts against the ~43 GB budget; cap it explicitly. Also FIFO eviction, no LRU touch on hit, so hot prefixes can be evicted by cold ones.

2. **Slot save/restore to NVMe for restart and cross-session warm-up (`--slot-save-path`).** Expected gain: avoid the 379 s cold prefill after server restart or for a known system prompt. Effort: S–M (a script that saves a slot after warm-up, restores on start; the API is in `server-context.cpp:6685/6721`). Reuse: existing endpoints. Risk: files are whole-slot (~8 GiB for a 27B at 128K), so keep one canonical prefix per file, not per session. Context size and model must match exactly; test that a mismatched restore fails cleanly. Write speed on the NVMe is unmeasured.

3. **`--cache-reuse N` for chunks at moved offsets** (e.g. the same tool result inside different conversations). Expected gain: moderate for agent loops. Effort: S to try. Risk: `can_shift` may be false for our hybrid/GDN Qwen3.8 path; verify with a log line on the 27B before planning on it. Not for SWA or multimodal (`server-context.cpp:1412-1428`).

4. **Port oMLX's block-hash chain + SSD block index as a Rust sidecar (new logic).** Design taken from oMLX: 256-token blocks; SHA-256 chain over model signature + parent + tokens; one file per block, tmp+rename+fsync; LRU index with a byte cap; a background writer with a bounded queue and inline fallback; `cache_signature` to refuse blocks from a different model/quant/KV type. Expected gain: finer-grained reuse than whole-slot files (shared prefix across sessions that diverge late), survives restart, no re-prefill. Effort: L (the engine's KV is contiguous per sequence, so block extraction needs a state-range API that llama.cpp does not expose; I have not checked whether `llama_state_seq_get_data` can be sliced by position, guess: no). Reuse: nothing from oMLX's Python. Rust port of the index/hash/writer logic only. Risk: correctness of partial restores with SWA/GDN layers (oMLX special-cases these with `layer_cache_types`, `paged_ssd_cache.py:217-300`); a silent mismatch is worse than a miss. Build it only if option 2 is not enough.

5. **Do not port** (MLX-specific or not needed on our engine): GPU paged blocks with copy-on-write (`paged_cache.py`) — our single-GPU/tensor-split engine already keeps KV contiguous; the Metal-safe raw-bytes handoff (`_extract_tensor_bytes` `:963`); the GDN checkpoint sidecars (`paged_ssd_cache.py:1447`) unless we run a GDN model that needs them.

## 4. Things I did not verify
- NVMe read/write speed on MS02 (needed for option 2 and the cost model).
- Flash-Next KV bytes/token and whether its layers allow KV shift.
- Whether `llama_state_seq_*` can export a position range (needed for option 4).
- The other `omlx` repos (`sooth`, `docxology`, `v7idea`): not cloned, not checked whether they differ.
- oMLX's reported TTFT numbers: user-reported, not reproduced.
- Nothing here was run on the B50s. All performance statements are from our existing notes or are marked as guesses.

## Sources
- `jundot/omlx` @624cff0e (shallow clone, `~/noevia-work/research-src/omlx/`): `README.md:185-195, 356-360, 382, 409-411`; `omlx/cache/paged_cache.py:84-130, 452, 994, 1307, 1339, 1394`; `omlx/cache/prefix_cache.py:244, 811`; `omlx/cache/paged_ssd_cache.py:68-72, 87-88, 103, 217-300, 294, 449, 963, 1017, 1051, 1150-1212, 1258, 1327, 1357-1398, 1447, 1597, 1985, 2112-2175, 2203, 2313-2324, 3290, 3426, 4221-4226`; `omlx/process_memory_enforcer.py:1285`.
- Search: https://github.com/ml-explore/mlx/discussions/3203 ; https://www.everydev.ai/tools/omlx/llms.txt (summary only).
- llama.cpp fork `llama-upstream/wt-up` @485af1ff: `common/arg.cpp:1687, 1700, 1706, 2386, 3612, 3644`; `common/common.h:651-658`; `tools/server/server-context.cpp:1412-1428, 4141-4175, 6685, 6721`; `tools/server/server-task.cpp:1838, 1923`.
- Our notes: `autoengine/research/measured.md:112, 113, 124, 126`; `agents/b50-lead.STATE.md:89`; `agents/b50-lead.STATE.md` (KV owner rule, 128K numbers).

## Measured cheap options (li55)

Run 2026-11-13 by `tools/cache-check.py` (queue job `0042-0461-autoengine-cache-check`, 240 s, rc 0). Qwen3.8-27B-UD-Q4_K_XL, measured-best config (tensor split, MTP n=2, ctx 32768, `-np 1`), image `autoengine-llama:deea01d-ring`. Chat completions, stream, greedy, `cache_prompt: true`; synthetic text. MemAvailable 48.9 GB at start, 48.95 GB at end (46-48 GB while loaded). Raw: `state/cache-check/result.json`, server logs `state/cache-check/server-p{1,2a,2b,3}-*.log`.

1. `--cache-ram 8192` (already the image default; the SSD tier configs set it to 0). P = 3,650 prompt tokens.

| request | TTFT | tokens evaluated / reused |
|---|---|---|
| P cold | 8.54 s (433 t/s) | 3650 / 0 |
| P again (same slot) | 0.24 s | 4 / 3646 |
| unrelated Q (evicts P from the slot) | 9.34 s | 3596 / 0 |
| P + suffix after Q (suffix is 28 tokens, not 50: text is built from whole sentences) | 4.55 s | 1057 / 2622 |
| P again after that | 2.26 s | 999 / 2651 |

Same-slot repeat is nearly free. After another prompt took the slot, the host cache restored only ~72 % of P (2622 of 3650 tokens, matching the context-checkpoint positions of this hybrid model), so TTFT halved (4.5 s vs 8.5 s cold) rather than going to ~0.

2. `--slot-save-path` (32K prefix, 31,252 prompt tokens, `-v host:/slots`, files are written as root).
   - Cold prefill: 67.7 s TTFT (463 t/s).
   - Save slot 0: 17.1 s, file 2,526 MB (31,259 tokens, includes 2 context checkpoints and the 123 MiB MTP draft state).
   - After a server restart (health in 12 s) restore: 1.9 s.
   - Same prompt after restore: TTFT 0.295 s (4 evaluated / 31,248 reused). Same prompt with a different final question: TTFT 3.4 s (1,020 evaluated / 30,224 reused).
   - So restore + continue is ~2 s + 0.3..3.4 s against a 67.7 s cold prefill (about 20x to 30x), at 2.5 GB of disk per 31K tokens (~81 KB/token). Save cost 17 s is a one-time write.

3. `--cache-reuse 256`: not usable on this model. Server log line: `W srv    load_model: cache_reuse is not supported by this context, it will be disabled`. Consistently, a prompt differing in the middle (A: head+midA+tail 3,574 tokens, B: head+midB+tail 3,410 tokens) was fully recomputed (B: 3410 evaluated / 0 reused, TTFT 9.08 s vs 8.37 s cold); no shift/reuse log lines. (Hybrid/recurrent memory cannot be KV-shifted.)

Limitations: single run per case (no repeats); P+suffix used a 28-token suffix; one prompt shape; the `-np 1` slot, so "idle-slot reuse" here means the host prompt cache after the slot was taken by another prompt.
