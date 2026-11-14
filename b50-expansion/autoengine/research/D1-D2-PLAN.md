# li75 D1 / D2: several chats at once, and the system-prompt prefix cache (plan, 2026-11-14 08:13Z)

Both are post-demo work: nothing here runs before 13:05Z. All runs use the frozen image
`autoengine-llama:51da580-live` and the frozen flags from `state/live/frozen.json`, so the only change is the one
under test. The image ships llama-server, llama-bench and test-backend-ops but not llama-batched-bench, so D1 drives
llama-server with concurrent HTTP clients. That is also closer to how Noevia uses it.

## Facts this plan rests on (no new measurement)
- KV per token, f16, from GGUF metadata (ITERATIONS 06:48Z): 27B 64 KiB (16 full-attention layers x 4 KV heads x
  512 x 2 B); Flash-Next 24 KiB, plus 3 KiB of indexer keys.
- The slot save measured 81 KB/token (31,252 tokens -> 2.5 GB). 64 KiB is 65.5 KB, so ~0.45 GB of the file is not
  KV. My guess, unverified, is per-slot state that does not scale with tokens (DeltaNet recurrent state, MTP context).
  d2c can check this: saves at two prefix lengths give the fixed part. So 81 KB is the file size per token, and 64 KiB
  is the KV size.
- The "81 KB vs ~30 KB, 2.7x discrepancy" in li75 C is not a discrepancy. measured.md:60's ~30 KB/token is for
  Ornith-122B, which has 12 full-attention layers, not the 27B.
- `--cache-reuse` is refused on Qwen3.8 hybrid models ("not supported by this context"). Prefix reuse has to be an
  exact-prefix restore: the in-RAM `--cache-ram` prompt cache or a slot file.
- A 2-4 row pass costs about 1.13x of one row once IQ4NL_NCOLS is on (b50-link profile 0511). That is the basis of the
  li75 estimate of 1.6-2.5x aggregate output.

## D1: -np 2 / 4, continuous batching
**Question:** how much total output (t/s summed over streams) do 2 or 4 parallel chats get, what does each stream
lose, and does MTP still work per slot?

**Context budget:** keep `-c 135168`. With `-np N` each slot gets c/N tokens (N = 4 gives ~33K per slot), at the
same VRAM, since the KV size is set by `-c`. Noevia's chats and agents stay under 32K except for long documents.

**Runs** (27B first, then Flash-Next; each arm runs twice in ABAB order, as ae-speed v1 does):

| arm | flags vs frozen | clients |
|---|---|---|
| d1a | `-np 1` (frozen) | 1 |
| d1b | `-np 2` | 2 concurrent |
| d1c | `-np 4` | 4 concurrent |
| d1d | `-np 4`, MTP off (`--spec-type` removed) | 4 concurrent |

- Prompt per client: an ae-speed v1 4K prompt with a distinct suffix, so the prefixes don't merge. Then 512
  generated tokens at temperature 0.
- Record per stream: `timings.predicted_per_second` and `prompt_per_second`. From `/metrics`: draft acceptance and
  `llamacpp:requests_processing`. Also record the wall time for all N streams to finish.
- **Gate:** greedy output of stream 0 is byte-identical between d1a and d1b/d1c, or else the batched path changes
  numerics. If it differs, run the demo quality gate (tools/demo_quality.py) on that arm before anything is kept.
- **Keep rule:** aggregate t/s at N = 2 is at least 1.4x d1a, and per-stream t/s stays at or above 0.6x d1a. If d1d
  beats d1c on aggregate, MTP is costing throughput at N = 4, and the planner turns the head off for N > 2.
- **Tooling (done 08:21Z):** `tools/multislot.py parallel --n N --arm <arm>` (tests/test_multislot.py, 4 tests) that
  fires N requests at once and writes `state/multislot/<arm>.json`; `multislot.py prefix` runs D2 (d2a/d2b/d2d; d2c also
  needs the `/slots` save, a server restart and a restore around it).
- **Flash-Next:** the CPU experts run per row (n-cpu-moe 42). Expect a smaller gain than on the 27B, because the
  CPU expert cost grows with the rows. Run d1a/d1b only, and d1c if d1b passes.
- About 4 GPU-min per arm per model, so ~40 GPU-min in total.

## D2: prefix cache for Noevia's repeated system prompts
**Question:** what is the TTFT of a new chat that shares Noevia's 4-8K system and tool prompt with an earlier chat,
when the prompt is (a) cold, (b) in the in-RAM `--cache-ram` cache, or (c) restored from a slot file?

**Runs** (27B, frozen flags, which already include `--cache-ram 2048`):
- d2a: cold. Send a 6K synthetic Noevia-style system prompt plus question 1, and record TTFT. That is the baseline.
- d2b: in-RAM cache. Send the same system prompt plus a different question 2, and record TTFT and the number of
  prompt tokens evaluated (`timings.prompt_n`). Expected: only the question's tokens are evaluated. If `prompt_n` is
  the whole prompt, the hybrid model's checkpoints don't cover the prefix; look at `--ctx-checkpoints` and record it.
- d2c: slot file. Start with `--slot-save-path`, and after d2a call `POST /slots/0?action=save`. Restart the server,
  call `action=restore`, then send question 2. Record the restore time and TTFT (31K tokens took 1.9 s to restore and
  gave a 0.3 s TTFT, ITERATIONS:254).
- d2d: capacity. A 6K prefix is ~0.4 GiB at 64 KiB/token, so `--cache-ram 2048` holds about 4 prefixes. Run 6
  distinct prefixes in rotation and record the hit rate.
- **Keep rule:** d2b or d2c gives TTFT under 1 s for a 6K shared prefix with identical greedy output. Then write the
  Noevia side as a code PR, not a plan PR. That PR would make the prompt layout put the static system and tool block
  first, so the exact prefix stays stable across chats. Any production change waits for the owner, and for the end
  of the Nextcloud move.
- About 10 GPU-min.

## Order after 13:05Z
1. iq4reorder syntax check, image, then test-backend-ops (GGML_SYCL_IQ4_REORDER=0/1).
2. bf16nc Flash-Next ABAB.
3. D2 (cheap, ~10 min).
4. D1 on the 27B.
5. D1 on Flash-Next.
