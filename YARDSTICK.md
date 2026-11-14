# ae-speed v1: the one speed yardstick (li54, 2026-11-13)

Every speed number for the Phase 1 models (Flash-Next GSQ-RCO IQ3_XXS, Qwen3.8-27B V3.1) and their stock references is
measured with this protocol (ae/bench.py `measure_openai`, recorded as `"yardstick": "ae-speed-v1"`), and only these numbers are reported.

- Endpoint: `/v1/chat/completions`, streaming, chat template, `enable_thinking: false`, neutral greedy sampling sent
  explicitly (temperature 0, top_k 1, top_p 1, min_p 0, penalties neutral, seed 42), `cache_prompt: false`.
- Counting: **wall clock**, from first to last streamed token (`(n_out - 1) / (t_last - t_first)`), so the draft
  head's acceptance is included. No server-side timings in the headline.
- Warm-up: 2-3 x 32-token requests; SSD-tiered configs also decode 2 x 256 natural tokens first (tier fill).
- **Decode (short):** median of 3 x 256-token natural stories (ignore_eos).
- **Decode @4K:** median of 2 x 128-token natural stories after a ~3,650-token filler prompt (the KV holds 4K).
- **Prefill:** prompt tokens / time-to-first-token over a ~3,650-token prompt, median of 2.
- Quality alongside: G2 (non-streaming top-8 logprobs vs the reference), 10-item smoke.
- Host load (loadavg at start/end) is recorded; compare runs only at similar load.

# ae-cold v1: what a model switch costs (council r1 item 3, 2026-11-14)

ae-speed warms up before it measures, so it cannot see start-up cost. ae-cold v1 records it, next to (never instead
of) the ae-speed numbers, with `AE_COLD_PROBE=1` on the run (ae/runner.py; default off, other runs unchanged).

- Start state, recorded with the run: (A) right after the other model ran, or (B) after `cachectl drop`.
- **t_prewarm:** `secs` of the `cachectl prewarm` JSON line (Flash-Next CPU experts; `--threads 8` sorted/merged
  reads, `--threads 1` = the old rank-order single reader).
- **t_load:** server.log `load_model: loading model` -> `load_model: initializing`. **t_listening:** the `listening
  on` stamp (since process start). **t_healthy:** wall clock from the container start to `/health` ok (`load_s`).
- **Probe:** right after `/health`, before any warm-up, 5 identical requests (a ~58-token synthetic prompt, 32 greedy
  tokens, streaming, `cache_prompt: false`; bench.py `measure_cold`).
- **Headline:** request 1 vs the median of requests 3-5 (request 2 can still carry first-use cost): TTFT = server
  `prompt eval time`, decode = `eval` tokens / time (c1.py `cold_from_log`, `cold_summary`; recorded as
  `"yardstick": "ae-cold-v1"`). The wall-clock TTFT/decode per request is kept beside it as the cross-check.
- Saved logs as the reference: 048b Flash-Next t_load 18.5 s, request 1 TTFT 7784 ms; 048c 27B t_load 17.6 s,
  request 1 TTFT 1736 ms (tests/test_c1.py `ColdStartLog`).
