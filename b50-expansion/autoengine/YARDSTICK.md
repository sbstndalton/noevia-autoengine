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
