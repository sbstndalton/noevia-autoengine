# Router smoke, 2026-11-11 11:58-12:00Z (evalq job 0001i-router-smoke, rc 0, 135 s, GPU lock held)

The router ran on 127.0.0.1:18090. Order: qwen3.5-9b (llama.cpp, renderD128), then qwen3.8-flash-next-iq2xs
(Strata, both cards), then qwen3.5-9b again. Each model got a cold request (which includes the swap) and a warm one,
both streamed, with synthetic prompts, temperature 0 and max_tokens 128.
Raw data: smoke/results-20261111T1158Z/ (smoke.json, router-events.jsonl, the backend logs).

| step | swap: stop old / ready new / total (s) | cold TTFT (s) | warm TTFT (s) | decode tok/s, cold / warm |
|---|---|---|---|---|
| none -> qwen3.5-9b | - / 43.3 / 43.3 | 44.0 | 0.30 | 31.3 / 31.4 |
| qwen3.5-9b -> flash-next IQ2_XS | 0.44 / 30.3 / 30.7 | 31.7 | 0.47 | 17.7 / 21.6 |
| flash-next -> qwen3.5-9b | 0.63 / 39.2 / 39.9 | 40.5 | 0.32 | 31.4 / 31.3 |

- Each swap stopped the previous backend and confirmed its container was gone before the next one started; no
  container was left over (`stop_containers_left: []`). The answers were coherent, and the two qwen3.5-9b passes
  produced identical text (greedy).
- After the smoke, `/router/unload` and SIGTERM left no nrouter-* containers, and ports 18090, 18190 and 18191 were
  closed. MemAvailable was 50 GB at the start. Production's llama container had no model loaded.
- The ~40 s llama.cpp load is mostly llama-server start-up and SYCL initialisation for a 9B model; it is not router
  overhead (the router adds well under 1 s).
- The Strata decode rate (18-22 tok/s) is below the bench figures (27-46 tok/s, 256-token greedy). The MTP layer was
  loaded, but drafts were accepted only 7/72 and 5/24 on these 20-50-token answers. Long answers have not been
  measured through the server.
