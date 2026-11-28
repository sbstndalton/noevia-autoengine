# noevia-router (prototype): one OpenAI endpoint, two engines, one model at a time

`router.py` (Python stdlib, no dependencies) listens on **127.0.0.1:18090** and serves `/v1/chat/completions`,
`/v1/completions` and any other `POST /v1/*`, streamed or not. The request's `model` picks an entry in `router.toml`.
If that model is not loaded, the router waits for in-flight requests to finish, stops the loaded backend (its stop
command, then SIGTERM/SIGKILL of its process group, then `docker rm -f` of its containers until they are gone),
starts the new one, polls its health check, and then proxies the request. Every swap is logged with its timings to
`logs/router-events.jsonl`, and the same records are served at `GET /router/status`.

    python3 router.py --config router.toml            # GPU use: ONLY inside an evalq job (see smoke/run-smoke.sh)
    python3 -m unittest discover -s tests -v          # 12 tests, fake backends + Strata's mock engine, no GPU

Routes: `GET /health`, `GET /v1/models` (all names and aliases, loaded/unloaded), `POST /v1/*`,
`GET /router/status`, `POST /router/unload`. Each model can set `ttl` (idle seconds before unload; 0 = never).

## Why this front
- **llama-swap** is the best off-the-shelf fit. It is a single Go binary with a per-model `cmd`, `cmdStop`, `proxy`,
  `checkEndpoint`, `ttl`, groups and aliases, and it works with any OpenAI-compatible upstream, so Strata would work
  through cmd+proxy. **It is not installed on MS02**, and fetching its binary is a download that needs the owner's
  approval. `llama-swap.yaml` is an untested equivalent config, ready if it is approved.
- **LiteLLM** is a proxy and load balancer for API backends. It does not start or stop local engines (no swapping)
  and pulls in a large Python dependency tree. Rejected.
- **llama-server's own router mode** (`--models-preset`, which production uses today) can only spawn llama-server
  children, so it cannot run Strata.
- So the prototype is a small custom router that follows the llama-swap model. On top of that it verifies the
  container is removed before the next start (needed for the GPU memory), waits for in-flight requests to drain,
  and records swap timings.
- **No shim was needed for Strata.** Strata ships its own OpenAI-compatible server (`serve/server.py`, wrapped for
  Arc by `sycl/serve/server_intel.py`), with chat completions, SSE streaming, `/health` and `/v1/models`. It drives
  the engine over stdin/stdout. `engines/strata/sycl/serve/strata-sycl.sh` is the engine launcher for MS02. It uses
  image dfd8e9bfdc67, `--network none`, our uid, and mounts the files at their host paths so the server's on-host
  checks (MTP present, engine binary) pass. A `build-sycl-aot` symlink makes `engine_binary()` read the real binary.

## Routing table (router.toml)
| model (aliases) | engine | devices | command / config | health |
|---|---|---|---|---|
| qwen3.5-9b | llama.cpp SYCL | renderD128 | engines/llama.sh 0, Qwen3.5-9B UD-Q4_K_XL, 32K | /health has "ok" |
| gemma-4-12b | llama.cpp SYCL | renderD128 | engines/llama.sh 0, gemma-4-12b QAT q4_0, 32K | /health has "ok" |
| qwen3.8-27b | llama.cpp SYCL | both, tensor | engines/llama.sh 01 + GGML_SYCL_DEV2DEV_MEMCPY=2 | /health has "ok" |
| qwen3.6-35b-a3b | llama.cpp SYCL | both, tensor | MoE that fits VRAM | /health has "ok" |
| gemma-4-26b-a4b | llama.cpp SYCL | both, layer | MoE that fits VRAM | /health has "ok" |
| qwen3.8-flash-next-iq2xs (flash-next) | Strata SYCL | both, layer split 36 | engines/strata/flash-next-iq2xs.json: MTP spec 3, fp16 KV + kv-resident 20480, 32K, 18 GB mirror | /health has "loaded": true |
| qwen3.8-flash-next-iq3s | Strata SYCL | both, split 41 | flash-next-iq3s.json: 32 GB mirror, needs ~50 GB MemAvailable | same |
| qwen3.6-35b-a3b-strata | Strata | both | **disabled** placeholder for the ~/noevia-work/strata-q36 port | same |

All llama.cpp entries share the container name `nrouter-llama` (upstream 127.0.0.1:18190). Strata uses
`nrouter-strata` (server on 127.0.0.1:18191). One-card models go on renderD128 (PCIe 5.0 x8). In the Strata split,
stage 0, which holds the RAM mirror, is level_zero:0 = renderD128.
Production's llama container also uses renderD128 when it loads a model (it was idle at smoke time).

## Adding a model
1. llama.cpp: add a `[[models]]` block with
   `cmd = "exec {dir}/engines/llama.sh DEV GGUF CTX 18190 [ENV=V ...] -- [llama-server args]"`, where DEV is
   0 / 1 / 01 (with `SPLIT=layer|tensor` in front for 01), and keep `stop`/`containers` as for the other entries.
   Take the flags from ~/noevia-work/evals/models/*.conf and b50-expansion/sweeps.
2. Strata: copy `engines/strata/flash-next-iq2xs.json`. Change `args` (host paths), `tokenizer`, `model_name`,
   `STRATA_MIRROR_MIB` and `--layer-split`. Add an entry like the flash-next one, with `ready_timeout` of 900.
   For the Qwen3.6 port: when strata-q36 has a serving build, point `STRATA_SYCL_BIN` (config `env`) at it, and set
   `enabled = true` on `qwen3.6-35b-a3b-strata`.
3. Run `python3 -c "import router; print(router.load_config('router.toml')[2])"` to check the names, then smoke the
   new entry through evalq with `MODELS="<name>"` before the smoke command.

## Smoke (measured)
See SMOKE.md: all 6 requests passed; swaps 30.7 s (to Strata) and 39.9 s (back to llama.cpp); warm TTFT 0.3-0.5 s.
