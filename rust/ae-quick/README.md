# ae-quick

A 1-5 minute targeted check of a **running** llama-server, run after every engine change (owner li37).
Rust, std + serde_json only (no Python in the runtime path). No GPU, docker run or model load of its own.

```
ae-quick --url http://127.0.0.1:18295 --tag <model-tag> \
         [--container ae-run] [--gguf FILE] [--image TAG] [--model-file PATH] \
         [--state state] [--iterations ITERATIONS.md] [--model-label L] \
         [--n-predict 128] [--smoke-tokens 128] [--min-smoke 6] [--identity-threshold 0.9] \
         [--deadline 600] [--allow-host-network] [--no-props-check] \
         [--set-reference] [--force] [--baseline KEY] \
         [--append-iterations "<step> <change>"]
```

1. **Guard** (ports `runner._assert_own_server`, the 010c fix): `docker inspect <container>` must show it running,
   publishing a port binding for the URL's port whose `HostIp` fits the URL host (`""`/`0.0.0.0`/`::` or equal to it;
   `localhost` = `127.0.0.1`), on `--image` / serving `--gguf` if given; `/health` ok; `/props` must answer with a
   `model_path` matching the container's `-m`. No port binding (host networking) is refused unless
   `--allow-host-network`; a missing/failed `/props` is refused unless `--no-props-check`. All refusals exit 3 before
   any request is sent. It re-checks `StartedAt` and the container fingerprint after the probes, so a mid-run
   restart discards the result.
2. **Speed probe**: 1 warm-up, a short g2 prompt (`--n-predict` tokens, ignore_eos) for decode t/s + draft acceptance
   (`draft_n_accepted/draft_n`), and the ~4K-token prompt (`synth_text(3100, 7000)`, same as `ae/bench.py`) for
   prefill t/s. Invalid when the decode did not produce `--n-predict` tokens or the prefill saw < 2000 prompt tokens.
   **Method: `tg_server`.** The numbers are the server's own `timings` (`predicted_per_second`, `prompt_per_second`).
   The tool does not stream, so it has no client wall-clock decode number; `speed.tg_method` in the JSON, the
   human line and the ITERATIONS row (`(ae-quick, tg_server)`) say so. Do not compare these 1:1 with the Python
   harness's wall-clock t/s.
   Sampling is neutral on `/completion` and `/v1/chat/completions` alike: temperature 0, top_k 1, top_p 1.0,
   min_p 0.0, repeat_penalty 1.0, presence/frequency_penalty 0.0, seed 42.
3. **Smoke**: the first 8 items of `ae/quality.py SMOKE`, greedy, thinking off; score n/8, answers saved. The first
   transport error aborts the run (exit 4); nothing is cached.
4. **Identity**: answers vs `state/quick/ref-<tag>.json`. Greedy output with a lossless draft head must match
   exactly: identity fails unless every answer is equal (trimmed). The mean token similarity (and
   `--identity-threshold`, an additional floor) is kept as information. Create the reference with `--set-reference`
   on a known-good run (needs smoke >= min).
5. **Cache**: key = sha256(tag, model file path:size:mtime, `--model-draft`/`-md` file size:mtime, image tag, container
   fingerprint, server args, prompt set, n-predict, smoke-tokens)[..16]. The fingerprint is the `docker inspect`
   image ID (`Image`, sha256), `Config.Env`, `Path`, `HostConfig.Devices`, `HostConfig.Memory` and the bind-mount
   sources. A hit prints `state/quick/<key>.json` (`"cached": true`) and skips the run, but `pass`, `identity` and
   `reasons` are recomputed from the cached raw answers/speeds with the CURRENT `--min-smoke`,
   `--identity-threshold` and reference. A stored run containing `<error ...>` answers is ignored; `--force` reruns.
6. **Deadline**: `--deadline SECS` (default 600) bounds the whole run; each request gets min(`--timeout`, time left);
   exceeding it exits 4.
7. **Output**: one JSON line then one human line on stdout; the JSON is also `state/quick/<key>.json`.
   `--append-iterations "<step> <change>"` appends an `ITERATIONS.md` row in the standard columns
   (`|` and newlines in user text are escaped; before = the latest strictly earlier result with a valid probe
   (tg > 0) for the tag, or `--baseline KEY`; RAM/VRAM are `-`).

Exit codes: 0 pass, 1 FAIL (smoke below `--min-smoke`, identity, invalid probe), 2 usage, 3 guard refused,
4 server/IO error. Env: `AE_STATE` (default `./state`), `AE_MODELS_ROOT` (default `/srv/noevia-models`),
`AE_QUICK_DOCKER` (docker binary, tests use a fake).

Tests (fake server on an ephemeral port): `~/bin/devrun cargo test --offline`.
