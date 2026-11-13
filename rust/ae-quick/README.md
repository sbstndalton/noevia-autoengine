# ae-quick

A 1-5 minute targeted check of a **running** llama-server, run after every engine change (owner li37).
Rust, std + serde_json only (no Python in the runtime path). No GPU, docker run or model load of its own.

```
ae-quick --url http://127.0.0.1:18295 --tag <model-tag> \
         [--container ae-run] [--gguf FILE] [--image TAG] [--model-file PATH] \
         [--state state] [--iterations ITERATIONS.md] [--model-label L] \
         [--n-predict 128] [--smoke-tokens 128] [--min-smoke 6] [--identity-threshold 0.9] \
         [--set-reference] [--force] [--baseline KEY] \
         [--append-iterations "<step> <change>"]
```

1. **Guard** (ports `runner._assert_own_server`, the 010c fix): `docker inspect <container>` must show it running,
   publishing the URL's port, on `--image` / serving `--gguf` if given; `/health` ok; `/props` `model_path` must match
   the container's `-m`. Otherwise exit 3 (`REFUSED`) before any request is sent. It re-checks `StartedAt` after the
   probes, so a mid-run restart discards the result.
2. **Speed probe**: 1 warm-up, a short g2 prompt (`--n-predict` tokens, ignore_eos) for decode t/s + draft acceptance
   (`draft_n_accepted/draft_n`), and the ~4K-token prompt (`synth_text(3100, 7000)`, same as `ae/bench.py`) for
   prefill t/s. All from the server's `timings`. Invalid when the decode did not produce `--n-predict` tokens or the
   prefill saw < 2000 prompt tokens.
3. **Smoke**: the first 8 items of `ae/quality.py SMOKE`, greedy, thinking off; score n/8, answers saved.
4. **Identity**: answers vs `state/quick/ref-<tag>.json` (mean token similarity >= `--identity-threshold`; greedy
   output should match exactly). Create the reference with `--set-reference` on a known-good run (needs smoke >= min).
5. **Cache**: key = sha256(tag, model file path:size:mtime, image, server args from `docker inspect`, prompt set,
   n-predict, smoke-tokens)[..16]. A hit prints `state/quick/<key>.json` (`"cached": true`) and skips the run;
   `--force` reruns.
6. **Output**: one JSON line then one human line on stdout; the JSON is also `state/quick/<key>.json`.
   `--append-iterations "<step> <change>"` appends an `ITERATIONS.md` row in the standard columns
   (before = the latest earlier result for the tag, or `--baseline KEY`; RAM/VRAM are `-`).

Exit codes: 0 pass, 1 FAIL (smoke below `--min-smoke`, identity, invalid probe), 2 usage, 3 guard refused,
4 server/IO error. Env: `AE_STATE` (default `./state`), `AE_MODELS_ROOT` (default `/srv/noevia-models`),
`AE_QUICK_DOCKER` (docker binary, tests use a fake).

Tests (fake server on an ephemeral port): `~/bin/devrun cargo test --offline`.
