# AGENTS.md — `noevia-autoengine` (MS-02 Ultra Dual-B50 Inference Engine)

## Always
- **Mandatory MS02 verification gate:** Pass (1) greedy `temp=0` token-for-token parity check against baseline, (2) real workload benchmark (prefill/decode t/s + VRAM/RSS), and (3) dual-B50 soak test before any engine merge or promotion.
- **Worktree & build hygiene:** Keep source worktrees in `~/noevia-work/wt/` (delete immediately after merge) and route heavy Rust/C++ builds through `~/bin/pcrun` (DaPC, max 2 concurrent slots via `dapc-worker.lock` / `dapc-worker-2.lock`; never use `dapc-worker-3.lock`) or approved N5/MS02 image build scripts with single-job locks.
- **Root-cause + delete:** Fix root causes in `engine/`, `ae/`, or `rust/`, add a regression check, and remove dead flags, shims, or superseded tuning paths touched by the change.
- **Single-owner state:** Maintain one writer per runtime config and state file (`/srv/noevia-models/config/llamacpp/models.ini`, `rules.json`, `agents/STATUS-B50.md`, `agents/inbox.md`); back up `models.ini` before any edit and apply scoped `env.*` only to child processes, never PID 1.
- **Model & role routing:** Enforce max **1 active `gemini-4-neon`** and max **1 active `claude-opus-5-5`** globally (never `gemini-4-carbon`). Automatically downgrade routine work to lower-tier or non-hot-quota models (`claude-sonnet-5-5` / `claude-haiku-5-5` / `gemini-4-hydrogen`) whenever a provider runs low.
- **Pinning & topology:** Pin `llama.cpp` via `engine/LLAMA_PIN.json` so `main`, `autoengine-live`, and live images never drift; avoid `--split-mode tensor` across asymmetric PCIe 5.0 x16 (GPU0) + 4.0 x4 (GPU1) links.
- **Resource & production safety:** Keep MS02 container RSS under memory caps (`< 36 GiB` / system RAM `< 70%`), preserve `noevia-inference-*` companion health (`embed`, `rerank`, `laya`, `kev`, `s1-router`), and mark all benchmark evidence with `HOST=ms02`.

## Ask
- Before downloading, deleting, or swapping live production GGUF weights under `/srv/noevia-models/models/`.
- Before changing systemd firewall/warmup units (`/etc/systemd/system/noevia-*.service`), Tailscale routing, or live production `noevia-inference-llama-1` image tags (never outside approved windows; avoid the 07:20–09:30Z blackout).
- Before deleting or archiving any repo, branch (outside merged PR cleanup), or worktree slated in the 10-to-2 consolidation plan.
- Before any change requiring secrets, credentials, or irreversible storage wipes.

## Never
- **Never** add new features or non-critical fixes to retiring inference repos (`noevia-inference-experiments`, `noevia-b50-ladder`, `noevia-llama.cpp`).
- **Never** run mock/synthetic tests against live inference ports (`18095`, `11435`, `18040`, `18080`) or leave `evalq` jobs running during production cutovers.
- **Never** use `gemini-4-carbon`, `git stash`, `git push --force`, or direct pushes to `master`.
- **Never** promote or swap live production engine containers during the 07:20–09:30Z (02:20–04:30 AM ET) blackout, or with `SYCL`/`Level Zero`/`GGML_ASSERT` errors, VRAM overflow (`> 15,500 MiB` per B50), or unverified `temp=0` parity.
- **Never** spawn a second global `gemini-4-neon` agent or write dual-writer updates to shared state/config files.
