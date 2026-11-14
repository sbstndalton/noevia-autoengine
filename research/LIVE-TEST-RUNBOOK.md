# Live test runbook (window 2026-11-14 10:00-13:00Z; never 09:00-09:30Z)

Status: written by b50-sonnet-live, 0a/frozen.json/live_run.py/run order by b50-sonnet-live2 (li73-li75), reviewed and fixed by b50-opus-live (li76). Nothing here has
been run against production. Image, flags and env come ONLY from `state/live/frozen.json` (autoengine writes it at the 08:00Z freeze;
image `autoengine-llama:51da580-live`). Quote only the claim sheet below; "128K not run (unstable)" for Flash-Next 128K.

## Claim sheet (li75 A; all ae-speed v1, short = median of 3, @4K = median of 2)
**27B** (tensor split, MTP n=2, image 51da580-live, `GGML_SYCL_IQ4NL_NCOLS=1`; B50LINK=2 only if frozen.json says so): decode @4K 25.1 / short 25.4
(048a, smoke 9, G2 pass); prefill short 411; 128K 13.1 decode / 342 prefill (fit128k, older image 5d5b093-hotx, speed only, no needle); acceptance
0.58 @4K / 0.59 @128K; TTFT 0.6 s warm, 0.24 s cached repeat, 8.5 s cold on a 3.6K prompt; VRAM 13.9/13.9 GiB @128K. vs stock llama.cpp (layer
split + MTP n=3, same harness/context): 25.1 vs 12.4 @4K = 2.0x, 25.4 vs 13.0 short = 1.95x. The gain is tensor split + the two kernel/exchange
fixes, not the head setting (our build on layer split n=2 = 13.2 = stock). **Do not quote** 27.22 (profiling image, one pair, suspect) nor
22.4/21.6/21.0 (older config).
**Flash-Next** (layer split ts 26,22, ncm 42, MTP n=2, 50g, prewarmed): decode @4K 18.5 (0517 ABAB: 19.0, 18.5, 18.3, 18.5), short 18.3-18.8, prefill
short 229, 128K 10.1 decode / 171 prefill (~13 min), acceptance 0.60 @4K / 0.80 @128K, VRAM 5.3/15.0 GiB @128K. Cold-start 16.7-18.5. **Do not quote**
19.3, the hot-pin +24%, or "1.4x vs stock" (cold: 13.51 vs stock 13.18 = 1.03x). Honest: ~18.5 t/s @4K with a warm page cache; stock parity cold.
**Not proven:** 27B 27 t/s with no quality loss; Flash-Next 128K needle (live window context is -c 65536: "128K not run (unstable)"); the 27B 128K
needle pass (3/3) was on the older 0310 config; quality vs UD (75.2 vs 76.8 reduced P1, Flash-Next).
**Demo wording:** "27B: 25 t/s @4K, about 2x stock llama.cpp on the same test. Flash-Next: about 18.5 t/s @4K when warm, 10 t/s at 128K."
(the 10 t/s at 128K is the older fit128k speed measurement; the live window itself measures Flash-Next at ~60K.)

## 0. Preconditions
- The production pause is APPROVED (li70, owner-delegated; Fable judged). Both Phase 1 configs use both cards, so GPU0
  overlaps production: `tools/live_run.py` stops `noevia-inference-llama-1` (and nothing else) for the window and restores it
  (section 0a). Do the steps by hand only if the script is unusable, and then follow 0a exactly.
- `ae-live` is the container name (the 12:50Z backstop `prod-restore-watchdog` removes `ae-live`/`ae-demo`), `127.0.0.1:18300` the
  port (not 18000/18295; no `noevia-` prefix); the served alias stays `ae-demo`.
- Models one at a time: **27B first**, then Flash-Next. `ae-live` is stopped between them; production stays down until restore.
- Headroom (checked by `preflight`): MemAvailable >= 18 GB, df >= 20 GB on the models disk and the work disk, port 18300 free.

## 0a. Production pause, run and restore (li70 approval, li71 items 1, 3, 6, 7) - the exact commands
**Approval (li70, 2026-11-14 ~00:55Z):** stop ONLY `noevia-inference-llama-1` for the live window 10:00-13:00Z (never 09:00-09:30Z).
Owner of the run = b50-lead. Safeguards: 09:55Z idle check (no non-health log lines for 30 min; if busy wait up to 30 min), announce
in agents/inbox.md + ledger, `docker stop` only (no rm, no compose, no models.ini/models-dir edits, other noevia-* untouched),
order 27B -> Flash-Next -> long block last in each model, synthetic/QA data only.
**Cross-session hold (done by b50-lead, li71 item 1):** written hold 09:55-13:05Z in the coordination ledger + fable-root's
inbox, ack by 09:30Z (no ack = NO-GO). The script re-checks every 60 s that production stays stopped and aborts + restores if it
was started by someone else.
**Restore is required on ANY abort and at the end**, not only at 12:50Z. Abort = `docker rm -f ae-live` then
`docker start noevia-inference-llama-1`. Triggers (watchdog, every 60 s): production running again; new xe/drm/GPU kernel errors
(journalctl -k since the last pass, whole-word error/hang/reset/fail/timeout/wedged or `*ERROR*`; dmesg is not readable here); MemAvailable < 18 GB;
ae-live exited or OOM-killed; 2 consecutive failed health checks; clock past 12:45Z. The `finally` also covers Ctrl-C / SIGTERM / SIGHUP, and
signals are ignored WHILE the restore runs (a second Ctrl-C cannot leave production stopped). After an abort no step re-creates ae-live.
The 12:50Z screen watchdog is only the backstop.

Commands (b50-lead types these, from the master checkout; run `all` inside a screen: `screen -S b50-live-run`):
```
cd ~/noevia-work/autoengine
# 09:35-09:59Z  read-only pre-flight, prints a list of failures and exits 1 if any
python3 tools/live_run.py preflight
# 09:55Z  everything: preflight -> stop-prod (09:55Z idle check) -> run-27b (waits for 10:00Z) -> run-flashnext -> restore (in finally)
#         in step mode end a chat hold with `touch .../NEXT`, not Ctrl-C (Ctrl-C restores production and ends the window)
python3 tools/live_run.py all
# or one step at a time (same guards; run-* refuse while production is running):
python3 tools/live_run.py stop-prod
python3 tools/live_run.py run-27b
python3 tools/live_run.py run-flashnext
python3 tools/live_run.py restore          # always safe to run; idempotent
tail -f state/live/$(date -u +%F)/run.log  # in a second window
touch state/live/$(date -u +%F)/NEXT       # end the current owner-chat hold early (go to the next model / restore)
```
**Owner-chat hold:** after each model's checks and needle blocks the run logs `READY FOR CHAT: <model> on ae-live until <HH:MM>Z` and keeps
ae-live up (watchdog on) until 11:15Z (27B) / 12:40Z (Flash-Next), or until `touch state/live/<date>/NEXT`. Ctrl-C ends the whole run with a
restore. `--no-hold` skips the hold (drills; `--ignore-window` also skips it). `run-*` never starts ae-live before 10:00Z: from 09:50Z it waits
(watchdog on), earlier it refuses.
Every step appends to `state/live/<UTC date>/run.log` and prints one `VERDICT <step>: PASS|FAIL - ...` line; `all` exits 0/1/2
(2 = aborted). Results: `state/live/<date>/{27b,flashnext}.json` (+ the usual `<UTC>-<model>/record.md`), `prod.json`
(device mapping + memory limit recorded at stop-prod), `run.log` (the restore EVIDENCE line for the ledger).
- **stop-prod** = `docker stop noevia-inference-llama-1`, then confirms GPU0 has no VRAM user. li71's literal check (no
  `drm-resident-vram0 > 0` in any noevia process's fdinfo) cannot be done from the host: production runs as root and its `/proc/<pid>/fdinfo`
  is unreadable to sebastian (checked 04:35Z), and we do not `docker exec` into noevia-* containers. Closest safe check, for up to 60 s:
  (1) no running container has `/dev/dri` mapped (docker inspect; production was the only noevia-* one with a GPU), (2) no readable host
  process holds `drm-resident-vram0 > 0` on GPU0's pdev, (3) GPU0 gt0 `idle_status` = gt-c6 in >= 2 of 3 samples. Fails (and restores
  production) otherwise. Records the device mapping and memory limit for the restore check. Refuses before 09:55Z and in 09:00-09:30Z.
  `preflight` also fails if any container other than production has `/dev/dri` mapped (e.g. a left-over evalq `ae-run`).
- **run-27b / run-flashnext** (order, retry and kill times: section 1) launch `ae-live` from `state/live/frozen.json` with `--cache-ram 2048`
  (Flash-Next: `--memory`/`docker_args` from frozen.json, `cachectl prewarm` first with `--gguf`/`--n-cpu-moe` taken from frozen.json, residency
  recorded), run chat + speed + tools, then **1 needle @32K**,
  then the long block: ONE prompt with 3 needles at 25/50/75 % (27B ~130K, cap 600 s, killed 11:00Z; Flash-Next ~60K, cap 1000 s, killed 12:30Z), prefilled
  once, then 3 questions that reuse the prompt cache, then a >= 128-token decode at depth. No fallback (the 32K needle already ran); a timeout or the kill time
  records "128K not measured in window". Speeds are labelled "cold cache" when the model file was not resident at the start (`fincore`). The container is created
  WITHOUT --rm so an exit/OOM stays inspectable.
- **restore**: `docker rm -f ae-live` (if present), `docker start noevia-inference-llama-1`, wait healthy (bounded 300 s), check
  `curl 10.69.0.133:18000/models` answers, compare device mapping + memory limit with `prod.json`, print the EVIDENCE line.
  After a clean restore: log it in the ledger, then remove the evals/queue/PAUSE hold (autoengine) so evalq resumes.
- **Kill switches (li72):** if the speed flags misbehave (wrong output, crash, quality doubt), edit `state/live/frozen.json` `env`: set
  `GGML_SYCL_IQ4NL_NCOLS` to `0` and delete `GGML_SYCL_B50LINK`, then re-run the model step (`live_run.py run-27b`); the live default stays the
  proven config unless the quality gate (rows 1-3) passed. Flash-Next: if ncm34 is unstable go back to ncm 42, `-ts 26,22`, 50g.
- Ledger: Noevia on the N5 must tolerate :18000 down for ~3 h (b50-lead confirms before 10:00Z).

### frozen.json schema (autoengine writes `state/live/frozen.json` at the 08:00Z freeze; example: `tools/live_plans/frozen.example.json`)
```
{ "schema": 1,                      // must be 1
  "frozen_utc": "2026-11-14T08:00:00Z",
  "image": "autoengine-llama:51da580-live",          // one image tag for both models (must exist locally)
  "models": {                       // keys: "27b" and/or "flashnext"
    "27b": {
      "gguf": "candidates/.../model.gguf",           // relative to /srv/noevia-models (mounted at /m); first shard for split ggufs
      "env":  {"GGML_SYCL_IQ4NL_NCOLS": "1", ...},   // docker -e, strings only (27B default: IQ4NL_NCOLS=1, B50LINK unset)
      "flags": ["-ngl","99","-ub","1024", ..., "-c","135168", ...],   // llama-server args exactly as measured; NOT -m/--model/--host/--port/--alias
      "memory_gb": null             // integer -> --memory=Ng --memory-swap=Ng; null = no cap
    },
    "flashnext": { ..., "-c": "65536" in flags, "memory_gb": 50,
      "docker_args": ["--memory-reservation=44g", "--memory-swappiness=0", "--ulimit", "memlock=-1"] } } }   // docker_args: optional, strings; -e/-p/-v/--device/--name refused
```
`live_run.py` adds `-m /m/<gguf>`, `--host 0.0.0.0 --port 8080 --alias ae-demo`, `--cache-ram 2048` (unless `--cache-ram` is in
`flags`), the two render devices, the render group, `-p 127.0.0.1:18300:8080` and `-v /srv/noevia-models:/m:ro`. Fit-probe flags:
`-c 135168 -ub 1024`, f16 KV, no `-ub 4096` on the 27B. `preflight` validates the file and that the image exists.

## 0b. Long context
The 27B 128K fit probe passed (`state/fit128k/result.json`, `-c 135168 -ub 1024`, f16 KV). Flash-Next runs at `-c 65536` in the window (li73); its
128K is "not run (unstable)". A context too small for the block is reported as "not measured in window", not as a failure.

## 1. Run order and decision tree (li75 B; `live_run.py all` does steps 2-9 itself)
| UTC | step |
|---|---|
| 09:35 | `live_run.py preflight` (nothing 09:00-09:30Z): MemAvailable >= 18 (aim 48), df >= 20 GB, port 18300 free, journal clean, creates `~/noevia-work/live-slots` |
| 09:55 | `docker stop noevia-inference-llama-1` (stop-prod; only it) |
| 10:00 | start the 27B from frozen.json (`-sm tensor ... -c 135168 -np 1 --spec-type draft-mtp --spec-draft-n-max 2`); not healthy in **10 min** or exited -> retry ONCE at `-c 34816` (long block then "not measured in window"), else skip the model |
| ~10:12 | chat + speed + tools, then **1 needle @32K**, then the 128K 3-needle block (one ~130K prompt, cold-prefill cap 600 s) **killed at 11:00Z**: "128K not measured in window" |
| ~10:30-11:15 | owner chats (section "Owner connection") after `READY FOR CHAT` in run.log; hold ends 11:15Z or `touch .../NEXT` |
| 11:15 | stop ae-live; if the 27B block overran **11:40Z skip Flash-Next**; else wait up to 5 min for MemAvailable >= 44 GB (else Flash-Next is aborted, production restored); `cachectl prewarm` (expert ranges only), then Flash-Next from frozen.json (`-c 65536`, `--memory 50g` - read from frozen.json, may become 56g -, `--memory-reservation 44g`, swappiness 0, memlock unlimited); no retry |
| ~11:47 | chat + speed + tools, 1 needle @32K, then 3 needles @~60K (prefill cap 1000 s, killed 12:30Z) |
| to 12:40 | owner chats (hold ends 12:40Z or NEXT); 12:45 watchdog abort as the backstop |
| 12:40-12:45 | stop ae-live, restore runs `docker start noevia-inference-llama-1` (b50-lead's script, not the owner), rm live slots |
| 12:50-13:05 | verify production healthy + one synthetic chat + clean journal; restore prints the 5-line report + ledger line |
Decision tree: container exits -> docker logs tail (logged), retry once at -c 34816, else skip that model. Health not OK in 10 min -> stop (27B retry at
32K; Flash-Next skip). GPU error in the journal -> abort, restore production, window over. MemAvailable < 18 GB -> abort now. OOMKilled -> abort
(27B skip 128K, Flash-Next end it). 27B < 20 t/s @4K or Flash-Next < 10 -> record, check power/journal, continue chat, don't claim. Needle fails -> record,
use only passing sizes. Owner stops -> stop, restore, report. Production not healthy by 13:00 -> `docker logs`, `docker restart` once, escalate at 13:10 in inbox.md.
End report (5 lines) + ledger line: `2026-11-14 live test | image 51da580-live | 27B tg4k/acc | FN tg4k | 128K done/skipped | state/live/<UTC>-<model>/ | prod restored <Z>`
(written to `state/live/<date>/report.txt` and the run log by `restore`).

## 2. Owner connection (the server binds 127.0.0.1:18300)
From the owner's machine: `ssh -L 18300:127.0.0.1:18300 ms02`, then any OpenAI-compatible UI with base URL `http://127.0.0.1:18300/v1`, any API key,
model alias `ae-demo` (the built-in web UI is off: `--no-webui`). To show: timings `predicted_per_second` / `prompt_per_second` in the response and the
draft acceptance in `curl -s 127.0.0.1:18300/metrics` (on ms02). Prompts to try: a short fact, a tool call (weather function), a question on a
20-page synthetic document, a Python LRU cache with tests. Synthetic / QA data only.

## 3. Standalone tools (not needed with live_run.py)
- `python3 tools/live_test.py run --model 27b --container ae-live --base http://127.0.0.1:18300` runs one model's checks by hand. Needle timeout default
  **600 s** (pass `--needle-timeout 1000` for Flash-Next); `--needles 1 --needle-ctx 32768` is the quick check; `--warmup` (Flash-Next) runs the host
  cachectl prewarm and records residency. `--container` defaults to `ae-live` (the VRAM fdinfo reader).
- `live_test.py prebuild` (128K slot) **refuses before 10:00Z** (the GPUs are not free) and is not part of the live window.
- `live_launch.py` is the older path (default container name `ae-demo`; the watchdog removes both names). With it, pass `--name ae-live --image-ref
  autoengine-llama:51da580-live`; env goes through `-e` only via frozen.json/live_run.py. Prefer `live_run.py`.
- The "decode @128K" figure is a dedicated run after the needle answers (same cached prompt, >= 128 generated tokens, ignore_eos); any decode figure from
  < 64 generated tokens is INFO-invalid and not graded. In the live window the long block's decode is graded as 128K only for the 27B; Flash-Next @60K is INFO.
- Thresholds: 27B >= 20 t/s @4K, >= 21 short, warm TTFT <= 2 s, >= 15 t/s @128K; Flash-Next >= 15 @4K (floor 10 = WARN), >= 16 short; 0 crashes,
  MemAvailable >= 18 GB, VRAM headroom >= 0.4 GiB/card.
- Cap: Flash-Next `--memory`/`--memory-swap` 50g (b50-opus-s0, evidence `0042-0503`); 40g cannot hold 36.6 GB of CPU experts + 3.8 GB dense; 56g if ncm34 wins
  (frozen.json is authoritative). Warm-up + 50g measured together: see the 0517 ABAB.

## 4. What the runner records
`state/live/<date>/{27b,flashnext}.json` (checks, `needles.small_32k`, `needles.long`, `accept`, `ctx_used`, retries), `state/live/<date>/report.txt`,
`prod.json`, `run.log`, and `state/live/<UTC>-<model>/{result.json,record.md}`. A failed check is recorded and the run continues; a dead server is a crash.

## 5. Rollback / stop rules
Abort and restore on any crash, GPU error, MemAvailable < 18 GB, or at 12:45Z: see 0a (the script does it; by hand:
`docker rm -f ae-live; docker start noevia-inference-llama-1`, then check health, `curl 10.69.0.133:18000/models`, device mapping and
the 32 GiB limit). Production must be restored on ANY abort and at the end of the run, not only at 12:50Z.

## 6. Freeze (08:00Z)
Autoengine writes `state/live/frozen.json` (schema in 0a) with the frozen image, flags and env; `live_run.py` reads only that file.
`live_launch.py` (older path) takes `--image-ref <tag>`; the frozen image is `autoengine-llama:51da580-live` for both models.

## 7. Known risks (not measured)
- The 27B fit probe passed at 128K (13.1 t/s decode, speed only, older image); the needle at 128K on the frozen config has not been run: the live block
  is its first measurement and may be "not measured in window" (cold prefill cap 600 s; at 342 t/s ~6.5 min).
- `fit128k` reports `ok:true` with `oom_or_alloc_fail:true` for the 27B: a false alarm (only warning: `llama_params_fit not implemented for
  SPLIT_MODE_TENSOR`); live_run.py does not read that flag, health + the watchdog decide.
- The 4K prefill rate extrapolates badly to long contexts (attention cost); trust only the measured cold prefill and question time.
