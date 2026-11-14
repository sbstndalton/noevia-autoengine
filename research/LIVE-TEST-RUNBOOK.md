# Live test runbook (window 2026-11-14 10:00-13:00Z; never 09:00-09:30Z)

Status: written by b50-sonnet-live, section 0a/frozen.json/live_run.py by b50-sonnet-live2. Nothing here has been run against production. Image tags, flags and the Flash-Next
`--memory` are taken from the sealed iteration plans and must be re-checked at the **08:00Z freeze** (see "Freeze").
Honest numbers only: the valid 27B figure is ~21.6 t/s @4K (single run, 041a); Flash-Next is 14-19 @4K depending on cache
state; there is NO valid 128K data for either model; do not quote 26.1 or 17.7.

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
order 27B -> Flash-Next -> 128K block last in each model, synthetic/QA data only.
**Cross-session hold (done by b50-lead, li71 item 1):** written hold 09:55-13:05Z in the coordination ledger + fable-root's
inbox, ack by 09:30Z (no ack = NO-GO). The script re-checks every 60 s that production stays stopped and aborts + restores if it
was started by someone else.
**Restore is required on ANY abort and at the end**, not only at 12:50Z. Abort = `docker rm -f ae-live` then
`docker start noevia-inference-llama-1`. Triggers (watchdog, every 60 s): production running again; new xe/drm/GPU kernel errors
(journalctl -k; dmesg is not readable here); MemAvailable < 18 GB; ae-live exited or OOM-killed; 2 consecutive failed health
checks; clock past 12:45Z. The `finally` also covers Ctrl-C / SIGTERM / SIGHUP. The 12:50Z screen watchdog is only the backstop.

Commands (b50-lead types these, from the master checkout; run `all` inside a screen: `screen -S b50-live-run`):
```
cd ~/noevia-work/autoengine
# 09:35-09:59Z  read-only pre-flight, prints a list of failures and exits 1 if any
python3 tools/live_run.py preflight
# 10:00Z  everything: preflight -> stop-prod -> run-27b -> run-flashnext -> restore (restore in finally)
python3 tools/live_run.py all
# or one step at a time (same guards; run-* refuse while production is running):
python3 tools/live_run.py stop-prod
python3 tools/live_run.py run-27b
python3 tools/live_run.py run-flashnext
python3 tools/live_run.py restore          # always safe to run; idempotent
tail -f state/live/$(date -u +%F)/run.log  # in a second window
```
Every step appends to `state/live/<UTC date>/run.log` and prints one `VERDICT <step>: PASS|FAIL - ...` line; `all` exits 0/1/2
(2 = aborted). Results: `state/live/<date>/{27b,flashnext}.json` (+ the usual `<UTC>-<model>/record.md`), `prod.json`
(device mapping + memory limit recorded at stop-prod), `run.log` (the restore EVIDENCE line for the ledger).
- **stop-prod** = `docker stop noevia-inference-llama-1`, then confirms GPU0 has no resident VRAM user: a `/proc/*/fdinfo` scan for
  `drm-resident-vram0 > 0` on GPU0's pdev, plus the same read-only scan inside any running noevia-* container with /dev/dri mapped
  (root containers' fdinfo is not readable from the host). If nothing is readable it falls back to GPU0 `idle_status` = gt-c6 and says
  so in the verdict. Records the device mapping and memory limit for the restore check. Refuses before 09:55Z and in 09:00-09:30Z.
- **run-27b / run-flashnext** launch `ae-live` from `state/live/frozen.json` (below) with `--cache-ram 2048` (Flash-Next:
  `--memory 50g --memory-swap 50g`, `cachectl prewarm` first, residency recorded), run chat + speed + tools, then the **128K block**:
  ONE ~130K-token prompt with 3 needles at 25/50/75 %, prefilled once (cold-prefill cap 600 s for the 27B, 1000 s for Flash-Next),
  then 3 questions that reuse the prompt cache, then a >= 128-token decode at depth. On a timeout or any failure it falls back
  to 1 needle @32K (reason recorded). No 7-depth gate. The block is skipped when it cannot finish inside the slot (27B 10:00-11:15Z,
  Flash-Next 11:25-12:40Z). Speeds are labelled "cold cache" when the model file was not resident at the start (`fincore`).
  The container is created WITHOUT --rm so an exit/OOM stays inspectable.
- **restore**: `docker rm -f ae-live` (if present), `docker start noevia-inference-llama-1`, wait healthy (bounded 300 s), check
  `curl 10.69.0.133:18000/models` answers, compare device mapping + memory limit with `prod.json`, print the EVIDENCE line.
  After a clean restore: log it in the ledger, then remove the evals/queue/PAUSE hold (autoengine) so evalq resumes.
- **Kill switches (li72):** if the speed flags misbehave, set `GGML_SYCL_IQ4NL_NCOLS=0` and unset `GGML_SYCL_B50LINK` in
  `state/live/frozen.json` (`env`) and re-run the model step; the live default stays the proven config unless the MUST tests passed.
- Ledger: Noevia on the N5 must tolerate :18000 down for ~3 h (b50-lead confirms before 10:00Z).

### frozen.json schema (autoengine writes `state/live/frozen.json` at the 08:00Z freeze; example: `tools/live_plans/frozen.example.json`)
```
{ "schema": 1,                      // must be 1
  "frozen_utc": "2026-11-14T08:00:00Z",
  "image": "autoengine-llama:51da580-live",          // one image tag for both models (must exist locally)
  "models": {                       // keys: "27b" and/or "flashnext"
    "27b": {
      "gguf": "candidates/.../model.gguf",           // relative to /srv/noevia-models (mounted at /m); first shard for split ggufs
      "env":  {"GGML_SYCL_IQ4NL_NCOLS": "1", "GGML_SYCL_B50LINK": "2", ...},   // docker -e, strings only
      "flags": ["-ngl","99","-ub","1024", ..., "-c","135168", ...],   // llama-server args exactly as measured; NOT -m/--model/--host/--port/--alias
      "memory_gb": null             // integer -> --memory=Ng --memory-swap=Ng; null = no cap
    },
    "flashnext": { ..., "memory_gb": 50 } } }
```
`live_run.py` adds `-m /m/<gguf>`, `--host 0.0.0.0 --port 8080 --alias ae-demo`, `--cache-ram 2048` (unless `--cache-ram` is in
`flags`), the two render devices, the render group, `-p 127.0.0.1:18300:8080` and `-v /srv/noevia-models:/m:ro`. Fit-probe flags:
`-c 135168 -ub 1024`, f16 KV, no `-ub 4096` on the 27B. `preflight` validates the file and that the image exists.

## 0b. 128K only if the fit probe passed (lead, 2026-11-13T23:56Z)
autoengine queues a 128K fit probe per model and sends the `-c` / KV flags that fit. **Run the 128K check only if that probe
passed; otherwise use the largest measured context** and say so in the record. Plumb the probe's flags in with
`live_launch.py --ctx <N> --extra '<flags, e.g. --no-kv-offload -ctk q8_0>'` and run the checks with `--needle-ctx <N-1024 or less>`
(prompt + reserve must fit in `-c`). The runner reports "skipped (n_ctx X)" instead of failing when the context is too small.

## 1. 128K block (li71 item 4; replaces the slot prebuild)
No prebuild before 10:00Z (the GPUs are not free; 09:00-09:30Z is banned) and no slot files: the 128K block runs inside each
model's slot, after chat/speed/tools, only if the 128K fit probe passed (it did: state/fit128k/result.json, both models). See 0a.
The old `live_test.py prebuild` / slot-restore path remains in the tool but is not part of the live window.

## 2. 27B (config 041a-27b-mtp-n2, image autoengine-llama:deea01d-ring)
`python3 tools/live_launch.py print --model 27b` emits (changes vs 041a: container name ae-demo, port 18300, `-d`, `-c 135168`
instead of 32768 so a 128K prompt fits, `--slot-save-path /slots` + the slot dir mount, `--alias ae-demo`):
```
docker run -d --rm --name ae-demo -e GGML_SYCL_DEV2DEV_MEMCPY=2 -e SYCL_ENABLE_DEFAULT_CONTEXTS=0 \
  --device /dev/dri/renderD128 --device /dev/dri/renderD129 --group-add 993 -p 127.0.0.1:18300:8080 \
  -v /srv/noevia-models:/m:ro -v /home/sebastian/noevia-work/live-slots:/slots --entrypoint /app/llama-server \
  autoengine-llama:deea01d-ring -m /m/candidates/hf-downloads/qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -ngl 99 -ub 1024 -b 2048 -fa on -sm tensor -ctk f16 -ctv f16 -c 135168 -np 1 --jinja --metrics --no-webui \
  --host 0.0.0.0 --port 8080 --spec-type draft-mtp --spec-draft-n-max 2 --slot-save-path /slots --alias ae-demo
```
Run: `python3 tools/live_test.py run --model 27b --slot-dir ~/noevia-work/live-slots`
(or `python3 -m ae.cli live-test run --model 27b ...`). Thresholds: >= 20 t/s @4K, >= 21 short, warm TTFT <= 2 s,
3/3 needles, >= 15 t/s @128K, 0 crashes, MemAvailable >= 18 GB, VRAM headroom >= 0.4 GiB/card (AUTOMATED: the runner samples
per-card resident VRAM from the container's xe DRM fdinfo after every check, headroom = 16 GiB card - peak; `--container`,
`--card-gib` override; SKIP only if `docker exec` is unreadable, then read `xpu-smi`/fdinfo by hand).
The "decode @128K" figure is a dedicated run after the needle answer (same cached prompt, >= 128 generated tokens, ignore_eos);
any decode figure from < 64 generated tokens is shown as INFO-invalid and is not graded (the 0510 "25.3 t/s @32K" was 13 tokens).

## 3. Flash-Next (config 045d-flashnext-hotx-off-2, image autoengine-llama:5d5b093-hotx)
`python3 tools/live_launch.py print --model flashnext` (`--memory` defaults to the 50g cap; `--memory 50` is the same):
```
docker run -d --rm --name ae-demo --device /dev/dri/renderD128 --device /dev/dri/renderD129 --group-add 993 \
  -p 127.0.0.1:18300:8080 -v /srv/noevia-models:/m:ro -v /home/sebastian/noevia-work/live-slots:/slots \
  --memory=50g --memory-swap=50g --entrypoint /app/llama-server autoengine-llama:5d5b093-hotx \
  -m /m/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  -ngl 99 -ub 1024 -b 1024 -fa on -sm layer -ts 26,22 --n-cpu-moe 42 -ctk f16 -ctv f16 -t 16 --no-warmup -c 135168 -np 1 \
  --jinja --metrics --no-webui --host 0.0.0.0 --port 8080 --spec-type draft-mtp \
  --model-draft /m/candidates/hf-downloads/qwen3.8-flash-next/MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf \
  --spec-draft-ngl 99 --spec-draft-n-max 2 --slot-save-path /slots --alias ae-demo
```
- **Cap**: live cap = **50g with `--memory-swap=50g`** (b50-opus-s0, accepted by the lead 2026-11-14T00:19Z; evidence job
  `0042-0503-b50-opus-s0-cap-abab`). 40g cannot hold the 36.6 GB of CPU experts plus 3.8 GB of dense weights. Cold-start ABAB:
  16.7-18.5 t/s @4K, MemAvailable min 42 GB, host swap +2 GB from other processes. Caveat: the warm-up and 50g were not
  yet measured together (the warm-up+50g measurement is due before 06:00Z; re-check this line at the freeze).
- **Warm-up** (host, before the Flash-Next block and before each measurement; page-cache state is part of the record):
```
python3 tools/live_launch.py warmup               # prints both commands; add --run-warmup to execute them
/home/sebastian/noevia-work/agents/b50-opus-s0-files/cachectl prewarm --gguf /srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --rank /home/sebastian/noevia-work/autoengine-b50-opus-s0-g0/state/hotx/flashnext-0300-hot.tsv --n-cpu-moe 42
/home/sebastian/noevia-work/agents/b50-opus-s0-files/cachectl residency --gguf /srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --n-cpu-moe 42
```
  `live_test.py run --model flashnext --warmup ...` runs the prewarm and then records the residency output in
  `result.json`/`record.md` (use it for the measured run; the engine is already up, the prewarm only touches the page cache).
- Run: `python3 tools/live_test.py run --model flashnext --slot-dir ~/noevia-work/live-slots`. Thresholds: >= 15 t/s @4K
  (floor 10 = WARN), >= 16 short, >= 10 t/s @128K, 0 crashes, MemAvailable >= 18 GB, VRAM headroom >= 0.4 GiB/card.
- The slot file is per model/config: prebuild again for Flash-Next (filename includes the model file name).

## 4. What the runner does and records
Writes `state/live/<UTC>-<model>/{result.json,record.md}`. Order: (a) 8-turn chat (history resent, per-turn TTFT/t/s/text,
turn 8 must still know the codename and ticket), (b) 3 short + 3 @4K speed runs (decode t/s, prefill t/s, TTFT; cache off),
(c) tool call (2 synthetic functions, valid JSON args, follow-up turn with the tool result), (d) needles (default 3 @128K via
slot restore; prints its time estimate and enforces `--needle-timeout`, default 3600 s; `--needles 1` or `--needle-ctx 32768`
as fallbacks), (e) pass/fail table + MemAvailable before/after each check. Synthetic QA data only. Every request has a deadline;
a failed check is recorded and the run continues, a dead server counts as a crash.
Time budget per model (honest): chat ~2-4 min, speed ~3-6 min, tools < 1 min, needles = restore (seconds to a minute) + question
(tens of seconds) when the slot is prebuilt; **up to ~2 h without it**. Owner manual chat is extra.

## 5. Rollback / stop rules
Abort and restore on any crash, GPU error, MemAvailable < 18 GB, or at 12:45Z: see 0a (the script does it; by hand:
`docker rm -f ae-live; docker start noevia-inference-llama-1`, then check health, `curl 10.69.0.133:18000/models`, device mapping and
the 32 GiB limit). Production must be restored on ANY abort and at the end of the run, not only at 12:50Z.

## 6. Freeze (08:00Z)
Autoengine writes `state/live/frozen.json` (schema in 0a) with the frozen image, flags and env; `live_run.py` reads only that file.
The older `live_launch.py` path: if the image changes, pass `--image-ref <tag>`
(and re-copy `tools/live_plans/*.json` from `state/iterations/{041a-27b-mtp-n2,045d-flashnext-hotx-off-2}/plan.json` if
flags changed). The sealed plans use two images: 27B `autoengine-llama:deea01d-ring`, Flash-Next `autoengine-llama:5d5b093-hotx`.

## 7. Known risks (not measured)
- 128K KV on the 27B with `-sm tensor` has never been run on this box; `-c 135168` may not fit with the 0.4 GiB/card headroom.
  If the load fails, fall back to the `-c 34816` + `--needle-ctx 32768` dry-run shape and report that 128K is unmeasured.
- Slot save/restore needs the engine to support `/slots?action=save|restore` with the draft-mtp context; the dry run
  (job 0042-0510) checked it at 32K only (it passed).
- The 4K prefill rate extrapolates badly to 128K (attention cost); trust only the measured restore + question time.
