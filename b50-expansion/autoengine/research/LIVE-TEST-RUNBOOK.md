# Live test runbook (window 2026-11-14 10:00-13:00Z; never 09:00-09:30Z)

Status: written by b50-sonnet-live. Nothing here has been run against production. Image tags, flags and the Flash-Next
`--memory` are taken from the sealed iteration plans and must be re-checked at the **08:00Z freeze** (see "Freeze").
Honest numbers only: the valid 27B figure is ~21.6 t/s @4K (single run, 041a); Flash-Next is 14-19 @4K depending on cache
state; there is NO valid 128K data for either model; do not quote 26.1 or 17.7.

## 0. Preconditions (owner)
- The OWNER decides the production pause. Both Phase 1 configs use both cards, so GPU0 overlaps production: the production
  llama container (`noevia-inference-llama-1`) must be stopped for the window. This runbook never stops or starts it.
- `ae-demo` is the container name, `127.0.0.1:18300` the port (not 18000/18295; no `noevia-` prefix).
- Models one at a time: **27B first**, then Flash-Next. Stop `ae-demo` between them.
- Check headroom before each launch: `grep MemAvailable /proc/meminfo` (>= 18 GB reserve), `df -h ~/noevia-work` (slot files:
  a 128K f16 KV slot is a multi-GB file; free space >= 20 GB), `ss -ltn | grep 18300` (must be empty).

## 0b. 128K only if the fit probe passed (lead, 2026-11-13T23:56Z)
autoengine queues a 128K fit probe per model and sends the `-c` / KV flags that fit. **Run the 128K check only if that probe
passed; otherwise use the largest measured context** and say so in the record. Plumb the probe's flags in with
`live_launch.py --ctx <N> --extra '<flags, e.g. --no-kv-offload -ctk q8_0>'` and run the checks with `--needle-ctx <N-1024 or less>`
(prompt + reserve must fit in `-c`). The runner reports "skipped (n_ctx X)" instead of failing when the context is too small.

## 1. Prepare the 128K slot (BEFORE 10:00Z if the GPUs are free, otherwise first thing in the window)
The 128K prefill is the expensive part (past 27B run: ~6900 s). Pay it once, save the slot, and every later needle check only pays
the restore + one question.
```
cd ~/noevia-work/autoengine-b50live          # or master once merged
python3 tools/live_launch.py print --model 27b      # shows the exact command (below); add --image-ref <frozen tag> if needed
python3 tools/live_launch.py run   --model 27b
python3 tools/live_test.py prebuild --model 27b --slot-dir ~/noevia-work/live-slots   # prefill once + save; timeout 3600 s
```
If the prebuild does not finish in 3600 s, stop it, state the result as "128K not measurable in the window" and run the
fallback `--needles 1 --needle-ctx 32768` (the runner prints the estimate first). Do not extend the window for it.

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
Stop on any crash, dmesg GPU error, MemAvailable < 18 GB, or at 13:00Z:
```
python3 tools/live_launch.py stop --name ae-demo      # = docker stop -t 30 ae-demo
```
The OWNER then restarts production (`noevia-inference-llama-1`, ~1 min). Delete the slot files afterwards
(`rm ~/noevia-work/live-slots/live-*.bin`).

## 6. Freeze (08:00Z)
Freeze image tag + flags at whatever autoengine has merged. If the image changes, pass `--image-ref <tag>` to `live_launch.py`
(and re-copy `tools/live_plans/*.json` from `state/iterations/{041a-27b-mtp-n2,045d-flashnext-hotx-off-2}/plan.json` if
flags changed). The sealed plans use two images: 27B `autoengine-llama:deea01d-ring`, Flash-Next `autoengine-llama:5d5b093-hotx`.

## 7. Known risks (not measured)
- 128K KV on the 27B with `-sm tensor` has never been run on this box; `-c 135168` may not fit with the 0.4 GiB/card headroom.
  If the load fails, fall back to the `-c 34816` + `--needle-ctx 32768` dry-run shape and report that 128K is unmeasured.
- Slot save/restore needs the engine to support `/slots?action=save|restore` with the draft-mtp context; the dry run
  (job 0042-0510) checked it at 32K only (it passed).
- The 4K prefill rate extrapolates badly to 128K (attention cost); trust only the measured restore + question time.
