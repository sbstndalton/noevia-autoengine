# Ladder status

Written 2026-11-17 by the ladder set-up agent. Plan and per-model table: `LADDER.md` in this folder.

## Queued now (tranche 1: Q8 reference of every model up to Gemma 4 E4B)

All on GPU1 only, image `autoengine-llama:5f60181-master`, 32K context, through evalq, one at a time. Queue started 02:22Z.

| Jobs | Model conf | Steps |
|---|---|---|
| 0400, 0401, 0402 | `ladder-lfm3-1.7b-q8` | smoke, p1, timing |
| 0403, 0404, 0405 | `ladder-lfm3-omni-2b-q8` | smoke, p1, timing |
| 0406, 0407, 0408 | `ladder-gemma4-e2b-q8` | smoke, p1, timing |
| 0409, 0410, 0411 | `ladder-qwen35-4b-q8` | smoke, p1, timing |
| 0412, 0413, 0414 | `ladder-bolt-e4b-q8` | smoke, p1, timing |
| 0415, 0416, 0417 | `ladder-gemma4-e4b-q8` | smoke, p1, timing |

Job names are `NNNN-ladder-<model>-<step>`. Each job is one line: `bash ladder/run-step.sh <step> <conf>`.

Measured on the first model (LFM3-1.7B): smoke 8 min, P1 28 min, timing 1 min. The larger models decode about three times slower, so allow 45 to 60 min each. About 5 hours in total, so the tranche should end between 07:15Z and 08:00Z. evalq will not start a job whose estimate reaches into the backup window (08:58Z to 09:30Z). If the last P1 has not started by about 07:50Z it waits, and the tranche ends near 10:40Z instead.

Where results go:
- Quality: `~/noevia-work/evals/results/runs/ladder-smoke/<conf>/` and `ladder-p1/<conf>/` (written by `bin/run-model.sh`).
- Timing: `ladder/results/timing/<conf>/results.json` and `summary.md`.
- Pass or fail per step: `ladder/state/<conf>.<step>.rc` (0 is a pass). P1 and timing skip themselves (exit 91) if the smoke did not pass.
- Job logs: `~/noevia-work/evals/logs/04NN-ladder-*.log`.

## Downloading now

`ladder/download.py downloads.tsv`, one file at a time, resumable, size and sha256 checked, log in `ladder/downloads.log`. Public Hugging Face, no token. Files land in `/srv/noevia-models/candidates/hf-downloads/ladder-<model>/`. About 111 GB in total; free space after it is about 283 GB (floor 120 GB; the script skips a file that would go under 130 GiB free).

Order:
1. Lower quants for tranche 1: LFM3-1.7B (Q4_K_M, Q6_K, Q5_K_M), LFM3-Omni-2B (Q4_K_M), Gemma 4 E2B, Qwen3.5-4B, Bolt-E4B, Gemma 4 E4B (UD-Q4_K_XL, UD-Q6_K_XL, UD-Q5_K_XL each).
2. Missing Q8 references: Qwen3.5-9B UD-Q8_K_XL (12.97 GB), Gemma 4 12B UD-Q8_K_XL (13.64 GB).
3. Their other quants: Qwen3.5-9B UD-Q6_K_XL, Gemma 4 12B UD-Q6_K_XL and UD-Q4_K_XL.

Not published, so nothing to download:
- LFM3-Omni-2B: no Q6 or Q5 (only Q4_0, Q4_K_M, Q8_0).
- Dory 4B: only Q5_K_M. No Q8.
- Gemma 4 E4B QAT and Gemma 4 12B QAT: only Q4 (and Q2). No QAT Q8. The non-QAT Q8 is the reference.

To check: `grep -E "DONE|FAILED|SKIP|MISSING|RETRY|ALL_FINISHED" ~/noevia-work/agents/newmodels2/ladder/downloads.log`. To resume after a break: `cd ~/noevia-work/agents/newmodels2/ladder && nohup setsid python3 download.py downloads.tsv >> downloads.log 2>&1 < /dev/null &` (finished files are verified and skipped).

## Next tranche and how to queue it

Confs already exist for all of these (`ladder/make-confs.sh` writes them). `queue-model.sh` refuses a conf whose model file is not on disk yet, or that is not GPU1 only.

```
cd ~/noevia-work/agents/newmodels2/ladder
# 2a. Q4 of every tranche 1 model (the first lower-quant test)
for m in lfm3-1.7b lfm3-omni-2b gemma4-e2b qwen35-4b bolt-e4b gemma4-e4b; do ./queue-model.sh ladder-$m-q4; done
./queue-model.sh ladder-gemma4-e4b-qat-q4          # production's QAT file, compared with the E4B Q8
# 2b. Qwen3.5-9B and Gemma 4 12B: Q8 reference, then Q4
./queue-model.sh ladder-qwen35-9b-q8;  ./queue-model.sh ladder-qwen35-9b-q4
./queue-model.sh ladder-gemma4-12b-q8; ./queue-model.sh ladder-gemma4-12b-qat-q4; ./queue-model.sh ladder-gemma4-12b-q4
# 2c. only where Q4 fails the decision rule: Q6, then Q5
./queue-model.sh ladder-<model>-q6
# close call: the 100-item knowledge run, once, on both quants
./queue-model.sh ladder-<model>-q8 --steps know100; ./queue-model.sh ladder-<model>-q4 --steps know100
```

Tranche 2a is about 7 hours, 2b about 6 hours. `--dry` prints the jobs without writing them.

Tranche 3 (models over 16 GB, GPU1 + system RAM): add rows to the table in `make-confs.sh` with `EXTRA="--fit on --fit-target 1024 --threads 8 --threads-batch 16 -ctk f16 -ctv f16"` (as in `camp-flint-q4-gpu1ram.conf`). `run-step.sh` sees `--fit on` and swaps `-ngl 99` for `--n-gpu-layers auto` in a temporary copy of the runner, the method of job 0300. `make-confs.sh` writes one fixed EXTRA today, so this needs a small edit there first. Order: Qwen3.6-35B-A3B (download Q8_0 36.9 GB and UD-Q6_K_XL 31.8 GB first), Qwen3.8-27B (all three quants on disk), Gemma 4 31B Q4, Bolt 74B.

Context runs: the `ctx` step, see "Context step" below. It no longer waits for the quant choice.

## What was verified, and what was not

Verified by running:
- Job 0400 started through evalq, loaded LFM3-1.7B on GPU1 only (container device list: `/dev/dri/renderD129`), server up in 3 s, probe 92 t/s, first tasks finished with rc 0.
- Production `noevia-inference-llama-1` stayed healthy (`/health` ok) before and after the start.
- Timing script logic against a fake server (`mock-server.py`): prompt sizes within 2% of target, both first-token times, cap counting.
- Downloads: files arrive and pass sha256.

- The whole standard set on a real model: jobs 0400 (smoke), 0401 (P1, 1684 s) and 0402 (timing) all ended rc 0 for LFM3-1.7B Q8. Timing result: first visible answer 0.20 s at 1K, 0.75 s at 4K, 2.71 s at 14K; decode 90, 89, 83 t/s; no reasoning tokens; no capped requests. The first request at a new prompt size is slower (1.27 s at 1K); the table uses the median of three.

Not verified yet:
- The `--fit` path in `run-step.sh` (no big model queued yet).
- The `know100` step.
- `bin/report.py ladder-p1` for the score table.

## Problems found

- The first queue attempt wrote no jobs: `queue-model.sh` used a temp folder that did not exist. Fixed before anything ran.
- `autoengine-llama:5f60181-master` does not know the `dory` architecture.
- The Bolt 74B "24GB" file is a packed 2-bit-class build by its header (IQ2_XXS), not a Q4.
- Downloads share the machine with the first jobs for about 40 minutes. They do not use the GPU. Quality is not affected; the first timing run (0402) may be slightly slowed by the sha256 check.

## Needs the owner's decision

1. Flash-Next cannot run on GPU1 alone: 75.8 GB is more than GPU1 plus free RAM. It needs GPU0 as well, or the SSD tier.
2. Big models (Qwen3.8-27B, Gemma 4 31B, Bolt 74B): GPU1 + RAM gives valid quality numbers but not their real speed. Real speed needs both cards.
3. Drop from the campaign: Dory 4B (one quant, fork image, weak), GLM 4.7 Flash (weak for its size), Gemma 4 26B A4B in both forms (tool use far below the rest). No Q8 run for Gemma 4 31B (too slow on one card).
4. Vision: test it or not. LFM3-Omni needs its projector downloaded (0.5 GB). Qwen3.5-9B, Gemma 4 12B and Qwen3.6-35B have projectors on disk.
5. The GPU1 guard: if `noevia-inference-llama-sycl-1` is started again, the next ladder job stops and pauses the whole evalq queue (same rule as the held campaign jobs). Someone must then decide who gets GPU1.

## Context step (`ctx`), added 2026-11-17

Why: the owner's rule is at least 128K for every model, better the native maximum, no YaRN or other extension. Until this step every ladder run used 32K. Goals: `CONTEXT-GOAL.md`.

How to queue it for a model (GPU1 only, through evalq, one job per size):
```
cd ~/noevia-work/agents/newmodels2/ladder
./ctx-run.sh --plan ladder-<model>-<quant>                   # sizes, time estimates, native maximum. No GPU.
./queue-model.sh ladder-<model>-<quant> --steps ctx --dry    # look at the jobs first
./queue-model.sh ladder-<model>-<quant> --steps ctx          # 65536, 131072, then the native maximum if larger
./queue-model.sh ladder-<model>-<quant> --steps ctx --front  # the same, ahead of the queued numbered jobs
./queue-model.sh ladder-<model>-<quant> --steps ctx-32768    # one size only
./queue-model.sh ladder-<model>-<quant> --steps ctx-131072 --force   # run it although a smaller size failed
./queue-model.sh ladder-<model>-<quant> --steps ctxwalk      # the whole walk as one job
```
It needs no smoke pass (the run proves the load itself). Add it to each new model right after its Q8 set, and to the chosen quant when that is not Q8. For the `--fit on` models of tranche 3 it keeps `--fit` and uses `--n-gpu-layers auto`, like the other steps; that path is not run yet.

What one job does (`ctx-run.sh CONF SIZE`, called by `run-step.sh ctx CONF SIZE`):
1. Reads the native maximum from the GGUF header (`ctx-plan.py native FILE`). A size above it is refused, also at queue time. A conf with a rope, YaRN, group-attention or metadata-override flag is refused.
2. Starts the server on GPU1 with `-c SIZE`, KV on the GPU at the conf's type (f16), `--cache-ram 0`, and a container memory cap that keeps 12 GB of system RAM free. If the load, or the test, fails with an out-of-GPU-memory message, it retries once with `--no-kv-offload` (KV in system RAM) and records that. It never changes the KV type.
3. Checks that the server is this job's server (alias, not the fake one) and that it reports `n_ctx` equal to SIZE.
4. `ctx-test.py`: prompt of about 90% of SIZE from `ctx-corpus.txt` (2.4 MB of real mixed text, built once by `build-ctx-corpus.py`, no repeats up to 262K) with 10 needles at even depths, one question asking for all of them as JSON, temperature 0, cold, streamed. Answer cap 1,536 tokens with thinking off, up to 8,192 with thinking on. The needle wording and scoring come from the earlier campaign's `b50-expansion/ctxtest.py`; its wrapper `ctxrun.sh` was not reused because it writes outside this folder, returns success when the server fails to start, and has no KV fallback.
5. Records: prompt tokens sent (server usage), time to first visible answer, prompt and decode tok/s (server timings), GPU memory (xe fdinfo inside the container: total and resident on the card, and driver memory in system RAM), server memory in system RAM, lowest free system memory.
6. Writes `results/ctx/<conf>/<size>/summary.md`, `result.json`, `state` (`pass` or `fail: reason`), `server-gpu.log` / `server-ram.log`, and `state/<conf>.ctx-<size>.rc`. Exit 0 only for a pass. A re-run moves the old result to `results/ctx/<conf>/previous/`.

Pass = loaded AND at least 9 of 10 needles. Fail reasons: did not load, out of memory, needles missed, timed out, cut off, refused. A size whose smaller size failed is skipped (exit 91, so evalq lists it under failed/; that is expected).

Filling in the scorecard: when jobs finish, run `python3 ctx-plan.py table`. It prints one row per conf with the columns of the "Context" section of `MODEL-SCORECARD.md` (native maximum, largest loaded, largest passed, KV place, first answer, decode, prompt speed, failed sizes). Copy the row in, add the job IDs from `~/noevia-work/evals/done` and `failed` (`ls | grep ctx`), and take GPU memory from the size's `summary.md`. If a model's native maximum is under 128,000, write "native maximum is N, cannot meet the 128K floor without extension" in LADDER.md ("Context floor") and in the scorecard row; `--plan` and `queue-model.sh` print that line.

Time estimates: `ctx-plan.py` takes the conf's measured prompt speed (an earlier ctx run, else the timing step's 14K row, else the same model's Q8, else an assumed 1,500 tok/s that it flags) and scales it down for long prompts. They are upper estimates: the first runs took a third to a half of them (15 s to 4.5 min each). A single run estimated over 90 minutes is cut down to the largest size under it, and the plan says so. No run so far came near that.

### Runs so far (2026-11-17, 10:37Z to 11:25Z)

Queued ahead of the Q4 quality runs with `--front`, without touching the running job. Results are in `MODEL-SCORECARD.md`, section "Context", and `LADDER.md`, section "Context floor".

| Jobs | Conf | Sizes | Result |
|---|---|---|---|
| 0421aa, 0421ab, 0421ac, 0421aq | `ladder-lfm3-1.7b-q8` | 65536, 131072, 262144, 65536 again | pass, pass (9/10), fail (7/10), pass |
| 0421ad, 0421ae, 0421ar | `ladder-lfm3-omni-2b-q8` | 65536, 128000, 32768 | fail (6/10), skipped, fail (7/10) |
| 0421af, 0421ag, 0421as | `ladder-gemma4-e2b-q8` | 65536, 131072, 32768 | fail (6/10), skipped, fail (4/10) |
| 0421ah, 0421ai, 0421aj | `ladder-qwen35-4b-q8` | 65536, 131072, 262144 | pass, pass, pass (all 10/10) |
| 0421ak, 0421al | `ladder-bolt-e4b-q8` | 65536, 131072 | pass, pass (10/10) |
| 0421am, 0421an | `ladder-gemma4-e4b-q8` | 65536, 131072 | pass (10/10), pass (9/10) |
| 0421ao, 0421ap | `ladder-gemma4-e4b-qat-q4` | 65536, 131072 | pass, pass (10/10) |
| 0422aa, 0422ab | `ladder-lfm3-omni-2b-q8`, `ladder-gemma4-e2b-q8`, both `--force` | 128000, 131072 | both load and take the full prompt; needle test fails (2/10 cut off, 3/10) |

### Verified, not verified, open points

Verified by running:
- `ctx-mock-test.sh`: every end state against the fake server (`mock-ctx-server.py`, a free port picked by the system, results in `results/ctx-mock/`): pass, needles missed, cut off, thinking then answer, server that does not start, out of GPU memory then RAM retry, out of memory both ways, server dying mid-test with and without a memory error, deadline, a server that is not the fake one, a server reporting another context, too little free memory, a size above the native maximum, skip after a failure, port 18095 refused, a port in use refused, a real run by hand refused, the walk, the walk stopping at a failure. All as expected. Also: a real-mode test refuses the fake server (exit 25).
- 19 real runs on GPU1 (21 evalq jobs, two of them skips; table above), seven model files, sizes 32,768 to 262,144. Prompt fill 88.7% to 89.8% of the context by the server's own count. Production (`noevia-inference-llama-1`) was not touched.
- `bash -n` on `run-step.sh`, `queue-model.sh`, `ctx-run.sh`, `ctx-mock-test.sh`. `--dry` queue of the default three steps, `timing`, `mtptune`, `ctx`, `ctx-<size>`, `ctxwalk`. Copies of the two edited scripts from before the change: `tmp/pre-ctx/`.

Not verified on a real model (fake server only): the KV-in-RAM retry (no model ran out of GPU memory), the out-of-memory, did-not-load, timed-out and host-RAM-guard endings, a thinking model, a `--fit on` conf, the 90-minute cut, and `ctxwalk` as a real job.

Open points:
- Gemma 4 E2B and LFM3 Omni 2B miss needles at 32K too (E2B: 4 of 10 at 32K, 6 of 10 at 65K). Their failure is not caused by the context length: they do not list every fact in one answer. A one-question-per-needle mode would separate the two causes. Not built; the owner or the lead should say whether it is wanted.
- LFM3-1.7B at 65K names all ten needles in its working text but never closes the answer (it runs to the cap, with 600 and with 1,536 tokens). The scorer counts needles named in the text, as the earlier campaign's scorer did, so this is a pass marked "cut off".
- LFM3 Omni 2B has a native maximum of 128,000, not 131,072. The step treats 128,000 as its last size.
- One read-only `GET /props` and one `docker exec` (reading fdinfo) went to the running eval server of job 0419/0420 while this step was being built, to learn what the server reports. No completion request was sent to it.

## MTP depth tuner (`mtptune`), added 2026-11-17

What it is: a ladder step that finds the best MTP draft depth for one model, or says "no drafting". Idea taken from MTPLX. Background and the engine findings: `MTPLX-NOTES.md`.

How to run it for a model (the conf's smoke must have passed; the conf must not set drafting itself):
```
cd ~/noevia-work/agents/newmodels2/ladder
./queue-model.sh ladder-<model>-<quant> --steps mtptune --dry    # look at the job first
./queue-model.sh ladder-<model>-<quant> --steps mtptune          # one evalq job, GPU1 only, about 20 to 45 min
```
What it does: 10 server starts, one after another, same prompts each time (mixed-text corpus, about 1K and 4K prompt tokens, 3 runs each, 384 generated tokens, cold).
- `base`: no drafting. `g1` to `g4`: draft depth 1 to 4, default greedy draft. Both at temperature 0 and at the sampling temperature (the conf's `SAMPLE` temperature, else 0.7).
- `p1` to `p4`: depth 1 to 4 with `--spec-draft-sampling probabilistic` (rejection sampling), at the sampling temperature only.
- `base2`: no drafting again at the end. It shows whether the text is repeatable and whether speed drifted.

The rule: a depth wins only if, at temperature 0, it is more than 3% faster than no drafting, not slower at any prompt size, and every generated text is identical to the no-drafting text. Otherwise the verdict is "no drafting". The sampling-temperature table is extra information.

Where results go: `ladder/results/mtptune/<conf>/summary.md`, `verdict.txt` (one line), `results.json`, and `arms/<arm>/` (server log, metrics, full texts). Pass or fail: `ladder/state/<conf>.mtptune.rc`. A re-run moves the last result to `previous/`.

Settings: put any of these in the model conf, or export them when testing with the fake server: `MTPTUNE_DEPTHS="1 2 3 4"`, `MTPTUNE_MODES="greedy probabilistic"`, `MTPTUNE_TEMP=0.7` (0 skips the second temperature), `MTPTUNE_SIZES=1024,4096`, `MTPTUNE_RUNS=3`, `MTPTUNE_MAX_TOKENS=384`, `MTPTUNE_MIN_GAIN=3`, `MTP_HEAD=<file under /srv/noevia-models>|builtin`.

Test with no GPU: `MTPTUNE_MOCK=1 bash mtp-tune.sh ladder-gemma4-e2b-q8` (fake server on port 18096, results in `results/mtptune-mock/`). Started by hand without `MTPTUNE_MOCK=1`, `mtp-tune.sh` refuses.

When a result is read: add the chosen depth and the with-drafting speed to the model's row in `MODEL-SCORECARD.md`.

### Models with an MTP head on disk

Checked 2026-11-17 from GGUF headers (`<arch>.nextn_predict_layers`). Paths are under `/srv/noevia-models`. The map the tuner reads is `ladder/mtp-heads.tsv`.

| Model | Head | Ladder conf today | Note |
|---|---|---|---|
| Gemma 4 E2B | `candidates/hf-downloads/gemma4-e2b/mtp-gemma-4-E2B-it.gguf` (Q8_0, 4 head layers) | `ladder-gemma4-e2b-*` | first real run queued, job 0445 |
| Gemma 4 E4B | `candidates/hf-downloads/gemma4-e4b/mtp-gemma-4-E4B-it.gguf` (Q8_0, 4 layers) | `ladder-gemma4-e4b-*` | |
| Nemotron Bolt E4B | none of its own. The map points it at the Gemma 4 E4B head | `ladder-bolt-e4b-*` | head not trained against Bolt's weights. Trust it only if the tuner shows good acceptance |
| Qwen3.5 4B | inside the model file (1 head layer) | `ladder-qwen35-4b-*` | found by the tuner on its own. Checked on the Q8 file only |
| Gemma 4 26B A4B | `candidates/hf-downloads/gemma4-26b-a4b-ud/mtp-gemma-4-26B-A4B-it.gguf` (Q8_0) and `models/gemma4-26b-qat/mtp-gemma-4-26B-A4B-it-Q4_0.gguf` | none yet | model recommended for drop in LADDER.md |
| Gemma 4 31B | `candidates/hf-downloads/gemma4-31b-mtp/mtp-gemma-4-31B-it.gguf` (BF16) | none yet | does not fit GPU1 alone |
| Qwen3.8 27B | inside the Q8_0 model file, and `candidates/hf-downloads/qwen3.8-27b/MTP/mtp-Qwen3.8-27B-Q4_0.gguf` | none yet | does not fit GPU1 alone |
| Qwen3.8 Flash-Next | `candidates/hf-downloads/qwen3.8-flash-next/MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` | none yet | needs both cards. Outside the ladder's GPU1 rule |

No head on disk: LFM3 1.7B, LFM3 Omni 2B, Qwen3.5 9B (checked the UD-Q8 file), Gemma 4 12B (checked the UD-Q8 file). The tuner stops with a clear message for these.

### Verified, not verified, and one mistake

Verified by running:
- The whole tuner loop against the fake server: normal case, a text mismatch at one depth (that depth is rejected), no depth faster (verdict "no drafting"), a baseline whose text is not repeatable (verdict "no drafting", flagged), a draft arm that fails to start (others continue), a baseline that fails to start (exit 6).
- `bash -n` on `run-step.sh`, `queue-model.sh`, `mtp-tune.sh`. `--dry` queue of `timing`, of the default three steps, and of `mtptune`.
- The engine accepts the draft flags the tuner passes, and rejects wrong values (`llama-server ... --help`, no GPU).
- The edited `stream-timing.py` in a real job: timing job 0411 (Qwen3.5-4B Q8) ran with it.

Not verified: the tuner on a real model. Job 0445 is the first. The numbers in this section about speed gains do not exist yet.

Mistake during testing, 2026-11-17 about 06:07Z to 06:08Z: one fake-server test was pointed at port 18095. That is the real eval server's port, and job 0410 (Qwen3.5-4B Q8, P1) was running. About six of my test requests (384 tokens each) went to that server before I stopped the test. Job 0410 finished rc 0. Its scores should not be affected (each request is separate, temperature 0), but it lost about two minutes. `mtp-tune.sh` now refuses port 18095 and any busy port in mock mode, and accepts only a server that answers as the fake one.

## XeStrata / XeMaya gate, added 2026-11-17

What it is: a run of the XeMaya engine (a fork of XeStrata, prebuilt package 0.1.0-beta.1) on our cards, to decide whether to adopt it. Result and every number: `XESTRATA-GATE.md`. Verdict: keep as reference; for Flash-Next it is about twice as fast as the llama.cpp path (28 against 15 tokens/s).

How to rerun (all through evalq; nothing is started by hand):
```
cd ~/noevia-work/agents/newmodels2/ladder
ls xe-confs/                       # one conf per measured configuration
# write a job file into ~/noevia-work/evals/queue/, e.g. NNNN-ladder-xe-<name>.job:
#   #!/bin/bash
#   # evalq: timeout=3600 est=30 idle=900 lock=yes containers=eval-ladder-xe-xemaya,eval-ladder-xe-llama,eval-ladder-xe-probe
#   bash /home/sebastian/noevia-work/agents/newmodels2/ladder/xe-run.sh xe-q36mtp-gpu1
bash xe-probe.sh                   # only inside an evalq job: device list, self-tests, link speeds
python3 xe-compare.py results/xestrata/A results/xestrata/B    # answers of two runs, side by side. No GPU.
```
- Image: `ladder-xemaya:0.1.0-beta.1` (Dockerfile and build context in `tmp/xe/ctx/`; rebuild with `docker build --network host -t ladder-xemaya:0.1.0-beta.1 tmp/xe/ctx`). It needs PyPI at build time only.
- Confs: `xe-confs/<name>.conf`. `KIND=xemaya` uses the engine config `tmp/xe/home/configs/$CFG`; `KIND=llama` runs our llama.cpp image on the same prompts. `DEVS=1` is GPU1 only. `DEVS=01` is both cards and turns on the production watch and the GPU0 cap.
- Results: `results/xestrata/<name>/` (`summary.md`, `results.json`, `sanity.json`, `engine.log`, `server.log`, `mem-samples.log`, `prod-watch.log`). A rerun moves the old folder to `results/xestrata/<name>.previous/`. Pass or fail: `state/xe-<name>.rc`.
- Containers have no network. The timing client runs inside the container, so no host port is used.
- Both-card rules built into `xe-run.sh`: production must be healthy before the start; the engine keeps 2 GiB of GPU0 free (`--vram-reserve-mib 2048` in the engine config); this test may hold at most `GPU0_MAX_MIB` (9,000) on GPU0; production is checked every 55 s and the test container is removed on a failed check; free RAM under 12 GB removes it too. It never touches a `noevia-*` container or `queue/PAUSE`.

Things to know before changing a config:
- Qwen3.6 (`qwen35moe`): no `--vram-reserve-later-mib`. An automatic two-card split needs `XEMAYA_SLOW_LINK_GPUS=1`, or GPU1 is left out because of its slower link.
- Flash-Next (`qwen4exp`): needs `--pack tmp/xe/home/packs/fn-iq3xxs` (built with the package's `tools/iq_pack.py`; XeMaya's own `models` command does not make it), `--spec` of at least 2, and `--mmap-experts --resident-budget-gib N` because the model is larger than GPU memory plus the RAM we may use. The MTP layer is `--mtp /xhome/mtp/rt` (a copy of our Strata port's `~/noevia-work/strata/mtp/rt`).
- Wrong engine arguments end the job in about 15 s with the reason in `results/xestrata/<name>/engine.log`.

Left on disk by this test: the image (20.4 GB, mostly shared layers), `tmp/xe/` (release package, source, pack 1.5 GB, MTP layer copy 0.8 GB, configs), and `/srv/noevia-models/candidates/hf-downloads/ladder-qwen36-mtp/` (22.85 GB, Unsloth's Qwen3.6-35B file with the MTP head). Delete the last one when it is no longer wanted.

Not done: any quality suite, context above 32K, a run with GPU0 free of production (the fair comparison with our own Strata port), the DeepSeek download (estimate only, in `XESTRATA-GATE.md`).

## MTP on every model (owner, 2026-11-17 19:00Z: "is MTP on every model if available when testing? It should be.")

- Quality runs (p1, know100, ctx) stay without drafting on purpose: MTP with exact-match acceptance at temperature 0 gives the same text, so it changes speed only. The mtptune step checks the same-text property per model and picks the fastest depth.
- Speed: every conf with a head gets an mtptune step. Queued 18:58Z: 0445 (gemma4-e2b q8), 0470-0476, 0478 (gemma4-26b qat, its own Q4_0 head), 0479 (qwen35-9b q4, head inside the file). The scorecard decode number per model is the best of no-drafting and the tuner's best depth.
- Files missing the head: Unsloth's normal repos strip the MTP layer from Qwen3.5-4B Q4/Q6 and the 9B Q8/Q6. Unsloth's MTP repos keep it. Downloading 4B Q4/Q6 and 9B Q8/Q6 (mtp-downloads.tsv) as ladder-qwen35-*-mtp-* confs. Their quality comes from the matching non-MTP run only if the main tensors match; otherwise they get their own p1.
- Gemma 4 12B: Google publishes the drafter only as safetensors (google/gemma-4-12B-it-assistant); GGUFs of it are by unknown uploaders. Our converter does not know the assistant architecture and MS02 has no torch. Next: convert it with upstream llama.cpp's converter in a container (normal turn).
- No head exists for LFM3 1.7B.

## Tranche 3 + p1card (2026-11-18 02:10Z to 02:25Z, 21:10 to 21:25 Eastern)

### p1card step (built and tested on the fake server)

What it is: one P1 run with the model card's recommended sampling and the card's thinking mode, as CARD-SETTINGS.md proposed. It does not re-decide quants (those stay greedy). Results go to `evals/results/runs/ladder-p1card/<conf>/`, never mixed with `ladder-p1`.

How to queue:
```
cd ~/noevia-work/agents/newmodels2/ladder
./queue-model.sh <conf> --steps p1card --est MIN --dry          # one job, the whole P1
./queue-model.sh <conf> --steps p1cardsplit --est MIN --dry     # nine jobs p1card-<task>, for slow models
```
- `card-settings.tsv` (new): one row per conf prefix, `SAMPLE | EXTRA_SERVER | REASONING`, values from CARD-SETTINGS.md. top_k, min_p and repeat penalty go to llama-server as flags (inspect drops them; the mock proves it sends none). A conf with no row is refused. A conf that sets SAMPLE is refused.
- Every p1card run: `--reasoning on`, context 65536 (`CTX_OVERRIDE`, new one-line option in `bin/run-model.sh`), `--max-tokens 32768 --time-limit 3600` (overrides each task's own cap), request timeout 3600 s, task timeout 21600 s, llama-server `--timeout` = request timeout + 600 (its default 3600 would cut long answers).
- Slow confs (`fitslow` in make-confs.sh: Qwen3.8-27B, Gemma 4 31B, Bolt-74B): request timeout 7200, sample limit 10800, task timeout 36000.
- Thinking check: with thinking on, `bin/run-model.sh` (new `PROBE_REQUIRE_REASONING=1`) stops after the probe with rc 10 and `server-status.json` "no_reasoning" if the answer has no reasoning. Such a run would be void (CARD-SETTINGS.md), so it costs minutes, not hours.
- Records: `card.txt` (one line per run: tasks, sampling, server flags, ctx, caps, timeouts), `settings.txt` ("card: ..."), `server-config.txt`. Pass or fail: `state/<conf>.p1card.rc`, or `state/<conf>.p1card-<task>.rc` for split jobs.
- Budgets: p1card est 300 / 600 min (plain / --fit) unless `--est`; timeout twice the estimate; idle limit 3600 / 7200 s (inspect writes nothing during one long thinking sample). `--est` now also works for the other non-ctx steps (smoke, p1, timing) of slow models, and raises their idle limit to 3600 s.
- Split shares of the whole estimate (per mille): mmlu_pro 60, gpqa 150, ifeval 40, svg_art 190, math 120, math_tools 120, humaneval 100, humaneval_tools 150, mbpp 70, plus 10 min per job for the load.

Verified (no GPU): `p1card-mock-test.sh`, 44 checks, all as expected. A fake `docker` first on PATH starts `mock-p1card-server.py` on a free port (37773 and others, never 18095) and records the server flags; the real run-step.sh, bin/run-model.sh and inspect tasks (mmlu_pro, gpqa, ifeval, math) run against it. Checked: `-c 65536`, `--reasoning on`, the card flags plus `--timeout`, every task request at temperature 1.0 / top_p 0.95 / presence 1.5 / max_tokens 32768 (also math, whose task sets 0.0 and 4096), no top_k or min_p sent, the .eval headers (temperature, max_tokens, top_p, request timeout 3600, sample limit 3600), the `--fit` runner copy (`--n-gpu-layers auto`, no `-ngl 99`, copy removed), slow limits (7800 / 10800), the Qwen3.8 and Gemma cards, the no-reasoning stop (rc 10, no task run), and refusals: no card row (2), smoke not passed (91), port 18095 (2), mock without the fake docker (2), a real run by hand without the evalq lock (93), mock mode for other steps (2). Real `state/` untouched; mock results removed after the test. Also `bash -n` on every changed script, `--dry` queues, and `make-confs.sh` into a scratch folder: all 40 existing confs byte-identical.
Not verified: a real model. The first real p1card is job 0511 (LFM3-1.7B, about 80 min). Check its `probe.json` (reasoning_chars > 0) and `card.txt` before trusting the later ones.

Changed files (old copies in `tmp/pre-p1card/`; every edit written as a new file and renamed over the old one): `bin/run-model.sh` (CTX_OVERRIDE, PROBE_REQUIRE_REASONING), `run-step.sh` (p1card step, mock guard), `queue-model.sh` (p1card, p1cardsplit, --est), `make-confs.sh` (kind column fit / fitslow / both; writes a conf only when it changes, by rename). New: `card-settings.tsv`, `mock-p1card-server.py`, `p1card-mock-test.sh`.

### Tranche 3 confs

| Conf | File | Kind |
|---|---|---|
| ladder-qwen36-35b-q8 | unsloth MTP repo Q8_0, 37.80 GB (downloaded 02:11Z, sha256 ok) | fit |
| ladder-qwen36-35b-q4 | unsloth MTP repo UD-Q4_K_XL, 22.85 GB | fit |
| ladder-flint-q4 / -q8 | unsloth UD-Q4_K_XL 25.05 / Q8_0 42.30 GB (same files as camp-flint-*-gpu1ram) | fit |
| ladder-qwen38-27b-q4 | unsloth v3.1 UD-Q4_K_XL, 17.66 GB | fitslow |
| ladder-qwen38-27b-iq3s | ISTA-DASLab GSQ-RCO IQ3_S-mtp, 12.12 GB (downloaded 02:03Z, sha256 ok) | fitslow (fits GPU1 at 32K; --fit only moves layers when the context needs it) |
| ladder-gemma4-31b-qatud-q4 | unsloth QAT UD-Q4_K_XL, 17.29 GB | fitslow |
| ladder-bolt74b-q4 | unsloth UD-Q4_K_XL, 50.22 GB (3 shards) | fitslow |
| ladder-bolt74b-24gb | NVIDIA 24GB QAD build, 22.02 GB | fit |
| ladder-flashnext-iq3xxs | ISTA IQ3_XXS, 75.84 GB, DEV=01 both cards | both. NOT queued; queue-model.sh refuses it (GPU1-only rule). Needs the owner's yes for GPU0 |

Reference quant per model (speed rules): Qwen3.6 Q8 (fits 16 GB + RAM, MoE, sane). Flint Q8 already measured (0303-0306). Qwen3.8-27B: Q8 (29 GB) and Q6 (25 GB) fit in memory but are dense with 11-15 GB in RAM, estimated 2-3 tok/s, so a greedy P1 would take 10-12 h and a thinking P1 two days: not sane. UD-Q4 is the reference and gets p1card; ISTA IQ3_S is the one-card alternative. Gemma 4 31B: QAT UD-Q4 only (as LADDER.md row 13). Bolt-74B: Q8/Q6 do not fit; UD-Q4 is the reference, the 24GB build second.

### Queued (all GPU1 through evalq, after the jobs already queued; nothing ahead of them was moved)

Estimates come from measured decode speeds where they exist (Qwen3.6 Q4 38 tok/s on GPU1 + RAM, job 0422ad; Flint Q4 44 / Q8 35, jobs 0302/0306; small picks from their timing runs) and otherwise from memory-bandwidth arithmetic (marked ~): Qwen3.6 Q8 ~30, Qwen3.8-27B Q4 ~7, IQ3_S ~11, Gemma 31B ~6, Bolt-74B Q4 ~8, 24GB ~15 tok/s. A thinking P1 is taken as about 450K generated tokens (Flint and Qwen3.8 xhigh 550K, Gemma 350K), from the greedy runs: Qwen3.5-9B's greedy P1 made about 95K tokens in 54 min.

| Jobs | Conf | Steps | Estimate |
|---|---|---|---|
| 0511 | ladder-lfm3-1.7b-q4 | p1card | 80 min |
| 0512 | ladder-gemma4-e4b-qat-q4 | p1card | 145 min |
| 0513 | ladder-qwen35-4b-q6 | p1card | 255 min (drop it if its 128K test 0492 fails) |
| 0514 | ladder-qwen35-9b-q4 | p1card | 310 min |
| 0515-0518 | ladder-qwen36-35b-q8 | smoke, p1, timing, ctx-131072 | about 2.3 h |
| 0519-0522 | ladder-qwen36-35b-q4 | smoke, p1, timing, ctx-131072 | about 2 h |
| 0523-0531 | ladder-qwen36-35b-q8 | p1card split (9 jobs) | 320 min + 9 loads, about 6.8 h |
| 0532-0534 | ladder-flint-q4 | smoke, timing (new script: first visible answer), ctx-131072 (P1 reused from 0301) | about 1 h |
| 0535-0537 | ladder-flint-q8 | smoke, timing, ctx-131072 (P1 reused from 0304) | about 1.1 h |
| 0538-0546 | ladder-flint-q8 | p1card split | 330 min + loads, about 7 h |
| 0547-0550 | ladder-qwen38-27b-q4 | smoke (80), p1 (280), timing, ctx-131072 | about 7 h |
| 0551-0554 | ladder-qwen38-27b-iq3s | smoke (50), p1 (175), timing, ctx-131072 | about 4.6 h |
| 0555-0563 | ladder-qwen38-27b-q4 | p1card split | 1560 min + loads, about 27.5 h |
| 0564-0567 | ladder-gemma4-31b-qatud-q4 | smoke (75), p1 (260), timing, ctx-131072 | about 6.7 h |
| 0568-0576 | ladder-gemma4-31b-qatud-q4 | p1card split | 1170 min + loads, about 21 h |
| 0577-0580 | ladder-bolt74b-q4 | smoke (70), p1 (245), timing, ctx-131072 | about 6.4 h |
| 0581-0584 | ladder-bolt74b-24gb | smoke, p1, timing, ctx-131072 | about 3.7 h |
| 0585-0593 | ladder-bolt74b-q4 | p1card split | 1130 min + loads, about 20.5 h |

Total: about 128 GPU hours (small p1cards 13 h, Qwen3.6 11 h, Flint 9 h, Qwen3.8-27B 39 h, Gemma 31B 28 h, Bolt-74B 31 h), plus the queue already ahead (0460-0510) and any waits for the 07:58-08:30Z backup window (a job only starts if its estimate ends before it). The ~ speeds are guesses until each model's timing job runs: re-estimate the 27B, 31B and Bolt p1card jobs from their timing results, and drop or reorder them if the run times are not sane.

Risks to watch:
- Bolt-74B UD-Q4 puts about 35 GB in system RAM. ctx-run.sh caps its container at free memory minus 12 GB (about 34 GB), so the 128K test may page from disk and time out; that would be a memory result, not a context result.
- Gemma 4 with `--reasoning on`: if the template does not insert `<|think|>`, the probe stops the run (rc 10). Then the card's thinking mode needs `--chat-template-kwargs '{"enable_thinking":true}'` in card-settings.tsv.
- Qwen3.8 thinking runs at the default effort (xhigh). If the 27B parts pass their budget, CARD-SETTINGS.md's fallback is a separate, labelled `reasoning_effort: medium` row.
- Disk after the two downloads: 152 GB free on /srv/noevia-models (floor 120). Both files are being copied to the N5 archive (`n5-archive.sh`, started 02:20Z).
