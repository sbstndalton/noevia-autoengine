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

After the quant choice: a context ladder per chosen model (32K, 64K, 128K, native), per `CONTEXT-GOAL.md`. No script for it yet in this folder.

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
