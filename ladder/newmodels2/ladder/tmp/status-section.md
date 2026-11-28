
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
