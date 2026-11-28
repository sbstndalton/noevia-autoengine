# CHANGELOG

## 2026-11-11 first build

Decisions
- Harness: Inspect (`inspect_ai` 0.3.289) + `inspect_evals` git main. It works here: uv-managed Python 3.12
  venv (system Python is 3.14; 3.12 chosen for wheel availability), OpenAI-compatible provider
  `openai-api/llamacpp/<model>` with `LLAMACPP_BASE_URL`. No reason found to fall back to lm-eval-harness.
- Thinking off with llama-server's generic `--reasoning off` (exists in build 11804) rather than
  `--chat-template-kwargs '{"enable_thinking":false}'`, because gemma-4 and flint templates have no
  `enable_thinking` variable. A probe request after start-up records whether a reasoning block came back
  (`probe.json`), and the report counts reasoning tokens per model.
- MATH-500 (HuggingFaceH4/MATH-500) instead of GSM8K for math: GSM8K is saturated for 9B+ models.
  Scored with inspect_evals' sympy exact-match (no grader model). The inspect_evals `math` task also
  calls a grader model (defaults to the model under test), so a custom task reuses only its scorer helpers.
- GPQA Diamond loads the public simple-evals CSV (not the gated HF repo). GAIA skipped (gated).
- Tool use measured three ways: BFCL (function-calling AST match, V1 + multi_turn_base), bare-vs-tools pairs
  on the same items (MATH-500 + python tool, HumanEval + python tool), and `minifix`: 10 synthetic
  bug-fix repos solved with bash+python tools, scored by hidden tests (each verified to fail on the
  original repo and pass with a reference fix: `tasks/minifix_ref/check.sh`).
- Sandbox: own image `eval-sandbox:1` and compose file (network_mode none, 2 CPU, 2 GB, pids 512, no
  host mounts, label `eval.owner=evalq` so cleanup removes only ours).

Fixes during build
- inspect_evals humaneval/mbpp default to 5 epochs with pass@k reducers; `--epochs 1` alone errors for
  mbpp ("pass_at_2 requires 2 epochs") -> added `--epochs-reducer mean`.
- minifix validation: root-owned `__pycache__` in a bind mount broke the reference check -> run the check
  container as the host uid with PYTHONDONTWRITEBYTECODE.
- evalq idle watchdog originally watched only the job log, which run-model.sh writes only between tasks
  -> it now also counts writes under results/runs (Inspect logs, inspect.out).
- evalq backup-window slack made configurable (`BW_SLACK`, default 5 min) so the guard can be self-tested.
- evalq self-test (isolated copy, fake window 2 min ahead): ok / exit-3 / timeout / idle-watchdog / container
  cleanup / backup-window kill + requeue all behaved; found and fixed: a job could start inside the kill
  window (07:58-08:00) and be killed every 35 s -> no start from BW_KILL on; rc 124 now labelled timeout.
- `systemctl --user stop evalq` took 150 s because bash defers SIGTERM while `flock -w 900` runs in the
  foreground -> flock and sleeps now run in the background + `wait` (stop takes ~3 s).
- Jobs left in running/ by a runner restart are put back in the queue at start-up.
- Subsets shrunk before the first full pass (mmlu_pro 70, gpqa 40, ifeval 60, math 40+40 tools,
  humaneval 60 + 30 tools, mbpp 40, bfcl 80, minifix 10, svg 8) to fit ~60-90 min per model.
- Full pass is gated on the smoke test (`bin/gate-smoke.sh`: every task logged successfully and at least
  one non-zero score), so a broken smoke fails the eval jobs fast while speed jobs still run.

## Not done yet
- Strata (Flash-Next engine) not integrated: the Strata agent drives the engine over stdin/stdout
  (bench/drive.py); its OpenAI server (`serve/server.py`, SYCL `server_intel.py`) has not been
  reviewed or run on ms02, and Qwen3.6 is not runnable on its SYCL path (strata/LOG.md). Phase 2.
