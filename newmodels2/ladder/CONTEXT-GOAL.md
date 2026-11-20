# Context goal (owner, 2026-11-17)

Added after the ladder started. Applies to every model in LADDER.md.

- Floor: at least 128K context for every model.
- Better: each model's native maximum context (from its GGUF metadata and model card).
- Long-term ideal: about 500K, only where the model supports it natively. No YaRN or other context extension.
- Pace: do not burn usage or GPU time fast. Context rungs are long runs; do one model at a time and stop a ladder at the first rung that fails.

How it changes the quant decision:
- A quant is judged at the context it must serve, not only at 32K. If Q8 cannot hold 128K on this machine but a lower quant can with quality within noise, that counts in favour of the lower quant.
- Keep KV at f16 first. Move KV to RAM or the other card before quantising it (owner rule, 2026-11-11). Quantised KV needs its own quality check.
- Per model, record: native max context, largest context that loads, largest context that passes a filled needle test, and speed at that size.

Runs: the ladder step `ctx` (built 2026-11-17: `ctx-run.sh`, `ctx-test.py`, `ctx-plan.py`). Queue it with `./queue-model.sh <conf> --steps ctx`. It makes one evalq job per size, GPU1 only: 65536, 131072, then the native maximum if that is larger. 32K is covered by the smoke, P1 and timing runs (`--steps ctx-32768` adds a 32K needle test when wanted).
- The native maximum is read from the GGUF header. A size above it is refused. No extension flag is ever passed, and a conf that carries one is refused.
- Each size is a filled-prompt needle test, not just a server start: a prompt of about 90% of the context from real mixed text (documentation, code, legal text, a table) with 10 unique facts at even depths, one question, temperature 0, cold. Pass = the model loaded AND gave at least 9 of the 10. Any other end is a failed job with the reason in a state file (did not load, out of memory, needles missed, timed out, cut off).
- KV stays f16 on the GPU. If that load runs out of GPU memory, the run retries once with the KV cache in system RAM (`--no-kv-offload`) and records it. The KV type is never changed by the step.
- A size is skipped once a smaller size failed (`--force` runs it anyway, to learn whether it loads). A single run is cut down if its time estimate passes 90 minutes.
- It does not wait for the quant decision any more: it was first run on the six finished Q8 references and on production's QAT Q4 file, ahead of the Q4 quality runs, because until then nothing had been tested above 32K. Run it again on the chosen quant when that differs from Q8.
- Results: `results/ctx/<conf>/<size>/summary.md`; the table is the "Context" section of MODEL-SCORECARD.md.

# Quant sources (owner, 2026-11-17, second addition)

- Permission: test different quant styles, and quants published by other reputable AI labs, not only the ones on disk. Named examples: ISTA-DASLab (GSQ-RCO), Unsloth (UD dynamic quants), NVIDIA. Others are fine if the publisher is a reputable lab.
- Not allowed by this: anonymous or unknown uploaders. Check the publisher and that the GGUF metadata matches the base model before downloading.
- Deliverable: a full list, QUANT-SOURCES.md in this folder. One section per model in LADDER.md: every published quant from each reputable source, with repo, file, size, quant style, whether it is on disk, whether this engine build can load that tensor type, and whether it can reach 128K on this machine by the fit maths. Mark which ones the ladder will test and why the rest are skipped.
- Disk: keep at least 120 GB free on /srv/noevia-models. Delete nothing without the owner's yes.

# Logging (owner, 2026-11-17, third addition)

Every finished run adds a row to MODEL-SCORECARD.md in this folder (linked at ~/noevia-work/MODEL-SCORECARD.md): quality, decode speed, first-token times, largest context proven, job IDs. Update "Current picks" whenever a decision changes. Do this in the same step as reading a result, not later.

# Model archive on the N5 (owner, 2026-11-17, fourth addition)

Every downloaded model file is copied to the N5 (DaServer) at /mnt/nvme_pool/ai-models/ms02-archive/hf-downloads/ so it never has to be downloaded again. Run ./n5-archive.sh after each batch of downloads (copy only, safe to re-run). Before any model is removed from MS02: check it is in the archive with the same size, and get the owner's yes. Restore with rsync from the archive.
