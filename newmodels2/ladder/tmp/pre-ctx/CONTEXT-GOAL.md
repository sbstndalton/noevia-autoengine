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

Runs: after a model's Q8 and lower-quant quality runs, queue a context ladder for the chosen quant: 32K, 64K, 128K, then native max. Each rung is a filled-prompt needle test, not just a server start.

# Quant sources (owner, 2026-11-17, second addition)

- Permission: test different quant styles, and quants published by other reputable AI labs, not only the ones on disk. Named examples: ISTA-DASLab (GSQ-RCO), Unsloth (UD dynamic quants), NVIDIA. Others are fine if the publisher is a reputable lab.
- Not allowed by this: anonymous or unknown uploaders. Check the publisher and that the GGUF metadata matches the base model before downloading.
- Deliverable: a full list, QUANT-SOURCES.md in this folder. One section per model in LADDER.md: every published quant from each reputable source, with repo, file, size, quant style, whether it is on disk, whether this engine build can load that tensor type, and whether it can reach 128K on this machine by the fit maths. Mark which ones the ladder will test and why the rest are skipped.
- Disk: keep at least 120 GB free on /srv/noevia-models. Delete nothing without the owner's yes.

# Logging (owner, 2026-11-17, third addition)

Every finished run adds a row to MODEL-SCORECARD.md in this folder (linked at ~/noevia-work/MODEL-SCORECARD.md): quality, decode speed, first-token times, largest context proven, job IDs. Update "Current picks" whenever a decision changes. Do this in the same step as reading a result, not later.

# Model archive on the N5 (owner, 2026-11-17, fourth addition)

Every downloaded model file is copied to the N5 (DaServer) at /mnt/nvme_pool/ai-models/ms02-archive/hf-downloads/ so it never has to be downloaded again. Run ./n5-archive.sh after each batch of downloads (copy only, safe to re-run). Before any model is removed from MS02: check it is in the archive with the same size, and get the owner's yes. Restore with rsync from the archive.
