# Engine view (2026-11-19)

Basalt-style page for our own engine: where a model sits on 2x Arc Pro B50 + system RAM, and how fast it runs.
Design spec and reference screenshots: `reference/`. Ideas copied from Basalt, no code.

## Open it from the Mac
    ssh -L 18771:127.0.0.1:18771 ms02
then http://127.0.0.1:18771 . Server: `./start.sh` (user process, nohup, no sudo, binds 127.0.0.1:18771 only, read-only; stop with `kill $(cat engine_view.pid)`).
`build_placement.py` regenerates `placement.json` (start.sh runs it).

## Panels
- **Placement**: animated hex grid. The orange dot steps down one row per 340 ms; the row lights up (MoE: a few cells). Pick a conf in the dropdown; the running research server's conf is followed automatically. Pause button; static under prefers-reduced-motion.
- **GPUs**: temp, PCIe link, VRAM, load and power with 60 s sparklines. **System**: CPU, RAM, disk read. **Experts**: drawn, greyed out, "not measured yet".
- **Speed**: decode tok/s (orange when generating, grey = last measured when idle), prefill, best seen, draft accepted/drafted. **Context / Slots / Queue** tabs, tokens-per-request chart, **Logs** (last 8 `docker logs` lines of the `eval-srv*` container; evalq.log when none runs).
- **Finished jobs**: from `evals/logs/evalq.log`.
- Dark by default, light via prefers-color-scheme. Server keeps ~5 min of history (`/api/history`) so a reload keeps charts.

## Measured vs n/a vs illustrative
- Measured: GPU power (xe hwmon energy counter delta), temperature (hwmon), PCIe link (sysfs, shown as the kernel reports it; it reads Gen1 x1 while busy here, probably the card's link as seen by the OS, not verified), load % (proxy: 1 - RC6 idle residency delta), RAM/CPU/disk from /proc, llama-server /metrics and /slots (research `eval-srv*` containers only; noevia-* and cowork-* are never queried).
- GPU0 VRAM used: derived from the ladder guard log heartbeat (a few minutes old at worst) - production = GPU total - GPU0 free before the job; research = heartbeat. GPU1 VRAM used: **n/a** (xe exposes no unprivileged counter; xpu-smi is not installed).
- Per-request token bars: derived from deltas of the cumulative metrics counters over a busy period (only requests seen since the server started).
- "Context" shows the peak sequence length seen (`n_tokens_max`), not the current fill.
- n/a: expert routing, prefix-cache hit, per-slot tok/s, TTFT.
- Placement: only 2 confs (flint gpu1ram) have real parsed `buffer size` lines. Every other conf is **estimated** (GGUF file size split by the requested ratio, even split if none) or has no data; the page says which. Cell colours follow those proportions; cell POSITIONS are illustrative (no per-expert data exists). KV strip only for confs with parsed KV.

## Screenshots
Headless chromium (playwright cache, libs borrowed read-only from `handoff/livetest-*/pw/libs` via LD_LIBRARY_PATH): `screenshot.png` (light, default headless), `screenshot-dark.png` (dark, with live data). The headless virtual clock makes rate numbers (decode tok/s now) read low/grey; in a real browser they update live. Not done: hero strip is a simplified flat hex field, not the isometric columns of the reference.
