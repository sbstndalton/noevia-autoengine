# Design spec taken from looking at https://basalt.jgulfo.com/ in a real browser (2026-11-19)
Reference screenshots are in this folder: 1-hero.png, 2-placement-hex-grid.png, 3-dashboard-top.png, 4-dashboard-bottom.png. LOOK AT THEM with the Read tool before designing; copy the structure and feel, not the Basalt name, logo or text.

## Look
- Near-black page (rgb 14,17,20), off-white text (233,236,238), ONE warm orange accent (about #f08045) used only for the headline number, live chart lines, the moving token dot and "hot" things. Everything else slate greys. Cards: 1px subtle border, 12px radius, slightly lighter than the page.
- Small UPPERCASE monospaced labels with letter-spacing for section names; big tabular numbers for the key stats (decode tok/s is huge, orange, with a small grey "tok/s" unit). System font stack is fine (no external fonts, no external requests).

## A. Placement diagram (the hex grid, screenshot 2)
- One hexagon per cell on a staggered (honeycomb) grid: one ROW per layer, one COLUMN per expert (MoE) or a fixed number of columns (dense). Legend under it with colour squares.
- Colours = where that piece lives: brown = main GPU VRAM, slate-blue = peer GPU, very dark = system RAM. For us: GPU0 = brown, GPU1 = slate-blue, RAM = dark; a tensor-split dense layer is drawn as a hex split half/half (GPU0 | GPU1); KV cache shown as a separate thin strip of hexes with the same colour code.
- It is ANIMATED: an orange dot (the "token") steps down the rows one layer at a time (about 340 ms per row, loops), and the cells in the row it is on light up bright orange-ish for about 300 ms then fade back (MoE lights only the few experts used; dense lights the whole row). Use CSS transitions/WebAAPI on SVG polygons, no libraries. Add a play/pause and respect prefers-reduced-motion (static, no animation).
- Honesty rule: we do NOT have per-expert placement. Draw the cell colours IN PROPORTION to the measured bytes per device (weights GPU0 / GPU1 / RAM from placement.json), laid out layer by layer where the log gives per-layer info, and otherwise in plausible fill order, and print a clearly visible caption "proportions measured, cell positions illustrative". Never present invented per-expert data as measured.
- A dropdown picks the conf (placement.json), plus the live running model when something is running.

## B. Live dashboard (screenshots 3 and 4), refresh every 1 s from /api/live
Left column, stacked cards:
- "GPUs   Charts · Last 60 s": for each GPU: name, temperature, PCIe link (Gen5 x8 / Gen4 x4: read from sysfs current_link_speed / current_link_width), VRAM "used / total GiB" with a thin bar, then "Load  Min · Avg   NN%" with a 60 s area sparkline, then "Power  Avg   NN / MAX W" with a 60 s sparkline. Production's share of GPU0 is shown as a grey segment in the VRAM bar.
- "System": CPU %, RAM "used / total GiB" bar, disk read MB/s.
- "Experts · last request": ONE stacked bar split VRAM / Peer / CPU with percentages under it. We do not measure this yet: draw it, label it "not measured yet" and leave it greyed out until the engine logs it.
Right column:
- "Speed   Last 60 s": a huge orange decode number (tok/s) on the left, a 60 s line chart (one orange line per slot plus a total when several run), footer "Single slot · Best N tok/s". Next to it a "Prefill · Last request" big number, a spiky 60 s chart, "Last prompt: N tok in S s" and "Prefix cache hit N%".
- Tabs Context | Requests | Queue(N): Context = big "17.9K / 262K · 7%" with a progress bar and 0 / half / max ticks; "Tokens per request  Last 12 requests" bar chart (grey bar = prompt tokens, orange cap = output tokens, dotted midline, y-axis labels). Requests/Slots tab = table per slot: tok/s, 60 s sparkline, output tok, context, MTP accept %, TTFT.
- "Logs   N lines": monospace, timestamp column on the left, the last 8 llama-server lines, wrapping. Pull real lines from the research server container logs (docker logs --tail, read-only) and from evalq.log. Basalt logs show a per-request line like "done pp=9820/0c 1.2s tg=903 176.2t/s acc=77% dl=5.4 end=stop hit=95.8% pcie=8.7%": show what we have (tg tok/s, accepted/drafted); "hit" and "pcie" are not in our logs, so leave them out.
- Header: engine/model name (small mono) on the left, a status pill on the right ("Generating" in orange / "Idle" in grey) and the address.
- Mobile: columns stack, no horizontal page scroll.

## C. Optional polish
- A quiet hero strip: an isometric field of hexagonal columns in dark greys with 2-3 orange "hot" columns (screenshot 1). Do this LAST and only if time remains; keep it a static SVG.
