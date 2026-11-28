# MTP depth tuning: ladder-qwen36-35b-q4-2gpu

**Verdict: ladder-qwen36-35b-q4-2gpu: no drafting (best was depth 2 at +7.9%: 6 of 6 texts differ); at temperature 0.7 the best is depth 2 probabilistic at +8.1%**

Run: `2026-11-18T15:37:52Z img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/ladder-qwen36-mtp/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf head=builtin dev=both ctx=32768 denv=[] reasoning=off ngl=[--n-gpu-layers auto] extra=[-b 2048 --fit on --threads 8 --threads-batch 16 -ctk f16 -ctv f16] depths=[1 2 3 4] modes=[greedy probabilistic] temp2=[0.7] sizes=1024,4096 runs=3 max_tokens=384 mock=0`

## Temperature 0 (this decides)

Decode tokens/s is the median of the runs, from the server's own timing. Gain is against no drafting. Acceptance is accepted draft tokens / drafted tokens. Same text = generated text identical to no drafting for the same prompt.

| arm | draft depth | decode t/s at 1020 prompt tokens | decode t/s at 4116 prompt tokens | mean gain | acceptance | accepted per position | tokens per verify step | same text | failed requests | status |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 41.5 | 40.4 | reference | n/a | n/a | n/a | reference | 0 | ok |
| base2 | 0 | 41.5 | 40.4 | -0.1% (drift) | n/a | n/a | n/a | 6/6 | 0 | ok |
| g1 | 1 | 41.7 | 41.8 | +1.9% | 81.1% | 81.1% | 1.81 | 0/6 | 0 | ok |
| g2 | 2 | 44.3 | 44.1 | +7.9% | 68.5% | 81.3%, 55.6% | 2.37 | 0/6 | 0 | ok |
| g3 | 3 | 43.5 | 42.6 | +5.1% | 57.1% | 78.9%, 54.2%, 37.6% | 2.71 | 0/6 | 0 | ok |
| g4 | 4 | 39.9 | 40.9 | -1.4% | 48.0% | 77.2%, 53.7%, 36.9%, 23.5% | 2.91 | 0/6 | 0 | ok |

- Text mismatch, arm g1, prompt 1024/1: first difference at character 366 of 2050. No drafting: `'arse` module for command-line parsing.\n\nThe first section be'`. With drafting: `'arse` module for command-line interface parsing.\n\nThe first '`.
- Text mismatch, arm g1, prompt 1024/2: first difference at character 116 of 2110. No drafting: `'l documentation, specifically focusing on Python programming'`. With drafting: `'l documentation, specifically blending elements of Python pr'`.
- Text mismatch, arm g1, prompt 1024/3: first difference at character 52 of 2108. No drafting: `'a composite of three distinct and unrelated technical docume'`. With drafting: `'a composite of three distinct technical documents, each addr'`.
- Text mismatch, arm g1, prompt 4096/1: first difference at character 200 of 2021. No drafting: `' implementations, and network service definitions. To provid'`. With drafting: `' implementations, and network protocol definitions. To provi'`.
- Text mismatch, arm g1, prompt 4096/2: first difference at character 300 of 2007. No drafting: `'y appear, noting the distinct shifts in subject matter.\n\nThe'`. With drafting: `'y appear, noting the distinct topics covered in each segment'`.
- Text mismatch, arm g1, prompt 4096/3: first difference at character 1477 of 2090. No drafting: `'ich show that small integers (such as 7) often evaluate to t'`. With drafting: `'ich show that small integers (like 7) often evaluate to the '`.
- Text mismatch, arm g2, prompt 1024/1: first difference at character 366 of 2050. No drafting: `'arse` module for command-line parsing.\n\nThe first section be'`. With drafting: `'arse` module for command-line interface parsing.\n\nThe first '`.
- Text mismatch, arm g2, prompt 1024/2: first difference at character 116 of 2110. No drafting: `'l documentation, specifically focusing on Python programming'`. With drafting: `'l documentation, specifically blending elements of Python pr'`.
- Text mismatch, arm g2, prompt 1024/3: first difference at character 52 of 2108. No drafting: `'a composite of three distinct and unrelated technical docume'`. With drafting: `'a composite of three distinct technical documents, each addr'`.
- Text mismatch, arm g2, prompt 4096/1: first difference at character 360 of 2021. No drafting: `'sjointed nature of the source text.\n\nThe material begins wit'`. With drafting: `'sjointed nature of the source material which seems to be a c'`.
- Text mismatch, arm g2, prompt 4096/2: first difference at character 331 of 2007. No drafting: `'hifts in subject matter.\n\nThe first segment addresses Python'`. With drafting: `'hifts in subject matter.\n\nThe document begins with an explan'`.
- Text mismatch, arm g2, prompt 4096/3: first difference at character 1477 of 2090. No drafting: `'ich show that small integers (such as 7) often evaluate to t'`. With drafting: `'ich show that small integers (like 7) often evaluate to the '`.
- Text mismatch, arm g3, prompt 1024/1: first difference at character 366 of 2050. No drafting: `'arse` module for command-line parsing.\n\nThe first section be'`. With drafting: `'arse` module for command-line interface parsing.\n\nThe first '`.
- Text mismatch, arm g3, prompt 1024/2: first difference at character 116 of 2110. No drafting: `'l documentation, specifically focusing on Python programming'`. With drafting: `'l documentation, specifically blending elements of Python pr'`.
- Text mismatch, arm g3, prompt 1024/3: first difference at character 52 of 2108. No drafting: `'a composite of three distinct and unrelated technical docume'`. With drafting: `'a composite of three distinct technical documents, each addr'`.
- Text mismatch, arm g3, prompt 4096/1: first difference at character 360 of 2021. No drafting: `'sjointed nature of the source text.\n\nThe material begins wit'`. With drafting: `'sjointed nature of the source material which seems to be a c'`.
- Text mismatch, arm g3, prompt 4096/2: first difference at character 331 of 2007. No drafting: `'hifts in subject matter.\n\nThe first segment addresses Python'`. With drafting: `'hifts in subject matter.\n\nThe document begins with an explan'`.
- Text mismatch, arm g3, prompt 4096/3: first difference at character 1477 of 2090. No drafting: `'ich show that small integers (such as 7) often evaluate to t'`. With drafting: `'ich show that small integers (like 7) often evaluate to the '`.
- Text mismatch, arm g4, prompt 1024/1: first difference at character 366 of 2050. No drafting: `'arse` module for command-line parsing.\n\nThe first section be'`. With drafting: `'arse` module for command-line interface parsing.\n\nThe first '`.
- Text mismatch, arm g4, prompt 1024/2: first difference at character 322 of 2110. No drafting: `'e` module, the formal grammar of Python assignment statement'`. With drafting: `'e` module, the formal grammar rules for object assignment in'`.
- Text mismatch, arm g4, prompt 1024/3: first difference at character 52 of 2108. No drafting: `'a composite of three distinct and unrelated technical docume'`. With drafting: `'a composite of three distinct technical documents, each addr'`.
- Text mismatch, arm g4, prompt 4096/1: first difference at character 459 of 2021. No drafting: `'stants likely associated with the `argparse` module, which i'`. With drafting: `'stants likely associated with an argument parsing library, s'`.
- Text mismatch, arm g4, prompt 4096/2: first difference at character 300 of 2007. No drafting: `'y appear, noting the distinct shifts in subject matter.\n\nThe'`. With drafting: `'y appear, noting the distinct topics covered in each segment'`.
- Text mismatch, arm g4, prompt 4096/3: first difference at character 1477 of 2090. No drafting: `'ich show that small integers (such as 7) often evaluate to t'`. With drafting: `'ich show that small integers (like 7) often evaluate to the '`.

## Temperature 0.7 (information, not part of the rule)

Greedy draft: the head proposes its top token; it is kept only if the target samples the same token. Probabilistic draft: the head samples a token; the target keeps it with probability min(1, p/q) and resamples from the remainder otherwise. Both give the target's own distribution. Texts are not compared here: sampled text differs by design.

| arm | draft depth | draft sampling | decode t/s at about 1024 | decode t/s at about 4096 | mean gain | acceptance | accepted per position | failed requests |
|---|---|---|---|---|---|---|---|---|
| base | 0 | none | 41.2 | 40.4 | reference | n/a | n/a | 0 |
| base2 | 0 | none | 41.2 | 40.3 | reference | n/a | n/a | 0 |
| g1 | 1 | greedy | 41.8 | 40.5 | +0.8% | 77.4% | 77.4% | 0 |
| g2 | 2 | greedy | 44.6 | 42.2 | +6.3% | 65.8% | 76.5%, 54.8% | 0 |
| g3 | 3 | greedy | 42.7 | 40.8 | +2.3% | 55.6% | 76.9%, 54.7%, 34.5% | 0 |
| g4 | 4 | greedy | 39.9 | 38.6 | -3.8% | 45.3% | 74.5%, 51.0%, 32.9%, 21.7% | 0 |
| p1 | 1 | probabilistic | 42.2 | 41.2 | +2.2% | 81.5% | 81.5% | 0 |
| p2 | 2 | probabilistic | 43.2 | 45.0 | +8.1% | 69.5% | 81.0%, 58.0% | 0 |
| p3 | 3 | probabilistic | 43.2 | 42.6 | +5.2% | 55.6% | 78.1%, 52.2%, 36.1% | 0 |
| p4 | 4 | probabilistic | 41.3 | 39.8 | -0.6% | 49.6% | 79.4%, 55.9%, 37.4%, 25.2% | 0 |

## How to read this

- A depth wins only if it is more than 3% faster than no drafting at temperature 0, is not slower at any prompt size, and every text is identical to the no-drafting text. Otherwise: no drafting.
- base2 is the same no-drafting run again at the end. If its text differs from base, the text check is not valid. If two baselines ran, the faster one is the bar.
- One kind of task only (a long prose report on mixed text). Acceptance changes with the task: code and copied text accept more, free prose less.
- A text mismatch does not have to mean wrong output. The verify pass scores several tokens in one batch; tiny rounding differences can flip a near tie. The rule still rejects the depth.
