# MTP depth tuning: ladder-qwen36-35b-q4-2gpu

**Verdict: ladder-qwen36-35b-q4-2gpu: no drafting (best was depth 3 at +8.6%: 6 of 6 texts differ); at temperature 0.7 the best is depth 3 probabilistic at +7.8%**

Run: `2026-11-18T13:17:06Z img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/ladder-qwen36-mtp/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf head=builtin dev=both ctx=32768 denv=[] reasoning=off ngl=[--n-gpu-layers auto] extra=[-b 2048 --fit on --threads 8 --threads-batch 16 -ctk f16 -ctv f16] depths=[1 2 3 4] modes=[greedy probabilistic] temp2=[0.7] sizes=1024,4096 runs=3 max_tokens=384 mock=0`

## Temperature 0 (this decides)

Decode tokens/s is the median of the runs, from the server's own timing. Gain is against no drafting. Acceptance is accepted draft tokens / drafted tokens. Same text = generated text identical to no drafting for the same prompt.

| arm | draft depth | decode t/s at 1020 prompt tokens | decode t/s at 4116 prompt tokens | mean gain | acceptance | accepted per position | tokens per verify step | same text | failed requests | status |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 42.5 | 41.3 | reference | n/a | n/a | n/a | reference | 0 | ok |
| base2 | 0 | 42.1 | 41.1 | -0.7% (drift) | n/a | n/a | n/a | 6/6 | 0 | ok |
| g1 | 1 | n/a | n/a | -0.7% (drift) | n/a | n/a | n/a | not compared | 1 | request_errors |
| g2 | 2 | 46.3 | 44.5 | +8.4% | 69.0% | 80.8%, 56.8% | 2.38 | 0/6 | 0 | ok |
| g3 | 3 | 45.3 | 45.6 | +8.6% | 58.6% | 80.5%, 55.6%, 38.9% | 2.75 | 0/6 | 0 | ok |
| g4 | 4 | 39.9 | 43.4 | -0.6% | 48.9% | 78.3%, 56.4%, 36.5%, 24.0% | 2.95 | 0/6 | 0 | ok |

- Text mismatch, arm g2, prompt 1024/1: first difference at character 366 of 2066. No drafting: `'arse` module for command-line parsing.\n\nThe first section be'`. With drafting: `'arse` module for command-line interface parsing.\n\nThe first '`.
- Text mismatch, arm g2, prompt 1024/2: first difference at character 322 of 2127. No drafting: `'e` module, the formal grammar of Python assignment statement'`. With drafting: `'e` module, the formal grammar rules for object assignment in'`.
- Text mismatch, arm g2, prompt 1024/3: first difference at character 132 of 2206. No drafting: `'ects of software development, ranging from legal licensing t'`. With drafting: `'ects of software development, legal licensing, and programmi'`.
- Text mismatch, arm g2, prompt 4096/1: first difference at character 360 of 2134. No drafting: `'sjointed nature of the source content.\n\nThe text begins with'`. With drafting: `'sjointed nature of the source material which seems to be a c'`.
- Text mismatch, arm g2, prompt 4096/2: first difference at character 655 of 1995. No drafting: `'es concrete examples, such as searching for a pattern in dat'`. With drafting: `'es concrete examples, such as matching a pattern in data or '`.
- Text mismatch, arm g2, prompt 4096/3: first difference at character 1477 of 2090. No drafting: `'ich show that small integers (such as 7) often evaluate to t'`. With drafting: `'ich show that small integers (like 7) often evaluate to the '`.
- Text mismatch, arm g3, prompt 1024/1: first difference at character 366 of 2066. No drafting: `'arse` module for command-line parsing.\n\nThe first section be'`. With drafting: `'arse` module for command-line interface parsing.\n\nThe first '`.
- Text mismatch, arm g3, prompt 1024/2: first difference at character 322 of 2127. No drafting: `'e` module, the formal grammar of Python assignment statement'`. With drafting: `'e` module, the formal grammar rules for object assignment in'`.
- Text mismatch, arm g3, prompt 1024/3: first difference at character 132 of 2206. No drafting: `'ects of software development, ranging from legal licensing t'`. With drafting: `'ects of software development, legal licensing, and programmi'`.
- Text mismatch, arm g3, prompt 4096/1: first difference at character 360 of 2134. No drafting: `'sjointed nature of the source content.\n\nThe text begins with'`. With drafting: `'sjointed nature of the source material which seems to be a c'`.
- Text mismatch, arm g3, prompt 4096/2: first difference at character 655 of 1995. No drafting: `'es concrete examples, such as searching for a pattern in dat'`. With drafting: `'es concrete examples, such as matching a pattern in data or '`.
- Text mismatch, arm g3, prompt 4096/3: first difference at character 1477 of 2090. No drafting: `'ich show that small integers (such as 7) often evaluate to t'`. With drafting: `'ich show that small integers (like 7) often evaluate to the '`.
- Text mismatch, arm g4, prompt 1024/1: first difference at character 366 of 2066. No drafting: `'arse` module for command-line parsing.\n\nThe first section be'`. With drafting: `'arse` module for command-line interface parsing.\n\nThe first '`.
- Text mismatch, arm g4, prompt 1024/2: first difference at character 322 of 2127. No drafting: `'e` module, the formal grammar of Python assignment statement'`. With drafting: `'e` module, the formal grammar rules for object assignment in'`.
- Text mismatch, arm g4, prompt 1024/3: first difference at character 132 of 2206. No drafting: `'ects of software development, ranging from legal licensing t'`. With drafting: `'ects of software development, legal licensing, and programmi'`.
- Text mismatch, arm g4, prompt 4096/1: first difference at character 360 of 2134. No drafting: `'sjointed nature of the source content.\n\nThe text begins with'`. With drafting: `'sjointed nature of the source text which jumps between diffe'`.
- Text mismatch, arm g4, prompt 4096/2: first difference at character 1625 of 1995. No drafting: `'y use `await`. A significant change in Python 3.7 is noted, '`. With drafting: `'y use `await`. A significant constraint noted is that `yield'`.
- Text mismatch, arm g4, prompt 4096/3: first difference at character 63 of 2090. No drafting: `'d compilation of documentation excerpts, primarily focusing '`. With drafting: `'d compilation of documentation, legal licenses, and code sni'`.

## Temperature 0.7 (information, not part of the rule)

Greedy draft: the head proposes its top token; it is kept only if the target samples the same token. Probabilistic draft: the head samples a token; the target keeps it with probability min(1, p/q) and resamples from the remainder otherwise. Both give the target's own distribution. Texts are not compared here: sampled text differs by design.

| arm | draft depth | draft sampling | decode t/s at about 1024 | decode t/s at about 4096 | mean gain | acceptance | accepted per position | failed requests |
|---|---|---|---|---|---|---|---|---|
| base | 0 | none | 41.9 | 41.2 | reference | n/a | n/a | 0 |
| base2 | 0 | none | 41.8 | 40.9 | reference | n/a | n/a | 0 |
| g2 | 2 | greedy | 43.4 | 42.3 | +3.1% | 65.4% | 76.6%, 54.1% | 0 |
| g3 | 3 | greedy | 42.3 | 41.6 | +0.9% | 54.9% | 76.4%, 53.5%, 34.2% | 0 |
| g4 | 4 | greedy | 42.0 | 40.5 | -0.7% | 47.4% | 77.0%, 53.2%, 35.4%, 23.0% | 0 |
| p1 | 1 | probabilistic | 42.9 | 41.6 | +1.6% | 78.9% | 78.9% | 0 |
| p2 | 2 | probabilistic | 44.1 | 42.7 | +4.4% | 66.5% | 79.2%, 53.7% | 0 |
| p3 | 3 | probabilistic | 45.8 | 43.9 | +7.8% | 59.0% | 82.0%, 56.2%, 38.3% | 0 |
| p4 | 4 | probabilistic | 41.7 | 41.9 | +0.5% | 48.1% | 80.3%, 53.1%, 35.9%, 21.9% | 0 |

## How to read this

- A depth wins only if it is more than 3% faster than no drafting at temperature 0, is not slower at any prompt size, and every text is identical to the no-drafting text. Otherwise: no drafting.
- base2 is the same no-drafting run again at the end. If its text differs from base, the text check is not valid. If two baselines ran, the faster one is the bar.
- One kind of task only (a long prose report on mixed text). Acceptance changes with the task: code and copied text accept more, free prose less.
- A text mismatch does not have to mean wrong output. The verify pass scores several tokens in one batch; tiny rounding differences can flip a near tie. The rule still rejects the depth.
- Arms that did not run cleanly, so they cannot win: g1 (request_errors). See arms/<arm>/server.log.
