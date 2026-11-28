# MTP depth tuning: ladder-qwen35-4b-mtp-q6

**Verdict: ladder-qwen35-4b-mtp-q6: no drafting (best was depth 3 at +61.4%: 6 of 6 texts differ); at temperature 0.7 the best is depth 3 probabilistic at +63.5%**

Run: `2026-11-18T05:18:56Z img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/ladder-qwen35-4b-mtp/Qwen3.5-4B-UD-Q6_K_XL.gguf head=builtin dev=1 ctx=32768 denv=[] reasoning=off ngl=[-ngl 99] extra=[-b 2048 -ctk f16 -ctv f16] depths=[1 2 3 4] modes=[greedy probabilistic] temp2=[0.7] sizes=1024,4096 runs=3 max_tokens=384 mock=0`

## Temperature 0 (this decides)

Decode tokens/s is the median of the runs, from the server's own timing. Gain is against no drafting. Acceptance is accepted draft tokens / drafted tokens. Same text = generated text identical to no drafting for the same prompt.

| arm | draft depth | decode t/s at 1020 prompt tokens | decode t/s at 4116 prompt tokens | mean gain | acceptance | accepted per position | tokens per verify step | same text | failed requests | status |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 37.3 | 36.2 | reference | n/a | n/a | n/a | reference | 0 | ok |
| base2 | 0 | 36.8 | 35.9 | -1.2% (drift) | n/a | n/a | n/a | 6/6 | 0 | ok |
| g1 | 1 | 53.9 | 52.0 | +44.0% | 77.8% | 77.8% | 1.78 | 0/6 | 0 | ok |
| g2 | 2 | 58.8 | 56.9 | +57.4% | 63.3% | 76.0%, 50.5% | 2.27 | 0/6 | 0 | ok |
| g3 | 3 | 61.2 | 57.5 | +61.4% | 53.3% | 76.4%, 50.1%, 33.3% | 2.60 | 0/6 | 0 | ok |
| g4 | 4 | 57.3 | 56.2 | +54.4% | 44.8% | 75.3%, 50.2%, 32.6%, 20.7% | 2.79 | 0/6 | 0 | ok |

- Text mismatch, arm g1, prompt 1024/1: first difference at character 14 of 2095. No drafting: `'\x00The provided material serves as a technical'`. With drafting: `'\x00The provided text serves as a technical doc'`.
- Text mismatch, arm g1, prompt 1024/2: first difference at character 375 of 2136. No drafting: `'and how intellectual property rights are structured within o'`. With drafting: `'and how intellectual property is governed in open-source env'`.
- Text mismatch, arm g1, prompt 1024/3: first difference at character 318 of 2207. No drafting: `'`argparse` library in Python. To create a coherent report, o'`. With drafting: `'`argparse` library in Python. Although the text is disjointe'`.
- Text mismatch, arm g1, prompt 4096/1: first difference at character 160 of 1955. No drafting: `'cusing on syntax definitions, network service port assignmen'`. With drafting: `'cusing on syntax definitions, utility classes, network servi'`.
- Text mismatch, arm g1, prompt 4096/2: first difference at character 207 of 2181. No drafting: `' programming constructs, and identifier management. The text'`. With drafting: `' programming constructs, and internal identifier handling me'`.
- Text mismatch, arm g1, prompt 4096/3: first difference at character 53 of 2169. No drafting: `'is a fragmented collection of excerpts from Python documenta'`. With drafting: `'is a fragmented collection of documentation excerpts, primar'`.
- Text mismatch, arm g2, prompt 1024/1: first difference at character 14 of 2095. No drafting: `'\x00The provided material serves as a technical'`. With drafting: `'\x00The provided text serves as a technical doc'`.
- Text mismatch, arm g2, prompt 1024/2: first difference at character 375 of 2136. No drafting: `'and how intellectual property rights are structured within o'`. With drafting: `'and how intellectual property is governed in open-source env'`.
- Text mismatch, arm g2, prompt 1024/3: first difference at character 318 of 2207. No drafting: `'`argparse` library in Python. To create a coherent report, o'`. With drafting: `'`argparse` library in Python. Although the text is disjointe'`.
- Text mismatch, arm g2, prompt 4096/1: first difference at character 160 of 1955. No drafting: `'cusing on syntax definitions, network service port assignmen'`. With drafting: `'cusing on syntax definitions, utility classes, network servi'`.
- Text mismatch, arm g2, prompt 4096/2: first difference at character 207 of 2181. No drafting: `' programming constructs, and identifier management. The text'`. With drafting: `' programming constructs, and internal identifier handling me'`.
- Text mismatch, arm g2, prompt 4096/3: first difference at character 53 of 2169. No drafting: `'is a fragmented collection of excerpts from Python documenta'`. With drafting: `'is a fragmented collection of documentation excerpts, primar'`.
- Text mismatch, arm g3, prompt 1024/1: first difference at character 14 of 2095. No drafting: `'\x00The provided material serves as a technical'`. With drafting: `'\x00The provided text serves as a technical doc'`.
- Text mismatch, arm g3, prompt 1024/2: first difference at character 375 of 2136. No drafting: `'and how intellectual property rights are structured within o'`. With drafting: `'and how intellectual property is governed in open-source env'`.
- Text mismatch, arm g3, prompt 1024/3: first difference at character 318 of 2207. No drafting: `'`argparse` library in Python. To create a coherent report, o'`. With drafting: `'`argparse` library in Python. Although the text is disjointe'`.
- Text mismatch, arm g3, prompt 4096/1: first difference at character 160 of 1955. No drafting: `'cusing on syntax definitions, network service port assignmen'`. With drafting: `'cusing on syntax definitions, utility classes, network servi'`.
- Text mismatch, arm g3, prompt 4096/2: first difference at character 207 of 2181. No drafting: `' programming constructs, and identifier management. The text'`. With drafting: `' programming constructs, and internal identifier handling me'`.
- Text mismatch, arm g3, prompt 4096/3: first difference at character 53 of 2169. No drafting: `'is a fragmented collection of excerpts from Python documenta'`. With drafting: `'is a fragmented collection of documentation excerpts, primar'`.
- Text mismatch, arm g4, prompt 1024/1: first difference at character 14 of 2095. No drafting: `'\x00The provided material serves as a technical'`. With drafting: `'\x00The provided text serves as a technical doc'`.
- Text mismatch, arm g4, prompt 1024/2: first difference at character 375 of 2136. No drafting: `'and how intellectual property rights are structured within o'`. With drafting: `'and how intellectual property is governed in open-source env'`.
- Text mismatch, arm g4, prompt 1024/3: first difference at character 318 of 2207. No drafting: `'`argparse` library in Python. To create a coherent report, o'`. With drafting: `'`argparse` library in Python. Although the text is disjointe'`.
- Text mismatch, arm g4, prompt 4096/1: first difference at character 160 of 1955. No drafting: `'cusing on syntax definitions, network service port assignmen'`. With drafting: `'cusing on syntax definitions, utility classes, network servi'`.
- Text mismatch, arm g4, prompt 4096/2: first difference at character 207 of 2181. No drafting: `' programming constructs, and identifier management. The text'`. With drafting: `' programming constructs, and internal identifier handling me'`.
- Text mismatch, arm g4, prompt 4096/3: first difference at character 53 of 2169. No drafting: `'is a fragmented collection of excerpts from Python documenta'`. With drafting: `'is a fragmented collection of documentation excerpts, primar'`.

## Temperature 0.7 (information, not part of the rule)

Greedy draft: the head proposes its top token; it is kept only if the target samples the same token. Probabilistic draft: the head samples a token; the target keeps it with probability min(1, p/q) and resamples from the remainder otherwise. Both give the target's own distribution. Texts are not compared here: sampled text differs by design.

| arm | draft depth | draft sampling | decode t/s at about 1024 | decode t/s at about 4096 | mean gain | acceptance | accepted per position | failed requests |
|---|---|---|---|---|---|---|---|---|
| base | 0 | none | 36.9 | 35.9 | reference | n/a | n/a | 0 |
| base2 | 0 | none | 36.6 | 35.7 | reference | n/a | n/a | 0 |
| g1 | 1 | greedy | 52.0 | 50.3 | +40.5% | 70.8% | 70.8% | 0 |
| g2 | 2 | greedy | 57.9 | 53.6 | +53.0% | 57.6% | 70.8%, 44.3% | 0 |
| g3 | 3 | greedy | 55.8 | 52.3 | +48.5% | 46.1% | 69.5%, 42.2%, 26.0% | 0 |
| g4 | 4 | greedy | 52.3 | 50.1 | +40.6% | 38.7% | 68.8%, 42.4%, 27.0%, 15.8% | 0 |
| p1 | 1 | probabilistic | 53.2 | 51.8 | +44.2% | 75.7% | 75.7% | 0 |
| p2 | 2 | probabilistic | 58.8 | 57.5 | +59.8% | 63.5% | 76.1%, 50.8% | 0 |
| p3 | 3 | probabilistic | 60.7 | 58.3 | +63.5% | 53.2% | 77.3%, 51.5%, 30.6% | 0 |
| p4 | 4 | probabilistic | 57.7 | 53.7 | +52.9% | 42.5% | 74.0%, 49.4%, 29.1%, 16.9% | 0 |

## How to read this

- A depth wins only if it is more than 3% faster than no drafting at temperature 0, is not slower at any prompt size, and every text is identical to the no-drafting text. Otherwise: no drafting.
- base2 is the same no-drafting run again at the end. If its text differs from base, the text check is not valid. If two baselines ran, the faster one is the bar.
- One kind of task only (a long prose report on mixed text). Acceptance changes with the task: code and copied text accept more, free prose less.
- A text mismatch does not have to mean wrong output. The verify pass scores several tokens in one batch; tiny rounding differences can flip a near tie. The rule still rejects the depth.
