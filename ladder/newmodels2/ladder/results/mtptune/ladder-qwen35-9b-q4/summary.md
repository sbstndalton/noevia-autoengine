# MTP depth tuning: ladder-qwen35-9b-q4

**Verdict: ladder-qwen35-9b-q4: no drafting (best was depth 3 at +60.6%: 6 of 6 texts differ); at temperature 0.7 the best is depth 3 probabilistic at +66.2%**

Run: `2026-11-18T04:17:22Z img=autoengine-llama:5f60181-master gguf=models/Qwen3.5-9B-UD-Q4_K_XL/Qwen3.5-9B-UD-Q4_K_XL.gguf head=builtin dev=1 ctx=32768 denv=[] reasoning=off ngl=[-ngl 99] extra=[-b 2048 -ctk f16 -ctv f16] depths=[1 2 3 4] modes=[greedy probabilistic] temp2=[0.7] sizes=1024,4096 runs=3 max_tokens=384 mock=0`

## Temperature 0 (this decides)

Decode tokens/s is the median of the runs, from the server's own timing. Gain is against no drafting. Acceptance is accepted draft tokens / drafted tokens. Same text = generated text identical to no drafting for the same prompt.

| arm | draft depth | decode t/s at 1020 prompt tokens | decode t/s at 4116 prompt tokens | mean gain | acceptance | accepted per position | tokens per verify step | same text | failed requests | status |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 30.2 | 29.5 | reference | n/a | n/a | n/a | reference | 0 | ok |
| base2 | 0 | 29.9 | 29.3 | -0.9% (drift) | n/a | n/a | n/a | 6/6 | 0 | ok |
| g1 | 1 | 44.6 | 42.0 | +45.0% | 78.7% | 78.7% | 1.79 | 0/6 | 0 | ok |
| g2 | 2 | 48.8 | 46.9 | +60.2% | 65.8% | 78.2%, 53.3% | 2.31 | 0/6 | 0 | ok |
| g3 | 3 | 49.8 | 46.2 | +60.6% | 53.8% | 76.1%, 52.4%, 32.3% | 2.61 | 0/6 | 0 | ok |
| g4 | 4 | 47.8 | 43.9 | +53.3% | 45.2% | 75.6%, 51.4%, 31.9%, 21.4% | 2.80 | 0/6 | 0 | ok |

- Text mismatch, arm g1, prompt 1024/1: first difference at character 60 of 2109. No drafting: `' technical reference document covering three distinct areas '`. With drafting: `' technical reference document detailing specific syntactic a'`.
- Text mismatch, arm g1, prompt 1024/2: first difference at character 1435 of 2126. No drafting: `'ulti-target context, the text highlights a specific mechanis'`. With drafting: `'ulti-target context, the text introduces the concept of a "s'`.
- Text mismatch, arm g1, prompt 1024/3: first difference at character 906 of 2077. No drafting: `'on. However, it draws a sharp distinction to exclude works t'`. With drafting: `'on. However, it draws a sharp line between true derivative w'`.
- Text mismatch, arm g1, prompt 4096/1: first difference at character 37 of 1981. No drafting: `'ovided text is a fragmented compilation of code snippets, do'`. With drafting: `'ovided text is a fragmented collection of code snippets, doc'`.
- Text mismatch, arm g1, prompt 4096/2: first difference at character 505 of 2091. No drafting: `'riables within an expression, significantly enhancing code r'`. With drafting: `'riables within an expression, which is particularly useful f'`.
- Text mismatch, arm g1, prompt 4096/3: first difference at character 1533 of 2131. No drafting: `'ect or different objects that share the same value. This beh'`. With drafting: `'ect or different objects that happen to share the same value'`.
- Text mismatch, arm g2, prompt 1024/1: first difference at character 60 of 2109. No drafting: `' technical reference document covering three distinct areas '`. With drafting: `' technical reference document detailing specific syntactic a'`.
- Text mismatch, arm g2, prompt 1024/2: first difference at character 1435 of 2126. No drafting: `'ulti-target context, the text highlights a specific mechanis'`. With drafting: `'ulti-target context, the text introduces the concept of a "s'`.
- Text mismatch, arm g2, prompt 1024/3: first difference at character 906 of 2077. No drafting: `'on. However, it draws a sharp distinction to exclude works t'`. With drafting: `'on. However, it draws a sharp line between true derivative w'`.
- Text mismatch, arm g2, prompt 4096/1: first difference at character 37 of 1981. No drafting: `'ovided text is a fragmented compilation of code snippets, do'`. With drafting: `'ovided text is a fragmented collection of code snippets, doc'`.
- Text mismatch, arm g2, prompt 4096/2: first difference at character 505 of 2091. No drafting: `'riables within an expression, significantly enhancing code r'`. With drafting: `'riables within an expression, which is particularly useful f'`.
- Text mismatch, arm g2, prompt 4096/3: first difference at character 1533 of 2131. No drafting: `'ect or different objects that share the same value. This beh'`. With drafting: `'ect or different objects that happen to share the same value'`.
- Text mismatch, arm g3, prompt 1024/1: first difference at character 60 of 2109. No drafting: `' technical reference document covering three distinct areas '`. With drafting: `' technical reference document detailing specific syntactic a'`.
- Text mismatch, arm g3, prompt 1024/2: first difference at character 1435 of 2126. No drafting: `'ulti-target context, the text highlights a specific mechanis'`. With drafting: `'ulti-target context, the text introduces the concept of a "s'`.
- Text mismatch, arm g3, prompt 1024/3: first difference at character 906 of 2077. No drafting: `'on. However, it draws a sharp distinction to exclude works t'`. With drafting: `'on. However, it draws a sharp line between true derivative w'`.
- Text mismatch, arm g3, prompt 4096/1: first difference at character 37 of 1981. No drafting: `'ovided text is a fragmented compilation of code snippets, do'`. With drafting: `'ovided text is a fragmented collection of code snippets, doc'`.
- Text mismatch, arm g3, prompt 4096/2: first difference at character 505 of 2091. No drafting: `'riables within an expression, significantly enhancing code r'`. With drafting: `'riables within an expression, which is particularly useful f'`.
- Text mismatch, arm g3, prompt 4096/3: first difference at character 1533 of 2131. No drafting: `'ect or different objects that share the same value. This beh'`. With drafting: `'ect or different objects that happen to share the same value'`.
- Text mismatch, arm g4, prompt 1024/1: first difference at character 60 of 2109. No drafting: `' technical reference document covering three distinct areas '`. With drafting: `' technical reference document detailing specific syntactic a'`.
- Text mismatch, arm g4, prompt 1024/2: first difference at character 1435 of 2126. No drafting: `'ulti-target context, the text highlights a specific mechanis'`. With drafting: `'ulti-target context, the text introduces the concept of a "s'`.
- Text mismatch, arm g4, prompt 1024/3: first difference at character 906 of 2077. No drafting: `'on. However, it draws a sharp distinction to exclude works t'`. With drafting: `'on. However, it draws a sharp line between true derivative w'`.
- Text mismatch, arm g4, prompt 4096/1: first difference at character 37 of 1981. No drafting: `'ovided text is a fragmented compilation of code snippets, do'`. With drafting: `'ovided text is a fragmented collection of code snippets, doc'`.
- Text mismatch, arm g4, prompt 4096/2: first difference at character 505 of 2091. No drafting: `'riables within an expression, significantly enhancing code r'`. With drafting: `'riables within an expression, which is particularly useful f'`.
- Text mismatch, arm g4, prompt 4096/3: first difference at character 1533 of 2131. No drafting: `'ect or different objects that share the same value. This beh'`. With drafting: `'ect or different objects that happen to share the same value'`.

## Temperature 0.7 (information, not part of the rule)

Greedy draft: the head proposes its top token; it is kept only if the target samples the same token. Probabilistic draft: the head samples a token; the target keeps it with probability min(1, p/q) and resamples from the remainder otherwise. Both give the target's own distribution. Texts are not compared here: sampled text differs by design.

| arm | draft depth | draft sampling | decode t/s at about 1024 | decode t/s at about 4096 | mean gain | acceptance | accepted per position | failed requests |
|---|---|---|---|---|---|---|---|---|
| base | 0 | none | 29.9 | 29.3 | reference | n/a | n/a | 0 |
| base2 | 0 | none | 29.7 | 29.1 | reference | n/a | n/a | 0 |
| g1 | 1 | greedy | 42.7 | 41.7 | +42.5% | 74.1% | 74.1% | 0 |
| g2 | 2 | greedy | 48.5 | 44.5 | +56.9% | 62.2% | 74.4%, 49.9% | 0 |
| g3 | 3 | greedy | 48.7 | 44.5 | +57.3% | 51.9% | 75.1%, 49.4%, 31.0% | 0 |
| g4 | 4 | greedy | 47.3 | 42.7 | +51.7% | 43.3% | 74.5%, 49.4%, 31.1%, 17.8% | 0 |
| p1 | 1 | probabilistic | 43.9 | 43.1 | +46.9% | 79.2% | 79.2% | 0 |
| p2 | 2 | probabilistic | 47.5 | 47.6 | +60.6% | 62.9% | 75.8%, 50.0% | 0 |
| p3 | 3 | probabilistic | 49.9 | 48.5 | +66.2% | 55.3% | 79.2%, 53.0%, 33.5% | 0 |
| p4 | 4 | probabilistic | 44.9 | 44.5 | +51.0% | 44.8% | 75.1%, 52.5%, 30.3%, 20.4% | 0 |

## How to read this

- A depth wins only if it is more than 3% faster than no drafting at temperature 0, is not slower at any prompt size, and every text is identical to the no-drafting text. Otherwise: no drafting.
- base2 is the same no-drafting run again at the end. If its text differs from base, the text check is not valid. If two baselines ran, the faster one is the bar.
- One kind of task only (a long prose report on mixed text). Acceptance changes with the task: code and copied text accept more, free prose less.
- A text mismatch does not have to mean wrong output. The verify pass scores several tokens in one batch; tiny rounding differences can flip a near tie. The rule still rejects the depth.
