# MTP depth tuning: ladder-gemma4-e2b-q8

**Verdict: ladder-gemma4-e2b-q8: no drafting (best was depth 4 at +73.3%: 6 of 6 texts differ); at temperature 0.7 the best is depth 3 probabilistic at +79.3%**

Run: `2026-11-17T19:05:58Z img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/gemma4-e2b/gemma-4-E2B-it-UD-Q8_K_XL.gguf head=candidates/hf-downloads/gemma4-e2b/mtp-gemma-4-E2B-it.gguf dev=1 ctx=32768 denv=[] reasoning=off ngl=[-ngl 99] extra=[-b 2048 -ctk f16 -ctv f16] depths=[1 2 3 4] modes=[greedy probabilistic] temp2=[0.7] sizes=1024,4096 runs=3 max_tokens=384 mock=0`

## Temperature 0 (this decides)

Decode tokens/s is the median of the runs, from the server's own timing. Gain is against no drafting. Acceptance is accepted draft tokens / drafted tokens. Same text = generated text identical to no drafting for the same prompt.

| arm | draft depth | decode t/s at 1017 prompt tokens | decode t/s at 4115 prompt tokens | mean gain | acceptance | accepted per position | tokens per verify step | same text | failed requests | status |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 53.9 | 51.9 | reference | n/a | n/a | n/a | reference | 0 | ok |
| base2 | 0 | 53.5 | 51.6 | -0.6% (drift) | n/a | n/a | n/a | 6/6 | 0 | ok |
| g1 | 1 | 75.5 | 76.8 | +44.0% | 69.1% | 69.1% | 1.69 | 0/6 | 0 | ok |
| g2 | 2 | 85.1 | 87.7 | +63.4% | 55.4% | 66.0%, 44.5% | 2.10 | 0/6 | 0 | ok |
| g3 | 3 | 89.2 | 91.6 | +71.1% | 45.9% | 64.2%, 44.2%, 29.1% | 2.38 | 0/6 | 0 | ok |
| g4 | 4 | 87.3 | 96.1 | +73.3% | 38.1% | 61.6%, 41.0%, 27.7%, 21.3% | 2.52 | 0/6 | 0 | ok |

- Text mismatch, arm g1, prompt 1024/1: first difference at character 134 of 1918. No drafting: `'concepts within a programming language context: **assert sta'`. With drafting: `'concepts within a programming context: **assert statements**'`.
- Text mismatch, arm g1, prompt 1024/2: first difference at character 224 of 1919. No drafting: `'related to argument definition) and the recursive rules gove'`. With drafting: `'related to argument definitions) and the recursive rules gov'`.
- Text mismatch, arm g1, prompt 1024/3: first difference at character 589 of 2168. No drafting: `'* This term is defined broadly. It encompasses any output th'`. With drafting: `'* This term is defined broadly to encompass any output resul'`.
- Text mismatch, arm g1, prompt 4096/1: first difference at character 823 of 1717. No drafting: `" 'ZERO_OR_MORE',`\n\nThis list strongly suggests that these ar"`. With drafting: `" 'ZERO_OR_MORE',`\n\nThis list seems to represent a set of pre"`.
- Text mismatch, arm g1, prompt 4096/2: first difference at character 250 of 2018. No drafting: `'ines, and identifier handling. The changes span various vers'`. With drafting: `'ines, and identifier handling.\n\n### Modifying the License\n\nT'`.
- Text mismatch, arm g1, prompt 4096/3: first difference at character 4 of 1859. No drafting: `'\x00## Detailed Report on Provided Ma'`. With drafting: `'\x00## Report on Python Material Snip'`.
- Text mismatch, arm g2, prompt 1024/1: first difference at character 134 of 1918. No drafting: `'concepts within a programming language context: **assert sta'`. With drafting: `'concepts within a programming context: **assert statements**'`.
- Text mismatch, arm g2, prompt 1024/2: first difference at character 224 of 1919. No drafting: `'related to argument definition) and the recursive rules gove'`. With drafting: `'related to argument definitions) and the recursive rules gov'`.
- Text mismatch, arm g2, prompt 1024/3: first difference at character 589 of 2168. No drafting: `'* This term is defined broadly. It encompasses any output th'`. With drafting: `'* This term is defined broadly to encompass any output resul'`.
- Text mismatch, arm g2, prompt 4096/1: first difference at character 14 of 1717. No drafting: `'\x00## Report on Provided Material\n\nThe provide'`. With drafting: `'\x00## Report on Material Analysis\n\nThe provide'`.
- Text mismatch, arm g2, prompt 4096/2: first difference at character 679 of 2018. No drafting: `"e work. This permission is conditional upon the user's use, "`. With drafting: `'e work. This permission is contingent upon the user complyin'`.
- Text mismatch, arm g2, prompt 4096/3: first difference at character 4 of 1859. No drafting: `'\x00## Detailed Report on Provided Ma'`. With drafting: `'\x00## Report on Python Material Snip'`.
- Text mismatch, arm g3, prompt 1024/1: first difference at character 134 of 1918. No drafting: `'concepts within a programming language context: **assert sta'`. With drafting: `'concepts within a programming context: **assert statements**'`.
- Text mismatch, arm g3, prompt 1024/2: first difference at character 224 of 1919. No drafting: `'related to argument definition) and the recursive rules gove'`. With drafting: `'related to argument definitions) and the recursive rules gov'`.
- Text mismatch, arm g3, prompt 1024/3: first difference at character 589 of 2168. No drafting: `'* This term is defined broadly. It encompasses any output th'`. With drafting: `'* This term is defined broadly to encompass any output resul'`.
- Text mismatch, arm g3, prompt 4096/1: first difference at character 14 of 1717. No drafting: `'\x00## Report on Provided Material\n\nThe provide'`. With drafting: `'\x00## Report on Material Analysis\n\nThe provide'`.
- Text mismatch, arm g3, prompt 4096/2: first difference at character 679 of 2018. No drafting: `"e work. This permission is conditional upon the user's use, "`. With drafting: `'e work. This permission is contingent upon the user complyin'`.
- Text mismatch, arm g3, prompt 4096/3: first difference at character 4 of 1859. No drafting: `'\x00## Detailed Report on Provided Ma'`. With drafting: `'\x00## Report on Python Material Snip'`.
- Text mismatch, arm g4, prompt 1024/1: first difference at character 1215 of 1918. No drafting: `'l circumstances, it is set to "True". However, if optimizati'`. With drafting: `'l circumstances, it is set to `"True"`. However, when optimi'`.
- Text mismatch, arm g4, prompt 1024/2: first difference at character 1613 of 1919. No drafting: `'ific classes that relate to **Formatting**. These classes ar'`. With drafting: `'ific classes that relate to **Help Formatting**. These class'`.
- Text mismatch, arm g4, prompt 1024/3: first difference at character 105 of 2168. No drafting: `'\n\nThe provided text excerpt contains several distinct sectio'`. With drafting: `'\n\nThe provided text excerpt covers several distinct topics: '`.
- Text mismatch, arm g4, prompt 4096/1: first difference at character 823 of 1717. No drafting: `" 'ZERO_OR_MORE',`\n\nThis list strongly suggests that these ar"`. With drafting: `" 'ZERO_OR_MORE',`\n\nThis list seems to represent a set of pre"`.
- Text mismatch, arm g4, prompt 4096/2: first difference at character 679 of 2018. No drafting: `"e work. This permission is conditional upon the user's use, "`. With drafting: `'e work. This permission is contingent upon the user complyin'`.
- Text mismatch, arm g4, prompt 4096/3: first difference at character 1238 of 1859. No drafting: `'Foo," the identifier "__spam" would be transformed into "_Fo'`. With drafting: `'Foo," the identifier "__spam" transforms into "_Foo__spam".\n'`.

## Temperature 0.7 (information, not part of the rule)

Greedy draft: the head proposes its top token; it is kept only if the target samples the same token. Probabilistic draft: the head samples a token; the target keeps it with probability min(1, p/q) and resamples from the remainder otherwise. Both give the target's own distribution. Texts are not compared here: sampled text differs by design.

| arm | draft depth | draft sampling | decode t/s at about 1024 | decode t/s at about 4096 | mean gain | acceptance | accepted per position | failed requests |
|---|---|---|---|---|---|---|---|---|
| base | 0 | none | 53.4 | 51.7 | reference | n/a | n/a | 0 |
| base2 | 0 | none | 53.2 | 51.5 | reference | n/a | n/a | 0 |
| g1 | 1 | greedy | 74.4 | 74.5 | +41.8% | 64.6% | 64.6% | 0 |
| g2 | 2 | greedy | 84.5 | 86.4 | +62.7% | 54.1% | 64.9%, 43.1% | 0 |
| g3 | 3 | greedy | 87.6 | 93.0 | +71.8% | 44.4% | 63.9%, 40.8%, 27.9% | 0 |
| g4 | 4 | greedy | 88.7 | 91.8 | +71.9% | 36.6% | 61.4%, 38.9%, 26.5%, 19.1% | 0 |
| p1 | 1 | probabilistic | 76.3 | 75.2 | +44.3% | 68.1% | 68.1% | 0 |
| p2 | 2 | probabilistic | 83.7 | 89.0 | +64.3% | 54.3% | 65.4%, 43.0% | 0 |
| p3 | 3 | probabilistic | 93.1 | 95.3 | +79.3% | 46.2% | 66.4%, 43.5%, 28.3% | 0 |
| p4 | 4 | probabilistic | 88.9 | 94.6 | +74.5% | 37.5% | 64.6%, 40.9%, 25.8%, 17.8% | 0 |

## How to read this

- A depth wins only if it is more than 3% faster than no drafting at temperature 0, is not slower at any prompt size, and every text is identical to the no-drafting text. Otherwise: no drafting.
- base2 is the same no-drafting run again at the end. If its text differs from base, the text check is not valid. If two baselines ran, the faster one is the bar.
- One kind of task only (a long prose report on mixed text). Acceptance changes with the task: code and copied text accept more, free prose less.
- A text mismatch does not have to mean wrong output. The verify pass scores several tokens in one batch; tiny rounding differences can flip a near tie. The rule still rejects the depth.
