# MTP depth tuning: ladder-gemma4-e4b-qat-q4

**Verdict: ladder-gemma4-e4b-qat-q4: no drafting (best was depth 3 at +63.9%: 6 of 6 texts differ); at temperature 0.7 the best is depth 2 greedy at +60.0%**

Run: `2026-11-18T04:05:00Z img=autoengine-llama:5f60181-master gguf=models/gemma-4-E4B-it-qat-UD-Q4_K_XL/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf head=candidates/hf-downloads/ladder-gemma4-e4b-qat/mtp-gemma-4-E4B-it.gguf dev=1 ctx=32768 denv=[] reasoning=off ngl=[-ngl 99] extra=[-b 2048 -ctk f16 -ctv f16] depths=[1 2 3 4] modes=[greedy probabilistic] temp2=[0.7] sizes=1024,4096 runs=3 max_tokens=384 mock=0`

## Temperature 0 (this decides)

Decode tokens/s is the median of the runs, from the server's own timing. Gain is against no drafting. Acceptance is accepted draft tokens / drafted tokens. Same text = generated text identical to no drafting for the same prompt.

| arm | draft depth | decode t/s at 1017 prompt tokens | decode t/s at 4115 prompt tokens | mean gain | acceptance | accepted per position | tokens per verify step | same text | failed requests | status |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 51.2 | 49.0 | reference | n/a | n/a | n/a | reference | 0 | ok |
| base2 | 0 | 50.9 | 48.9 | -0.3% (drift) | n/a | n/a | n/a | 6/6 | 0 | ok |
| g1 | 1 | 74.9 | 71.5 | +46.1% | 65.1% | 65.1% | 1.65 | 3/6 | 0 | ok |
| g2 | 2 | 80.1 | 80.7 | +60.6% | 52.7% | 64.0%, 41.3% | 2.05 | 1/6 | 0 | ok |
| g3 | 3 | 82.9 | 81.3 | +63.9% | 42.0% | 60.8%, 39.5%, 25.1% | 2.25 | 0/6 | 0 | ok |
| g4 | 4 | 80.0 | 74.6 | +54.3% | 36.8% | 62.0%, 40.2%, 27.4%, 17.1% | 2.47 | 0/6 | 0 | ok |

- Text mismatch, arm g1, prompt 4096/1: first difference at character 163 of 1876. No drafting: `'drawn from different parts of a software development ecosyst'`. With drafting: `"drawn from different parts of Python's standard library docu"`.
- Text mismatch, arm g1, prompt 4096/2: first difference at character 44 of 2036. No drafting: `'ive Report on Python Language and Library Documentation Snip'`. With drafting: `'ive Report on Python Language Features and Documentation Sni'`.
- Text mismatch, arm g1, prompt 4096/3: first difference at character 711 of 1837. No drafting: `'s.\n\nA key distinction is made between module names and impor'`. With drafting: `'s.\n\nA key distinction is made regarding imported names. The '`.
- Text mismatch, arm g2, prompt 1024/1: first difference at character 1888 of 1892. No drafting: `'terial explicitly states that when'`. With drafting: `'terial explicitly states that the'`.
- Text mismatch, arm g2, prompt 1024/2: first difference at character 1836 of 2003. No drafting: `' how an object is assigned to one or more targets (variables'`. With drafting: `' how an object is assigned to a target, particularly when th'`.
- Text mismatch, arm g2, prompt 4096/1: first difference at character 163 of 1876. No drafting: `'drawn from different parts of a software development ecosyst'`. With drafting: `"drawn from different parts of Python's standard library docu"`.
- Text mismatch, arm g2, prompt 4096/2: first difference at character 44 of 2036. No drafting: `'ive Report on Python Language and Library Documentation Snip'`. With drafting: `'ive Report on Python Language Features and Documentation Sni'`.
- Text mismatch, arm g2, prompt 4096/3: first difference at character 536 of 1837. No drafting: `'s a mechanism used to prevent naming collisions in classes, '`. With drafting: `'s a mechanism used to prevent attribute name clashes in subc'`.
- Text mismatch, arm g3, prompt 1024/1: first difference at character 236 of 1892. No drafting: `'nt and assignment statements. The text is structured to defi'`. With drafting: `'nt and assignment statements. Furthermore, it includes an un'`.
- Text mismatch, arm g3, prompt 1024/2: first difference at character 118 of 2003. No drafting: `'l is a collection of excerpts from what appears to be Python'`. With drafting: `'l is a collection of excerpts drawn from technical documenta'`.
- Text mismatch, arm g3, prompt 1024/3: first difference at character 421 of 2136. No drafting: `'lyze each section sequentially to provide a detailed underst'`. With drafting: `'lyze each section sequentially, presenting a detailed descri'`.
- Text mismatch, arm g3, prompt 4096/1: first difference at character 401 of 1876. No drafting: `'uage features like augmented and annotated assignments.\n\n###'`. With drafting: `'uage features like augmented assignments and annotated assig'`.
- Text mismatch, arm g3, prompt 4096/2: first difference at character 44 of 2036. No drafting: `'ive Report on Python Language and Library Documentation Snip'`. With drafting: `'ive Report on Python Language Features and Documentation Sni'`.
- Text mismatch, arm g3, prompt 4096/3: first difference at character 649 of 1837. No drafting: `'otherwise conflict with those in subclasses or imported modu'`. With drafting: `'otherwise conflict with those from imported modules or membe'`.
- Text mismatch, arm g4, prompt 1024/1: first difference at character 176 of 1892. No drafting: `'mental, aspects of the Python language: the `assert` stateme'`. With drafting: `'mental, aspects of the Python programming language: the `ass'`.
- Text mismatch, arm g4, prompt 1024/2: first difference at character 118 of 2003. No drafting: `'l is a collection of excerpts from what appears to be Python'`. With drafting: `'l is a collection of excerpts drawn from technical documenta'`.
- Text mismatch, arm g4, prompt 1024/3: first difference at character 287 of 2136. No drafting: `'ification (specifically Python, given the syntax), and docum'`. With drafting: `'ification (specifically Python), and documentation for a com'`.
- Text mismatch, arm g4, prompt 4096/1: first difference at character 60 of 1876. No drafting: `'ovided Material\n\nThe provided text is a compilation of sever'`. With drafting: `'ovided Material\n\nThe provided material is a compilation of s'`.
- Text mismatch, arm g4, prompt 4096/2: first difference at character 154 of 2036. No drafting: `'erpts from what appears to be a technical documentation, lik'`. With drafting: `'erpts from what appears to be Python language documentation,'`.
- Text mismatch, arm g4, prompt 4096/3: first difference at character 613 of 1837. No drafting: `' dealing with attributes that might otherwise conflict with '`. With drafting: `' dealing with attributes that start with double underscores.'`.

## Temperature 0.7 (information, not part of the rule)

Greedy draft: the head proposes its top token; it is kept only if the target samples the same token. Probabilistic draft: the head samples a token; the target keeps it with probability min(1, p/q) and resamples from the remainder otherwise. Both give the target's own distribution. Texts are not compared here: sampled text differs by design.

| arm | draft depth | draft sampling | decode t/s at about 1024 | decode t/s at about 4096 | mean gain | acceptance | accepted per position | failed requests |
|---|---|---|---|---|---|---|---|---|
| base | 0 | none | 50.9 | 48.9 | reference | n/a | n/a | 0 |
| base2 | 0 | none | 50.7 | 48.8 | reference | n/a | n/a | 0 |
| g1 | 1 | greedy | 73.3 | 71.0 | +44.7% | 61.0% | 61.0% | 0 |
| g2 | 2 | greedy | 82.6 | 77.0 | +60.0% | 49.1% | 59.6%, 38.4% | 0 |
| g3 | 3 | greedy | 79.0 | 79.9 | +59.3% | 41.4% | 62.2%, 37.4%, 24.3% | 0 |
| g4 | 4 | greedy | 71.2 | 73.2 | +44.7% | 33.3% | 58.7%, 36.6%, 21.9%, 15.5% | 0 |
| p1 | 1 | probabilistic | 72.0 | 70.9 | +43.3% | 63.3% | 63.3% | 0 |
| p2 | 2 | probabilistic | 82.8 | 76.9 | +60.0% | 52.8% | 63.2%, 42.4% | 0 |
| p3 | 3 | probabilistic | 80.6 | 77.1 | +58.1% | 40.2% | 61.5%, 36.1%, 22.6% | 0 |
| p4 | 4 | probabilistic | 74.9 | 76.5 | +51.7% | 36.5% | 60.8%, 39.7%, 26.7%, 18.4% | 0 |

## How to read this

- A depth wins only if it is more than 3% faster than no drafting at temperature 0, is not slower at any prompt size, and every text is identical to the no-drafting text. Otherwise: no drafting.
- base2 is the same no-drafting run again at the end. If its text differs from base, the text check is not valid. If two baselines ran, the faster one is the bar.
- One kind of task only (a long prose report on mixed text). Acceptance changes with the task: code and copied text accept more, free prose less.
- A text mismatch does not have to mean wrong output. The verify pass scores several tokens in one batch; tiny rounding differences can flip a near tie. The rule still rejects the depth.
