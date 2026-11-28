# MTP depth tuning: ladder-gemma4-26b-qatud-q4

**Verdict: ladder-gemma4-26b-qatud-q4: no drafting (check not valid: baseline text not repeatable); at temperature 0.7 the best is depth 1 greedy at +29.1%**

Run: `2026-11-18T09:30:27Z img=autoengine-llama:5f60181-master gguf=candidates/hf-downloads/ladder-gemma4-26b-qatud/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf head=models/gemma4-26b-qat/mtp-gemma-4-26B-A4B-it-Q4_0.gguf dev=1 ctx=32768 denv=[] reasoning=off ngl=[-ngl 99] extra=[-b 2048 -ctk f16 -ctv f16] depths=[1 2 3 4] modes=[greedy probabilistic] temp2=[0.7] sizes=1024,4096 runs=3 max_tokens=384 mock=0`

## Temperature 0 (this decides)

Decode tokens/s is the median of the runs, from the server's own timing. Gain is against no drafting. Acceptance is accepted draft tokens / drafted tokens. Same text = generated text identical to no drafting for the same prompt.

| arm | draft depth | decode t/s at 1021 prompt tokens | decode t/s at 4119 prompt tokens | mean gain | acceptance | accepted per position | tokens per verify step | same text | failed requests | status |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 32.6 | 31.0 | reference | n/a | n/a | n/a | reference | 0 | ok |
| base2 | 0 | 31.2 | 30.0 | -3.8% (drift) | n/a | n/a | n/a | 0/6 | 0 | ok |
| g1 | 1 | 41.2 | 39.8 | +27.3% | 74.3% | 74.3% | 1.74 | 0/6 | 0 | ok |
| g2 | 2 | 41.0 | 38.9 | +25.6% | 64.0% | 76.0%, 51.9% | 2.28 | 0/6 | 0 | ok |
| g3 | 3 | 39.1 | 38.7 | +22.4% | 57.0% | 77.0%, 54.5%, 39.1% | 2.71 | 0/6 | 0 | ok |
| g4 | 4 | 33.8 | 34.1 | +6.6% | 44.6% | 73.5%, 49.9%, 32.5%, 21.5% | 2.77 | 0/6 | 0 | ok |

- Text mismatch, arm base2, prompt 1024/1: first difference at character 22 of 1998. No drafting: `'\x00### Report on Python Language Syntax and the Argpar'`. With drafting: `'\x00### Report on Python Programming Concepts and the A'`.
- Text mismatch, arm base2, prompt 1024/2: first difference at character 344 of 2061. No drafting: `'s and contains several abrupt cut-offs, this report will fol'`. With drafting: `'s and contains several abrupt endings, this report will foll'`.
- Text mismatch, arm base2, prompt 1024/3: first difference at character 125 of 2143. No drafting: `'n of disparate fragments from various technical documents, l'`. With drafting: `'n of disparate fragments from several distinct technical doc'`.
- Text mismatch, arm base2, prompt 4096/1: first difference at character 199 of 1929. No drafting: `' of several distinct types of technical documentation and so'`. With drafting: `' of several distinct types of documents: Python programming '`.
- Text mismatch, arm base2, prompt 4096/2: first difference at character 5 of 2128. No drafting: `'\x00### Comprehensive Report on the Pr'`. With drafting: `'\x00### Report on Technical Documentat'`.
- Text mismatch, arm base2, prompt 4096/3: first difference at character 154 of 2132. No drafting: `'distinct technical documents, likely extracted from differen'`. With drafting: `'distinct technical documents, primarily focusing on the Pyth'`.
- Text mismatch, arm g1, prompt 1024/1: first difference at character 22 of 1998. No drafting: `'\x00### Report on Python Language Syntax and the Argpar'`. With drafting: `'\x00### Report on Python Programming Concepts and the A'`.
- Text mismatch, arm g1, prompt 1024/2: first difference at character 89 of 2061. No drafting: `'ovided text is a fragmented collection of technical document'`. With drafting: `'ovided text is a fragmented compilation of three distinct ty'`.
- Text mismatch, arm g1, prompt 1024/3: first difference at character 333 of 2143. No drafting: `'es. Because the material is non-contiguous and covers differ'`. With drafting: `'es. Because the material is not a single cohesive document b'`.
- Text mismatch, arm g1, prompt 4096/1: first difference at character 38 of 1929. No drafting: `'ort on the Provided Technical Documentation and Source Code\n'`. With drafting: `'ort on the Provided Technical and Legal Documentation\n\nThe p'`.
- Text mismatch, arm g1, prompt 4096/2: first difference at character 116 of 2128. No drafting: `'s a fragmented compilation of several distinct technical doc'`. With drafting: `'s a fragmented compilation of various technical documents, p'`.
- Text mismatch, arm g1, prompt 4096/3: first difference at character 116 of 2132. No drafting: `'s a fragmented compilation of several distinct technical doc'`. With drafting: `'s a fragmented compilation of various technical documents, p'`.
- Text mismatch, arm g2, prompt 1024/1: first difference at character 22 of 1998. No drafting: `'\x00### Report on Python Language Syntax and the Argpar'`. With drafting: `'\x00### Report on Python Programming Concepts and the A'`.
- Text mismatch, arm g2, prompt 1024/2: first difference at character 76 of 2061. No drafting: `'ation\n\nThe provided text is a fragmented collection of techn'`. With drafting: `'ation\n\nThe provided text is a composite of three distinct ty'`.
- Text mismatch, arm g2, prompt 1024/3: first difference at character 504 of 2143. No drafting: `'ctional purpose and technical subject matter.\n\n#### I. Legal'`. With drafting: `'ctional purpose and technical meaning.\n\n#### Legal Definitio'`.
- Text mismatch, arm g2, prompt 4096/1: first difference at character 199 of 1929. No drafting: `' of several distinct types of technical documentation and so'`. With drafting: `' of several distinct types of documents: Python programming '`.
- Text mismatch, arm g2, prompt 4096/2: first difference at character 5 of 2128. No drafting: `'\x00### Comprehensive Report on the Pr'`. With drafting: `'\x00### Report on Technical Documentat'`.
- Text mismatch, arm g2, prompt 4096/3: first difference at character 116 of 2132. No drafting: `'s a fragmented compilation of several distinct technical doc'`. With drafting: `'s a fragmented compilation of various technical documents, p'`.
- Text mismatch, arm g3, prompt 1024/1: first difference at character 22 of 1998. No drafting: `'\x00### Report on Python Language Syntax and the Argpar'`. With drafting: `'\x00### Report on Python Programming Concepts and the A'`.
- Text mismatch, arm g3, prompt 1024/2: first difference at character 344 of 2061. No drafting: `'s and contains several abrupt cut-offs, this report will fol'`. With drafting: `'s and contains several abrupt endings, this report will foll'`.
- Text mismatch, arm g3, prompt 1024/3: first difference at character 333 of 2143. No drafting: `'es. Because the material is non-contiguous and covers differ'`. With drafting: `'es. Because the material is not a single cohesive document b'`.
- Text mismatch, arm g3, prompt 4096/1: first difference at character 199 of 1929. No drafting: `' of several distinct types of technical documentation and so'`. With drafting: `' of several distinct types of documents: Python programming '`.
- Text mismatch, arm g3, prompt 4096/2: first difference at character 164 of 2128. No drafting: `'echnical documents, including excerpts from a software licen'`. With drafting: `'echnical documents, including sections from a software licen'`.
- Text mismatch, arm g3, prompt 4096/3: first difference at character 154 of 2132. No drafting: `'distinct technical documents, likely extracted from differen'`. With drafting: `'distinct technical documents, primarily focusing on the Pyth'`.
- Text mismatch, arm g4, prompt 1024/1: first difference at character 22 of 1998. No drafting: `'\x00### Report on Python Language Syntax and the Argpar'`. With drafting: `'\x00### Report on Python Programming Concepts and the A'`.
- Text mismatch, arm g4, prompt 1024/2: first difference at character 344 of 2061. No drafting: `'s and contains several abrupt cut-offs, this report will fol'`. With drafting: `'s and contains several abrupt endings, this report will foll'`.
- Text mismatch, arm g4, prompt 1024/3: first difference at character 242 of 2143. No drafting: `'icenses, programming language documentation (specifically Py'`. With drafting: `'icenses, programming language specifications, and API docume'`.
- Text mismatch, arm g4, prompt 4096/1: first difference at character 222 of 1929. No drafting: `'pes of technical documentation and source code. It includes '`. With drafting: `'pes of technical documentation: Python programming language '`.
- Text mismatch, arm g4, prompt 4096/2: first difference at character 164 of 2128. No drafting: `'echnical documents, including excerpts from a software licen'`. With drafting: `'echnical documents, including sections from a software licen'`.
- Text mismatch, arm g4, prompt 4096/3: first difference at character 5 of 2132. No drafting: `'\x00### Comprehensive Report on the Pr'`. With drafting: `'\x00### Report on the Provided Technic'`.

## Temperature 0.7 (information, not part of the rule)

Greedy draft: the head proposes its top token; it is kept only if the target samples the same token. Probabilistic draft: the head samples a token; the target keeps it with probability min(1, p/q) and resamples from the remainder otherwise. Both give the target's own distribution. Texts are not compared here: sampled text differs by design.

| arm | draft depth | draft sampling | decode t/s at about 1024 | decode t/s at about 4096 | mean gain | acceptance | accepted per position | failed requests |
|---|---|---|---|---|---|---|---|---|
| base | 0 | none | 31.7 | 30.5 | reference | n/a | n/a | 0 |
| base2 | 0 | none | 31.0 | 29.9 | reference | n/a | n/a | 0 |
| g1 | 1 | greedy | 40.6 | 39.7 | +29.1% | 74.5% | 74.5% | 0 |
| g2 | 2 | greedy | 39.0 | 38.2 | +24.0% | 59.6% | 72.3%, 46.7% | 0 |
| g3 | 3 | greedy | 38.7 | 37.9 | +23.2% | 54.2% | 75.1%, 51.9%, 34.8% | 0 |
| g4 | 4 | greedy | 35.8 | 34.2 | +12.5% | 45.0% | 74.1%, 51.0%, 32.9%, 21.4% | 0 |
| p1 | 1 | probabilistic | 40.6 | 39.7 | +29.1% | 76.4% | 76.4% | 0 |
| p2 | 2 | probabilistic | 41.1 | 38.9 | +28.5% | 62.2% | 72.9%, 51.3% | 0 |
| p3 | 3 | probabilistic | 41.3 | 38.5 | +28.2% | 55.4% | 76.2%, 52.8%, 36.4% | 0 |
| p4 | 4 | probabilistic | 35.8 | 35.4 | +14.4% | 46.3% | 73.6%, 53.0%, 35.3%, 22.6% | 0 |

## How to read this

- A depth wins only if it is more than 3% faster than no drafting at temperature 0, is not slower at any prompt size, and every text is identical to the no-drafting text. Otherwise: no drafting.
- base2 is the same no-drafting run again at the end. If its text differs from base, the text check is not valid. If two baselines ran, the faster one is the bar.
- One kind of task only (a long prose report on mixed text). Acceptance changes with the task: code and copied text accept more, free prose less.
- A text mismatch does not have to mean wrong output. The verify pass scores several tokens in one batch; tiny rounding differences can flip a near tie. The rule still rejects the depth.
- Problems found: baseline text not repeatable.
