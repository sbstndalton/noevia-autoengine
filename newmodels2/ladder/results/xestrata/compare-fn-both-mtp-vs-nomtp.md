# Answer comparison at temperature 0

A = `xe-fn-both-mtp`, B = `xe-fn-both`. Same prompts (sha256 match).

| prompt | identical | leading words equal | words A | words B | A starts | B starts |
|---|---|---|---|---|---|---|
| sanity: What is 17*23? Answer with just the number. | yes | 1 | 1 | 1 | 391 | 391 |
| sanity: Explain in two sentences why the sky is blue. | no | 29 | 41 | 41 | Sunlight scatters as it passes through Earth's atmosphere, w | Sunlight scatters as it passes through Earth's atmosphere, w |
| sanity: Write a Python function is_prime(n) that returns T | yes | 42 | 42 | 42 | ```python def is_prime(n):     if n < 2:         return Fals | ```python def is_prime(n):     if n < 2:         return Fals |
| sanity: List the first eight prime numbers, separated by c | yes | 8 | 8 | 8 | 2, 3, 5, 7, 11, 13, 17, 19 | 2, 3, 5, 7, 11, 13, 17, 19 |
| sanity: Translate to German: 'The weather is nice today an | yes | 11 | 11 | 11 | Das Wetter ist heute schön und wir werden zum See gehen. | Das Wetter ist heute schön und wir werden zum See gehen. |
| timing 3887 tokens, run 1 | no | 16 | 58 | 67 | The provided text is a heterogeneous collection of technical | The provided text is a heterogeneous collection of technical |
| timing 3764 tokens, run 2 | yes | 66 | 66 | 66 | The provided text is a disjointed collection of technical do | The provided text is a disjointed collection of technical do |
| timing 14344 tokens, run 1 | yes | 56 | 56 | 56 | The provided text is a heterogeneous collection of technical | The provided text is a heterogeneous collection of technical |
| timing 14262 tokens, run 2 | no | 30 | 64 | 65 | The provided text is a heterogeneous collection of technical | The provided text is a heterogeneous collection of technical |
| timing 27434 tokens, run 1 | no | 18 | 71 | 68 | The provided text is a heterogeneous collection of technical | The provided text is a heterogeneous collection of technical |
| timing 26551 tokens, run 2 | yes | 52 | 52 | 52 | The provided text is a heterogeneous collection of technical | The provided text is a heterogeneous collection of technical |

7 of 11 answers identical. Mean share of the shorter answer that agrees before the first difference: 79%.
