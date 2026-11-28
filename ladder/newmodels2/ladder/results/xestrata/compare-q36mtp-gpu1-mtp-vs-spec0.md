# Answer comparison at temperature 0

A = `xe-q36mtp-gpu1`, B = `xe-q36mtp-gpu1-spec0`. Same prompts (sha256 match).

| prompt | identical | leading words equal | words A | words B | A starts | B starts |
|---|---|---|---|---|---|---|
| sanity: What is 17*23? Answer with just the number. | yes | 1 | 1 | 1 | 391 | 391 |
| sanity: Explain in two sentences why the sky is blue. | yes | 44 | 44 | 44 | Sunlight reaches Earth's atmosphere and is scattered in all  | Sunlight reaches Earth's atmosphere and is scattered in all  |
| sanity: Write a Python function is_prime(n) that returns T | yes | 42 | 42 | 42 | ```python def is_prime(n):     if n < 2:         return Fals | ```python def is_prime(n):     if n < 2:         return Fals |
| sanity: List the first eight prime numbers, separated by c | yes | 8 | 8 | 8 | 2, 3, 5, 7, 11, 13, 17, 19 | 2, 3, 5, 7, 11, 13, 17, 19 |
| sanity: Translate to German: 'The weather is nice today an | yes | 12 | 12 | 12 | Das Wetter ist heute schön und wir werden zum See spazieren  | Das Wetter ist heute schön und wir werden zum See spazieren  |
| timing 976 tokens, run 1 | no | 30 | 48 | 47 | The provided text consists of excerpts from Python documenta | The provided text consists of excerpts from Python documenta |
| timing 996 tokens, run 2 | no | 23 | 57 | 47 | The provided text is a disjointed compilation of excerpts fr | The provided text is a disjointed compilation of excerpts fr |
| timing 1055 tokens, run 3 | no | 14 | 67 | 64 | The provided text is a fragmented compilation of documentati | The provided text is a fragmented compilation of documentati |
| timing 4557 tokens, run 1 | no | 8 | 70 | 66 | The provided text is a fragmented compilation of Python docu | The provided text is a fragmented compilation of disparate t |
| timing 4654 tokens, run 2 | no | 9 | 62 | 50 | The provided text is a fragmented compilation of Python lang | The provided text is a fragmented compilation of Python docu |
| timing 4502 tokens, run 3 | no | 14 | 70 | 58 | The provided text is a fragmented compilation of Python docu | The provided text is a fragmented compilation of Python docu |
| timing 16268 tokens, run 1 | no | 29 | 62 | 60 | The provided text is a fragmented compilation of Python docu | The provided text is a fragmented compilation of Python docu |
| timing 16146 tokens, run 2 | no | 27 | 69 | 71 | The provided text is a fragmented compilation of disparate t | The provided text is a fragmented compilation of disparate t |
| timing 16047 tokens, run 3 | no | 12 | 64 | 61 | The provided text is a fragmented compilation of Python lang | The provided text is a fragmented compilation of Python lang |

5 of 14 answers identical. Mean share of the shorter answer that agrees before the first difference: 57%.
