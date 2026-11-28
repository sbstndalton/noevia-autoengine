# prodcheck2: embedding, reranker and CPU-only MoE presets, sycl against base11610

Images: sycl `autoengine-llama:5f60181-master`; base11610 `noevia-embed:b11610-n5`. Same args and models.ini copy as prodcheck (ladder/PRODCHECK.md). GPU1 only.

## Embedding

| Preset | Dim sycl / base11610 | Cosine per text (min) | related > unrelated (sycl / base11610) | Result |
|---|---|---|---|---|
| nomic-embed-text-v1 | 768 / 768 | 0.9990, 0.9992, 0.9990, 0.9989, 0.9990 (min 0.9989) | True / True | PASS |
| embeddinggemma-2-Q8_0 | [] / [] | n/a | n/a | NOT SERVED ON EITHER IMAGE (same as baseline, not a regression): {"error": {"code": 501, "message": "This server does not support embeddings. Start it with `--embeddings`", "type": "not_supported_error"}} |

Pairs checked: sourdough question vs sourdough instructions, and cat vs kitten, must both score above cat vs revenue. Pair cosines (bread, cat-kitten, cat-revenue) are in compare.json.

## Reranker

| Preset | Order sycl | Order base11610 | Max score diff | Result |
|---|---|---|---|---|
| qwen3-reranker-0.6b-q8_0 | no scores: /v1/rerank 501 {"error": {"code": 501, "message": "This server does not support reranking. Start it with `--reranking`", "type": "not_s; /rerank 501 {"error": {"code": 501, "message": "This server does not support reranking. Start it with `--reranking`", "type": "not_s | no scores: /v1/rerank 501 {"error": {"code": 501, "message": "This server does not support reranking. Start it with `--reranking`", "type": "not_s; /rerank 501 {"error": {"code": 501, "message": "This server does not support reranking. Start it with `--reranking`", "type": "not_s | n/a | NO RERANK ON EITHER IMAGE (same as baseline, not a regression) |

Documents 0 to 4: 0 and 4 are bread-baking steps, 2 is about starters, 1 and 3 are unrelated. Scores per document are in compare.json.

## CPU-only MoE presets (temperature 0, 64 tokens)

| Preset | Loads sycl / base11610 (s incl. load) | Decode tok/s sycl / base11610 | Text same | Result |
|---|---|---|---|---|
| Qwen3.6-35B-A3B-UD-Q4_K_XL | True / True (30.95 / 18.44) | 14.04 / 13.48 | False | PASS |
| gemma-4-26B_q4_0-it | True / True (19.13 / 18.77) | 20.14 / 20.17 | True | PASS |

Texts (content|reasoning):

Qwen3.6-35B-A3B-UD-Q4_K_XL text, sycl: "The three primary colors of light are red, green, and blue. Screens use them because these specific wavelengths can be combined in various intensities to stimulate the human eye's cone cells and create the perception of a wide spectrum of other colors.|"

Qwen3.6-35B-A3B-UD-Q4_K_XL text, base11610: "The three primary colors of light are red, green, and blue. Screens use them because these specific wavelengths can be combined in various intensities to stimulate the human eye's color receptors and create the perception of virtually any other color.|"

gemma-4-26B_q4_0-it text, sycl: 'The three primary colors of light are **red, green, and blue**.\n\nScreens use these colors because they can be combined in varying intensities to create the full spectrum of colors visible to the human eye.|'

gemma-4-26B_q4_0-it text, base11610: 'The three primary colors of light are **red, green, and blue**.\n\nScreens use these colors because they can be combined in varying intensities to create the full spectrum of colors visible to the human eye.|'

Overall: PASS
