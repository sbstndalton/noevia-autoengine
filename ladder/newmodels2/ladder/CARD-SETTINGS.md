# Model-card settings against what our tests used

Written 2026-11-18 01:45Z (20:45 Eastern, 17 Nov). Answers the owner's question: "did you use the hugging face model page recommended settings for the model?"

Plain answer: no. Every ladder quality run used greedy decoding (temperature 0), thinking off (`--reasoning off`), 32K context and 2,048-8,192 output tokens. We chose this on purpose, so that two quants of one model differ only in the file. But no model card recommends it. Most of these models think by default, and Flint cannot switch thinking off at all. Quant choices made under greedy decoding stay valid as comparisons. The absolute scores, and comparisons between different models, may not match how the models are meant to run.

Sources: the original lab's Hugging Face card for each model (linked), plus the Unsloth docs where they add llama.cpp flags. Checked 2026-11-17. Card text is quoted as data.

## What each card says

### LiquidAI LFM3-1.7B ([card](https://huggingface.co/LiquidAI/LFM3-1.7B))
- Sampling: "**General** (chat, tool use, agents, coding): `temperature=0.1,top_k=50, repetition_penalty=1.1`" and "**Math & STEM**: `temperature=1.0, top_p=0.95, top_k=20`". `generation_config.json` gives 0.1 / 50 / 1.1. The GGUF card command is `--temp 0.1 --top-k 50 --repeat-penalty 1.1`. No min_p.
- Thinking: "Reasoning is enabled by default. You can set `enable_thinking=False` to disable thinking traces, but this behavior can be inconsistent, especially for reasoning-heavy tasks." "Reasoning from turns before the latest user message is removed unless `preserve_thinking=True`."
- Max output: no figure. The quick start uses `max_new_tokens=2048`. The evals ran with "no output limit other than the context length".
- Context: "256K tokens (input + output)".
- Template: XML tool calls (`<tool_call><function=…><parameter=…>`). "`function.arguments` must be a Python mapping". For llama.cpp, "use a GGUF with the current chat template or load it with `--chat-template-file`". The card warns the model is "not recommended for agentic coding or complex multi-step reasoning".

### Qwen3.5-4B and Qwen3.5-9B ([4B card](https://huggingface.co/Qwen/Qwen3.5-4B), [9B card](https://huggingface.co/Qwen/Qwen3.5-9B); identical)
- "Thinking mode for general tasks: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`"
- "Thinking mode for precise coding tasks (e.g., WebDev): `temperature=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`"
- "Instruct (or non-thinking) mode for general tasks: `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`"
- "Instruct (or non-thinking) mode for reasoning tasks: `temperature=1.0`, `top_p=1.0`, `top_k=40`, `min_p=0.0`, `presence_penalty=2.0`, `repetition_penalty=1.0`"
- Thinking: "Qwen3.5 models operate in thinking mode by default". Switch off with `chat_template_kwargs: {"enable_thinking": false}`. "Qwen3.5 does not officially support the soft switch of Qwen3, i.e., `/think` and `/nothink`." Conflict: the [Unsloth docs](https://unsloth.ai/docs/models/qwen3.5) say "For Qwen3.5 0.8B, 2B, 4B and 9B, reasoning is disabled by default". Always set the switch explicitly, and check `reasoning_chars` in the run's probe.json.
- Max output: "32,768 tokens for most queries … math and programming competitions … 81,920 tokens."
- Context: "262,144 natively", extensible by YaRN, which we do not use.
- Template: "historical model output should only include the final output part and does not need to include the thinking content" (the template does this). Tool calls in qwen3_coder XML style.

### Qwen3.6-35B-A3B ([card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B))
- Thinking general and thinking precise coding: same values as Qwen3.5 (1.0 / 0.95 / 20 / 0.0 / presence 1.5, and 0.6 / presence 0.0 for coding).
- "Instruct (or non-thinking) mode: `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`". There is no separate non-thinking reasoning set.
- Thinking is on by default, switched off with `enable_thinking: false`. There is a new `preserve_thinking` (default off).
- Max output 32,768 / 81,920. Context 262,144. The card says to keep "a context length of at least 128K tokens to preserve thinking capabilities."

### Qwen3.8-27B ([card](https://huggingface.co/Qwen/Qwen3.8-27B)) and Qwen3.8 Flash-Next ([card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next))
- "Thinking Mode: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`". Note presence 0.0, unlike 3.5 and 3.6.
- "Instruct (or non-thinking) mode: `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`".
- Thinking: "Thinking mode is on by default and can be disabled per request" (`enable_thinking`). `reasoning_effort` takes "`xhigh` (default) … `medium` … `low`". "`preserve_thinking` is enabled by default". The card also says "lower reasoning effort does not always reduce overall task completion time." [Unsloth](https://unsloth.ai/docs/models/qwen3.8) examples use `reasoning_effort: medium`.
- Max output: "Reasoning Content: … 262,144 tokens. Final Response: … 131,072 tokens."
- Context: 262,144 native.
- [ISTA's Flash-Next card](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) adds no sampling changes. Its Coder numbers are "measured at xhigh reasoning effort". Its run notes: `-lm mmap --lazy-mode on`, so the n-gram shard stays on disk.

### Google Gemma 4: E4B, 12B, 26B A4B, 31B ([31B card](https://huggingface.co/google/gemma-4-31B-it), [12B QAT card](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf), [prompt format](https://gemma.ai/get-started/prompt-formatting/))
- "Use the following standardized sampling configuration across all use cases: `temperature=1.0` `top_p=0.95` `top_k=64`." The values are the same for thinking and non-thinking. min_p and repetition penalty are not mentioned.
- Thinking: "Thinking is enabled by including the `<|think|>` token at the start of the system prompt. To disable thinking, remove the token." In llama-server this is the `enable_thinking` template kwarg (Unsloth: `--chat-template-kwargs '{"enable_thinking":true}'`; llama-cli "might not work reliably"). With thinking off, "For all models except for the E2B and E4B variants … the model will still generate the tags but with an empty thought block". 26B and 31B may produce a thought channel even when thinking is off.
- History: "Thoughts from previous model turns must *not be added* … with the exception of tool call turns where thinking content should be preserved."
- Max output: no recommendation. The examples use `max_new_tokens=1024`.
- Context: "128K tokens" for E4B; "256K tokens" for 12B, 26B A4B and 31B.
- Template: native system role; tool calls use `<|tool_call>call:name{…}<tool_call|>`, with strings in `<|"|>`. Images go before text.

### NVIDIA Nemotron 3.5 Bolt 74B A9B ([24GB GGUF card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF))
- "Recommended Sampling | Text: temperature 1.0, top_p 0.95". The values are the same with reasoning on and off. No top_k, min_p or penalties.
- Thinking: "Set `enable_thinking` to `False` to disable reasoning. For medium reasoning effort, use `{"enable_thinking": True, "medium_effort": True}`. Reasoning tokens and the final answer share the `max_tokens` budget."
- Max output: the examples use `max_tokens=16384` and treat `finish_reason == "length"` as an error.
- Context: "Up to 256K tokens". Recipes use `--jinja --flash-attn on`. vLLM uses the `qwen3_coder` tool parser.

### Flint Preview, RecursiveSI ([card](https://huggingface.co/RecursiveSI/flint))
- "Temperature | 1.0 ; Top-p / top-k | 0.95 / 20". The GGUF cards add `--min-p 0`. No penalties.
- Thinking: no switch exists. It always reasons. The card says "preserve returned `reasoning_content` in conversation history."
- Max output: "Output budget for hard problems | At least 32768 tokens, including reasoning." The bundled agent configs use "a configurable 65,536-token generation budget".
- Context: "262,144 tokens, including prompt and generated output."
- Recursive's llama.cpp line: `-c 262144 -np 1 -fa on -ctk f16 -ctv f16 --jinja --temp 1 --top-p 0.95 --top-k 20 --min-p 0`.

## What our tests used against what the card says

Ours, for every ladder quality run (`bin/run-model.sh` defaults, `suite.conf`, `tasks/evaltasks.py`): `--temperature 0` (greedy), `--seed 42`, `--reasoning off`, CTX 32768. Output caps: mmlu_pro 2048, gpqa 3072, ifeval 2048, humaneval 2048, mbpp 2048, math 4096, math_tools 4096, humaneval_tools 4096, svg_art 8192. llama-server's own defaults apply to anything the request does not set (top_k 40, top_p 0.95, min_p 0.05, repeat_penalty 1.0); at temperature 0 they do not matter.

| Model (picked quant) | Card temp / top_p / top_k / min_p / presence / repeat | Card default mode | Card max output | Card ctx | Ours | Biggest gap |
|---|---|---|---|---|---|---|
| LFM3-1.7B (Q4_K_M) | general 0.1 / - / 50 / - / - / 1.1; math 1.0 / 0.95 / 20 | reasoning on | none (2048 in example) | 256K | 0 greedy, off, 32K | we ran with thinking off; the card says off is "inconsistent" |
| Qwen3.5-4B (UD-Q6_K_XL), 9B (UD-Q4_K_XL) | thinking 1.0 / 0.95 / 20 / 0 / 1.5 / 1.0; non-thinking 0.7 / 0.8 / 20 / 0 / 1.5 / 1.0 | thinking on | 32,768 (81,920 hard) | 262K | same | thinking off, no presence penalty, caps 16x below card |
| Qwen3.6-35B-A3B (UD-Q4_K_XL) | thinking as 3.5; non-thinking 0.7 / 0.8 / 20 / 0 / 1.5 | thinking on | 32,768 / 81,920 | 262K (keep ≥128K) | same (tranche 3, not run yet) | as above |
| Qwen3.8-27B (open) | thinking 1.0 / 0.95 / 20 / 0 / 0.0 / 1.0; non-thinking 0.7 / 0.8 / 20 / 0 / 1.5 | thinking on, effort xhigh | reasoning 262,144 + answer 131,072 | 262K | same (campaign rows also greedy) | thinking off |
| Flash-Next (IQ3_XXS) | as 27B | thinking on, effort xhigh | as 27B | 262K | same (campaign confs set card sampling and then `SAMPLE=""`) | thinking off |
| Gemma 4 E4B QAT, 12B, 26B, 31B | 1.0 / 0.95 / 64 / - / - / - | thinking off unless `<|think|>` | none (1024 in example) | 128K (E4B), 256K | 0 greedy, off, 32K | only the sampling differs; thinking-off is a supported mode |
| Bolt-74B (undecided) | 1.0 / 0.95 / - / - / - / - | per template, `enable_thinking` | 16,384 in examples | 256K | same | thinking off, caps 5-8x below examples |
| Flint (UD-Q4_K_XL) | 1.0 / 0.95 / 20 / 0 | always thinks | ≥32,768 | 262K | greedy; thinks anyway, but with 2-8K caps | **caps**: answers get cut off mid-thought. This is the likely cause of the "false Q8 drop" (LADDER.md rule 6). |

Two mechanical gaps found while checking:
1. **top_k and min_p never reach the server through `SAMPLE`.** Inspect's OpenAI provider sends only temperature, top_p, presence/frequency penalty, seed and max_tokens (`inspect_ai/model/_openai.py`, `openai_completion_params`). So the old campaign confs that set `SAMPLE="… --top-k 20"` never applied top_k, and llama-server used its default top_k 40 and min_p 0.05. Card top_k, min_p and repeat penalty must be set as llama-server flags (`EXTRA_SERVER="--top-k 20 --min-p 0 --repeat-penalty 1.0"`) or through `--extra-body`.
2. **The task caps sit inside the tasks.** Inspect merges the CLI over the task's own `GenerateConfig` (`task.config.merge(...)`, `_eval/task/run.py`), so `--temperature` from `SAMPLE` overrides evaltasks.py's 0.0. Each max_tokens needs `--max-tokens` in `EXTRA_INSPECT`, which comes last on the command line and wins.

## Proposed step `--steps p1card` (not implemented)

Purpose: one P1 run per model, on the picked quant only, with the card's recommended settings in the card's default mode (thinking on wherever the card defaults to it). It answers "does the model rank and score the same when run as its makers intend?" It does not re-decide quants: quant comparisons stay greedy. It is sampled, single-epoch decoding on 8-15 items per task, so read differences under about 5 points as noise.

### Changes it needs

1. `bin/run-model.sh`: one line next to `REASONING_OVERRIDE`:
   `[ -n "${CTX_OVERRIDE:-}" ] && CTX=$CTX_OVERRIDE`. Without it the conf's CTX=32768 cannot hold a 32K answer plus the prompt.
2. `ladder/card-settings.tsv` (new): one row per conf prefix, with columns `SAMPLE | EXTRA_SERVER | REASONING`. Values are in the table below.
3. `ladder/run-step.sh`, new case:
   ```
   p1card) need_smoke
     IFS='|' read -r CS CX CR < <(awk -F'|' -v m="$MODEL" '$1!~/^#/ && index(m,$1)==1{print $2"|"$3"|"$4; exit}' "$LAD/card-settings.tsv" | sed 's/ *| */|/g')
     [ -n "$CS" ] || { log "no card row for $MODEL"; exit 2; }
     SAMPLE="$CS" EXTRA_SERVER="$CX" REASONING_OVERRIDE="$CR" CTX_OVERRIDE=65536 \
     TASK_TIMEOUT=21600 REQ_TIMEOUT=3600 EXTRA_INSPECT="--max-tokens 32768 --time-limit 3600" \
       bash "$RUNNER" "$MODEL" P1 ladder-p1card; rc=$?;;
   ```
   Write it as a new file and rename it over the old one: the queue may be running this script.
4. `ladder/queue-model.sh` budget lines: `p1card:0) echo "28800 300 2400";;` and `p1card:1) echo "43200 600 2400";;`.
5. Results go to `evals/results/runs/ladder-p1card/<conf>/`. `settings.txt` records `card: <SAMPLE>`. probe.json must show `reasoning_chars > 0` for every thinking-on model, or the run did not think and is void.

Why these numbers: 32,768 is the Qwen cards' "most queries" figure and Flint's minimum, and it is above Bolt's 16,384 example. CTX 65536 holds the prompt plus a full answer (llama-server `-np 1`, so the whole context is one slot). Every model that passed ctx-131072 on GPU1 can load 65536. Gemma 4 26B QAT on GPU1 alone and anything at 32K only keep `CTX_OVERRIDE=32768` with `--max-tokens 24576`. `--time-limit 3600` replaces the 600 s per-sample limit of math_tools and humaneval_tools. Thinking turns run several times longer.

### Settings per model (rows of card-settings.tsv)

| Conf (picked quant) | SAMPLE (sent per request) | EXTRA_SERVER (llama-server flags) | REASONING | Card note |
|---|---|---|---|---|
| ladder-lfm3-1.7b-q4 | `--temperature 0.1 --top-p 1.0` | `--top-k 50 --min-p 0 --repeat-penalty 1.1` | on | card "General" set; top_p and min_p are not on the card, so we set them to the no-filter values transformers uses. The "Math & STEM" set (1.0 / 0.95 / 20) is per-task and cannot be applied in one P1 run. |
| ladder-qwen35-4b-q6, ladder-qwen35-9b-q4 | `--temperature 1.0 --top-p 0.95 --presence-penalty 1.5` | `--top-k 20 --min-p 0 --repeat-penalty 1.0` | on | "thinking mode for general tasks" |
| ladder-qwen36-35b-* (tranche 3) | `--temperature 1.0 --top-p 0.95 --presence-penalty 1.5` | `--top-k 20 --min-p 0 --repeat-penalty 1.0` (plus its `--fit on`) | on | as 3.5 |
| ladder-qwen38-27b-* | `--temperature 1.0 --top-p 0.95 --presence-penalty 0` | `--top-k 20 --min-p 0 --repeat-penalty 1.0` | on (effort default xhigh) | card default. xhigh can use very long reasoning; if the run passes its budget, record that and rerun with `--chat-template-kwargs {"reasoning_effort":"medium"}` (Unsloth's example) as a separate, labelled row |
| ladder-flashnext-* (both cards; owner's yes for GPU0 needed) | as 27B | as 27B, plus ISTA's `-lm mmap --lazy-mode on` if the engine has it | on | at 12-28 tok/s a thinking P1 may take 10 h or more; run it last |
| ladder-gemma4-e4b-qat-q4, ladder-gemma4-12b-*, ladder-gemma4-26b-* | `--temperature 1.0 --top-p 0.95` | `--top-k 64 --min-p 0` | on | Google's one set for all modes. min_p is not on the card; 0 turns off llama.cpp's default 0.05. Check that `--reasoning on` really inserts `<|think|>` (probe reasoning_chars). |
| ladder-bolt74b-* | `--temperature 1.0 --top-p 0.95` | `--top-k 0 --min-p 0` | on | card names no top_k or min_p; 0 turns both filters off |
| ladder-flint-q4 | `--temperature 1.0 --top-p 0.95` | `--top-k 20 --min-p 0` | on (always thinks) | the cheapest high-value run: same mode as before, only the sampling and the caps change |

Optional cheaper twin, `p1cardnt`: the same step with the card's non-thinking set and REASONING off. The Qwen sets are 0.7 / 0.8 / top_k 20 / presence 1.5; LFM3 and Gemma use the same values as above. The default caps are kept. It costs about the same as a normal P1 and separates the effect of sampling from the effect of thinking.

### Tasks that need more output tokens with thinking on
- Most at risk under today's caps: **gpqa** (3072), **mmlu_pro** (2048), **math** (4096) and **math_tools** (4096). Reasoning traces on these regularly run 4K to 30K tokens.
- **humaneval** and **mbpp** (2048): a thinking model often spends 2K or more before writing code. Today it would be cut off and scored wrong.
- **ifeval** (2048): short answers, but the thinking comes first.
- **humaneval_tools** (4096) and **math_tools** (4096, 600 s per sample): multi-turn tool use. The context grows with each turn, so these need both the larger CTX and the longer time limit.
- **svg_art** (8192): the least at risk, but thinking plus a full SVG still passes 8K.
- Every capped request still counts apart, as in LADDER.md rule 6. A model with many capped answers at 32,768 gets a note, not a lower score.
