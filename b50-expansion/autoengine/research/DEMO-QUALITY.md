# Demo quality gate, live-20261114 (b50-opus-q, lead li73 §1)

Jobs 0042-0520 (04:11-04:30Z) and 0042-0521 (04:32-04:47Z), image `autoengine-llama:51da580-live`, tool
`tools/demo_quality.py` (tests `tests/test_demo_quality.py`). Raw per-arm JSON (G2 top-10 logprobs per position,
smoke answers, timings, host state) and server logs: `autoengine-b50q/state/demoq/` (kept, not deleted, so later
candidates can be compared against the same references: `demo_quality.py compare REF.json CAND.json --mode ...`).

Method per arm: one llama-server launch (container ae-run), G2 = the first 8 `bench.g2_prompts` x 256 tokens (or 3 x
512), greedy, ignore_eos, `n_probs` 10 (raw softmax, `post_sampling_probs` false), MTP head on unless noted; the
10-item smoke (chat, thinking off); pooled MTP acceptance from the server timings. Comparison over the aligned prefix up
to and including the first token difference: token identity, top-1 agreement, partial KL(ref||cand) (lower bound,
`quality.partial_kl`), max |logprob| difference on shared top-k tokens, and for each first divergence the reference's
top-2 gap (near-tie < 0.1). 27B = 041a config (tensor split, MTP n=2, `--cache-ram 0`). Flash-Next = 045d config
(ncm 42 -ts 26,22, MTP n=2) + `--memory 50g`, `cachectl prewarm` before each run.

## Verdict

| step | what | result | numbers |
|---|---|---|---|
| 1 | 27B flags-off reference (IQ4NL_NCOLS=0, B50LINK unset) | PASS | smoke 9/10, acceptance 0.729, 2 in-server repeats identical |
| 2 | 27B B50LINK=2 vs off | PASS | 8/8 prompts token-identical, max dlogprob 0.0, acceptance 0.729 = 0.729, smoke answers identical |
| 3 | 27B IQ4NL alone vs off | PASS | bit-identical: 8/8, max dlogprob 0.0, top-1 1.000, KL 0, acceptance equal, smoke 9 = 9 |
| 3 | 27B IQ4NL + B50LINK=2 (frozen config) vs off | PASS | bit-identical (as above) |
| 3b | 27B IQ4NL alone vs off, 3 x 512 (li72 MUST), MTP on | PASS | 3/3 identical, max dlogprob 0.0, acceptance 0.750 = 0.750, smoke 9 = 9 |
| 3b | same, MTP off | PASS | 3/3 identical, max dlogprob 0.0, smoke 9 = 9 |
| 4 | Flash-Next 50g, image flags (IQ4NL_NCOLS=1) vs off | PASS at the noise floor (identity is impossible, see below) | top-1 0.996, KL 0.00067, 3/8 identical, acceptance 0.811 -> 0.818, smoke 8 = 8 |
| 4 | Flash-Next A/A: the same config run twice | (floor) | top-1 0.997, KL 0.00077, 4/8 identical, max dlogprob 2.56, one divergence at gap 0.19, acceptance 0.818 / 0.810 |
| 5 | Flash-Next ncm34 -ts 41,8 --memory 56g vs ncm42 | quality PASS (counts only if autoengine's speed ABAB passes) | top-1 0.995 (>= 0.97), KL 0.0009 (<= 0.02), acceptance 0.818 -> 0.796 (-2.7 %, within 5 %), smoke 8 = 8 |
| 6 | Flash-Next 1 needle @32K (28,969 tokens) | PASS on both | ncm42: correct (119 s); ncm34: correct (107 s) |

The 27B flags were active: G2 decode 24.1 (off) / 24.7 (link) / 27.1 (IQ4NL) / 27.7 (both) t/s.

## Findings

1. **IQ4_NL multi-column is bit-exact, not just close.** The 2..8-column kernel keeps the per-column summation order,
   so greedy output, logprobs and draft acceptance are unchanged. li73's warning ("ae-quick identity will falsely fail
   IQ4NL") does not apply: identity is the right test for this flag, and it passes.
2. **Flash-Next is not run-to-run deterministic** on the same image and the same config. This existed before: in
   autoengine's 0517 ABAB, B1 vs B2 (identical runs) differ at the first generated token on 12 of 24 prompts (top-1
   0.989, KL 0.0008), and so do A1 vs A2 on the hotx image. In my runs, first-token logprobs of the same prompt
   differ by up to 0.3 between identical launches (max 2.6 on a top-10 token deeper in the sequence). The differences
   start at the prefill logits, and short prompts are sometimes bit-identical, sometimes not, so it looks like a
   nondeterministic reduction or ordering in the prefill/offload path (CPU-expert MUL_MAT_ID offload or the
   multi-threaded CPU expert path), amplified by MoE top-k routing flips. Smoke, needle and acceptance are not
   affected. Backlog: find the source (run the same prompt twice in one server vs across restarts, `-t 1`,
   `GGML_OP_OFFLOAD_MIN_BATCH` high) before using identity gates on Flash-Next.
3. Step 4's three divergences with a reference top-2 gap above 0.1 (0.17, 0.18, 0.30) are inside that A/A noise (the A/A
   pair has one at 0.19 and logprob swings up to 2.6), so they are not attributed to the flag.

## Honest demo wording

- 27B: "The speed flags change no output. With them on and off, greedy output, token probabilities and draft acceptance
  are bit-identical (8 prompts x 256 tokens, 3 x 512 with and without the draft head, smoke 9/10)."
- Flash-Next: "Quality is checked against itself. It is not bit-reproducible from run to run (MoE routing near-ties),
  so we compare against the run-to-run spread. The flags and the ncm34 placement stay within it (top-1 agreement
  >= 99.5 %). The smoke test is unchanged at 8/10, and 1 needle at 32K was found. The 3-bit file scored 75.2 vs 76.8
  for the 4-bit file on a small older 4-task sample. Long-context quality beyond 1 needle at 32K was not measured,
  and coding quality was not compared."
