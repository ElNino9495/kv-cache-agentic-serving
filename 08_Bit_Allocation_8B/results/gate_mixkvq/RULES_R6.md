# MixKVQ study (guess job, R6-R8): rules fixed before the run

Written by `python -m experiments.gate.summarize_mixbits --write-rules` before any GPU job; every summary.md repeats these rules verbatim with its verdicts.

## Rules (verbatim)

- R6 (does Kush's guesser help on the 8B): mixkvq_k2.3_vpastguess (Kush's final method: MixKVQ keys at 2.3 average key bits + per-token value bits from share(past attention) + share(guesser attention), 1-bit floor, the same byte budget; the 8B guesses for itself during the pause, 4 guesses x 32 tokens, top-p 0.95, half from the tool header and half from the assistant header) beats keys only: the 95% CI upper bound of mean dNLL(mixkvq_k2.3_vpastguess) - dNLL(mixkvq_k2.3) is below 0.
- R7 (memory saving with the guesser): mixkvq_k2.3_vpastguess is not worse than uniform_int3: the 95% CI upper bound of mean dNLL(mixkvq_k2.3_vpastguess) - dNLL(uniform_int3) is below +0.01, AND its bytes are below uniform_int3's on every pause.
- R8 (how much of the best case the guesser reaches): mixkvq_k2.3_vpastguess closes at least half of the gap from keys only to the best case: the 95% CI upper bound of mean [dNLL(mixkvq_k2.3_vpastguess) - (dNLL(mixkvq_k2.3) + dNLL(mixkvq_k2.3_voracle)) / 2] is below 0.
- Judge R6-R8 only on the rows named in them; do not substitute another row (mixkvq_k2.3_vguess, mixkvq_k2.3_vpast or mixkvq_k2.3_vpastguess_s1) after the fact. Timing is reported, not ruled on.

## How they are tested

- CIs are paired 95% bootstrap CIs over pauses (plot_gate.paired_ci: 2000 resamples, seed 0); means are over pauses; every row is rerun in the same job, so every comparison is within one run.
- The verdicts are taken on the real-target job (the gate's recorded next agent messages, <= 256 tokens). The self-target job (run 4's T=0.7 targets, <= 64 tokens) is tested the same way and reported for information only.
- Rows, guesser settings (Kush's Experiments/5: 4 x 32 tokens, top-p 0.95, seed 0 for the ruled rows) and algorithms are fixed in run_mixbits.py (--rows guess) before the run; nothing is tuned on these pauses. mixkvq_k2.3_vguess, mixkvq_k2.3_vpast and mixkvq_k2.3_vpastguess_s1 (guesser seed 1) are diagnostics.

## Timing claims

- All times: one A40, plain PyTorch (unfused quantize -> dequantize, no bit packing, no custom kernels), so they are upper bounds for a packed implementation. pause_work = past_attn (vpast rows only) + alloc + quant + offload: the work that must finish before the tool returns. If it does not fit, the extra time before the first reply token is max(0, pause_work - pause). reload (host -> device) happens after the pause for every scheme and is shown separately.
- guess = generating the 4 x 32 tokens with the 8B (plain transformers, one guess at a time, 132 forwards per seed) + computing their squared attention from captured queries (in a real system the attention would come out of the decode kernels). It is part of pause_work for the guess rows: the work must finish before the tool returns, or it delays the first reply token. Upper bounds.

## Recorded tool pauses

- Pause = the tool message's `extra.timestamp` minus the preceding assistant message's `extra.timestamp` in the raw recordings (data/swe/raw/*.traj.json: the 10 mini-SWE-agent runs on SWE-bench Verified in data.INSTANCES, from john-b-yang/20260901_mini-v2.4.2_gemini-3-5-flash). The assistant timestamp is taken when the model's response is logged, the tool timestamp when the command's output is logged, so the gap is the command's run time in the SWE-bench Docker container plus harness overhead (commands time out at 60 s). Every assistant message issues exactly one command and is followed by exactly one tool message (719 pairs; the 10 final assistant messages end in `exit`). Gate turn k = the k-th assistant -> tool pair, as in data.conversation.
- These durations were measured on the machine that made the recordings, not on ours. 'Fits inside the pause' compares each pause's timed work with its own recorded pause; the share of all 719 recorded pauses that are at least as long is given too.
- All recorded: 719 pauses: min 0.129 s, p10 0.141, median 0.153, p90 1.255, p99 51.194, max 60.11 s.
- The gate's 31 pauses: 31 pauses: min 0.131 s, p10 0.143, median 0.171, p90 1.700, p99 51.194, max 51.19 s.

## Settings

- Guesser (Kush's Experiments/5, ported): the 8B guesses for itself during the pause, starting from the exact bf16 history cache, without the real tool output. 4 guesses of 32 sampled tokens (top-p 0.95): 2 start with the tool header (imagine the tool output), 2 with the assistant header (imagine the next message). They run one after another on the shared history. Signal: squared attention from the 32 sampled tokens' queries over the history, summed over query heads per KV head and over guesses (Kush's importance). Seeds: per pause from (seed, instance, turn); seed 0 for vguess / vpastguess, seed 1 for vpastguess_s1. Guess texts in guesses.jsonl.
- Kush's final method: weight = share(past) + share(guess), share = each (layer, KV head)'s weights divided by their sum over the middle tokens. Past attention here is from the last 4096 history queries (as in the first job; Kush accumulated every past query over the replayed turns).
- Bit agreement with the best case (voracle): share of middle tokens (every layer and KV head) given the same value bits, and the mean |bit difference|, with the 1-bit floor on both sides (the rows that are run) and without it (0-6 bits on both sides, as in Kush's bit_agreement_summary.csv, where the guesser's 52-56% vs past attention's 30-37% come from). Agreement enters no rule.
- MixKVQ tiers: global percentiles of A = I x S over every (layer, KV head, 128-token block, channel), set so the token-weighted average key code bits are 2.3 or 2.7 (bf16 counted as 16). The paper's thresholds (tau_BF16, tau_INT4) = (1.44, 0.79) were tuned with Optuna on GSM8K for R1-Distill-Llama-8B and are not used. The paper does not give the split between tiers: half of the bits above int2 go to bf16 channels, half to int4.
- I = mean |query| after RoPE per channel over every history query (the running accumulator of the paper's App. D.2, read at quantization time, which in this design is the pause), summed over the 4 query heads of each KV head. S = the channel's range over each 128-token block (the paper's residual length R = 128).
- Quantization groups: keys per channel over 16-token blocks, values per token (the gate's layout; the paper uses G = 32). bf16 everywhere: block 0 (16 tokens), the last 64 tokens and the partial tail block (the gate's pins; the paper's ablations use 32 sink tokens and R = 128). Values are uniform int2 in mixkvq_*, as in the paper.
- Bytes include fp16 scale + zero per quantized group, the bf16 channels' raw values, MixKVQ's tier map (2 bits per channel per head per 128-token block), Kush's bit map (3 bits per channel pair per head) and the 3-bit value tag per token and head (paid out of the value budget).
- Past attention: squared attention from the last 4096 history queries, divided by how many of them could see each token. Oracle: squared attention from the tool output and target queries (offline only).
