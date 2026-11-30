# MixKVQ study: rules fixed before the run

Written by `python -m experiments.gate.summarize_mixbits --write-rules` before any GPU job; every summary.md repeats these rules verbatim with its verdicts.

## Rules (verbatim)

- R1: mixkvq_k2.7 (MixKVQ keys at 2.7 average key bits, values uniform int2) beats uniform_int2: the 95% paired bootstrap CI of mean dNLL(mixkvq_k2.7) - dNLL(uniform_int2) over pauses lies entirely below 0. Reported with it, not part of the test: both rows' bytes and mixkvq_k2.7 - uniform_int3.
- R2 (memory saving): mixkvq_k2.3_vpast (MixKVQ keys at 2.3 average key bits + per-token value bits from past attention) is not worse than uniform_int3: the 95% CI upper bound of mean dNLL(mixkvq_k2.3_vpast) - dNLL(uniform_int3) is below +0.01, AND its bytes are below uniform_int3's on every pause.
- R3: past-attention value bits help on top of MixKVQ keys: the 95% CI of mean dNLL(mixkvq_k2.3_vpast) - dNLL(mixkvq_k2.3) lies entirely below 0.
- R4 (is a guesser worth building next): mean dNLL(mixkvq_k2.3_vpast) - mean dNLL(mixkvq_k2.3_voracle) is larger than 2 x the s.d. over pauses of noise_ctrl's dNLL. PASS = the oracle leaves room, a guesser may be built next; FAIL = stop guesser work.
- Judge R1-R4 only on the rows named in them; do not substitute a better-looking row (e.g. kushdp_* or erronly_*) after the fact.

## How they are tested

- CIs are paired 95% bootstrap CIs over pauses (plot_gate.paired_ci: 2000 resamples, seed 0); means are over pauses; every comparison is within one job.
- Verdicts are taken on the real-target job (the gate's recorded next agent messages, <= 256 tokens). The self-target job (run 4's T=0.7 targets, <= 64 tokens) is tested the same way and reported for information only.
- Rows and algorithms are fixed in mixbits.py / run_mixbits.py before the run. MixKVQ's tiers come from global percentiles hitting 2.3 / 2.7 average key bits, not from the paper's thresholds (1.44, 0.79), and nothing is tuned on these pauses.

## Timing claims

- All times: one A40, plain PyTorch (unfused quantize -> dequantize, no bit packing, no custom kernels), so they are upper bounds for a packed implementation. pause_work = past_attn (vpast rows only) + alloc + quant + offload: the work that must finish before the tool returns. If it does not fit, the extra time before the first reply token is max(0, pause_work - pause). reload (host -> device) happens after the pause for every scheme and is shown separately.

## Recorded tool pauses

- Pause = the tool message's `extra.timestamp` minus the preceding assistant message's `extra.timestamp` in the raw recordings (data/swe/raw/*.traj.json: the 10 mini-SWE-agent runs on SWE-bench Verified in data.INSTANCES, from john-b-yang/20260901_mini-v2.4.2_gemini-3-5-flash). The assistant timestamp is taken when the model's response is logged, the tool timestamp when the command's output is logged, so the gap is the command's run time in the SWE-bench Docker container plus harness overhead (commands time out at 60 s). Every assistant message issues exactly one command and is followed by exactly one tool message (719 pairs; the 10 final assistant messages end in `exit`). Gate turn k = the k-th assistant -> tool pair, as in data.conversation.
- These durations were measured on the machine that made the recordings, not on ours. 'Fits inside the pause' compares each pause's timed work with its own recorded pause; the share of all 719 recorded pauses that are at least as long is given too.
- All recorded: 719 pauses: min 0.129 s, p10 0.141, median 0.153, p90 1.255, p99 51.194, max 60.11 s.
- The gate's 31 pauses: 31 pauses: min 0.131 s, p10 0.143, median 0.171, p90 1.700, p99 51.194, max 51.19 s.

## Settings

- MixKVQ tiers: global percentiles of A = I x S over every (layer, KV head, 128-token block, channel), set so the token-weighted average key code bits are 2.3 or 2.7 (bf16 counted as 16). The paper's thresholds (tau_BF16, tau_INT4) = (1.44, 0.79) were tuned with Optuna on GSM8K for R1-Distill-Llama-8B and are not used. The paper does not give the split between tiers: half of the bits above int2 go to bf16 channels, half to int4.
- I = mean |query| after RoPE per channel over every history query (the running accumulator of the paper's App. D.2, read at quantization time, which in this design is the pause), summed over the 4 query heads of each KV head. S = the channel's range over each 128-token block (the paper's residual length R = 128).
- Quantization groups: keys per channel over 16-token blocks, values per token (the gate's layout; the paper uses G = 32). bf16 everywhere: block 0 (16 tokens), the last 64 tokens and the partial tail block (the gate's pins; the paper's ablations use 32 sink tokens and R = 128). Values are uniform int2 in mixkvq_*, as in the paper.
- Bytes include fp16 scale + zero per quantized group, the bf16 channels' raw values, MixKVQ's tier map (2 bits per channel per head per 128-token block), Kush's bit map (3 bits per channel pair per head) and the 3-bit value tag per token and head (paid out of the value budget).
- Past attention: squared attention from the last 4096 history queries, divided by how many of them could see each token. Oracle: squared attention from the tool output and target queries (offline only).
