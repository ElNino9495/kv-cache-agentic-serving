# MixKVQ study: llama-3.1-8b-instruct-real

Model unsloth/Llama-3.1-8B-Instruct, real targets, 1 pauses; peak memory 19.1 GiB; 0 min of pause processing.

## Pre-registered decision rules (verbatim)

- R1: mixkvq_k2.7 (MixKVQ keys at 2.7 average key bits, values uniform int2) beats uniform_int2: the 95% paired bootstrap CI of mean dNLL(mixkvq_k2.7) - dNLL(uniform_int2) over pauses lies entirely below 0. Reported with it, not part of the test: both rows' bytes and mixkvq_k2.7 - uniform_int3.
- R2 (memory saving): mixkvq_k2.3_vpast (MixKVQ keys at 2.3 average key bits + per-token value bits from past attention) is not worse than uniform_int3: the 95% CI upper bound of mean dNLL(mixkvq_k2.3_vpast) - dNLL(uniform_int3) is below +0.01, AND its bytes are below uniform_int3's on every pause.
- R3: past-attention value bits help on top of MixKVQ keys: the 95% CI of mean dNLL(mixkvq_k2.3_vpast) - dNLL(mixkvq_k2.3) lies entirely below 0.
- R4 (is a guesser worth building next): mean dNLL(mixkvq_k2.3_vpast) - mean dNLL(mixkvq_k2.3_voracle) is larger than 2 x the s.d. over pauses of noise_ctrl's dNLL. PASS = the oracle leaves room, a guesser may be built next; FAIL = stop guesser work.
- Judge R1-R4 only on the rows named in them; do not substitute a better-looking row (e.g. kushdp_* or erronly_*) after the fact.

- CIs are paired 95% bootstrap CIs over pauses (plot_gate.paired_ci: 2000 resamples, seed 0); means are over pauses; every comparison is within one job.
- Verdicts are taken on the real-target job (the gate's recorded next agent messages, <= 256 tokens). The self-target job (run 4's T=0.7 targets, <= 64 tokens) is tested the same way and reported for information only.
- Rows and algorithms are fixed in mixbits.py / run_mixbits.py before the run. MixKVQ's tiers come from global percentiles hitting 2.3 / 2.7 average key bits, not from the paper's thresholds (1.44, 0.79), and nothing is tuned on these pauses.

### Verdicts from this job (real targets)

- **R1: PASS**
  - mixkvq_k2.7 - uniform_int2 = -0.0299 [-0.0299, -0.0299]: CI entirely below 0 -> yes
  - (not tested) bytes: mixkvq_k2.7 0.2245, uniform_int2 0.2039, uniform_int3 0.2657 of bf16; mixkvq_k2.7 - uniform_int3 = +0.0296 [+0.0296, +0.0296]
- **R2: FAIL**
  - mixkvq_k2.3_vpast - uniform_int3 = +0.0289 [+0.0289, +0.0289]: CI upper < +0.01 -> no
  - bytes 0.2130 vs 0.2657 of bf16 (mean); fewer bytes on every pause -> yes
- **R3: PASS**
  - mixkvq_k2.3_vpast - mixkvq_k2.3 = -0.0081 [-0.0081, -0.0081]: CI entirely below 0 -> yes
- **R4: FAIL**
  - mean dNLL vpast - voracle = +0.0245; 2 x s.d.(noise_ctrl) = nan -> gap larger: no (stop guesser work)

## Quality

Controls: uniform_bf16 max |dNLL| 0.00e+00 (must be 0); noise_ctrl mean -0.0032, s.d. nan over pauses.

| row | mean dNLL | median dNLL | mean KL | top-1 | bytes / bf16 | key bits | value bits |
|---|---|---|---|---|---|---|---|
| uniform_bf16 | +0.0000 | +0.0000 | 0.0000 | 1.000 | 1.0000 | 16.000 | 16.000 |
| noise_ctrl | -0.0032 | -0.0032 | 0.0002 | 1.000 | 1.0000 | 16.000 | 16.000 |
| uniform_int2 | +0.0577 | +0.0577 | 0.0454 | 0.917 | 0.2039 | 2.000 | 2.000 |
| uniform_int3 | -0.0017 | -0.0017 | 0.0028 | 0.979 | 0.2657 | 3.000 | 3.000 |
| uniform_int4 | -0.0006 | -0.0006 | 0.0005 | 0.979 | 0.3276 | 4.000 | 4.000 |
| mixkvq_k2.3 | +0.0353 | +0.0353 | 0.0155 | 0.938 | 0.2130 | 2.300 | 2.000 |
| mixkvq_k2.7 | +0.0278 | +0.0278 | 0.0122 | 0.958 | 0.2245 | 2.700 | 2.000 |
| erronly_k2.3 | +0.0278 | +0.0278 | 0.0179 | 0.938 | 0.2130 | 2.300 | 2.000 |
| erronly_k2.7 | +0.0227 | +0.0227 | 0.0177 | 0.938 | 0.2245 | 2.700 | 2.000 |
| kushdp_k2.3 | +0.0253 | +0.0253 | 0.0107 | 0.938 | 0.2131 | 2.297 | 2.000 |
| kushdp_k2.7 | +0.0209 | +0.0209 | 0.0111 | 0.958 | 0.2256 | 2.703 | 2.000 |
| mixkvq_k2.3_vpast | +0.0272 | +0.0272 | 0.0050 | 0.958 | 0.2130 | 2.300 | 1.977 |
| mixkvq_k2.3_voracle | +0.0027 | +0.0027 | 0.0017 | 0.958 | 0.2130 | 2.300 | 1.977 |

Paired differences (mean [95% CI] over pauses; wins / losses = pauses better / worse by more than 2 x s.d.(noise_ctrl) = nan):

| row | dNLL vs uniform_int2 | KL vs uniform_int2 | dNLL vs uniform_int3 | KL vs uniform_int3 | wins/losses vs int2 | wins/losses vs int3 |
|---|---|---|---|---|---|---|
| uniform_int2 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0594 [+0.0594, +0.0594] | +0.0426 [+0.0426, +0.0426] | 0 / 0 | 0 / 0 |
| uniform_int3 | -0.0594 [-0.0594, -0.0594] | -0.0426 [-0.0426, -0.0426] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 0 / 0 | 0 / 0 |
| uniform_int4 | -0.0584 [-0.0584, -0.0584] | -0.0450 [-0.0450, -0.0450] | +0.0011 [+0.0011, +0.0011] | -0.0023 [-0.0023, -0.0023] | 0 / 0 | 0 / 0 |
| mixkvq_k2.3 | -0.0224 [-0.0224, -0.0224] | -0.0300 [-0.0300, -0.0300] | +0.0370 [+0.0370, +0.0370] | +0.0127 [+0.0127, +0.0127] | 0 / 0 | 0 / 0 |
| mixkvq_k2.7 | -0.0299 [-0.0299, -0.0299] | -0.0332 [-0.0332, -0.0332] | +0.0296 [+0.0296, +0.0296] | +0.0094 [+0.0094, +0.0094] | 0 / 0 | 0 / 0 |
| erronly_k2.3 | -0.0299 [-0.0299, -0.0299] | -0.0275 [-0.0275, -0.0275] | +0.0295 [+0.0295, +0.0295] | +0.0151 [+0.0151, +0.0151] | 0 / 0 | 0 / 0 |
| erronly_k2.7 | -0.0350 [-0.0350, -0.0350] | -0.0278 [-0.0278, -0.0278] | +0.0245 [+0.0245, +0.0245] | +0.0149 [+0.0149, +0.0149] | 0 / 0 | 0 / 0 |
| kushdp_k2.3 | -0.0324 [-0.0324, -0.0324] | -0.0348 [-0.0348, -0.0348] | +0.0270 [+0.0270, +0.0270] | +0.0079 [+0.0079, +0.0079] | 0 / 0 | 0 / 0 |
| kushdp_k2.7 | -0.0368 [-0.0368, -0.0368] | -0.0343 [-0.0343, -0.0343] | +0.0227 [+0.0227, +0.0227] | +0.0083 [+0.0083, +0.0083] | 0 / 0 | 0 / 0 |
| mixkvq_k2.3_vpast | -0.0305 [-0.0305, -0.0305] | -0.0405 [-0.0405, -0.0405] | +0.0289 [+0.0289, +0.0289] | +0.0022 [+0.0022, +0.0022] | 0 / 0 | 0 / 0 |
| mixkvq_k2.3_voracle | -0.0550 [-0.0550, -0.0550] | -0.0438 [-0.0438, -0.0438] | +0.0045 [+0.0045, +0.0045] | -0.0011 [-0.0011, -0.0011] | 0 / 0 | 0 / 0 |

## Timing (upper bounds)

- All times: one A40, plain PyTorch (unfused quantize -> dequantize, no bit packing, no custom kernels), so they are upper bounds for a packed implementation. pause_work = past_attn (vpast rows only) + alloc + quant + offload: the work that must finish before the tool returns. If it does not fit, the extra time before the first reply token is max(0, pause_work - pause). reload (host -> device) happens after the pause for every scheme and is shown separately.

Per step, median / p90 / max over pauses (ms):

| row | past_attn | alloc | quant | offload | pause_work | reload |
|---|---|---|---|---|---|---|
| uniform_bf16 | n/a | 0 / 0 / 0 | 7 / 7 / 7 | 85 / 85 / 85 | 92 / 92 / 92 | 92 / 92 / 92 |
| noise_ctrl | n/a | 0 / 0 / 0 | 7 / 7 / 7 | 85 / 85 / 85 | 92 / 92 / 92 | 92 / 92 / 92 |
| uniform_int2 | n/a | 0 / 0 / 0 | 117 / 117 / 117 | 16 / 16 / 16 | 133 / 133 / 133 | 18 / 18 / 18 |
| uniform_int3 | n/a | 0 / 0 / 0 | 117 / 117 / 117 | 22 / 22 / 22 | 139 / 139 / 139 | 23 / 23 / 23 |
| uniform_int4 | n/a | 0 / 0 / 0 | 117 / 117 / 117 | 27 / 27 / 27 | 144 / 144 / 144 | 29 / 29 / 29 |
| mixkvq_k2.3 | n/a | 95 / 95 / 95 | 146 / 146 / 146 | 17 / 17 / 17 | 258 / 258 / 258 | 19 / 19 / 19 |
| mixkvq_k2.7 | n/a | 11 / 11 / 11 | 118 / 118 / 118 | 19 / 19 / 19 | 147 / 147 / 147 | 20 / 20 / 20 |
| erronly_k2.3 | n/a | 10 / 10 / 10 | 118 / 118 / 118 | 19 / 19 / 19 | 148 / 148 / 148 | 19 / 19 / 19 |
| erronly_k2.7 | n/a | 10 / 10 / 10 | 118 / 118 / 118 | 19 / 19 / 19 | 147 / 147 / 147 | 20 / 20 / 20 |
| kushdp_k2.3 | n/a | 557 / 557 / 557 | 117 / 117 / 117 | 18 / 18 / 18 | 691 / 691 / 691 | 19 / 19 / 19 |
| kushdp_k2.7 | n/a | 530 / 530 / 530 | 117 / 117 / 117 | 20 / 20 / 20 | 667 / 667 / 667 | 20 / 20 / 20 |
| mixkvq_k2.3_vpast | 2981 / 2981 / 2981 | 723 / 723 / 723 | 118 / 118 / 118 | 17 / 17 / 17 | 3839 / 3839 / 3839 | 19 / 19 / 19 |
| mixkvq_k2.3_voracle | n/a | 704 / 704 / 704 | 118 / 118 / 118 | 17 / 17 / 17 | n/a | 19 / 19 / 19 |

Fits inside the pause (pauses whose step time <= their own recorded pause, of the pauses with a timing; share of all recorded pauses at least as long, averaged over this row's pause times), and the extra time before the first reply token when it does not fit:

| row | alloc fits | quant fits | offload fits | pause_work fits | pause_work vs all 719 | extra ms: mean / median / p90 / max |
|---|---|---|---|---|---|---|
| uniform_bf16 | 1/1 | 1/1 | 1/1 | 1/1 | 100% | 0 / 0 / 0 / 0 |
| uniform_int2 | 1/1 | 1/1 | 1/1 | 1/1 | 98% | 0 / 0 / 0 / 0 |
| uniform_int3 | 1/1 | 1/1 | 1/1 | 1/1 | 95% | 0 / 0 / 0 / 0 |
| uniform_int4 | 1/1 | 1/1 | 1/1 | 0/1 | 80% | 3 / 3 / 3 / 3 |
| mixkvq_k2.3 | 1/1 | 0/1 | 1/1 | 0/1 | 27% | 116 / 116 / 116 / 116 |
| mixkvq_k2.7 | 1/1 | 1/1 | 1/1 | 0/1 | 67% | 6 / 6 / 6 / 6 |
| erronly_k2.3 | 1/1 | 1/1 | 1/1 | 0/1 | 67% | 6 / 6 / 6 / 6 |
| erronly_k2.7 | 1/1 | 1/1 | 1/1 | 0/1 | 67% | 6 / 6 / 6 / 6 |
| kushdp_k2.3 | 0/1 | 1/1 | 1/1 | 0/1 | 14% | 550 / 550 / 550 / 550 |
| kushdp_k2.7 | 0/1 | 1/1 | 1/1 | 0/1 | 16% | 526 / 526 / 526 / 526 |
| mixkvq_k2.3_vpast | 0/1 | 1/1 | 1/1 | 0/1 | 4% | 3698 / 3698 / 3698 / 3698 |
| mixkvq_k2.3_voracle | 0/1 | 1/1 | 1/1 | n/a | n/a | n/a |

## Recorded tool pauses

- Pause = the tool message's `extra.timestamp` minus the preceding assistant message's `extra.timestamp` in the raw recordings (data/swe/raw/*.traj.json: the 10 mini-SWE-agent runs on SWE-bench Verified in data.INSTANCES, from john-b-yang/20260901_mini-v2.4.2_gemini-3-5-flash). The assistant timestamp is taken when the model's response is logged, the tool timestamp when the command's output is logged, so the gap is the command's run time in the SWE-bench Docker container plus harness overhead (commands time out at 60 s). Every assistant message issues exactly one command and is followed by exactly one tool message (719 pairs; the 10 final assistant messages end in `exit`). Gate turn k = the k-th assistant -> tool pair, as in data.conversation.
- These durations were measured on the machine that made the recordings, not on ours. 'Fits inside the pause' compares each pause's timed work with its own recorded pause; the share of all 719 recorded pauses that are at least as long is given too.
- All recorded: 719 pauses: min 0.129 s, p10 0.141, median 0.153, p90 1.255, p99 51.194, max 60.11 s.
- This job's pauses: 1 pauses: min 0.141 s, p10 0.141, median 0.141, p90 0.141, p99 0.141, max 0.14 s.

## Settings

- MixKVQ tiers: global percentiles of A = I x S over every (layer, KV head, 128-token block, channel), set so the token-weighted average key code bits are 2.3 or 2.7 (bf16 counted as 16). The paper's thresholds (tau_BF16, tau_INT4) = (1.44, 0.79) were tuned with Optuna on GSM8K for R1-Distill-Llama-8B and are not used. The paper does not give the split between tiers: half of the bits above int2 go to bf16 channels, half to int4.
- I = mean |query| after RoPE per channel over every history query (the running accumulator of the paper's App. D.2, read at quantization time, which in this design is the pause), summed over the 4 query heads of each KV head. S = the channel's range over each 128-token block (the paper's residual length R = 128).
- Quantization groups: keys per channel over 16-token blocks, values per token (the gate's layout; the paper uses G = 32). bf16 everywhere: block 0 (16 tokens), the last 64 tokens and the partial tail block (the gate's pins; the paper's ablations use 32 sink tokens and R = 128). Values are uniform int2 in mixkvq_*, as in the paper.
- Bytes include fp16 scale + zero per quantized group, the bf16 channels' raw values, MixKVQ's tier map (2 bits per channel per head per 128-token block), Kush's bit map (3 bits per channel pair per head) and the 3-bit value tag per token and head (paid out of the value budget).
- Past attention: squared attention from the last 4096 history queries, divided by how many of them could see each token. Oracle: squared attention from the tool output and target queries (offline only).
