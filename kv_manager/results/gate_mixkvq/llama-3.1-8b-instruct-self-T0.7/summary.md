# MixKVQ study: llama-3.1-8b-instruct-self-T0.7

Model unsloth/Llama-3.1-8B-Instruct, self targets, 31 pauses, run id 20261130-124941-self; peak memory 32.5 GiB; 14 min of pause processing.

## Pre-registered decision rules (verbatim)

- R1: mixkvq_k2.7 (MixKVQ keys at 2.7 average key bits, values uniform int2) beats uniform_int2: the 95% paired bootstrap CI of mean dNLL(mixkvq_k2.7) - dNLL(uniform_int2) over pauses lies entirely below 0. Reported with it, not part of the test: both rows' bytes and mixkvq_k2.7 - uniform_int3.
- R2 (memory saving): mixkvq_k2.3_vpast (MixKVQ keys at 2.3 average key bits + per-token value bits from past attention) is not worse than uniform_int3: the 95% CI upper bound of mean dNLL(mixkvq_k2.3_vpast) - dNLL(uniform_int3) is below +0.01, AND its bytes are below uniform_int3's on every pause.
- R3: past-attention value bits help on top of MixKVQ keys: the 95% CI of mean dNLL(mixkvq_k2.3_vpast) - dNLL(mixkvq_k2.3) lies entirely below 0.
- R4 (is a guesser worth building next): mean dNLL(mixkvq_k2.3_vpast) - mean dNLL(mixkvq_k2.3_voracle) is larger than 2 x the s.d. over pauses of noise_ctrl's dNLL. PASS = the oracle leaves room, a guesser may be built next; FAIL = stop guesser work.
- Judge R1-R4 only on the rows named in them; do not substitute a better-looking row (e.g. kushdp_* or erronly_*) after the fact.

- CIs are paired 95% bootstrap CIs over pauses (plot_gate.paired_ci: 2000 resamples, seed 0); means are over pauses; every comparison is within one job.
- Verdicts are taken on the real-target job (the gate's recorded next agent messages, <= 256 tokens). The self-target job (run 4's T=0.7 targets, <= 64 tokens) is tested the same way and reported for information only.
- Rows and algorithms are fixed in mixbits.py / run_mixbits.py before the run. MixKVQ's tiers come from global percentiles hitting 2.3 / 2.7 average key bits, not from the paper's thresholds (1.44, 0.79), and nothing is tuned on these pauses.

### Verdicts from this job (self targets; for information only)

- **R1: PASS**
  - mixkvq_k2.7 - uniform_int2 = -0.0104 [-0.0181, -0.0024]: CI entirely below 0 -> yes
  - (not tested) bytes: mixkvq_k2.7 0.2210, uniform_int2 0.2004, uniform_int3 0.2625 of bf16; mixkvq_k2.7 - uniform_int3 = +0.0206 [+0.0118, +0.0296]
- **R2: FAIL**
  - mixkvq_k2.3_vpast - uniform_int3 = +0.0202 [+0.0086, +0.0325]: CI upper < +0.01 -> no
  - bytes 0.2095 vs 0.2625 of bf16 (mean); fewer bytes on every pause -> yes
- **R3: FAIL**
  - mixkvq_k2.3_vpast - mixkvq_k2.3 = -0.0007 [-0.0090, +0.0090]: CI entirely below 0 -> no
- **R4: PASS**
  - mean dNLL vpast - voracle = +0.0203; 2 x s.d.(noise_ctrl) = 0.0065 -> gap larger: yes (room for a guesser)

## Quality

Controls: uniform_bf16 max |dNLL| 0.00e+00 (must be 0); noise_ctrl mean +0.0002, s.d. 0.0032 over pauses.

| row | mean dNLL | median dNLL | mean KL | top-1 | bytes / bf16 | key bits | value bits |
|---|---|---|---|---|---|---|---|
| uniform_bf16 | +0.0000 | +0.0000 | 0.0000 | 1.000 | 1.0000 | 16.000 | 16.000 |
| noise_ctrl | +0.0002 | +0.0006 | 0.0003 | 0.995 | 1.0000 | 16.000 | 16.000 |
| uniform_int2 | +0.0347 | +0.0251 | 0.0295 | 0.946 | 0.2004 | 2.000 | 2.000 |
| uniform_int3 | +0.0037 | +0.0054 | 0.0033 | 0.985 | 0.2625 | 3.000 | 3.000 |
| uniform_int4 | -0.0002 | +0.0001 | 0.0009 | 0.994 | 0.3246 | 4.000 | 4.000 |
| mixkvq_k2.3 | +0.0246 | +0.0184 | 0.0178 | 0.962 | 0.2095 | 2.300 | 2.000 |
| mixkvq_k2.7 | +0.0243 | +0.0220 | 0.0161 | 0.964 | 0.2210 | 2.700 | 2.000 |
| erronly_k2.3 | +0.0295 | +0.0218 | 0.0196 | 0.959 | 0.2095 | 2.300 | 2.000 |
| erronly_k2.7 | +0.0248 | +0.0224 | 0.0169 | 0.962 | 0.2210 | 2.700 | 2.000 |
| kushdp_k2.3 | +0.0215 | +0.0164 | 0.0157 | 0.968 | 0.2096 | 2.297 | 2.000 |
| kushdp_k2.7 | +0.0201 | +0.0183 | 0.0150 | 0.967 | 0.2222 | 2.703 | 2.000 |
| mixkvq_k2.3_vpast | +0.0239 | +0.0116 | 0.0156 | 0.966 | 0.2095 | 2.300 | 1.977 |
| mixkvq_k2.3_voracle | +0.0037 | +0.0020 | 0.0033 | 0.983 | 0.2095 | 2.300 | 1.977 |

Paired differences (mean [95% CI] over pauses; wins / losses = pauses better / worse by more than 2 x s.d.(noise_ctrl) = 0.0065):

| row | dNLL vs uniform_int2 | KL vs uniform_int2 | dNLL vs uniform_int3 | KL vs uniform_int3 | wins/losses vs int2 | wins/losses vs int3 |
|---|---|---|---|---|---|---|
| uniform_int2 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0310 [+0.0199, +0.0427] | +0.0263 [+0.0214, +0.0317] | 0 / 0 | 3 / 26 |
| uniform_int3 | -0.0310 [-0.0427, -0.0199] | -0.0263 [-0.0317, -0.0214] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 26 / 3 | 0 / 0 |
| uniform_int4 | -0.0349 [-0.0468, -0.0237] | -0.0286 [-0.0341, -0.0236] | -0.0039 [-0.0087, +0.0009] | -0.0023 [-0.0031, -0.0018] | 24 / 1 | 14 / 6 |
| mixkvq_k2.3 | -0.0101 [-0.0175, -0.0019] | -0.0118 [-0.0150, -0.0090] | +0.0209 [+0.0118, +0.0308] | +0.0145 [+0.0116, +0.0180] | 20 / 6 | 2 / 20 |
| mixkvq_k2.7 | -0.0104 [-0.0181, -0.0024] | -0.0135 [-0.0174, -0.0100] | +0.0206 [+0.0118, +0.0296] | +0.0128 [+0.0100, +0.0160] | 18 / 6 | 3 / 21 |
| erronly_k2.3 | -0.0053 [-0.0117, +0.0013] | -0.0100 [-0.0127, -0.0075] | +0.0257 [+0.0159, +0.0356] | +0.0163 [+0.0130, +0.0202] | 18 / 7 | 2 / 21 |
| erronly_k2.7 | -0.0100 [-0.0176, -0.0020] | -0.0127 [-0.0161, -0.0095] | +0.0210 [+0.0122, +0.0300] | +0.0136 [+0.0109, +0.0167] | 19 / 8 | 4 / 22 |
| kushdp_k2.3 | -0.0132 [-0.0229, -0.0034] | -0.0138 [-0.0180, -0.0102] | +0.0177 [+0.0083, +0.0277] | +0.0125 [+0.0096, +0.0158] | 21 / 5 | 4 / 17 |
| kushdp_k2.7 | -0.0146 [-0.0236, -0.0056] | -0.0145 [-0.0185, -0.0108] | +0.0163 [+0.0077, +0.0253] | +0.0118 [+0.0091, +0.0149] | 21 / 4 | 6 / 17 |
| mixkvq_k2.3_vpast | -0.0108 [-0.0216, +0.0006] | -0.0139 [-0.0189, -0.0086] | +0.0202 [+0.0086, +0.0325] | +0.0124 [+0.0065, +0.0189] | 18 / 7 | 3 / 17 |
| mixkvq_k2.3_voracle | -0.0311 [-0.0446, -0.0185] | -0.0263 [-0.0318, -0.0214] | -0.0001 [-0.0070, +0.0063] | +0.0000 [-0.0010, +0.0009] | 23 / 3 | 7 / 8 |

## Timing (upper bounds)

- All times: one A40, plain PyTorch (unfused quantize -> dequantize, no bit packing, no custom kernels), so they are upper bounds for a packed implementation. pause_work = past_attn (vpast rows only) + alloc + quant + offload: the work that must finish before the tool returns. If it does not fit, the extra time before the first reply token is max(0, pause_work - pause). reload (host -> device) happens after the pause for every scheme and is shown separately.

Per step, median / p90 / max over pauses (ms):

| row | past_attn | alloc | quant | offload | pause_work | reload |
|---|---|---|---|---|---|---|
| uniform_bf16 | n/a | 0 / 0 / 0 | 13 / 24 / 25 | 170 / 326 / 356 | 182 / 350 / 381 | 179 / 344 / 364 |
| noise_ctrl | n/a | 0 / 0 / 0 | 13 / 24 / 25 | 175 / 334 / 340 | 188 / 358 / 365 | 179 / 344 / 364 |
| uniform_int2 | n/a | 0 / 0 / 0 | 223 / 431 / 455 | 34 / 63 / 70 | 256 / 497 / 525 | 35 / 67 / 71 |
| uniform_int3 | n/a | 0 / 0 / 0 | 223 / 431 / 455 | 44 / 84 / 92 | 270 / 516 / 546 | 46 / 88 / 94 |
| uniform_int4 | n/a | 0 / 0 / 0 | 223 / 431 / 455 | 55 / 102 / 114 | 276 / 533 / 569 | 57 / 110 / 116 |
| mixkvq_k2.3 | n/a | 19 / 35 / 67 | 225 / 434 / 458 | 36 / 66 / 74 | 280 / 538 / 570 | 36 / 70 / 74 |
| mixkvq_k2.7 | n/a | 19 / 35 / 37 | 226 / 434 / 459 | 38 / 71 / 78 | 283 / 543 / 574 | 38 / 74 / 78 |
| erronly_k2.3 | n/a | 18 / 35 / 37 | 225 / 433 / 458 | 35 / 67 / 73 | 281 / 537 / 567 | 36 / 70 / 74 |
| erronly_k2.7 | n/a | 18 / 35 / 37 | 225 / 434 / 458 | 38 / 72 / 76 | 282 / 541 / 568 | 38 / 74 / 79 |
| kushdp_k2.3 | n/a | 986 / 1878 / 1983 | 223 / 430 / 455 | 35 / 65 / 71 | 1244 / 2374 / 2509 | 36 / 70 / 74 |
| kushdp_k2.7 | n/a | 986 / 1877 / 1982 | 223 / 430 / 455 | 38 / 70 / 75 | 1245 / 2382 / 2512 | 39 / 75 / 79 |
| mixkvq_k2.3_vpast | 6110 / 12903 / 13573 | 1038 / 1886 / 1993 | 225 / 434 / 458 | 34 / 66 / 73 | 7410 / 15289 / 16098 | 36 / 70 / 74 |
| mixkvq_k2.3_voracle | n/a | 1036 / 1886 / 1993 | 225 / 434 / 458 | 35 / 68 / 74 | n/a | 36 / 70 / 74 |

Fits inside the pause (pauses whose step time <= their own recorded pause, of the pauses with a timing; share of all recorded pauses at least as long, averaged over this row's pause times), and the extra time before the first reply token when it does not fit:

| row | alloc fits | quant fits | offload fits | pause_work fits | pause_work vs all 719 | extra ms: mean / median / p90 / max |
|---|---|---|---|---|---|---|
| uniform_bf16 | 31/31 | 31/31 | 22/31 | 20/31 | 51% | 32 / 0 / 123 / 235 |
| uniform_int2 | 31/31 | 20/31 | 31/31 | 20/31 | 48% | 67 / 0 / 243 / 369 |
| uniform_int3 | 31/31 | 20/31 | 31/31 | 20/31 | 47% | 72 / 0 / 258 / 385 |
| uniform_int4 | 31/31 | 20/31 | 31/31 | 19/31 | 43% | 78 / 0 / 277 / 407 |
| mixkvq_k2.3 | 31/31 | 20/31 | 31/31 | 19/31 | 41% | 80 / 0 / 275 / 409 |
| mixkvq_k2.7 | 31/31 | 20/31 | 31/31 | 19/31 | 41% | 79 / 0 / 279 / 413 |
| erronly_k2.3 | 31/31 | 20/31 | 31/31 | 19/31 | 43% | 78 / 0 / 278 / 406 |
| erronly_k2.7 | 31/31 | 20/31 | 31/31 | 19/31 | 41% | 79 / 0 / 281 / 416 |
| kushdp_k2.3 | 4/31 | 20/31 | 31/31 | 4/31 | 10% | 865 / 672 / 1750 / 2258 |
| kushdp_k2.7 | 4/31 | 20/31 | 31/31 | 4/31 | 10% | 867 / 675 / 1755 / 2257 |
| mixkvq_k2.3_vpast | 4/31 | 20/31 | 31/31 | 2/31 | 4% | 7198 / 7029 / 12312 / 15224 |
| mixkvq_k2.3_voracle | 4/31 | 20/31 | 31/31 | n/a | n/a | n/a |

## Recorded tool pauses

- Pause = the tool message's `extra.timestamp` minus the preceding assistant message's `extra.timestamp` in the raw recordings (data/swe/raw/*.traj.json: the 10 mini-SWE-agent runs on SWE-bench Verified in data.INSTANCES, from john-b-yang/20260901_mini-v2.4.2_gemini-3-5-flash). The assistant timestamp is taken when the model's response is logged, the tool timestamp when the command's output is logged, so the gap is the command's run time in the SWE-bench Docker container plus harness overhead (commands time out at 60 s). Every assistant message issues exactly one command and is followed by exactly one tool message (719 pairs; the 10 final assistant messages end in `exit`). Gate turn k = the k-th assistant -> tool pair, as in data.conversation.
- These durations were measured on the machine that made the recordings, not on ours. 'Fits inside the pause' compares each pause's timed work with its own recorded pause; the share of all 719 recorded pauses that are at least as long is given too.
- All recorded: 719 pauses: min 0.129 s, p10 0.141, median 0.153, p90 1.255, p99 51.194, max 60.11 s.
- This job's pauses: 31 pauses: min 0.131 s, p10 0.143, median 0.171, p90 1.700, p99 51.194, max 51.19 s.

## Settings

- MixKVQ tiers: global percentiles of A = I x S over every (layer, KV head, 128-token block, channel), set so the token-weighted average key code bits are 2.3 or 2.7 (bf16 counted as 16). The paper's thresholds (tau_BF16, tau_INT4) = (1.44, 0.79) were tuned with Optuna on GSM8K for R1-Distill-Llama-8B and are not used. The paper does not give the split between tiers: half of the bits above int2 go to bf16 channels, half to int4.
- I = mean |query| after RoPE per channel over every history query (the running accumulator of the paper's App. D.2, read at quantization time, which in this design is the pause), summed over the 4 query heads of each KV head. S = the channel's range over each 128-token block (the paper's residual length R = 128).
- Quantization groups: keys per channel over 16-token blocks, values per token (the gate's layout; the paper uses G = 32). bf16 everywhere: block 0 (16 tokens), the last 64 tokens and the partial tail block (the gate's pins; the paper's ablations use 32 sink tokens and R = 128). Values are uniform int2 in mixkvq_*, as in the paper.
- Bytes include fp16 scale + zero per quantized group, the bf16 channels' raw values, MixKVQ's tier map (2 bits per channel per head per 128-token block), Kush's bit map (3 bits per channel pair per head) and the 3-bit value tag per token and head (paid out of the value budget).
- Past attention: squared attention from the last 4096 history queries, divided by how many of them could see each token. Oracle: squared attention from the tool output and target queries (offline only).
