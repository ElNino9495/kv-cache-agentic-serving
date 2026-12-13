# MixKVQ study: llama-3.1-8b-instruct-self-T0.7-guess

Model unsloth/Llama-3.1-8B-Instruct, self targets, 31 pauses, run id 20261130-152558-guess-self; peak memory 33.1 GiB; 20 min of pause processing.

## Pre-registered decision rules (verbatim)

- R6 (does Kush's guesser help on the 8B): mixkvq_k2.3_vpastguess (Kush's final method: MixKVQ keys at 2.3 average key bits + per-token value bits from share(past attention) + share(guesser attention), 1-bit floor, the same byte budget; the 8B guesses for itself during the pause, 4 guesses x 32 tokens, top-p 0.95, half from the tool header and half from the assistant header) beats keys only: the 95% CI upper bound of mean dNLL(mixkvq_k2.3_vpastguess) - dNLL(mixkvq_k2.3) is below 0.
- R7 (memory saving with the guesser): mixkvq_k2.3_vpastguess is not worse than uniform_int3: the 95% CI upper bound of mean dNLL(mixkvq_k2.3_vpastguess) - dNLL(uniform_int3) is below +0.01, AND its bytes are below uniform_int3's on every pause.
- R8 (how much of the best case the guesser reaches): mixkvq_k2.3_vpastguess closes at least half of the gap from keys only to the best case: the 95% CI upper bound of mean [dNLL(mixkvq_k2.3_vpastguess) - (dNLL(mixkvq_k2.3) + dNLL(mixkvq_k2.3_voracle)) / 2] is below 0.
- Judge R6-R8 only on the rows named in them; do not substitute another row (mixkvq_k2.3_vguess, mixkvq_k2.3_vpast or mixkvq_k2.3_vpastguess_s1) after the fact. Timing is reported, not ruled on.

- CIs are paired 95% bootstrap CIs over pauses (plot_gate.paired_ci: 2000 resamples, seed 0); means are over pauses; every row is rerun in the same job, so every comparison is within one run.
- The verdicts are taken on the real-target job (the gate's recorded next agent messages, <= 256 tokens). The self-target job (run 4's T=0.7 targets, <= 64 tokens) is tested the same way and reported for information only.
- Rows, guesser settings (Kush's Experiments/5: 4 x 32 tokens, top-p 0.95, seed 0 for the ruled rows) and algorithms are fixed in run_mixbits.py (--rows guess) before the run; nothing is tuned on these pauses. mixkvq_k2.3_vguess, mixkvq_k2.3_vpast and mixkvq_k2.3_vpastguess_s1 (guesser seed 1) are diagnostics.

### Verdicts from this job (self targets; for information only)

- **R6: PASS**
  - mixkvq_k2.3_vpastguess - mixkvq_k2.3 = -0.0088 [-0.0162, -0.0022]: CI upper < 0 -> yes
- **R7: FAIL**
  - mixkvq_k2.3_vpastguess - uniform_int3 = +0.0120 [+0.0049, +0.0196]: CI upper < +0.01 -> no
  - bytes 0.2095 vs 0.2625 of bf16 (mean); fewer bytes on every pause -> yes
- **R8: FAIL**
  - mixkvq_k2.3_vpastguess - (mixkvq_k2.3 + voracle) / 2 = +0.0011 [-0.0038, +0.0067]: CI upper < 0 -> no
  - (not tested) gap keys only - best case = +0.0200 [+0.0099, +0.0309]; closed by the guesser = +0.0088 [+0.0022, +0.0162] (44% of the mean gap)

## Quality

Controls: uniform_bf16 max |dNLL| 0.00e+00 (must be 0); noise_ctrl mean +0.0002, s.d. 0.0032 over pauses.

kvm.quant check: uniform maps through mixbits equal run_gate's uniform rows bit for bit on 31/31 pauses (every layer).

| row | mean dNLL | median dNLL | mean KL | top-1 | bytes / bf16 | key bits | value bits |
|---|---|---|---|---|---|---|---|
| uniform_bf16 | +0.0000 | +0.0000 | 0.0000 | 1.000 | 1.0000 | 16.000 | 16.000 |
| noise_ctrl | +0.0002 | +0.0006 | 0.0003 | 0.995 | 1.0000 | 16.000 | 16.000 |
| uniform_int2 | +0.0347 | +0.0251 | 0.0295 | 0.946 | 0.2004 | 2.000 | 2.000 |
| uniform_int3 | +0.0026 | +0.0041 | 0.0031 | 0.989 | 0.2625 | 3.000 | 3.000 |
| uniform_int4 | +0.0002 | +0.0006 | 0.0009 | 0.993 | 0.3246 | 4.000 | 4.000 |
| mixkvq_k2.3 | +0.0234 | +0.0219 | 0.0176 | 0.961 | 0.2095 | 2.300 | 2.000 |
| mixkvq_k2.3_vpast | +0.0238 | +0.0125 | 0.0154 | 0.966 | 0.2095 | 2.300 | 1.977 |
| mixkvq_k2.3_vguess | +0.0077 | +0.0091 | 0.0079 | 0.978 | 0.2095 | 2.300 | 1.977 |
| mixkvq_k2.3_vpastguess | +0.0145 | +0.0129 | 0.0107 | 0.971 | 0.2095 | 2.300 | 1.977 |
| mixkvq_k2.3_vpastguess_s1 | +0.0154 | +0.0085 | 0.0103 | 0.971 | 0.2095 | 2.300 | 1.977 |
| mixkvq_k2.3_voracle | +0.0034 | +0.0034 | 0.0031 | 0.983 | 0.2095 | 2.300 | 1.977 |

Paired differences (mean [95% CI] over pauses; wins / losses = pauses better / worse by more than 2 x s.d.(noise_ctrl) = 0.0065):

| row | dNLL vs uniform_int2 | KL vs uniform_int2 | dNLL vs uniform_int3 | KL vs uniform_int3 | wins/losses vs int2 | wins/losses vs int3 |
|---|---|---|---|---|---|---|
| uniform_int2 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0321 [+0.0210, +0.0440] | +0.0264 [+0.0215, +0.0318] | 0 / 0 | 3 / 25 |
| uniform_int3 | -0.0321 [-0.0440, -0.0210] | -0.0264 [-0.0318, -0.0215] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 25 / 3 | 0 / 0 |
| uniform_int4 | -0.0345 [-0.0463, -0.0234] | -0.0287 [-0.0342, -0.0236] | -0.0024 [-0.0066, +0.0019] | -0.0023 [-0.0030, -0.0017] | 25 / 2 | 12 / 5 |
| mixkvq_k2.3 | -0.0113 [-0.0181, -0.0042] | -0.0119 [-0.0150, -0.0093] | +0.0208 [+0.0118, +0.0305] | +0.0145 [+0.0115, +0.0181] | 19 / 3 | 3 / 19 |
| mixkvq_k2.3_vpast | -0.0110 [-0.0217, +0.0005] | -0.0142 [-0.0191, -0.0090] | +0.0212 [+0.0097, +0.0340] | +0.0122 [+0.0065, +0.0186] | 18 / 7 | 3 / 16 |
| mixkvq_k2.3_vguess | -0.0271 [-0.0394, -0.0158] | -0.0217 [-0.0278, -0.0161] | +0.0051 [-0.0014, +0.0114] | +0.0047 [+0.0024, +0.0070] | 22 / 3 | 8 / 12 |
| mixkvq_k2.3_vpastguess | -0.0202 [-0.0309, -0.0093] | -0.0188 [-0.0235, -0.0140] | +0.0120 [+0.0049, +0.0196] | +0.0076 [+0.0039, +0.0119] | 21 / 4 | 4 / 16 |
| mixkvq_k2.3_vpastguess_s1 | -0.0193 [-0.0306, -0.0073] | -0.0192 [-0.0244, -0.0141] | +0.0128 [+0.0050, +0.0225] | +0.0072 [+0.0038, +0.0113] | 22 / 5 | 4 / 13 |
| mixkvq_k2.3_voracle | -0.0313 [-0.0449, -0.0187] | -0.0264 [-0.0319, -0.0215] | +0.0009 [-0.0061, +0.0071] | -0.0000 [-0.0011, +0.0008] | 25 / 3 | 9 / 7 |

## Bit agreement with the best case (voracle)

Share of middle tokens (every layer and KV head) with the same value bits as the best case, and the mean |bit difference|, mean over pauses. Floor = 1-6 bits on both sides (the rows that are run); no floor = 0-6 bits on both sides (Kush's table).

| value bits from | same bits, floor | bits off, floor | same bits, no floor | bits off, no floor |
|---|---|---|---|---|
| vpast | 53.3% | 0.96 | 39.8% | 1.41 |
| vguess | 71.7% | 0.40 | 64.0% | 0.58 |
| vpastguess | 58.5% | 0.74 | 47.2% | 1.09 |

## Timing (upper bounds)

- All times: one A40, plain PyTorch (unfused quantize -> dequantize, no bit packing, no custom kernels), so they are upper bounds for a packed implementation. pause_work = past_attn (vpast rows only) + alloc + quant + offload: the work that must finish before the tool returns. If it does not fit, the extra time before the first reply token is max(0, pause_work - pause). reload (host -> device) happens after the pause for every scheme and is shown separately.
- guess = generating the 4 x 32 tokens with the 8B (plain transformers, one guess at a time, 132 forwards per seed) + computing their squared attention from captured queries (in a real system the attention would come out of the decode kernels). It is part of pause_work for the guess rows: the work must finish before the tool returns, or it delays the first reply token. Upper bounds.

Per step, median / p90 / max over pauses (ms):

| row | past_attn | guess | alloc | quant | offload | pause_work | reload |
|---|---|---|---|---|---|---|---|
| uniform_bf16 | n/a | n/a | 0 / 0 / 0 | 12 / 24 / 25 | 190 / 374 / 396 | 203 / 398 / 421 | 205 / 348 / 418 |
| noise_ctrl | n/a | n/a | 0 / 0 / 0 | 13 / 24 / 25 | 190 / 352 / 398 | 202 / 376 / 423 | 205 / 394 / 421 |
| uniform_int2 | n/a | n/a | 0 / 0 / 0 | 225 / 433 / 457 | 37 / 73 / 79 | 262 / 506 / 537 | 40 / 77 / 82 |
| uniform_int3 | n/a | n/a | 0 / 0 / 0 | 225 / 433 / 457 | 49 / 97 / 102 | 275 / 529 / 559 | 52 / 102 / 107 |
| uniform_int4 | n/a | n/a | 0 / 0 / 0 | 225 / 433 / 457 | 62 / 120 / 126 | 286 / 553 / 584 | 65 / 127 / 134 |
| mixkvq_k2.3 | n/a | n/a | 19 / 35 / 37 | 226 / 436 / 461 | 39 / 77 / 81 | 285 / 548 / 578 | 41 / 81 / 85 |
| mixkvq_k2.3_vpast | 6111 / 12894 / 13562 | n/a | 1030 / 1888 / 1996 | 226 / 436 / 461 | 39 / 76 / 81 | 7407 / 15295 / 16099 | 41 / 81 / 85 |
| mixkvq_k2.3_vguess | n/a | 6296 / 8182 / 8412 | 1030 / 1888 / 1996 | 226 / 436 / 461 | 40 / 77 / 81 | 7591 / 10583 / 10949 | 41 / 81 / 85 |
| mixkvq_k2.3_vpastguess | 6111 / 12894 / 13562 | 6296 / 8182 / 8412 | 1030 / 1888 / 1996 | 226 / 436 / 461 | 39 / 76 / 81 | 13702 / 23476 / 24511 | 42 / 81 / 86 |
| mixkvq_k2.3_vpastguess_s1 | 6111 / 12894 / 13562 | 6296 / 8181 / 8412 | 1030 / 1888 / 1996 | 226 / 436 / 461 | 39 / 77 / 81 | 13703 / 23476 / 24511 | 43 / 81 / 85 |
| mixkvq_k2.3_voracle | n/a | n/a | 1030 / 1888 / 1996 | 226 / 436 / 460 | 39 / 77 / 81 | n/a | 41 / 81 / 85 |

Fits inside the pause (pauses whose step time <= their own recorded pause, of the pauses with a timing; share of all recorded pauses at least as long, averaged over this row's pause times), and the extra time before the first reply token when it does not fit:

| row | guess fits | alloc fits | quant fits | offload fits | pause_work fits | pause_work vs all 719 | extra ms: mean / median / p90 / max |
|---|---|---|---|---|---|---|---|
| uniform_bf16 | n/a | 31/31 | 31/31 | 20/31 | 20/31 | 50% | 42 / 0 / 162 / 269 |
| uniform_int2 | n/a | 31/31 | 20/31 | 31/31 | 20/31 | 48% | 70 / 0 / 244 / 377 |
| uniform_int3 | n/a | 31/31 | 20/31 | 31/31 | 20/31 | 45% | 75 / 0 / 260 / 400 |
| uniform_int4 | n/a | 31/31 | 20/31 | 31/31 | 19/31 | 40% | 81 / 0 / 277 / 425 |
| mixkvq_k2.3 | n/a | 31/31 | 20/31 | 31/31 | 19/31 | 38% | 81 / 0 / 277 / 419 |
| mixkvq_k2.3_vpast | n/a | 4/31 | 20/31 | 31/31 | 2/31 | 4% | 7199 / 7028 / 12329 / 15248 |
| mixkvq_k2.3_vguess | 2/31 | 4/31 | 20/31 | 31/31 | 2/31 | 4% | 6805 / 7272 / 9351 / 10487 |
| mixkvq_k2.3_vpastguess | 2/31 | 4/31 | 20/31 | 31/31 | 2/31 | 3% | 13254 / 13255 / 19844 / 23456 |
| mixkvq_k2.3_vpastguess_s1 | 2/31 | 4/31 | 20/31 | 31/31 | 2/31 | 3% | 13252 / 13256 / 19844 / 23455 |
| mixkvq_k2.3_voracle | n/a | 4/31 | 20/31 | 31/31 | n/a | n/a | n/a |

## Recorded tool pauses

- Pause = the tool message's `extra.timestamp` minus the preceding assistant message's `extra.timestamp` in the raw recordings (data/swe/raw/*.traj.json: the 10 mini-SWE-agent runs on SWE-bench Verified in data.INSTANCES, from john-b-yang/20260901_mini-v2.4.2_gemini-3-5-flash). The assistant timestamp is taken when the model's response is logged, the tool timestamp when the command's output is logged, so the gap is the command's run time in the SWE-bench Docker container plus harness overhead (commands time out at 60 s). Every assistant message issues exactly one command and is followed by exactly one tool message (719 pairs; the 10 final assistant messages end in `exit`). Gate turn k = the k-th assistant -> tool pair, as in data.conversation.
- These durations were measured on the machine that made the recordings, not on ours. 'Fits inside the pause' compares each pause's timed work with its own recorded pause; the share of all 719 recorded pauses that are at least as long is given too.
- All recorded: 719 pauses: min 0.129 s, p10 0.141, median 0.153, p90 1.255, p99 51.194, max 60.11 s.
- This job's pauses: 31 pauses: min 0.131 s, p10 0.143, median 0.171, p90 1.700, p99 51.194, max 51.19 s.

## Settings

- Guesser (Kush's Experiments/5, ported): the 8B guesses for itself during the pause, starting from the exact bf16 history cache, without the real tool output. 4 guesses of 32 sampled tokens (top-p 0.95): 2 start with the tool header (imagine the tool output), 2 with the assistant header (imagine the next message). They run one after another on the shared history. Signal: squared attention from the 32 sampled tokens' queries over the history, summed over query heads per KV head and over guesses (Kush's importance). Seeds: per pause from (seed, instance, turn); seed 0 for vguess / vpastguess, seed 1 for vpastguess_s1. Guess texts in guesses.jsonl.
- Kush's final method: weight = share(past) + share(guess), share = each (layer, KV head)'s weights divided by their sum over the middle tokens. Past attention here is from the last 4096 history queries (as in the first job; Kush accumulated every past query over the replayed turns).
- Bit agreement with the best case (voracle): share of middle tokens (every layer and KV head) given the same value bits, and the mean |bit difference|, with the 1-bit floor on both sides (the rows that are run) and without it (0-6 bits on both sides, as in Kush's bit_agreement_summary.csv, where the guesser's 52-56% vs past attention's 30-37% come from). Agreement enters no rule.
- MixKVQ tiers: global percentiles of A = I x S over every (layer, KV head, 128-token block, channel), set so the token-weighted average key code bits are 2.3 or 2.7 (bf16 counted as 16). The paper's thresholds (tau_BF16, tau_INT4) = (1.44, 0.79) were tuned with Optuna on GSM8K for R1-Distill-Llama-8B and are not used. The paper does not give the split between tiers: half of the bits above int2 go to bf16 channels, half to int4.
- I = mean |query| after RoPE per channel over every history query (the running accumulator of the paper's App. D.2, read at quantization time, which in this design is the pause), summed over the 4 query heads of each KV head. S = the channel's range over each 128-token block (the paper's residual length R = 128).
- Quantization groups: keys per channel over 16-token blocks, values per token (the gate's layout; the paper uses G = 32). bf16 everywhere: block 0 (16 tokens), the last 64 tokens and the partial tail block (the gate's pins; the paper's ablations use 32 sink tokens and R = 128). Values are uniform int2 in mixkvq_*, as in the paper.
- Bytes include fp16 scale + zero per quantized group, the bf16 channels' raw values, MixKVQ's tier map (2 bits per channel per head per 128-token block), Kush's bit map (3 bits per channel pair per head) and the 3-bit value tag per token and head (paid out of the value budget).
- Past attention: squared attention from the last 4096 history queries, divided by how many of them could see each token. Oracle: squared attention from the tool output and target queries (offline only).
