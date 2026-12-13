# MixKVQ study: llama-3.1-8b-instruct-real-guess

Model unsloth/Llama-3.1-8B-Instruct, real targets, 31 pauses, run id 20261130-152558-guess-real; peak memory 33.1 GiB; 20 min of pause processing.

## Pre-registered decision rules (verbatim)

- R6 (does Kush's guesser help on the 8B): mixkvq_k2.3_vpastguess (Kush's final method: MixKVQ keys at 2.3 average key bits + per-token value bits from share(past attention) + share(guesser attention), 1-bit floor, the same byte budget; the 8B guesses for itself during the pause, 4 guesses x 32 tokens, top-p 0.95, half from the tool header and half from the assistant header) beats keys only: the 95% CI upper bound of mean dNLL(mixkvq_k2.3_vpastguess) - dNLL(mixkvq_k2.3) is below 0.
- R7 (memory saving with the guesser): mixkvq_k2.3_vpastguess is not worse than uniform_int3: the 95% CI upper bound of mean dNLL(mixkvq_k2.3_vpastguess) - dNLL(uniform_int3) is below +0.01, AND its bytes are below uniform_int3's on every pause.
- R8 (how much of the best case the guesser reaches): mixkvq_k2.3_vpastguess closes at least half of the gap from keys only to the best case: the 95% CI upper bound of mean [dNLL(mixkvq_k2.3_vpastguess) - (dNLL(mixkvq_k2.3) + dNLL(mixkvq_k2.3_voracle)) / 2] is below 0.
- Judge R6-R8 only on the rows named in them; do not substitute another row (mixkvq_k2.3_vguess, mixkvq_k2.3_vpast or mixkvq_k2.3_vpastguess_s1) after the fact. Timing is reported, not ruled on.

- CIs are paired 95% bootstrap CIs over pauses (plot_gate.paired_ci: 2000 resamples, seed 0); means are over pauses; every row is rerun in the same job, so every comparison is within one run.
- The verdicts are taken on the real-target job (the gate's recorded next agent messages, <= 256 tokens). The self-target job (run 4's T=0.7 targets, <= 64 tokens) is tested the same way and reported for information only.
- Rows, guesser settings (Kush's Experiments/5: 4 x 32 tokens, top-p 0.95, seed 0 for the ruled rows) and algorithms are fixed in run_mixbits.py (--rows guess) before the run; nothing is tuned on these pauses. mixkvq_k2.3_vguess, mixkvq_k2.3_vpast and mixkvq_k2.3_vpastguess_s1 (guesser seed 1) are diagnostics.

### Verdicts from this job (real targets)

- **R6: FAIL**
  - mixkvq_k2.3_vpastguess - mixkvq_k2.3 = -0.0017 [-0.0104, +0.0083]: CI upper < 0 -> no
- **R7: FAIL**
  - mixkvq_k2.3_vpastguess - uniform_int3 = +0.0168 [+0.0059, +0.0301]: CI upper < +0.01 -> no
  - bytes 0.2095 vs 0.2625 of bf16 (mean); fewer bytes on every pause -> yes
- **R8: FAIL**
  - mixkvq_k2.3_vpastguess - (mixkvq_k2.3 + voracle) / 2 = +0.0061 [-0.0023, +0.0165]: CI upper < 0 -> no
  - (not tested) gap keys only - best case = +0.0157 [+0.0080, +0.0236]; closed by the guesser = +0.0017 [-0.0083, +0.0104] (11% of the mean gap)

## Quality

Controls: uniform_bf16 max |dNLL| 0.00e+00 (must be 0); noise_ctrl mean +0.0006, s.d. 0.0035 over pauses.

kvm.quant check: uniform maps through mixbits equal run_gate's uniform rows bit for bit on 31/31 pauses (every layer).

| row | mean dNLL | median dNLL | mean KL | top-1 | bytes / bf16 | key bits | value bits |
|---|---|---|---|---|---|---|---|
| uniform_bf16 | +0.0000 | +0.0000 | 0.0000 | 1.000 | 1.0000 | 16.000 | 16.000 |
| noise_ctrl | +0.0006 | -0.0000 | 0.0003 | 0.994 | 1.0000 | 16.000 | 16.000 |
| uniform_int2 | +0.0332 | +0.0241 | 0.0265 | 0.955 | 0.2004 | 2.000 | 2.000 |
| uniform_int3 | -0.0001 | +0.0017 | 0.0025 | 0.987 | 0.2625 | 3.000 | 3.000 |
| uniform_int4 | +0.0009 | +0.0005 | 0.0009 | 0.991 | 0.3246 | 4.000 | 4.000 |
| mixkvq_k2.3 | +0.0184 | +0.0195 | 0.0129 | 0.965 | 0.2095 | 2.300 | 2.000 |
| mixkvq_k2.3_vpast | +0.0204 | +0.0137 | 0.0113 | 0.970 | 0.2095 | 2.300 | 1.977 |
| mixkvq_k2.3_vguess | +0.0154 | +0.0090 | 0.0079 | 0.976 | 0.2095 | 2.300 | 1.977 |
| mixkvq_k2.3_vpastguess | +0.0166 | +0.0102 | 0.0092 | 0.977 | 0.2095 | 2.300 | 1.977 |
| mixkvq_k2.3_vpastguess_s1 | +0.0158 | +0.0100 | 0.0094 | 0.972 | 0.2095 | 2.300 | 1.977 |
| mixkvq_k2.3_voracle | +0.0027 | +0.0022 | 0.0024 | 0.989 | 0.2095 | 2.300 | 1.977 |

Paired differences (mean [95% CI] over pauses; wins / losses = pauses better / worse by more than 2 x s.d.(noise_ctrl) = 0.0069):

| row | dNLL vs uniform_int2 | KL vs uniform_int2 | dNLL vs uniform_int3 | KL vs uniform_int3 | wins/losses vs int2 | wins/losses vs int3 |
|---|---|---|---|---|---|---|
| uniform_int2 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0333 [+0.0176, +0.0508] | +0.0240 [+0.0168, +0.0340] | 0 / 0 | 4 / 24 |
| uniform_int3 | -0.0333 [-0.0508, -0.0176] | -0.0240 [-0.0340, -0.0168] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 24 / 4 | 0 / 0 |
| uniform_int4 | -0.0323 [-0.0481, -0.0179] | -0.0256 [-0.0358, -0.0181] | +0.0010 [-0.0031, +0.0051] | -0.0016 [-0.0021, -0.0012] | 25 / 4 | 5 / 8 |
| mixkvq_k2.3 | -0.0148 [-0.0341, -0.0005] | -0.0136 [-0.0222, -0.0080] | +0.0185 [+0.0074, +0.0291] | +0.0104 [+0.0084, +0.0129] | 16 / 6 | 3 / 22 |
| mixkvq_k2.3_vpast | -0.0128 [-0.0317, +0.0048] | -0.0151 [-0.0260, -0.0067] | +0.0206 [+0.0078, +0.0359] | +0.0089 [+0.0052, +0.0139] | 18 / 8 | 3 / 18 |
| mixkvq_k2.3_vguess | -0.0178 [-0.0325, -0.0038] | -0.0186 [-0.0289, -0.0110] | +0.0155 [+0.0071, +0.0257] | +0.0054 [+0.0033, +0.0076] | 19 / 7 | 3 / 20 |
| mixkvq_k2.3_vpastguess | -0.0165 [-0.0344, -0.0001] | -0.0173 [-0.0279, -0.0093] | +0.0168 [+0.0059, +0.0301] | +0.0067 [+0.0040, +0.0097] | 19 / 7 | 3 / 19 |
| mixkvq_k2.3_vpastguess_s1 | -0.0174 [-0.0361, -0.0003] | -0.0170 [-0.0272, -0.0090] | +0.0159 [+0.0040, +0.0293] | +0.0070 [+0.0040, +0.0108] | 20 / 6 | 4 / 20 |
| mixkvq_k2.3_voracle | -0.0305 [-0.0488, -0.0147] | -0.0241 [-0.0342, -0.0166] | +0.0028 [-0.0027, +0.0078] | -0.0001 [-0.0006, +0.0004] | 22 / 4 | 5 / 13 |

## Bit agreement with the best case (voracle)

Share of middle tokens (every layer and KV head) with the same value bits as the best case, and the mean |bit difference|, mean over pauses. Floor = 1-6 bits on both sides (the rows that are run); no floor = 0-6 bits on both sides (Kush's table).

| value bits from | same bits, floor | bits off, floor | same bits, no floor | bits off, no floor |
|---|---|---|---|---|
| vpast | 53.6% | 0.95 | 39.8% | 1.41 |
| vguess | 69.7% | 0.44 | 61.3% | 0.64 |
| vpastguess | 58.8% | 0.74 | 47.3% | 1.09 |

## Timing (upper bounds)

- All times: one A40, plain PyTorch (unfused quantize -> dequantize, no bit packing, no custom kernels), so they are upper bounds for a packed implementation. pause_work = past_attn (vpast rows only) + alloc + quant + offload: the work that must finish before the tool returns. If it does not fit, the extra time before the first reply token is max(0, pause_work - pause). reload (host -> device) happens after the pause for every scheme and is shown separately.
- guess = generating the 4 x 32 tokens with the 8B (plain transformers, one guess at a time, 132 forwards per seed) + computing their squared attention from captured queries (in a real system the attention would come out of the decode kernels). It is part of pause_work for the guess rows: the work must finish before the tool returns, or it delays the first reply token. Upper bounds.

Per step, median / p90 / max over pauses (ms):

| row | past_attn | guess | alloc | quant | offload | pause_work | reload |
|---|---|---|---|---|---|---|---|
| uniform_bf16 | n/a | n/a | 0 / 0 / 0 | 12 / 24 / 25 | 166 / 322 / 340 | 179 / 346 / 365 | 183 / 351 / 370 |
| noise_ctrl | n/a | n/a | 0 / 0 / 0 | 13 / 24 / 25 | 166 / 321 / 340 | 179 / 345 / 365 | 181 / 350 / 369 |
| uniform_int2 | n/a | n/a | 0 / 0 / 0 | 224 / 433 / 457 | 32 / 63 / 66 | 257 / 496 / 523 | 36 / 67 / 71 |
| uniform_int3 | n/a | n/a | 0 / 0 / 0 | 224 / 433 / 457 | 43 / 83 / 88 | 267 / 515 / 545 | 46 / 89 / 94 |
| uniform_int4 | n/a | n/a | 0 / 0 / 0 | 225 / 433 / 457 | 53 / 103 / 108 | 278 / 536 / 566 | 58 / 111 / 116 |
| mixkvq_k2.3 | n/a | n/a | 19 / 35 / 37 | 226 / 436 / 461 | 34 / 66 / 69 | 279 / 537 / 567 | 37 / 71 / 79 |
| mixkvq_k2.3_vpast | 6110 / 12894 / 13562 | n/a | 1036 / 1887 / 1996 | 226 / 436 / 460 | 34 / 66 / 69 | 7408 / 15283 / 16087 | 37 / 71 / 75 |
| mixkvq_k2.3_vguess | n/a | 6293 / 8189 / 8409 | 1036 / 1887 / 1995 | 226 / 436 / 460 | 34 / 66 / 69 | 7589 / 10577 / 10934 | 36 / 70 / 74 |
| mixkvq_k2.3_vpastguess | 6110 / 12894 / 13562 | 6293 / 8189 / 8409 | 1035 / 1887 / 1995 | 226 / 436 / 460 | 34 / 65 / 69 | 13699 / 23472 / 24496 | 36 / 71 / 79 |
| mixkvq_k2.3_vpastguess_s1 | 6110 / 12894 / 13562 | 6293 / 8189 / 8409 | 1034 / 1887 / 1995 | 226 / 436 / 460 | 34 / 66 / 69 | 13698 / 23472 / 24496 | 36 / 70 / 74 |
| mixkvq_k2.3_voracle | n/a | n/a | 1035 / 1887 / 1996 | 226 / 436 / 460 | 34 / 66 / 69 | n/a | 36 / 70 / 74 |

Fits inside the pause (pauses whose step time <= their own recorded pause, of the pauses with a timing; share of all recorded pauses at least as long, averaged over this row's pause times), and the extra time before the first reply token when it does not fit:

| row | guess fits | alloc fits | quant fits | offload fits | pause_work fits | pause_work vs all 719 | extra ms: mean / median / p90 / max |
|---|---|---|---|---|---|---|---|
| uniform_bf16 | n/a | 31/31 | 31/31 | 22/31 | 21/31 | 51% | 30 / 0 / 122 / 216 |
| uniform_int2 | n/a | 31/31 | 20/31 | 31/31 | 20/31 | 48% | 67 / 0 / 244 / 366 |
| uniform_int3 | n/a | 31/31 | 20/31 | 31/31 | 20/31 | 47% | 72 / 0 / 260 / 387 |
| uniform_int4 | n/a | 31/31 | 20/31 | 31/31 | 19/31 | 44% | 77 / 0 / 277 / 408 |
| mixkvq_k2.3 | n/a | 31/31 | 20/31 | 31/31 | 19/31 | 41% | 79 / 0 / 277 / 408 |
| mixkvq_k2.3_vpast | n/a | 4/31 | 20/31 | 31/31 | 2/31 | 4% | 7196 / 7027 / 12319 / 15236 |
| mixkvq_k2.3_vguess | 2/31 | 4/31 | 20/31 | 31/31 | 2/31 | 4% | 6801 / 7270 / 9338 / 10472 |
| mixkvq_k2.3_vpastguess | 2/31 | 4/31 | 20/31 | 31/31 | 2/31 | 3% | 13250 / 13254 / 19832 / 23439 |
| mixkvq_k2.3_vpastguess_s1 | 2/31 | 4/31 | 20/31 | 31/31 | 2/31 | 3% | 13248 / 13252 / 19831 / 23439 |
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
