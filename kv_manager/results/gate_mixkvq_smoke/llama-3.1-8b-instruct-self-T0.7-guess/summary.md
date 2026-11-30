# MixKVQ study: llama-3.1-8b-instruct-self-T0.7-guess

Model unsloth/Llama-3.1-8B-Instruct, self targets, 1 pauses; peak memory 19.3 GiB; 0 min of pause processing.

## Pre-registered decision rules (verbatim)

- R6 (does Kush's guesser help on the 8B): mixkvq_k2.3_vpastguess (Kush's final method: MixKVQ keys at 2.3 average key bits + per-token value bits from share(past attention) + share(guesser attention), 1-bit floor, the same byte budget; the 8B guesses for itself during the pause, 4 guesses x 32 tokens, top-p 0.95, half from the tool header and half from the assistant header) beats keys only: the 95% CI upper bound of mean dNLL(mixkvq_k2.3_vpastguess) - dNLL(mixkvq_k2.3) is below 0.
- R7 (memory saving with the guesser): mixkvq_k2.3_vpastguess is not worse than uniform_int3: the 95% CI upper bound of mean dNLL(mixkvq_k2.3_vpastguess) - dNLL(uniform_int3) is below +0.01, AND its bytes are below uniform_int3's on every pause.
- R8 (how much of the best case the guesser reaches): mixkvq_k2.3_vpastguess closes at least half of the gap from keys only to the best case: the 95% CI upper bound of mean [dNLL(mixkvq_k2.3_vpastguess) - (dNLL(mixkvq_k2.3) + dNLL(mixkvq_k2.3_voracle)) / 2] is below 0.
- Judge R6-R8 only on the rows named in them; do not substitute another row (mixkvq_k2.3_vguess, mixkvq_k2.3_vpast or mixkvq_k2.3_vpastguess_s1) after the fact. Timing is reported, not ruled on.

- CIs are paired 95% bootstrap CIs over pauses (plot_gate.paired_ci: 2000 resamples, seed 0); means are over pauses; every row is rerun in the same job, so every comparison is within one run.
- The verdicts are taken on the real-target job (the gate's recorded next agent messages, <= 256 tokens). The self-target job (run 4's T=0.7 targets, <= 64 tokens) is tested the same way and reported for information only.
- Rows, guesser settings (Kush's Experiments/5: 4 x 32 tokens, top-p 0.95, seed 0 for the ruled rows) and algorithms are fixed in run_mixbits.py (--rows guess) before the run; nothing is tuned on these pauses. mixkvq_k2.3_vguess, mixkvq_k2.3_vpast and mixkvq_k2.3_vpastguess_s1 (guesser seed 1) are diagnostics.

### Verdicts from this job (self targets; for information only)

- **R6: FAIL**
  - mixkvq_k2.3_vpastguess - mixkvq_k2.3 = +0.0061 [+0.0061, +0.0061]: CI upper < 0 -> no
- **R7: PASS**
  - mixkvq_k2.3_vpastguess - uniform_int3 = -0.0002 [-0.0002, -0.0002]: CI upper < +0.01 -> yes
  - bytes 0.2130 vs 0.2657 of bf16 (mean); fewer bytes on every pause -> yes
- **R8: PASS**
  - mixkvq_k2.3_vpastguess - (mixkvq_k2.3 + voracle) / 2 = -0.0050 [-0.0050, -0.0050]: CI upper < 0 -> yes
  - (not tested) gap keys only - best case = -0.0222 [-0.0222, -0.0222]; closed by the guesser = -0.0061 [-0.0061, -0.0061] (28% of the mean gap)

## Quality

Controls: uniform_bf16 max |dNLL| 0.00e+00 (must be 0); noise_ctrl mean -0.0052, s.d. nan over pauses.

kvm.quant check: uniform maps through mixbits equal run_gate's uniform rows bit for bit on 1/1 pauses (every layer).

| row | mean dNLL | median dNLL | mean KL | top-1 | bytes / bf16 | key bits | value bits |
|---|---|---|---|---|---|---|---|
| uniform_bf16 | +0.0000 | +0.0000 | 0.0000 | 1.000 | 1.0000 | 16.000 | 16.000 |
| noise_ctrl | -0.0052 | -0.0052 | 0.0003 | 1.000 | 1.0000 | 16.000 | 16.000 |
| uniform_int2 | -0.0385 | -0.0385 | 0.0300 | 0.930 | 0.2039 | 2.000 | 2.000 |
| uniform_int3 | -0.0060 | -0.0060 | 0.0071 | 1.000 | 0.2657 | 3.000 | 3.000 |
| uniform_int4 | -0.0229 | -0.0229 | 0.0013 | 1.000 | 0.3276 | 4.000 | 4.000 |
| mixkvq_k2.3 | -0.0123 | -0.0123 | 0.0153 | 0.930 | 0.2130 | 2.300 | 2.000 |
| mixkvq_k2.3_vpast | -0.0119 | -0.0119 | 0.0072 | 0.977 | 0.2130 | 2.300 | 1.977 |
| mixkvq_k2.3_vguess | -0.0013 | -0.0013 | 0.0258 | 0.953 | 0.2130 | 2.300 | 1.977 |
| mixkvq_k2.3_vpastguess | -0.0062 | -0.0062 | 0.0075 | 1.000 | 0.2130 | 2.300 | 1.977 |
| mixkvq_k2.3_vpastguess_s1 | -0.0071 | -0.0071 | 0.0064 | 0.953 | 0.2130 | 2.300 | 1.977 |
| mixkvq_k2.3_voracle | +0.0099 | +0.0099 | 0.0029 | 0.953 | 0.2130 | 2.300 | 1.977 |

Paired differences (mean [95% CI] over pauses; wins / losses = pauses better / worse by more than 2 x s.d.(noise_ctrl) = nan):

| row | dNLL vs uniform_int2 | KL vs uniform_int2 | dNLL vs uniform_int3 | KL vs uniform_int3 | wins/losses vs int2 | wins/losses vs int3 |
|---|---|---|---|---|---|---|
| uniform_int2 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0325 [-0.0325, -0.0325] | +0.0229 [+0.0229, +0.0229] | 0 / 0 | 0 / 0 |
| uniform_int3 | +0.0325 [+0.0325, +0.0325] | -0.0229 [-0.0229, -0.0229] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 0 / 0 | 0 / 0 |
| uniform_int4 | +0.0156 [+0.0156, +0.0156] | -0.0287 [-0.0287, -0.0287] | -0.0169 [-0.0169, -0.0169] | -0.0058 [-0.0058, -0.0058] | 0 / 0 | 0 / 0 |
| mixkvq_k2.3 | +0.0262 [+0.0262, +0.0262] | -0.0147 [-0.0147, -0.0147] | -0.0063 [-0.0063, -0.0063] | +0.0082 [+0.0082, +0.0082] | 0 / 0 | 0 / 0 |
| mixkvq_k2.3_vpast | +0.0266 [+0.0266, +0.0266] | -0.0228 [-0.0228, -0.0228] | -0.0059 [-0.0059, -0.0059] | +0.0001 [+0.0001, +0.0001] | 0 / 0 | 0 / 0 |
| mixkvq_k2.3_vguess | +0.0372 [+0.0372, +0.0372] | -0.0042 [-0.0042, -0.0042] | +0.0047 [+0.0047, +0.0047] | +0.0187 [+0.0187, +0.0187] | 0 / 0 | 0 / 0 |
| mixkvq_k2.3_vpastguess | +0.0323 [+0.0323, +0.0323] | -0.0225 [-0.0225, -0.0225] | -0.0002 [-0.0002, -0.0002] | +0.0004 [+0.0004, +0.0004] | 0 / 0 | 0 / 0 |
| mixkvq_k2.3_vpastguess_s1 | +0.0313 [+0.0313, +0.0313] | -0.0236 [-0.0236, -0.0236] | -0.0011 [-0.0011, -0.0011] | -0.0007 [-0.0007, -0.0007] | 0 / 0 | 0 / 0 |
| mixkvq_k2.3_voracle | +0.0484 [+0.0484, +0.0484] | -0.0272 [-0.0272, -0.0272] | +0.0159 [+0.0159, +0.0159] | -0.0042 [-0.0042, -0.0042] | 0 / 0 | 0 / 0 |

## Bit agreement with the best case (voracle)

Share of middle tokens (every layer and KV head) with the same value bits as the best case, and the mean |bit difference|, mean over pauses. Floor = 1-6 bits on both sides (the rows that are run); no floor = 0-6 bits on both sides (Kush's table).

| value bits from | same bits, floor | bits off, floor | same bits, no floor | bits off, no floor |
|---|---|---|---|---|
| vpast | 54.2% | 0.87 | 40.6% | 1.39 |
| vguess | 71.4% | 0.43 | 62.6% | 0.64 |
| vpastguess | 59.3% | 0.68 | 47.0% | 1.05 |

## Timing (upper bounds)

- All times: one A40, plain PyTorch (unfused quantize -> dequantize, no bit packing, no custom kernels), so they are upper bounds for a packed implementation. pause_work = past_attn (vpast rows only) + alloc + quant + offload: the work that must finish before the tool returns. If it does not fit, the extra time before the first reply token is max(0, pause_work - pause). reload (host -> device) happens after the pause for every scheme and is shown separately.
- guess = generating the 4 x 32 tokens with the 8B (plain transformers, one guess at a time, 132 forwards per seed) + computing their squared attention from captured queries (in a real system the attention would come out of the decode kernels). It is part of pause_work for the guess rows: the work must finish before the tool returns, or it delays the first reply token. Upper bounds.

Per step, median / p90 / max over pauses (ms):

| row | past_attn | guess | alloc | quant | offload | pause_work | reload |
|---|---|---|---|---|---|---|---|
| uniform_bf16 | n/a | n/a | 0 / 0 / 0 | 7 / 7 / 7 | 85 / 85 / 85 | 92 / 92 / 92 | 92 / 92 / 92 |
| noise_ctrl | n/a | n/a | 0 / 0 / 0 | 7 / 7 / 7 | 85 / 85 / 85 | 92 / 92 / 92 | 92 / 92 / 92 |
| uniform_int2 | n/a | n/a | 0 / 0 / 0 | 117 / 117 / 117 | 17 / 17 / 17 | 134 / 134 / 134 | 18 / 18 / 18 |
| uniform_int3 | n/a | n/a | 0 / 0 / 0 | 117 / 117 / 117 | 22 / 22 / 22 | 139 / 139 / 139 | 23 / 23 / 23 |
| uniform_int4 | n/a | n/a | 0 / 0 / 0 | 117 / 117 / 117 | 27 / 27 / 27 | 144 / 144 / 144 | 29 / 29 / 29 |
| mixkvq_k2.3 | n/a | n/a | 43 / 43 / 43 | 145 / 145 / 145 | 17 / 17 / 17 | 205 / 205 / 205 | 19 / 19 / 19 |
| mixkvq_k2.3_vpast | 2978 / 2978 / 2978 | n/a | 666 / 666 / 666 | 118 / 118 / 118 | 17 / 17 / 17 | 3780 / 3780 / 3780 | 19 / 19 / 19 |
| mixkvq_k2.3_vguess | n/a | 5456 / 5456 / 5456 | 646 / 646 / 646 | 118 / 118 / 118 | 17 / 17 / 17 | 6238 / 6238 / 6238 | 18 / 18 / 18 |
| mixkvq_k2.3_vpastguess | 2978 / 2978 / 2978 | 5456 / 5456 / 5456 | 645 / 645 / 645 | 118 / 118 / 118 | 17 / 17 / 17 | 9214 / 9214 / 9214 | 20 / 20 / 20 |
| mixkvq_k2.3_vpastguess_s1 | 2978 / 2978 / 2978 | 5283 / 5283 / 5283 | 648 / 648 / 648 | 118 / 118 / 118 | 17 / 17 / 17 | 9045 / 9045 / 9045 | 19 / 19 / 19 |
| mixkvq_k2.3_voracle | n/a | n/a | 646 / 646 / 646 | 118 / 118 / 118 | 17 / 17 / 17 | n/a | 19 / 19 / 19 |

Fits inside the pause (pauses whose step time <= their own recorded pause, of the pauses with a timing; share of all recorded pauses at least as long, averaged over this row's pause times), and the extra time before the first reply token when it does not fit:

| row | guess fits | alloc fits | quant fits | offload fits | pause_work fits | pause_work vs all 719 | extra ms: mean / median / p90 / max |
|---|---|---|---|---|---|---|---|
| uniform_bf16 | n/a | 1/1 | 1/1 | 1/1 | 1/1 | 100% | 0 / 0 / 0 / 0 |
| uniform_int2 | n/a | 1/1 | 1/1 | 1/1 | 1/1 | 98% | 0 / 0 / 0 / 0 |
| uniform_int3 | n/a | 1/1 | 1/1 | 1/1 | 1/1 | 96% | 0 / 0 / 0 / 0 |
| uniform_int4 | n/a | 1/1 | 1/1 | 1/1 | 0/1 | 79% | 3 / 3 / 3 / 3 |
| mixkvq_k2.3 | n/a | 1/1 | 0/1 | 1/1 | 0/1 | 28% | 64 / 64 / 64 / 64 |
| mixkvq_k2.3_vpast | n/a | 0/1 | 1/1 | 1/1 | 0/1 | 4% | 3638 / 3638 / 3638 / 3638 |
| mixkvq_k2.3_vguess | 0/1 | 0/1 | 1/1 | 1/1 | 0/1 | 4% | 6097 / 6097 / 6097 / 6097 |
| mixkvq_k2.3_vpastguess | 0/1 | 0/1 | 1/1 | 1/1 | 0/1 | 3% | 9073 / 9073 / 9073 / 9073 |
| mixkvq_k2.3_vpastguess_s1 | 0/1 | 0/1 | 1/1 | 1/1 | 0/1 | 3% | 8903 / 8903 / 8903 / 8903 |
| mixkvq_k2.3_voracle | n/a | 0/1 | 1/1 | 1/1 | n/a | n/a | n/a |

## Recorded tool pauses

- Pause = the tool message's `extra.timestamp` minus the preceding assistant message's `extra.timestamp` in the raw recordings (data/swe/raw/*.traj.json: the 10 mini-SWE-agent runs on SWE-bench Verified in data.INSTANCES, from john-b-yang/20260901_mini-v2.4.2_gemini-3-5-flash). The assistant timestamp is taken when the model's response is logged, the tool timestamp when the command's output is logged, so the gap is the command's run time in the SWE-bench Docker container plus harness overhead (commands time out at 60 s). Every assistant message issues exactly one command and is followed by exactly one tool message (719 pairs; the 10 final assistant messages end in `exit`). Gate turn k = the k-th assistant -> tool pair, as in data.conversation.
- These durations were measured on the machine that made the recordings, not on ours. 'Fits inside the pause' compares each pause's timed work with its own recorded pause; the share of all 719 recorded pauses that are at least as long is given too.
- All recorded: 719 pauses: min 0.129 s, p10 0.141, median 0.153, p90 1.255, p99 51.194, max 60.11 s.
- This job's pauses: 1 pauses: min 0.141 s, p10 0.141, median 0.141, p90 0.141, p99 0.141, max 0.14 s.

## Settings

- Guesser (Kush's Experiments/5, ported): the 8B guesses for itself during the pause, starting from the exact bf16 history cache, without the real tool output. 4 guesses of 32 sampled tokens (top-p 0.95): 2 start with the tool header (imagine the tool output), 2 with the assistant header (imagine the next message). They run one after another on the shared history. Signal: squared attention from the 32 sampled tokens' queries over the history, summed over query heads per KV head and over guesses (Kush's importance). Seeds: per pause from (seed, instance, turn); seed 0 for vguess / vpastguess, seed 1 for vpastguess_s1. Guess texts in guesses.jsonl.
- Kush's final method: weight = share(past) + share(guess), share = each (layer, KV head)'s weights divided by their sum over the middle tokens. Past attention here is from the last 4096 history queries (as in the first job; Kush accumulated every past query over the replayed turns).
- Bit agreement with the best case (voracle): share of middle tokens (every layer and KV head) given the same value bits, and the mean |bit difference|, with the 1-bit floor on both sides (the rows that are run) and without it (0-6 bits on both sides, as in Kush's bit_agreement_summary.csv, where the guesser's 52-56% vs past attention's 30-37% come from). Agreement enters no rule.
- MixKVQ tiers: global percentiles of A = I x S over every (layer, KV head, 128-token block, channel), set so the token-weighted average key code bits are 2.3 or 2.7 (bf16 counted as 16). The paper's thresholds (tau_BF16, tau_INT4) = (1.44, 0.79) were tuned with Optuna on GSM8K for R1-Distill-Llama-8B and are not used. The paper does not give the split between tiers: half of the bits above int2 go to bf16 channels, half to int4.
- I = mean |query| after RoPE per channel over every history query (the running accumulator of the paper's App. D.2, read at quantization time, which in this design is the pause), summed over the 4 query heads of each KV head. S = the channel's range over each 128-token block (the paper's residual length R = 128).
- Quantization groups: keys per channel over 16-token blocks, values per token (the gate's layout; the paper uses G = 32). bf16 everywhere: block 0 (16 tokens), the last 64 tokens and the partial tail block (the gate's pins; the paper's ablations use 32 sink tokens and R = 128). Values are uniform int2 in mixkvq_*, as in the paper.
- Bytes include fp16 scale + zero per quantized group, the bf16 channels' raw values, MixKVQ's tier map (2 bits per channel per head per 128-token block), Kush's bit map (3 bits per channel pair per head) and the 3-bit value tag per token and head (paid out of the value budget).
- Past attention: squared attention from the last 4096 history queries, divided by how many of them could see each token. Oracle: squared attention from the tool output and target queries (offline only).
