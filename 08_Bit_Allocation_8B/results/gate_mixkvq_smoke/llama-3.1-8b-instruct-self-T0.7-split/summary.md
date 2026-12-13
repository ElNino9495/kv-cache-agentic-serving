# MixKVQ study: llama-3.1-8b-instruct-self-T0.7-split

Model unsloth/Llama-3.1-8B-Instruct, self targets, 1 pauses; peak memory 19.1 GiB; 0 min of pause processing.

## Pre-registered decision rules (verbatim)

- R5 (memory saving without any guessing): mixkvq_k2.3_vtool (row (a): MixKVQ keys at 2.3 average key bits + per-token value bits from the tool-output queries' attention only, 1-bit floor, the same byte budget; the cache stays exact during the pause and is compressed after the tool returns) is not worse than uniform_int3: the 95% CI upper bound of mean dNLL(mixkvq_k2.3_vtool) - dNLL(uniform_int3) is below +0.01, AND its bytes are below uniform_int3's on every pause. PASS = a memory saving without any guessing.
- Judge R5 only on the rows named in it; do not substitute another row (mixkvq_k2.3_vtarget, mixkvq_k2.3_voracle or mixkvq_k2.3_v2_exactpf) after the fact.

- The CI is a paired 95% bootstrap CI over pauses (plot_gate.paired_ci: 2000 resamples, seed 0); means are over pauses; uniform_int3 is rerun in the same job, so the comparison is within one run.
- The verdict is taken on the real-target job (the gate's recorded next agent messages, <= 256 tokens). The self-target job (run 4's T=0.7 targets, <= 64 tokens) is tested the same way and reported for information only.
- Rows are fixed in run_mixbits.py (--rows split) before the run. Rows (b) mixkvq_k2.3_vtarget, the combined mixkvq_k2.3_voracle and mixkvq_k2.3_v2_exactpf are diagnostics and enter no rule.

### Verdicts from this job (self targets; for information only)

- **R5: FAIL**
  - mixkvq_k2.3_vtool - uniform_int3 = +0.0200 [+0.0200, +0.0200]: CI upper < +0.01 -> no
  - bytes 0.2130 vs 0.2657 of bf16 (mean); fewer bytes on every pause -> yes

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
| mixkvq_k2.3_vtool | +0.0140 | +0.0140 | 0.0087 | 1.000 | 0.2130 | 2.300 | 1.977 |
| mixkvq_k2.3_vtarget | -0.0040 | -0.0040 | 0.0061 | 0.953 | 0.2130 | 2.300 | 1.977 |
| mixkvq_k2.3_voracle | +0.0099 | +0.0099 | 0.0029 | 0.953 | 0.2130 | 2.300 | 1.977 |
| mixkvq_k2.3_v2_exactpf | -0.0182 | -0.0182 | 0.0136 | 0.930 | 0.2130 | 2.300 | 2.000 |

Paired differences (mean [95% CI] over pauses; wins / losses = pauses better / worse by more than 2 x s.d.(noise_ctrl) = nan):

| row | dNLL vs uniform_int2 | KL vs uniform_int2 | dNLL vs uniform_int3 | KL vs uniform_int3 | wins/losses vs int2 | wins/losses vs int3 |
|---|---|---|---|---|---|---|
| uniform_int2 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0325 [-0.0325, -0.0325] | +0.0229 [+0.0229, +0.0229] | 0 / 0 | 0 / 0 |
| uniform_int3 | +0.0325 [+0.0325, +0.0325] | -0.0229 [-0.0229, -0.0229] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 0 / 0 | 0 / 0 |
| uniform_int4 | +0.0156 [+0.0156, +0.0156] | -0.0287 [-0.0287, -0.0287] | -0.0169 [-0.0169, -0.0169] | -0.0058 [-0.0058, -0.0058] | 0 / 0 | 0 / 0 |
| mixkvq_k2.3 | +0.0262 [+0.0262, +0.0262] | -0.0147 [-0.0147, -0.0147] | -0.0063 [-0.0063, -0.0063] | +0.0082 [+0.0082, +0.0082] | 0 / 0 | 0 / 0 |
| mixkvq_k2.3_vtool | +0.0525 [+0.0525, +0.0525] | -0.0213 [-0.0213, -0.0213] | +0.0200 [+0.0200, +0.0200] | +0.0016 [+0.0016, +0.0016] | 0 / 0 | 0 / 0 |
| mixkvq_k2.3_vtarget | +0.0344 [+0.0344, +0.0344] | -0.0239 [-0.0239, -0.0239] | +0.0020 [+0.0020, +0.0020] | -0.0010 [-0.0010, -0.0010] | 0 / 0 | 0 / 0 |
| mixkvq_k2.3_voracle | +0.0484 [+0.0484, +0.0484] | -0.0272 [-0.0272, -0.0272] | +0.0159 [+0.0159, +0.0159] | -0.0042 [-0.0042, -0.0042] | 0 / 0 | 0 / 0 |
| mixkvq_k2.3_v2_exactpf | +0.0203 [+0.0203, +0.0203] | -0.0164 [-0.0164, -0.0164] | -0.0122 [-0.0122, -0.0122] | +0.0065 [+0.0065, +0.0065] | 0 / 0 | 0 / 0 |

## Timing (upper bounds)

- All times: one A40, plain PyTorch (unfused quantize -> dequantize, no bit packing, no custom kernels), so they are upper bounds for a packed implementation. pause_work = past_attn (vpast rows only) + alloc + quant + offload: the work that must finish before the tool returns. If it does not fit, the extra time before the first reply token is max(0, pause_work - pause). reload (host -> device) happens after the pause for every scheme and is shown separately.
- after_tool = attention collection (the tool-output queries' attention over the history; row (a) only) + allocation (MixKVQ key tiers, value error tables, value-bit search) + quantization (unfused quantize -> dequantize of every layer's middle, writing the cache). All of it happens after the tool returns and before the first reply token, so it is added latency in full. Plain PyTorch on one A40: upper bounds.

Per step, median / p90 / max over pauses (ms):

| row | past_attn | alloc | quant | offload | pause_work | reload |
|---|---|---|---|---|---|---|
| uniform_bf16 | n/a | 0 / 0 / 0 | 7 / 7 / 7 | 98 / 98 / 98 | 105 / 105 / 105 | 140 / 140 / 140 |
| noise_ctrl | n/a | 0 / 0 / 0 | 8 / 8 / 8 | 112 / 112 / 112 | 120 / 120 / 120 | 138 / 138 / 138 |
| uniform_int2 | n/a | 0 / 0 / 0 | 118 / 118 / 118 | 21 / 21 / 21 | 139 / 139 / 139 | 27 / 27 / 27 |
| uniform_int3 | n/a | 0 / 0 / 0 | 118 / 118 / 118 | 29 / 29 / 29 | 147 / 147 / 147 | 38 / 38 / 38 |
| uniform_int4 | n/a | 0 / 0 / 0 | 118 / 118 / 118 | 32 / 32 / 32 | 149 / 149 / 149 | 40 / 40 / 40 |
| mixkvq_k2.3 | n/a | 38 / 38 / 38 | 132 / 132 / 132 | 23 / 23 / 23 | 193 / 193 / 193 | 29 / 29 / 29 |
| mixkvq_k2.3_vtool | n/a | 644 / 644 / 644 | 123 / 123 / 123 | n/a | n/a | n/a |
| mixkvq_k2.3_vtarget | n/a | 644 / 644 / 644 | 119 / 119 / 119 | 22 / 22 / 22 | n/a | 29 / 29 / 29 |
| mixkvq_k2.3_voracle | n/a | 649 / 649 / 649 | 119 / 119 / 119 | 22 / 22 / 22 | n/a | 29 / 29 / 29 |
| mixkvq_k2.3_v2_exactpf | n/a | 38 / 38 / 38 | 123 / 123 / 123 | n/a | n/a | n/a |

Fits inside the pause (pauses whose step time <= their own recorded pause, of the pauses with a timing; share of all recorded pauses at least as long, averaged over this row's pause times), and the extra time before the first reply token when it does not fit:

| row | alloc fits | quant fits | offload fits | pause_work fits | pause_work vs all 719 | extra ms: mean / median / p90 / max |
|---|---|---|---|---|---|---|
| uniform_bf16 | 1/1 | 1/1 | 1/1 | 1/1 | 100% | 0 / 0 / 0 / 0 |
| uniform_int2 | 1/1 | 1/1 | 1/1 | 1/1 | 95% | 0 / 0 / 0 / 0 |
| uniform_int3 | 1/1 | 1/1 | 1/1 | 0/1 | 69% | 5 / 5 / 5 / 5 |
| uniform_int4 | 1/1 | 1/1 | 1/1 | 0/1 | 60% | 8 / 8 / 8 / 8 |
| mixkvq_k2.3 | 1/1 | 1/1 | 1/1 | 0/1 | 29% | 52 / 52 / 52 / 52 |
| mixkvq_k2.3_vtarget | 0/1 | 1/1 | 1/1 | n/a | n/a | n/a |
| mixkvq_k2.3_voracle | 0/1 | 1/1 | 1/1 | n/a | n/a | n/a |

Rows compressed after the tool returns (no work inside the pause; all of it delays the first reply token), median / p90 / max over pauses (ms):

| row | attention collection | allocation | quantization | extra time before the first reply token |
|---|---|---|---|---|
| mixkvq_k2.3_vtool | 59 / 59 / 59 | 644 / 644 / 644 | 123 / 123 / 123 | 826 / 826 / 826 |
| mixkvq_k2.3_v2_exactpf | none | 38 / 38 / 38 | 123 / 123 / 123 | 161 / 161 / 161 |

## Recorded tool pauses

- Pause = the tool message's `extra.timestamp` minus the preceding assistant message's `extra.timestamp` in the raw recordings (data/swe/raw/*.traj.json: the 10 mini-SWE-agent runs on SWE-bench Verified in data.INSTANCES, from john-b-yang/20260901_mini-v2.4.2_gemini-3-5-flash). The assistant timestamp is taken when the model's response is logged, the tool timestamp when the command's output is logged, so the gap is the command's run time in the SWE-bench Docker container plus harness overhead (commands time out at 60 s). Every assistant message issues exactly one command and is followed by exactly one tool message (719 pairs; the 10 final assistant messages end in `exit`). Gate turn k = the k-th assistant -> tool pair, as in data.conversation.
- These durations were measured on the machine that made the recordings, not on ours. 'Fits inside the pause' compares each pause's timed work with its own recorded pause; the share of all 719 recorded pauses that are at least as long is given too.
- All recorded: 719 pauses: min 0.129 s, p10 0.141, median 0.153, p90 1.255, p99 51.194, max 60.11 s.
- This job's pauses: 1 pauses: min 0.141 s, p10 0.141, median 0.141, p90 0.141, p99 0.141, max 0.14 s.

## Settings

- Row (a) mixkvq_k2.3_vtool: the cache stays exact (bf16, on the GPU) during the tool pause and is compressed after the tool returns. The tool output is prefilled on the exact cache; the squared attention its queries give each history token sets the value bits (Kush's allocator, 1-6 bits, 1-bit floor, 3-bit tag paid from the int2 value budget); the history is then compressed (MixKVQ@2.3 keys, those value bits) and the reply runs on the compressed history plus the tool output's exact KV. Nothing is offloaded during the pause, so this design frees no GPU memory while the tool runs; the saving applies from the reply on.
- Row (b) mixkvq_k2.3_vtarget: value bits from the target queries' attention (the future; offline only). The combined row mixkvq_k2.3_voracle uses the sum of both, as in the first MixKVQ job. Both run in the old mode: the tool output is prefilled on the compressed history, as in every other row.
- mixkvq_k2.3_v2_exactpf (diagnostic): (a)'s mode with uniform int2 values, to separate the effect of prefilling the tool output on the exact cache from the effect of the value bits.
- Every pause checks that uniform maps through mixbits equal run_gate's uniform rows bit for bit on that pause's KV (kvm.quant for 2 and 4 bits, fakequant for 3); the job stops otherwise.
- MixKVQ tiers: global percentiles of A = I x S over every (layer, KV head, 128-token block, channel), set so the token-weighted average key code bits are 2.3 or 2.7 (bf16 counted as 16). The paper's thresholds (tau_BF16, tau_INT4) = (1.44, 0.79) were tuned with Optuna on GSM8K for R1-Distill-Llama-8B and are not used. The paper does not give the split between tiers: half of the bits above int2 go to bf16 channels, half to int4.
- I = mean |query| after RoPE per channel over every history query (the running accumulator of the paper's App. D.2, read at quantization time, which in this design is the pause), summed over the 4 query heads of each KV head. S = the channel's range over each 128-token block (the paper's residual length R = 128).
- Quantization groups: keys per channel over 16-token blocks, values per token (the gate's layout; the paper uses G = 32). bf16 everywhere: block 0 (16 tokens), the last 64 tokens and the partial tail block (the gate's pins; the paper's ablations use 32 sink tokens and R = 128). Values are uniform int2 in mixkvq_*, as in the paper.
- Bytes include fp16 scale + zero per quantized group, the bf16 channels' raw values, MixKVQ's tier map (2 bits per channel per head per 128-token block), Kush's bit map (3 bits per channel pair per head) and the 3-bit value tag per token and head (paid out of the value budget).
- Past attention: squared attention from the last 4096 history queries, divided by how many of them could see each token. Oracle: squared attention from the tool output and target queries (offline only).
