# MixKVQ study: llama-3.1-8b-instruct-self-T0.7-split

Model unsloth/Llama-3.1-8B-Instruct, self targets, 31 pauses, run id 20261130-142515-split-self; peak memory 32.9 GiB; 9 min of pause processing.

## Pre-registered decision rules (verbatim)

- R5 (memory saving without any guessing): mixkvq_k2.3_vtool (row (a): MixKVQ keys at 2.3 average key bits + per-token value bits from the tool-output queries' attention only, 1-bit floor, the same byte budget; the cache stays exact during the pause and is compressed after the tool returns) is not worse than uniform_int3: the 95% CI upper bound of mean dNLL(mixkvq_k2.3_vtool) - dNLL(uniform_int3) is below +0.01, AND its bytes are below uniform_int3's on every pause. PASS = a memory saving without any guessing.
- Judge R5 only on the rows named in it; do not substitute another row (mixkvq_k2.3_vtarget, mixkvq_k2.3_voracle or mixkvq_k2.3_v2_exactpf) after the fact.

- The CI is a paired 95% bootstrap CI over pauses (plot_gate.paired_ci: 2000 resamples, seed 0); means are over pauses; uniform_int3 is rerun in the same job, so the comparison is within one run.
- The verdict is taken on the real-target job (the gate's recorded next agent messages, <= 256 tokens). The self-target job (run 4's T=0.7 targets, <= 64 tokens) is tested the same way and reported for information only.
- Rows are fixed in run_mixbits.py (--rows split) before the run. Rows (b) mixkvq_k2.3_vtarget, the combined mixkvq_k2.3_voracle and mixkvq_k2.3_v2_exactpf are diagnostics and enter no rule.

### Verdicts from this job (self targets; for information only)

- **R5: FAIL**
  - mixkvq_k2.3_vtool - uniform_int3 = +0.0098 [+0.0010, +0.0190]: CI upper < +0.01 -> no
  - bytes 0.2095 vs 0.2625 of bf16 (mean); fewer bytes on every pause -> yes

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
| mixkvq_k2.3_vtool | +0.0123 | +0.0111 | 0.0105 | 0.977 | 0.2095 | 2.300 | 1.977 |
| mixkvq_k2.3_vtarget | +0.0035 | +0.0039 | 0.0043 | 0.979 | 0.2095 | 2.300 | 1.977 |
| mixkvq_k2.3_voracle | +0.0034 | +0.0034 | 0.0031 | 0.983 | 0.2095 | 2.300 | 1.977 |
| mixkvq_k2.3_v2_exactpf | +0.0223 | +0.0197 | 0.0151 | 0.964 | 0.2095 | 2.300 | 2.000 |

Paired differences (mean [95% CI] over pauses; wins / losses = pauses better / worse by more than 2 x s.d.(noise_ctrl) = 0.0065):

| row | dNLL vs uniform_int2 | KL vs uniform_int2 | dNLL vs uniform_int3 | KL vs uniform_int3 | wins/losses vs int2 | wins/losses vs int3 |
|---|---|---|---|---|---|---|
| uniform_int2 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0321 [+0.0210, +0.0440] | +0.0264 [+0.0215, +0.0318] | 0 / 0 | 3 / 25 |
| uniform_int3 | -0.0321 [-0.0440, -0.0210] | -0.0264 [-0.0318, -0.0215] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 25 / 3 | 0 / 0 |
| uniform_int4 | -0.0345 [-0.0463, -0.0234] | -0.0287 [-0.0342, -0.0236] | -0.0024 [-0.0066, +0.0019] | -0.0023 [-0.0030, -0.0017] | 25 / 2 | 12 / 5 |
| mixkvq_k2.3 | -0.0113 [-0.0181, -0.0042] | -0.0119 [-0.0150, -0.0093] | +0.0208 [+0.0118, +0.0305] | +0.0145 [+0.0115, +0.0181] | 19 / 3 | 3 / 19 |
| mixkvq_k2.3_vtool | -0.0224 [-0.0345, -0.0101] | -0.0191 [-0.0253, -0.0131] | +0.0098 [+0.0010, +0.0190] | +0.0073 [+0.0038, +0.0121] | 21 / 4 | 5 / 16 |
| mixkvq_k2.3_vtarget | -0.0312 [-0.0436, -0.0201] | -0.0252 [-0.0307, -0.0204] | +0.0009 [-0.0065, +0.0079] | +0.0012 [+0.0001, +0.0022] | 25 / 2 | 7 / 9 |
| mixkvq_k2.3_voracle | -0.0313 [-0.0449, -0.0187] | -0.0264 [-0.0319, -0.0215] | +0.0009 [-0.0061, +0.0071] | -0.0000 [-0.0011, +0.0008] | 25 / 3 | 9 / 7 |
| mixkvq_k2.3_v2_exactpf | -0.0124 [-0.0208, -0.0034] | -0.0145 [-0.0178, -0.0114] | +0.0198 [+0.0114, +0.0294] | +0.0119 [+0.0088, +0.0157] | 17 / 6 | 4 / 23 |

## Timing (upper bounds)

- All times: one A40, plain PyTorch (unfused quantize -> dequantize, no bit packing, no custom kernels), so they are upper bounds for a packed implementation. pause_work = past_attn (vpast rows only) + alloc + quant + offload: the work that must finish before the tool returns. If it does not fit, the extra time before the first reply token is max(0, pause_work - pause). reload (host -> device) happens after the pause for every scheme and is shown separately.
- after_tool = attention collection (the tool-output queries' attention over the history; row (a) only) + allocation (MixKVQ key tiers, value error tables, value-bit search) + quantization (unfused quantize -> dequantize of every layer's middle, writing the cache). All of it happens after the tool returns and before the first reply token, so it is added latency in full. Plain PyTorch on one A40: upper bounds.

Per step, median / p90 / max over pauses (ms):

| row | past_attn | alloc | quant | offload | pause_work | reload |
|---|---|---|---|---|---|---|
| uniform_bf16 | n/a | 0 / 0 / 0 | 12 / 24 / 25 | 211 / 404 / 425 | 224 / 428 / 450 | 276 / 523 / 551 |
| noise_ctrl | n/a | 0 / 0 / 0 | 13 / 24 / 98 | 210 / 393 / 424 | 222 / 417 / 450 | 270 / 520 / 551 |
| uniform_int2 | n/a | 0 / 0 / 0 | 225 / 433 / 458 | 42 / 81 / 85 | 267 / 514 / 543 | 55 / 95 / 110 |
| uniform_int3 | n/a | 0 / 0 / 0 | 225 / 433 / 458 | 55 / 98 / 105 | 280 / 532 / 563 | 73 / 130 / 151 |
| uniform_int4 | n/a | 0 / 0 / 0 | 225 / 433 / 458 | 66 / 126 / 139 | 293 / 563 / 597 | 88 / 165 / 174 |
| mixkvq_k2.3 | n/a | 19 / 35 / 39 | 227 / 436 / 461 | 43 / 79 / 87 | 288 / 554 / 585 | 57 / 106 / 116 |
| mixkvq_k2.3_vtool | n/a | 1039 / 1891 / 1997 | 235 / 452 / 480 | n/a | n/a | n/a |
| mixkvq_k2.3_vtarget | n/a | 1039 / 1891 / 1997 | 226 / 436 / 461 | 44 / 78 / 89 | n/a | 57 / 108 / 114 |
| mixkvq_k2.3_voracle | n/a | 1040 / 1891 / 1997 | 227 / 436 / 461 | 44 / 71 / 84 | n/a | 58 / 90 / 118 |
| mixkvq_k2.3_v2_exactpf | n/a | 19 / 35 / 39 | 235 / 452 / 481 | n/a | n/a | n/a |

Fits inside the pause (pauses whose step time <= their own recorded pause, of the pauses with a timing; share of all recorded pauses at least as long, averaged over this row's pause times), and the extra time before the first reply token when it does not fit:

| row | alloc fits | quant fits | offload fits | pause_work fits | pause_work vs all 719 | extra ms: mean / median / p90 / max |
|---|---|---|---|---|---|---|
| uniform_bf16 | 31/31 | 31/31 | 20/31 | 20/31 | 49% | 51 / 0 / 188 / 300 |
| uniform_int2 | 31/31 | 20/31 | 31/31 | 20/31 | 47% | 72 / 0 / 258 / 386 |
| uniform_int3 | 31/31 | 20/31 | 31/31 | 19/31 | 43% | 77 / 0 / 272 / 409 |
| uniform_int4 | 31/31 | 20/31 | 30/31 | 16/31 | 36% | 84 / 0 / 298 / 439 |
| mixkvq_k2.3 | 31/31 | 20/31 | 31/31 | 17/31 | 36% | 84 / 0 / 293 / 424 |
| mixkvq_k2.3_vtarget | 4/31 | 20/31 | 31/31 | n/a | n/a | n/a |
| mixkvq_k2.3_voracle | 4/31 | 20/31 | 31/31 | n/a | n/a | n/a |

Rows compressed after the tool returns (no work inside the pause; all of it delays the first reply token), median / p90 / max over pauses (ms):

| row | attention collection | allocation | quantization | extra time before the first reply token |
|---|---|---|---|---|
| mixkvq_k2.3_vtool | 229 / 1058 / 10325 | 1039 / 1891 / 1997 | 235 / 452 / 480 | 1436 / 3358 / 12802 |
| mixkvq_k2.3_v2_exactpf | none | 19 / 35 / 39 | 235 / 452 / 481 | 254 / 487 / 518 |

## Recorded tool pauses

- Pause = the tool message's `extra.timestamp` minus the preceding assistant message's `extra.timestamp` in the raw recordings (data/swe/raw/*.traj.json: the 10 mini-SWE-agent runs on SWE-bench Verified in data.INSTANCES, from john-b-yang/20260901_mini-v2.4.2_gemini-3-5-flash). The assistant timestamp is taken when the model's response is logged, the tool timestamp when the command's output is logged, so the gap is the command's run time in the SWE-bench Docker container plus harness overhead (commands time out at 60 s). Every assistant message issues exactly one command and is followed by exactly one tool message (719 pairs; the 10 final assistant messages end in `exit`). Gate turn k = the k-th assistant -> tool pair, as in data.conversation.
- These durations were measured on the machine that made the recordings, not on ours. 'Fits inside the pause' compares each pause's timed work with its own recorded pause; the share of all 719 recorded pauses that are at least as long is given too.
- All recorded: 719 pauses: min 0.129 s, p10 0.141, median 0.153, p90 1.255, p99 51.194, max 60.11 s.
- This job's pauses: 31 pauses: min 0.131 s, p10 0.143, median 0.171, p90 1.700, p99 51.194, max 51.19 s.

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
