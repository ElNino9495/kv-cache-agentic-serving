# Step 9: final method and final results

[Project overview](../README.md) | Before: [Step 8, the 8B model and timing](../8_phase5_mixkvq_and_timing_on_8B/)

| | |
|---|---|
| **Final report** | [`final_report.pdf`](final_report.pdf) |
| **Poster** | [`poster.pdf`](poster.pdf) |

## The final method

No token is kept exact. The old cache is stored at an average of 2 bits, the same memory as plain 2-bit
storage, but the bits are spread unevenly.

1. **While the tool runs,** the model writes 4 short guesses (32 tokens each) of what comes next. It cannot
   see the tool output yet.
2. **Key bits:** each number inside a key gets 0 to 6 bits. Numbers that past queries used heavily get more.
3. **Value bits:** each old token gets 1 to 6 bits. Tokens that the guesses and the past replies looked at get
   more.
4. The cache is shrunk with those bits before the tool returns.

## Final code

| What | Code |
|---|---|
| The final method on the 1B model | [`7_phase4_bit_allocation_on_1B/5_final_mix_keys_and_values/code/`](../7_phase4_bit_allocation_on_1B/5_final_mix_keys_and_values/code/) (one Colab notebook, with its outputs) |
| The final method on the 8B model | [`kv_manager/experiments/gate/run_mixbits.py`](../kv_manager/experiments/gate/run_mixbits.py), [`mixbits.py`](../kv_manager/experiments/gate/mixbits.py), [`summarize_mixbits.py`](../kv_manager/experiments/gate/summarize_mixbits.py) |
| The three figures below | [`code/make_figures.py`](code/make_figures.py) |

## Final result files

| What | Results |
|---|---|
| 1B model: every method, every recording | [`7_phase4_bit_allocation_on_1B/5_final_mix_keys_and_values/results/`](../7_phase4_bit_allocation_on_1B/5_final_mix_keys_and_values/results/) (`summary.csv`, `head_to_head.csv`, `per_recording.csv`) |
| 8B model: every method, with the pass rules | [`kv_manager/results/gate_mixkvq/llama-3.1-8b-instruct-real-guess/summary.md`](../kv_manager/results/gate_mixkvq/llama-3.1-8b-instruct-real-guess/summary.md) |
| Length of all 719 recorded tool calls | [`kv_manager/results/gate_mixkvq/llama-3.1-8b-instruct-real-guess/pauses_all.csv`](../kv_manager/results/gate_mixkvq/llama-3.1-8b-instruct-real-guess/pauses_all.csv) |

## Result 1: on the 1B model, key bits remove 73% of the damage and the guess removes 19% more

![Damage at 2-bit memory on the 1B model](figures/1_damage_1B_model.png)

Llama-3.2-1B, 10 recordings, 200 tool calls. Damage is the KL divergence from the exact cache on the real next
reply. Black lines are 95% ranges.

| Method | 2-bit memory | 3-bit memory |
|---|---|---|
| Plain quantization | 0.0991 | 0.0102 |
| Key bits | 0.0265 | 0.0036 |
| Key bits + value bits from past attention | 0.0257 | 0.0043 |
| Key bits + value bits from the guess | 0.0297 | **0.0029** |
| **Key bits + value bits from past attention and the guess (final method)** | **0.0215** | 0.0038 |
| Best case: value bits from the real next reply | 0.0098 | 0.0018 |

Plain 4-bit is 0.0020. At 2-bit the final method beats key bits alone in 9 of 10 recordings.

## Result 2: on the 8B model the order is the same, and only a perfect guess reaches 3-bit quality

![Damage against memory on the 8B model](figures/2_damage_vs_memory_8B_model.png)

Llama-3.1-8B, 31 tool calls.

| Method | Memory (share of the exact cache) | Damage (KL) |
|---|---|---|
| Plain 2-bit | 20.0% | 0.0265 |
| Plain 3-bit | 26.3% | 0.0025 |
| Plain 4-bit | 32.5% | 0.0009 |
| Key bits | 21.0% | 0.0129 |
| Key bits + value bits from the guess | 21.0% | 0.0079 |
| Key bits + value bits from past attention and the guess | 21.0% | 0.0092 |
| Best case: value bits from the real next reply | 21.0% | 0.0024 |

Key bits remove about half of plain 2-bit's damage. The gain of the guess over key bits is not statistically
clear on these 31 tool calls. The best case gives plain 3-bit quality with about 20% less memory.

## Result 3: a guess takes 6.3 seconds, and half of all tool calls end within 0.15 seconds

![How long tool calls last](figures/3_tool_call_time.png)

719 recorded tool calls. The guess was timed on one A40 GPU with code that was not optimized. It fits in 2 of
31 tested tool calls; the key-bit pipeline fits in 19. The 4% of calls that last longer than a guess hold 77%
of all waiting time.

## What we learned

- Which key numbers matter is stable across queries, so past queries are a cheap guide for key bits.
- Which values matter depends on the tool output and the reply, which do not exist yet when the guess is made.
- Reading a new tool output over an already shrunk history adds error before the reply starts.
- Plain 3-bit quantization is a high bar. No mixed-precision or speculative scheme that we could build beats it
  at lower memory.
- Tool-call time is very uneven, so guessing should be done only when a call is expected to be long.

## What it is, and what it is not

| Goal | Reached? |
|---|---|
| Less damage at the same memory | Yes: 78% less than plain 2-bit on the 1B model, about half on the 8B model |
| Less memory for the same damage | No: nothing that can be built reaches plain 3-bit quality with less memory |
| The guess fits inside a typical tool call | No: 6.3 s against a median of 0.15 s |

## Next steps

- Guess only on long tool calls.
- Predict value bits right after the tool output arrives, with a fast draft model that can see it.
- Fused kernels for mixed-bit packing, and plain 3-bit reload inside vLLM to measure real time to first token.
- Task completion on SWE-bench and longer agent runs, to check that next-word damage translates to accuracy.

## Redrawing the figures

From the repository root:

```bash
python 9_final_results/code/make_figures.py \
    7_phase4_bit_allocation_on_1B/5_final_mix_keys_and_values/results/summary.csv \
    kv_manager/results/gate_mixkvq/llama-3.1-8b-instruct-real-guess/pauses_all.csv \
    9_final_results/figures
```

It needs `matplotlib`.
