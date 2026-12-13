# Step 9: final method and final results

[Project overview](../README.md) | Before: [Step 8, bit allocation on the 8B model](../08_Bit_Allocation_8B/)

## Documents

| File | What it is |
|---|---|
| [`Final_Report.pdf`](Final_Report.pdf) | The final report |
| [`Poster.pdf`](Poster.pdf) | The final poster |

The same two files are also at the top level of the repository.

## Code

| File | What it is |
|---|---|
| [`code/final_method_1B_model.ipynb`](code/final_method_1B_model.ipynb) | The final method on Llama-3.2-1B: one Colab notebook, with its outputs. Open it in Google Colab with a T4 or L4 GPU and run all cells |
| [`code/final_method_8B_model/mixbits.py`](code/final_method_8B_model/mixbits.py) | The final method on Llama-3.1-8B: bit allocation for keys and values |
| [`code/final_method_8B_model/run_mixbits.py`](code/final_method_8B_model/run_mixbits.py) | Runs it on the 31 tool calls, with the guesser and the timing |
| [`code/final_method_8B_model/summarize_mixbits.py`](code/final_method_8B_model/summarize_mixbits.py) | Tables, 95% ranges and verdicts |
| [`code/make_figures.py`](code/make_figures.py) | Draws the three figures below from the result files |

These are the same files as in [Step 7, experiment 5](../07_Bit_Allocation_1B/5_Final_Method/) and
[Step 8](../08_Bit_Allocation_8B/). To run the 8B code, use the Step 8 folder: it also holds the files this
code imports and the job script.

## Results

| File | What it holds |
|---|---|
| [`results/1B_model_all_methods.csv`](results/1B_model_all_methods.csv) | 1B model: damage of every method at 2-bit and 3-bit memory, with 95% ranges |
| [`results/1B_model_head_to_head.csv`](results/1B_model_head_to_head.csv) | 1B model: pairs of methods compared on the same words |
| [`results/1B_model_per_recording.csv`](results/1B_model_per_recording.csv) | 1B model: every method on each of the 10 recordings |
| [`results/1B_model_time_per_turn.csv`](results/1B_model_time_per_turn.csv) | 1B model: time for the guess, the bit decision and the shrinking |
| [`results/8B_model_all_methods.md`](results/8B_model_all_methods.md) | 8B model: every method, the pass rules and verdicts, bit agreement, timing |
| [`results/8B_model_per_tool_call.csv`](results/8B_model_per_tool_call.csv) | 8B model: every method on each of the 31 tool calls |
| [`results/tool_call_lengths_719_calls.csv`](results/tool_call_lengths_719_calls.csv) | Length of every recorded tool call |
| [`figures/`](figures/) | The three figures below |

## The final method

No token is kept exact. The old cache is stored at an average of 2 bits, the same memory as plain 2-bit
storage, but the bits are spread unevenly.

1. **While the tool runs,** the model writes 4 short guesses (32 tokens each) of what comes next. It cannot
   see the tool output yet.
2. **Key bits:** each number inside a key gets 0 to 6 bits. Numbers that past queries used heavily get more.
3. **Value bits:** each old token gets 1 to 6 bits. Tokens that the guesses and the past replies looked at get
   more.
4. The cache is shrunk with those bits before the tool returns.

## Result 1: on the 1B model, key bits remove 73% of the damage and the guess removes 19% more

![Damage at 2-bit memory on the 1B model](figures/Figure_1_Damage_1B_Model.png)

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

![Damage against memory on the 8B model](figures/Figure_2_Damage_vs_Memory_8B_Model.png)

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

![How long tool calls last](figures/Figure_3_Tool_Call_Time.png)

719 recorded tool calls. The guess was timed on one A40 GPU with code that was not optimized. It fits in 2 of
31 tested tool calls; the key-bit pipeline fits in 19. The 4% of calls that last longer than a guess hold 77%
of all waiting time.

## What we learned

- Which key numbers matter is stable across queries, so past queries are a cheap guide for key bits.
- Which values matter depends on the tool output and the reply, which do not exist yet when the guess is made.
- Reading a new tool output over an already shrunk history adds error before the reply starts.
- Plain 3-bit quantization is a high bar. No mixed-precision or speculative scheme that we could build beats it
  at lower memory.
- Tool-call time is very uneven: a few long calls hold most of the waiting time.

## What was reached

| Goal | Reached? |
|---|---|
| Less damage at the same memory | Yes: 78% less than plain 2-bit on the 1B model, about half on the 8B model |
| Less memory for the same damage | No: nothing that can be built reaches plain 3-bit quality with less memory |
| The guess fits inside a typical tool call | No: 6.3 s against a median of 0.15 s |

## Redrawing the figures

Run from this folder. It needs `matplotlib`.

```bash
python code/make_figures.py results/1B_model_all_methods.csv results/tool_call_lengths_719_calls.csv figures
```
