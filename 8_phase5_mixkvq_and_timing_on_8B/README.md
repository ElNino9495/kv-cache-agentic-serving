# Step 8: the same method on the 8B model, and timing (Phase 5)

[Project overview](../README.md) | Before: [Step 7, bit allocation on the 1B model](../7_phase4_bit_allocation_on_1B/) | Next: [Step 9, final results](../9_final_results/)

Step 7 found, on the 1B model, that key bits and guessed value bits lower the damage at the same memory. This
step runs the same ideas on Llama-3.1-8B and measures whether the work fits inside a tool call.

## Questions

1. Do key bits and guessed value bits hold on the 8B model?
2. Can they match plain 3-bit quality with fewer bytes?
3. Does the work fit inside a tool call?

## Code

The code lives in the shared 8B code folder, [`kv_manager/`](../kv_manager/).

| File | What it does |
|---|---|
| [`kv_manager/experiments/gate/mixbits.py`](../kv_manager/experiments/gate/mixbits.py) | Bit allocation: MixKVQ tiers for keys, bits per token for values |
| [`kv_manager/experiments/gate/run_mixbits.py`](../kv_manager/experiments/gate/run_mixbits.py) | Runs the study on the 31 pauses, including the guesser and the timing |
| [`kv_manager/experiments/gate/summarize_mixbits.py`](../kv_manager/experiments/gate/summarize_mixbits.py) | Tables, paired 95% ranges, verdicts, tool-call lengths |
| [`kv_manager/experiments/gate/greatlakes_mixkvq.sbatch`](../kv_manager/experiments/gate/greatlakes_mixkvq.sbatch) | Cluster job file |
| [`kv_manager/tests/test_mixbits.py`](../kv_manager/tests/test_mixbits.py), [`test_guesser.py`](../kv_manager/tests/test_guesser.py) | Unit tests |

## Results

All under [`kv_manager/results/gate_mixkvq/`](../kv_manager/results/gate_mixkvq/). Each folder has `summary.md`
with the full tables.

| Job | Rules | Folder (recorded replies) |
|---|---|---|
| 1: key bits, value bits from past attention | R1 to R4, in [`RULES.md`](../kv_manager/results/gate_mixkvq/RULES.md) | [`llama-3.1-8b-instruct-real/`](../kv_manager/results/gate_mixkvq/llama-3.1-8b-instruct-real/) |
| 2: where the best case gets its information | R5, in [`RULES_R5.md`](../kv_manager/results/gate_mixkvq/RULES_R5.md) | [`llama-3.1-8b-instruct-real-split/`](../kv_manager/results/gate_mixkvq/llama-3.1-8b-instruct-real-split/) |
| 3: the guesser | R6 to R8, in [`RULES_R6.md`](../kv_manager/results/gate_mixkvq/RULES_R6.md) | [`llama-3.1-8b-instruct-real-guess/`](../kv_manager/results/gate_mixkvq/llama-3.1-8b-instruct-real-guess/) |

Each job was also run on text written by the model itself (the `self-T0.7` folders), for information.
The length of every recorded tool call is in
[`pauses_all.csv`](../kv_manager/results/gate_mixkvq/llama-3.1-8b-instruct-real-guess/pauses_all.csv).

## How the test works

- Llama-3.1-8B-Instruct, the same 31 tool-call pauses as Step 5.
- **Keys:** MixKVQ, set so that the average is 2.3 or 2.7 key bits.
- **Values:** bits per token from past attention, from the tool output's attention, from a guesser, or from the
  real reply (best case). Every value keeps at least 1 bit.
- **The guesser:** during the pause the 8B model writes 4 guesses of 32 tokens for itself. It cannot see the
  tool output.
- Pass rules were written down before each job.
- In the code and the result files of this step, "Experiments/5" means the final experiment of Step 7
  ([`5_final_mix_keys_and_values`](../7_phase4_bit_allocation_on_1B/5_final_mix_keys_and_values/)).

## Results in numbers

| Row (31 pauses, recorded replies) | Memory (share of exact cache) | ΔNLL | KL |
|---|---|---|---|
| Plain 2-bit | 20.0% | +0.0332 | 0.0265 |
| Plain 3-bit | 26.3% | −0.0001 | 0.0025 |
| Plain 4-bit | 32.5% | +0.0009 | 0.0009 |
| Key bits (2.3) | 21.0% | +0.0184 | 0.0129 |
| + value bits from past attention | 21.0% | +0.0204 | 0.0113 |
| + value bits from the guesser | 21.0% | +0.0154 | 0.0079 |
| + value bits from past attention and the guesser | 21.0% | +0.0166 | 0.0092 |
| + value bits from the real reply (best case) | 21.0% | +0.0027 | 0.0024 |

| Rule | Question | Verdict |
|---|---|---|
| R1 | Do key bits beat plain 2-bit? | PASS: −0.0156 [−0.0333, −0.0024] |
| R2 | Key bits + value bits from past attention as good as plain 3-bit, with fewer bytes? | FAIL: +0.0219 [+0.0093, +0.0365] |
| R3 | Do value bits from past attention help? | FAIL: +0.0021 [−0.0075, +0.0131] |
| R4 | Is there room for a guesser? | PASS: the best case is within +0.0044 of plain 3-bit at 20% fewer bytes |
| R5 | Are value bits from the tool output's attention enough? | FAIL: +0.0149 [+0.0063, +0.0241] against plain 3-bit |
| R6 | Do value bits from past attention + guesser beat key bits alone? | FAIL: −0.0017 [−0.0106, +0.0081] |
| R7 | Is that as good as plain 3-bit, with fewer bytes? | FAIL: +0.0168 [+0.0059, +0.0301] |
| R8 | Does it close half of the gap from key bits to the best case? | FAIL: it closes 11% |

## What it shows

- **Key bits work:** they remove about half of plain 2-bit's damage at almost the same memory. All key methods
  land at about the same damage, so what is left is in the 2-bit values.
- **Past attention does not help for values,** the same as on the 1B model.
- **The guesser gives the lowest damage of anything that can be built,** and its bits match the best case most
  often (70% of tokens, against 54% for past attention). But on 31 pauses the gain over key bits is not
  statistically clear.
- **Only the real reply's attention reaches plain 3-bit quality,** at about 20% fewer bytes. Everything
  available before the reply stays above plain 3-bit.
- Reading the tool output on the exact cache and compressing afterwards helps a little (−0.0045).

## Timing

The recordings carry timestamps, so the length of each of the 719 tool calls is known: median 0.153 s,
90th percentile 1.26 s, maximum 60 s. Work times are from one A40 in plain PyTorch, so they are upper bounds.

| Work | Median time | Fits in its own pause |
|---|---|---|
| Plain 2-bit (quantize, move to CPU) | 0.26 s | 20 of 31 |
| Key bits (choose, quantize, move to CPU) | 0.28 s; choosing takes 19 ms | 19 of 31 |
| One round of guesses | 6.3 s | 2 of 31 |

- Key bits cost almost nothing extra.
- A round of guesses does not fit a typical tool call.
- The 4% of calls that last longer than a guess hold 77% of all waiting time, so guessing only on long calls
  would still cover most of the time a cache sits idle.

## How to run

[`kv_manager/README.md`](../kv_manager/README.md). It needs a GPU with 40 GB or more.
