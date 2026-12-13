# Experiment 2: different bits for the numbers inside a key (one recording)

Code: [`code/kv_guided_bits_experiment_colab.ipynb`](code/kv_guided_bits_experiment_colab.ipynb) (a Colab notebook, with its outputs). Results: [`results/`](results/)

Back to the [overview](../README.md). Before: [experiment 1](../1_pool_and_guesser/). Next: [experiment 3](../3_key_bits_ten_recordings/).

## Why

Experiment 1 showed that keeping some tokens exact (16-bit) costs too much memory.
So this experiment keeps no exact tokens. All earlier work asked "which tokens matter". This one asks "which numbers inside every token matter".

## The idea

Every old token has a key: 64 numbers per head. A new word multiplies its query with the key, number by number. Where the query is close to zero, the key number hardly matters.

Plain quantization gives all 64 numbers the same bits. Here the total bits stay the same, but the numbers that queries use heavily get more bits (up to 6) and the others get fewer (down to 0).

How the bits are shared out, for each layer and head:

1. Measure the rounding error of each key number at 0, 1, ... 6 bits.
2. Multiply it by how big the queries are at that number.
3. Pick the bits that make the total as small as possible, with the average fixed at 2 or 3.

Llama rotates key numbers in pairs (number i with number i+32), so each pair gets the same bits.

Only the keys are treated this way. Values are shrunk the plain way in every method.

## What was compared (same memory in every row of a bit level)

| Method | Where the key bits go |
|---|---|
| Plain 2 / 3 / 4-bit | Same bits for every number |
| No queries | By how spread out the key numbers are |
| Past queries | By the queries of words already written |
| Guesser | By the queries of guessed next words (4 guesses of 32 words, written during the tool call) |
| Real next words | By the queries of the real next words (best case, not possible in practice) |

## Setup

- Recording `django__django-11265`, 20 turns, 1,109 scored reply tokens. GPU: T4.
- Model `unsloth/Llama-3.2-1B-Instruct`, guesser = the same model.

## Results (KL from the exact KV cache, lower is better)

| Method | 2-bit size | 3-bit size |
|---|---|---|
| Plain | 0.1121 | 0.0111 |
| No queries | 0.0530 | 0.0071 |
| Past queries | 0.0334 | 0.0040 |
| Guesser | 0.0303 | 0.0037 |
| Real next words (best case) | 0.0317 | 0.0039 |

Plain 4-bit: 0.0021.

![damage at the same memory](results/1_damage_same_memory.png)

Cost per turn: the guesser about 1.6 seconds, deciding the bits 186 ms, shrinking 34 ms.

## What worked

- First win over plain quantization at exactly the same memory: about 70% less damage at 2-bit and about 64% at 3-bit.
- Half of the gain comes without any queries, the rest from knowing the queries.

## What was missing

- Only one recording, so small differences cannot be trusted.
- The guesser looked about 9% better than past queries, but the 95% ranges overlap.
- It is not a memory saving: 2-bit with this method (0.0303) is still worse than plain 3-bit (0.0111).

## What came next

Run the same test on ten recordings to see if the win and the guesser's small lead are real. That is [experiment 3](../3_key_bits_ten_recordings/).

## Files

| File | What it is |
|---|---|
| `code/kv_guided_bits_experiment_colab.ipynb` | The notebook, with the outputs of the run |
| `results/summary.csv` | One row per method |
| `results/head_to_head.csv` | Pairs of methods compared on the same words, with 95% ranges |
| `results/cost.csv` | Time per turn |
| `results/bit_agreement_summary.csv` | How close each method's bits are to the best case |
| `results/settings.json` | The settings of the run |
| `results/*.png` | Graphs |

To run: open the notebook in Colab, pick a GPU, Run all. Results go to `/content/kv_guided_bits_experiment/results` and to Google Drive under `MyDrive/kv_guided_bits_experiment`.
