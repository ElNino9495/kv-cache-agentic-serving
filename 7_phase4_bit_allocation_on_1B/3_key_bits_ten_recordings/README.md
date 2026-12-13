# Experiment 3: different bits for the numbers inside a key (ten recordings)

Code: [`code/kv_guided_bits_many_recordings_colab.ipynb`](code/kv_guided_bits_many_recordings_colab.ipynb) (a Colab notebook, with its outputs). Results: [`results/`](results/)

Back to the [overview](../README.md). Before: [experiment 2](../2_key_bits_one_recording/). Next: [experiment 4](../4_value_bits_four_recordings/).

## Why

Experiment 2 beat plain quantization, but on one recording. Two things had to be checked on more data:

1. Does the win over plain hold?
2. Is the guesser really better than past queries?

## The idea

The same method as [experiment 2](../2_key_bits_one_recording/): the 64 numbers of a key get different bits, with the average fixed. Nothing was changed in the method.

What was added to the test:

- ten recordings in one run
- a table with every recording on its own row
- for every comparison, in how many recordings the first method was better
- 95% ranges that redraw whole recordings, which is stricter than redrawing turns

## Setup

- Ten recordings, 20 turns each: 200 turns, 8,980 scored reply tokens. GPU: L4.
- Model `unsloth/Llama-3.2-1B-Instruct`, guesser = the same model.

## Results (KL from the exact KV cache, lower is better)

| Method | 2-bit size | 3-bit size |
|---|---|---|
| Plain | 0.0988 | 0.0113 |
| No queries | 0.0442 | 0.0075 |
| Past queries | 0.0266 | 0.0042 |
| Guesser | 0.0260 | 0.0041 |
| Real next words (best case) | 0.0258 | 0.0040 |

Plain 4-bit: 0.0026.

![every recording](results/3_each_recording.png)

| Comparison | Result |
|---|---|
| Past queries against plain | 73% less damage at 2-bit, 63% at 3-bit. Better in 10 of 10 recordings |
| Guesser against past queries | 2 to 3% apart, no clear difference. Better in 6 of 10 recordings |
| Best case against past queries | About 3% apart |
| 2-bit with this method against plain 3-bit | Still worse, in 10 of 10 recordings |

How close the chosen bits are to the best case: past queries 91%, guesser 90%, no queries 52%.

Cost per turn: the guesser about 1.5 seconds, deciding the bits 134 ms, shrinking 21 ms.

One more check from this run: with only the keys at 2-bit (values exact) the damage is 0.0764. With only the values at 2-bit (keys exact) it is 0.0177.

## What worked

- The win over plain is real: about 70% less damage at the same memory, in every recording.
- The same top word is picked 95.4% of the time at 2-bit, against 90.8% for plain.

## Why the guesser part failed

- The guesser is no better than past queries. The small lead in experiment 2 was noise.
- Even the best case (the real next words) is only about 3% better than past queries. So there is nothing left to gain by knowing the future here.
- The reason: which key numbers are used heavily hardly changes from word to word. The words already written show it.

## What this means for the project

- Without the guesser, this method is very close to **MixKVQ** (arXiv 2512.19206), which also gives key channels different bits using recent queries. So the key part is not new.
- What this test adds to MixKVQ: an exact same-memory comparison, agent tool-call recordings, and the check that guessing ahead does not help for keys.

## What came next

Look for a place where knowing the future can help. The values were still shrunk the plain way, and a value matters only as much as its token is looked at.
Which tokens are looked at changes a lot from word to word (Phase 1 showed this). So the next test chooses bits per token for the values. That is [experiment 4](../4_value_bits_four_recordings/).

## Files

| File | What it is |
|---|---|
| `code/kv_guided_bits_many_recordings_colab.ipynb` | The notebook, with the outputs of the run |
| `results/summary.csv` | One row per method, all recordings together |
| `results/per_recording.csv` | Every recording on its own row |
| `results/head_to_head.csv` | Pairs of methods compared on the same words, with 95% ranges |
| `results/cost.csv` | Time per turn |
| `results/bit_agreement_summary.csv` | How close each method's bits are to the best case |
| `results/settings.json` | The settings of the run |
| `results/*.png` | Graphs |

To run: open the notebook in Colab, pick a GPU, Run all. About 2 minutes per recording. Results go to `/content/kv_guided_bits_multi/results` and to Google Drive under `MyDrive/kv_guided_bits_multi`.
