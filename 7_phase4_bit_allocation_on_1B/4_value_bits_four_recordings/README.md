# Experiment 4: different bits per token for the values (four recordings)

Code: [`code/kv_value_bits_experiment_colab.ipynb`](code/kv_value_bits_experiment_colab.ipynb) (a Colab notebook, with its outputs). Results: [`results/`](results/)

Back to the [overview](../README.md). Before: [experiment 3](../3_key_bits_ten_recordings/). Next: [experiment 5](../5_final_mix_keys_and_values/).

## Why

Experiment 3 gave two results:

- Different bits for the numbers inside a key beat plain quantization, but the guesser added nothing there.
- The values were still shrunk the plain way.

This experiment tries the guesser on the values.

## The idea

A value is used differently from a key. The model first decides how much to look at each old token (the attention), then takes that much of the token's value.

So for values the question is "which tokens will be looked at":

- A token that gets a lot of attention gets more bits for its value (up to 6).
- A token that gets almost none gets fewer bits (down to 0).
- The average stays at 2 or 3, so the memory is the same as plain. Each token needs a small tag saying how many bits it has (3 bits). The tag is paid for out of the value bits.

Keys use the method from experiment 3 (bits by past queries) in every row except plain.

Importance of a token = the sum of (attention on it) squared, over the words that look at it, for each layer and head.

## What was compared (same memory in every row of a bit level)

| Method | How the value bits are chosen |
|---|---|
| Plain | Same bits for every token (keys plain too) |
| Keys only | Same bits for every token |
| + values by size | By the value numbers alone, no attention |
| + values by past attention | By the attention each token got so far |
| + values by guesser | By the attention of guessed next words (4 guesses of 32 words during the tool call) |
| + values by past + guesser | The two scores added together |
| + values by real next attention | Best case, not possible in practice |

## Setup

- Four recordings, 20 turns each: 80 turns, 3,649 scored reply tokens. GPU: T4.
- Model `unsloth/Llama-3.2-1B-Instruct`, guesser = the same model.

## Results (KL from the exact KV cache, lower is better)

| Method | 2-bit size | 3-bit size |
|---|---|---|
| Plain | 0.0999 | 0.0102 |
| Keys only | 0.0280 | 0.0035 |
| + values by size | 0.0341 | 0.0041 |
| + values by past attention | 0.0310 | 0.0068 |
| + values by guesser | 0.0396 | 0.0036 |
| + values by past + guesser | **0.0228** | 0.0052 |
| + values by real next attention (best case) | 0.0098 | 0.0018 |

Plain 4-bit: 0.0019.

![damage at the same memory](results/1_damage_same_memory.png)

## What worked

- **Past + guesser at 2-bit:** 19% less damage than keys only, better in 4 of 4 recordings. This is the first time the guesser added something.
- **There is a lot of room.** The best case cuts the damage by 65% at 2-bit and 50% at 3-bit. Best case 2-bit (0.0098) is as good as plain 3-bit (0.0102). For keys there was no room at all.
- The guesser's bits are closer to the best case than past attention's: 55% of tokens get the same bits, against 37%.

## What failed

- **At 3-bit nothing beat keys only.** Past attention and past + guesser were worse, the guesser alone was the same.
- **The guesser alone was worse at 2-bit** (0.0396), and much worse on one recording (0.0556).
- **Past attention alone did not help** at either size.

A likely reason for the guesser alone failing: it gives 0 bits to 44% of the tokens. When it is wrong about one of them, that token's value is wiped out. This was not tested in this run.

## What was missing

- Only four recordings.
- No protection against a wrong guess giving a token 0 bits.

## What came next

Run on ten recordings and add rows where every value gets at least 1 bit. That is [experiment 5](../5_final_mix_keys_and_values/), the final method.

## Files

| File | What it is |
|---|---|
| `code/kv_value_bits_experiment_colab.ipynb` | The notebook, with the outputs of the run |
| `results/summary.csv` | One row per method, all recordings together |
| `results/per_recording.csv` | Every recording on its own row |
| `results/head_to_head.csv` | Pairs of methods compared on the same words, with 95% ranges |
| `results/cost.csv` | Time per turn and how the value bits were shared out |
| `results/bit_agreement_summary.csv` | How close each method's bits are to the best case |
| `results/settings.json` | The settings of the run |
| `results/*.png` | Graphs |

To run: open the notebook in Colab, pick a GPU, Run all. About 3 minutes per recording. Results go to `/content/kv_value_bits_experiment/results` and to Google Drive under `MyDrive/kv_value_bits_experiment`.
