# Experiment 1: pool and guesser

Code: [`code/kv_restart_experiment_colab.ipynb`](code/kv_restart_experiment_colab.ipynb) (a Colab notebook, with its outputs). Results: [`results/`](results/)

Back to the [overview](../README.md). Next: [experiment 2](../2_key_bits_one_recording/).

## Why

Plain quantization could not be beaten on quality: plain 3-bit and 4-bit already do almost no damage.
So this experiment looked at two other things:

- **time:** how long the agent waits for KV data after a tool call and while it writes
- **GPU memory:** how much KV cache the agent holds on the GPU

## The idea

Start from the fetch study: a rough 2-bit KV cache on the GPU, the exact 16-bit copy on the CPU, and for every word the model fetches the exact tokens it needs.

Three things were added:

1. **Pool.** Fetched exact tokens stay on the GPU instead of being thrown away after one word. If the next word needs the same token, there is nothing to fetch.
2. **Guesser.** While the model writes, a guesser writes a few short guesses of what comes next, sees which old tokens those guesses use, and fetches them in the background.
3. **3-turn rule.** An exact token that was not used for 3 turns is removed from the GPU. Its rough copy stays.

## What was compared

| Method | What it does |
|---|---|
| Keep 16-bit on GPU | Normal serving, the KV cache never leaves the GPU |
| Reload 16-bit | The KV cache goes to the CPU during the tool call and comes back full size |
| Plain 4 / 3 / 2-bit | Plain quantization: comes back shrunk and stays shrunk |
| Fetch every word | 2-bit on the GPU, fetch exact tokens for every word, then throw them away |
| Idea without guesser | Fetch every word + pool + 3-turn rule |
| Idea (full) | Fetch every word + pool + 3-turn rule + guesser |

## Setup

- Recording `django__django-11265`, first 8 tool calls, tool outputs cut to 300 tokens, replies to 96 tokens.
- Model `unsloth/Llama-3.2-1B-Instruct`, guesser = the same model. GPU: L4.
- 128 exact tokens fetched per word, 4 guesses of 10 words, guesser fetches up to 256 tokens.
- Transfer times come from real CPU-to-GPU copies measured on the Colab GPU.

## Results

| Method | GPU memory while writing (MB) | Wait for KV data (ms) | Damage (delta NLL) | Same top word |
|---|---|---|---|---|
| Keep 16-bit on GPU | 95.6 | 0.0 | 0.0000 | 100.0% |
| Reload 16-bit | 95.6 | 7.6 | 0.0000 | 100.0% |
| Plain 4-bit | 35.3 | 2.4 | -0.0009 | 98.9% |
| Plain 3-bit | 29.9 | 1.9 | 0.0103 | 95.6% |
| Plain 2-bit | 24.6 | 1.5 | 0.1577 | 88.8% |
| Fetch every word | 28.6 | 104.7 | 0.0322 | 95.6% |
| Idea without guesser | 71.0 | 12.4 | 0.0131 | 97.3% |
| Idea (full) | 104.6 | 8.0 | 0.0043 | 97.7% |

The full idea also moved 17 MB in the background for the guesser.

![memory](results/2_memory.png)

## What worked

- The pool cut the waiting time a lot: 104.7 ms for fetching every word, 12.4 ms with the pool, 8.0 ms with the guesser added.
- The guesser lowered the damage (0.0131 to 0.0043).

## Why it failed

- **Memory.** The full idea held 104.6 MB on the GPU while writing. That is more than the exact cache (95.6 MB), because it keeps the 2-bit copy and a growing pool of exact tokens.
- **Plain 4-bit is better on everything.** It uses 35.3 MB, waits 2.4 ms, and does less damage.
- So keeping exact 16-bit tokens on the GPU costs too much. One exact token takes as much memory as about 6 tokens at 2-bit.

## Limits of this test

- One recording and 8 turns. The 3-turn rule only starts acting from turn 4.
- A simulation in `transformers`, not a real serving system.
- Tokens are picked per token, the same for all layers and heads.

## What came next

Keep no exact tokens at all. Spend the same bits as plain quantization, but spend them better. That is [experiment 2](../2_key_bits_one_recording/).

## Files

| File | What it is |
|---|---|
| `code/kv_restart_experiment_colab.ipynb` | The notebook, with the outputs of the run |
| `results/summary.csv` | One row per method |
| `results/per_turn.csv` | The same numbers for every turn |
| `results/settings.json` | The settings of the run |
| `results/*.png` | Graphs: time, memory, damage, per turn |

To run: open the notebook in Colab, pick a GPU, Run all. It takes a few minutes. Results go to `/content/kv_restart_experiment/results` and to Google Drive under `MyDrive/kv_restart_experiment`.
