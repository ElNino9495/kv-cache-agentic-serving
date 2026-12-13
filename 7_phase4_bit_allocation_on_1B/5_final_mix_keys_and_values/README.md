# Experiment 5 (final method): keys by past queries + values by past attention and a guesser

Code: [`code/kv_value_bits_10_recordings_colab.ipynb`](code/kv_value_bits_10_recordings_colab.ipynb) (a Colab notebook, with its outputs). Results: [`results/`](results/)

Back to the [overview](../README.md). Before: [experiment 4](../4_value_bits_four_recordings/).

## Summary

- The old KV cache is shrunk to an average of 2 or 3 bits. Same memory as plain quantization, no 16-bit tokens, no fetching.
- Keys: the 64 numbers of a key get different bits, chosen from past queries.
- Values: every old token gets its own number of bits (1 to 6), chosen from past attention plus a guesser.
- On 10 recordings this does **78% less damage than plain 2-bit**, and **19% less than keys only**, in 9 of 10 recordings.
- It is a quality gain at the same memory. It is not a memory saving.

## Why this experiment

[Experiment 4](../4_value_bits_four_recordings/) showed, on four recordings, that choosing value bits with past attention + guesser helps at 2-bit. It also showed that the guesser alone is unsafe, because it gave 0 bits to almost half of the tokens.

This run checks two things:

1. Does the result hold on ten recordings?
2. Does a minimum of 1 bit for every value make it safer?

## How the method works

One turn of the agent looks like this:

1. The model writes its reply and asks for a tool.
2. **The tool runs. During this time:**
   - The guesser writes 4 short guesses (32 words each) of what comes next. Half of them imagine the tool output, half imagine the model's next message. The guesser cannot see the real tool output.
   - We note how much attention every old token gets from those guesses.
3. **The bits are decided:**
   - **Keys.** For each layer and head, the 64 key numbers get between 0 and 6 bits. Numbers that past queries used heavily get more. The average stays at 2 (or 3).
   - **Values.** For each layer and head, every old token gets between 1 and 6 bits. The score of a token is (its share of past attention) + (its share of the guesser's attention). A higher score gives more bits. The average stays at 2 (or 3), minus a 3-bit tag per token that says how many bits it has.
4. The old cache is shrunk with those bits. The first 4 tokens and the newest 64 tokens stay exact, as in plain.
5. The tool output comes back, and the model reads it and writes its next reply on top of the shrunk cache.

Details:

- Importance of a token = the sum of (attention on it) squared over the words that look at it. Past attention is divided by how many words could have looked at the token, so old tokens are not favoured just for being old.
- Bits are shared out so that the total of (rounding error of a token at that many bits) x (importance of the token) is as small as possible within the memory budget. The rounding error is measured on the real values.
- "At least 1 bit" means no value can go to 0 bits, so one wrong guess cannot wipe a token out.

## All combinations that were tested

Keys use the same method (bits by past queries) in every row except plain. Only the way the value bits are chosen changes.

KL from the exact KV cache, lower is better. The numbers in brackets are the 95% range. 10 recordings, 200 turns, 8,980 scored reply tokens.

| # | Keys | Values | 2-bit size | 3-bit size |
|---|---|---|---|---|
| 0 | Plain | Plain | 0.0991 (0.0905 to 0.1076) | 0.0102 (0.0092 to 0.0115) |
| 1 | Past queries | Plain ("keys only") | 0.0265 (0.0235 to 0.0297) | 0.0036 (0.0034 to 0.0039) |
| 2 | Past queries | By size, no attention | 0.0322 (0.0287 to 0.0363) | 0.0041 (0.0037 to 0.0045) |
| 3 | Past queries | Past attention | 0.0325 (0.0266 to 0.0390) | 0.0081 (0.0058 to 0.0110) |
| 4 | Past queries | Guesser | 0.0311 (0.0232 to 0.0395) | 0.0034 (0.0029 to 0.0040) |
| 5 | Past queries | Past attention + guesser | 0.0249 (0.0201 to 0.0310) | 0.0056 (0.0040 to 0.0076) |
| 6 | Past queries | Past attention, at least 1 bit | 0.0257 (0.0221 to 0.0298) | 0.0043 (0.0036 to 0.0050) |
| 7 | Past queries | Guesser, at least 1 bit | 0.0297 (0.0252 to 0.0337) | **0.0029** (0.0027 to 0.0032) |
| **8** | **Past queries** | **Past attention + guesser, at least 1 bit (final method)** | **0.0215** (0.0187 to 0.0244) | 0.0038 (0.0032 to 0.0044) |
| 9 | Past queries | Real next attention (best case, not possible in practice) | 0.0098 (0.0091 to 0.0106) | 0.0018 (0.0017 to 0.0020) |

For comparison: plain 4-bit is 0.0020 (0.0018 to 0.0023), and the exact cache is 0.

How often the top word is the same as with the exact cache, at 2-bit: plain 90.5%, keys only 95.4%, final method 95.6%, best case 96.8%.

![damage at the same memory](results/1_damage_same_memory.png)

## Head to head

Each row compares two methods on exactly the same words. "Better in" counts recordings.

**At 2-bit size**

| First | Second | Change | Better in | Verdict |
|---|---|---|---|---|
| Keys only (1) | Plain (0) | -73% | 10 of 10 | first is better |
| Final method (8) | Keys only (1) | -19% | 9 of 10 | first is better |
| Final method (8) | Past attention, at least 1 bit (6) | -16% | 9 of 10 | first is better |
| Past attention, at least 1 bit (6) | Keys only (1) | -3% | 6 of 10 | no clear difference |
| Guesser, at least 1 bit (7) | Keys only (1) | +12% | 4 of 10 | no clear difference |
| Past + guesser, no minimum (5) | Keys only (1) | -6% | 7 of 10 | no clear difference |
| Best case (9) | Final method (8) | -54% | 10 of 10 | first is better |
| Final method (8) | Plain 3-bit | +110% | 0 of 10 | second is better |

**At 3-bit size**

| First | Second | Change | Better in | Verdict |
|---|---|---|---|---|
| Keys only (1) | Plain (0) | -65% | 10 of 10 | first is better |
| Guesser, at least 1 bit (7) | Keys only (1) | -20% | 9 of 10 | first is better |
| Guesser, at least 1 bit (7) | Past attention, at least 1 bit (6) | -32% | 8 of 10 | first is better |
| Final method (8) | Keys only (1) | +6% | 4 of 10 | no clear difference |
| Past attention, at least 1 bit (6) | Keys only (1) | +19% | 2 of 10 | second is better |
| Best case (9) | Final method (8) | -52% | 10 of 10 | first is better |
| Final method (8) | Plain 4-bit | +87% | 0 of 10 | second is better |

The full table is in [`results/head_to_head.csv`](results/head_to_head.csv).

## Every recording

**2-bit size**

| Recording | Plain 2-bit | Keys only | Past, at least 1 bit | Guesser, at least 1 bit | Final method | Best case | Plain 3-bit |
|---|---|---|---|---|---|---|---|
| django__django-11265 | 0.1161 | 0.0336 | 0.0369 | 0.0335 | 0.0262 | 0.0096 | 0.0102 |
| sphinx-doc__sphinx-8548 | 0.0748 | 0.0205 | 0.0186 | 0.0240 | 0.0148 | 0.0087 | 0.0104 |
| sympy__sympy-12419 | 0.0982 | 0.0253 | 0.0227 | 0.0357 | 0.0204 | 0.0103 | 0.0083 |
| scikit-learn__scikit-learn-11310 | 0.1196 | 0.0385 | 0.0278 | 0.0368 | 0.0208 | 0.0111 | 0.0153 |
| pytest-dev__pytest-5787 | 0.0858 | 0.0288 | 0.0215 | 0.0173 | 0.0169 | 0.0086 | 0.0105 |
| pydata__xarray-4687 | 0.1029 | 0.0302 | 0.0281 | 0.0271 | 0.0235 | 0.0116 | 0.0134 |
| psf__requests-2931 | 0.1003 | 0.0223 | 0.0241 | 0.0379 | 0.0266 | 0.0103 | 0.0099 |
| pallets__flask-5014 | 0.0829 | 0.0201 | 0.0190 | 0.0208 | 0.0161 | 0.0076 | 0.0078 |
| mwaskom__seaborn-3069 | 0.1025 | 0.0219 | 0.0247 | 0.0274 | 0.0203 | 0.0098 | 0.0079 |
| astropy__astropy-13398 | 0.1164 | 0.0296 | 0.0330 | 0.0357 | 0.0280 | 0.0114 | 0.0120 |

The final method is better than keys only in every recording except `psf__requests-2931`.

**3-bit size**

| Recording | Plain 3-bit | Keys only | Past, at least 1 bit | Guesser, at least 1 bit | Final method | Best case | Plain 4-bit |
|---|---|---|---|---|---|---|---|
| django__django-11265 | 0.0102 | 0.0038 | 0.0059 | 0.0028 | 0.0051 | 0.0017 | 0.0020 |
| sphinx-doc__sphinx-8548 | 0.0104 | 0.0031 | 0.0035 | 0.0025 | 0.0032 | 0.0018 | 0.0018 |
| sympy__sympy-12419 | 0.0083 | 0.0031 | 0.0039 | 0.0027 | 0.0033 | 0.0015 | 0.0018 |
| scikit-learn__scikit-learn-11310 | 0.0153 | 0.0048 | 0.0048 | 0.0033 | 0.0042 | 0.0025 | 0.0023 |
| pytest-dev__pytest-5787 | 0.0105 | 0.0033 | 0.0043 | 0.0027 | 0.0037 | 0.0018 | 0.0019 |
| pydata__xarray-4687 | 0.0134 | 0.0043 | 0.0051 | 0.0026 | 0.0042 | 0.0022 | 0.0024 |
| psf__requests-2931 | 0.0099 | 0.0034 | 0.0034 | 0.0037 | 0.0032 | 0.0019 | 0.0022 |
| pallets__flask-5014 | 0.0078 | 0.0031 | 0.0023 | 0.0026 | 0.0021 | 0.0013 | 0.0014 |
| mwaskom__seaborn-3069 | 0.0079 | 0.0041 | 0.0049 | 0.0027 | 0.0044 | 0.0020 | 0.0022 |
| astropy__astropy-13398 | 0.0120 | 0.0041 | 0.0052 | 0.0037 | 0.0051 | 0.0021 | 0.0029 |

![every recording](results/3_each_recording.png)

## What worked

1. **The guesser helps at both sizes.**
   - At 2-bit, past attention + guesser does 19% less damage than keys only (9 of 10 recordings).
   - At 3-bit, the guesser alone does 20% less damage than keys only (9 of 10 recordings).
2. **Past attention alone adds nothing.** It is the same as keys only at 2-bit and worse at 3-bit. So the extra gain comes from guessing ahead.
3. **The "at least 1 bit" rule matters.** Without it, past + guesser at 2-bit is only 6% better than keys only, with no clear difference. With it, 19%.
4. **Against plain quantization** the final method does 78% less damage at 2-bit and 63% less at 3-bit, at the same memory.

## What did not work

1. **No single setting wins at both sizes.** Past + guesser wins at 2-bit and only ties at 3-bit. The guesser alone wins at 3-bit and is a little worse than keys only at 2-bit (not a clear difference).
2. **No memory saving.** To use less memory, our 2-bit would have to be as good as plain 3-bit, and our 3-bit as good as plain 4-bit. It is not:

   | Ours | Plain, one size bigger |
   |---|---|
   | Best 2-bit: 0.0215 | Plain 3-bit: 0.0102 (ours is about 2 times worse) |
   | Best 3-bit: 0.0029 | Plain 4-bit: 0.0020 (ours is about 1.5 times worse) |

3. **The guesser only catches part of what is possible.** The best case reaches 0.0098 at 2-bit (as good as plain 3-bit) and 0.0018 at 3-bit (as good as plain 4-bit). So a memory saving is possible in principle, but the guesser is not good enough yet.

## Why the final method was chosen

- It is the safe choice: better than keys only at 2-bit, and equal at 3-bit. The guesser alone can be worse at 2-bit.
- The damage at 3-bit is already very small, so the 2-bit win is the one that matters most.
- It still shows the guesser is needed, because past attention alone gives nothing.

## Cost per turn (T4)

| Step | Time |
|---|---|
| Guesser (4 guesses of 32 words) | about 2.3 seconds |
| Measuring the values and deciding the bits | about 170 ms |
| Shrinking the old cache | about 30 ms |

The guesser runs while the tool runs. We did not measure how long real tool calls take, so we do not know yet if it always fits.

How the value bits are shared out at 2-bit: without the minimum, the guesser gives 0 bits to 44% of the tokens and 4 or more bits to 23%. With the minimum, every token has at least 1 bit and about 4% to 10% have 4 or more.

## How this relates to the proposal and to other work

- The proposal's steps "guess ahead with several rollouts" and "use their attention to find important tokens" are what this method does.
- The proposal kept the important tokens at 16-bit. That did not beat plain (Phase 2 gate, and [experiment 1](../1_pool_and_guesser/)). Here no token is at 16-bit. Every token gets more or fewer bits.
- The key part is close to **MixKVQ** (arXiv 2512.19206).
- Bits per token from **past** attention exist in ZipCache and MiKV. Guessing ahead exists in SpecKV and LookaheadKV, but for dropping tokens.
- We did not find work that guesses ahead to choose how many bits each token's value gets. This was checked from paper summaries, not a full search.

## Limits

- A simulation in `transformers`. Numbers are rounded as if stored in few bits but kept in 16-bit tensors. Sizes are calculated.
- The 1B model only. The guesser is the same model as the main model.
- Bits are chosen per token, per layer and per head. A real system would probably need whole blocks of tokens to share a bit number.
- Seven ways of choosing value bits were tried. Picking the best one after seeing the results makes it look a little better than it is.
- Quality is measured as KL on the next words, not as "did the agent still solve the task".

## What to do next

1. Run on the 8B model, with the 1B model as the guesser. For values the guesser only has to say which tokens matter, and tokens are the same in both models.
2. Compare 1 guess against 4 and 8.
3. Measure how long real tool calls take, against the 2.3 seconds the guesser needs.
4. Find one setting that wins at both sizes.

## Settings of this run

| Setting | Value |
|---|---|
| Model | `unsloth/Llama-3.2-1B-Instruct` |
| Recordings | 10, the first 20 tool calls of each |
| Tool output / reply cut | 300 / 128 tokens |
| Key bits per number | 0 to 6 |
| Value bits per token | 0 to 6, or 1 to 6 in the "at least 1 bit" rows |
| Tag per token | 3 bits, paid out of the value bits |
| Always exact | first 4 tokens, newest 64 tokens |
| Guesser | 4 guesses of 32 words |
| GPU | T4 |

All of them are in [`results/settings.json`](results/settings.json) and in section 2 of the notebook.

## Files

| File | What it is |
|---|---|
| `code/kv_value_bits_10_recordings_colab.ipynb` | The notebook, with the outputs of the run |
| `results/summary.csv` | One row per method, all recordings together |
| `results/per_recording.csv` | Every recording on its own row |
| `results/head_to_head.csv` | Pairs of methods compared on the same words, with 95% ranges |
| `results/cost.csv` | Time per turn and how the value bits were shared out |
| `results/bit_agreement_summary.csv` | How close each method's bits are to the best case |
| `results/settings.json` | The settings of the run |
| `results/*.png` | Graphs |

## How to run

1. Open the notebook in Google Colab.
2. Runtime > Change runtime type > a GPU (T4 or L4).
3. Runtime > Run all. It takes about an hour for ten recordings.
4. Results go to `/content/kv_value_bits_10_recordings/results` and to Google Drive under `MyDrive/kv_value_bits_10_recordings`.
