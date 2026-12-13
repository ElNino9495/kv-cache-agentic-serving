# Step 7: bit allocation on the 1B model (Phase 4)

[Project overview](../README.md) | Before: [Step 6, the fetch study](../6_phase3_fetch_study_on_8B/) | Next: [Step 8, the 8B model and timing](../8_phase5_mixkvq_and_timing_on_8B/)

Steps 5 and 6 showed that exact tokens cost too much, whether they are kept or fetched. This step keeps no exact token and asks where a fixed number of bits should go.

## Code and results

Each experiment has its own folder with `code/` (one Colab notebook, with its outputs), `results/` and a README.

| # | Experiment | Code | Results |
|---|---|---|---|
| 1 | Pool and guesser | [`code/`](1_pool_and_guesser/code/) | [`results/`](1_pool_and_guesser/results/) |
| 2 | Key bits, one recording | [`code/`](2_key_bits_one_recording/code/) | [`results/`](2_key_bits_one_recording/results/) |
| 3 | Key bits, ten recordings | [`code/`](3_key_bits_ten_recordings/code/) | [`results/`](3_key_bits_ten_recordings/results/) |
| 4 | Value bits, four recordings | [`code/`](4_value_bits_four_recordings/code/) | [`results/`](4_value_bits_four_recordings/results/) |
| 5 | **Final mix, ten recordings (the final method)** | [`code/`](5_final_mix_keys_and_values/code/) | [`results/`](5_final_mix_keys_and_values/results/) |

This folder holds five experiments, in the order they were done. Each one has its own folder with a README, the notebook that was run (with its outputs), and the result files.

## Final method

**Keys by past queries + values by past attention and a guesser** (folder [`5_final_mix_keys_and_values`](5_final_mix_keys_and_values/)).

In short:

- The whole old KV cache is shrunk to an average of 2 or 3 bits, the same memory as plain quantization.
- No token is kept at 16-bit, and nothing is fetched from the CPU.
- **Keys:** each key has 64 numbers. The numbers the model's queries use most get more bits, the others get fewer.
- **Values:** each old token gets its own number of bits (1 to 6). Tokens the model is expected to look at get more bits, the others get fewer.
- To find those tokens we add two scores: the attention each token got so far (past attention), and the attention it gets from a few guessed continuations written during the tool call (the guesser).

Result on 10 recordings, 200 turns, Llama-3.2-1B (KL from the exact KV cache, lower is better):

| Method | 2-bit size | 3-bit size |
|---|---|---|
| Plain quantization | 0.0991 | 0.0102 |
| Keys only | 0.0265 | 0.0036 |
| Keys + values by past attention | 0.0257 | 0.0043 |
| Keys + values by guesser | 0.0297 | **0.0029** |
| **Keys + values by past attention + guesser (final method)** | **0.0215** | 0.0038 |

- At 2-bit size the final method does 78% less damage than plain, and 19% less than keys only (better in 9 of 10 recordings).
- Values by past attention alone add nothing. The extra gain comes from the guesser.
- It is a quality gain at the same memory, **not a memory saving**: our 2-bit (0.0215) is still about 2 times worse than plain 3-bit (0.0102).
- Tested on the 1B model only.

Everything about the final method is in [`5_final_mix_keys_and_values/README.md`](5_final_mix_keys_and_values/README.md).

## Where these experiments start

Before these experiments, the project had these results:

- **Phase 1** ([Step 3](../3_phase1_real_traces_and_guess_scoring/)): guessing ahead finds the tokens the model will use better than looking back.
- **Phase 2 gate** (8B model): the idea from the proposal, keeping the guessed tokens at 16-bit and the rest at 2-bit, did not beat plain quantization. Plain 3-bit and 4-bit already do almost no damage.
- **Fetch study:** a 1-bit or 2-bit cache on the GPU plus fetching exact tokens from the CPU for every word. It can beat plain 2-bit, but it moves about 40 times more data.

So the open question was: is there any way to use the guesser that beats plain quantization?

## How the experiments connect

```
1. Pool and guesser            keep fetched 16-bit tokens on the GPU, guess which to fetch
        |                      -> failed: exact tokens cost too much memory
        v
2. Key bits, one recording     no 16-bit tokens at all; give the 64 numbers of a key different bits
        |                      -> first win over plain at the same memory, but only one recording
        v
3. Key bits, ten recordings    same test on 10 recordings
        |                      -> the win holds, but the guesser adds nothing, and the idea is close to MixKVQ
        v
4. Value bits, four recordings keys as in 3, plus different bits per token for the values
        |                      -> past + guesser helps at 2-bit; guesser alone is unsafe (many tokens get 0 bits)
        v
5. Final mix, ten recordings   same as 4 on 10 recordings, with at least 1 bit for every value
                               -> the guesser gives about 20% less damage on top of keys only
```

| # | Folder | Question | Result | What it led to |
|---|---|---|---|---|
| 1 | [`1_pool_and_guesser`](1_pool_and_guesser/) | Can a pool of fetched 16-bit tokens plus a guesser save time or memory? | No. It used more GPU memory than the exact cache, and plain 4-bit was better on memory, waiting time and damage | Stop keeping 16-bit tokens |
| 2 | [`2_key_bits_one_recording`](2_key_bits_one_recording/) | Can we beat plain at the same memory by giving the numbers inside a key different bits? | Yes, about 70% less damage on one recording | Test on more recordings |
| 3 | [`3_key_bits_ten_recordings`](3_key_bits_ten_recordings/) | Does it hold on 10 recordings, and does the guesser help? | It holds in 10 of 10. The guesser is no better than past queries, and even the best case leaves no room | The key part works but is not new (MixKVQ). Look for a place where guessing can help |
| 4 | [`4_value_bits_four_recordings`](4_value_bits_four_recordings/) | Does the guesser help when choosing bits per token for the values? | Past + guesser: 19% less damage at 2-bit. Guesser alone: worse. The best case shows a lot of room | Test on 10 recordings, and stop tokens from getting 0 bits |
| 5 | [`5_final_mix_keys_and_values`](5_final_mix_keys_and_values/) | Does it hold on 10 recordings with at least 1 bit per value? | Yes. About 20% less damage on top of keys only, in 9 of 10 recordings | **Final method** |

## All results in one table

Experiments 2 to 5 use the same measure, KL from the exact KV cache (lower is better). Experiment 1 measured time and memory, so it is not in this table.

| Experiment | Recordings | Method | 2-bit size | 3-bit size |
|---|---|---|---|---|
| 2 | 1 | Plain | 0.1121 | 0.0111 |
| 2 | 1 | Keys by past queries | 0.0334 | 0.0040 |
| 2 | 1 | Keys by guesser | 0.0303 | 0.0037 |
| 3 | 10 | Plain | 0.0988 | 0.0113 |
| 3 | 10 | Keys by past queries | 0.0266 | 0.0042 |
| 3 | 10 | Keys by guesser | 0.0260 | 0.0041 |
| 3 | 10 | Keys by real next words (best case) | 0.0258 | 0.0040 |
| 4 | 4 | Keys only | 0.0280 | 0.0035 |
| 4 | 4 | Keys + values by past + guesser | 0.0228 | 0.0052 |
| 4 | 4 | Keys + values by real next attention (best case) | 0.0098 | 0.0018 |
| 5 | 10 | Keys only | 0.0265 | 0.0036 |
| 5 | 10 | Keys + values by past + guesser, at least 1 bit (**final**) | 0.0215 | 0.0038 |
| 5 | 10 | Keys + values by guesser, at least 1 bit | 0.0297 | 0.0029 |
| 5 | 10 | Keys + values by real next attention (best case) | 0.0098 | 0.0018 |

For comparison, plain 4-bit is about 0.0020.

## Words used in this folder

| Word | Meaning |
|---|---|
| Key, value | The two things the KV cache stores for every old token. Each is 64 numbers per head |
| Plain quantization | Every key and value is stored with the same number of bits (KIVI style) |
| 2-bit size, 3-bit size | The average number of bits. All methods in one column use the same memory |
| Damage / KL | How different the model's next-word probabilities are from the ones with the exact cache. 0 = no damage |
| Query | What a new word uses to look at the old tokens. It is multiplied with each key |
| Past queries | The queries of the words already written |
| Past attention | How much each old token was looked at so far |
| Guesser | During the tool call, the model writes a few short guesses of what comes next. We read the queries and the attention of those guesses |
| Best case | Bits chosen from the real next words. Not possible in practice. It shows how much there is to gain |
| Keys only | Keys by past queries, values plain. The method from experiment 3 |

## Setup shared by experiments 2 to 5

- **Data:** mini-SWE-agent runs on SWE-bench Verified, the same ten recordings used in Phase 1.
- **Model:** `unsloth/Llama-3.2-1B-Instruct` (16 layers, 8 KV heads, 64 numbers per key). The guesser is the same model.
- **Replay:** the first 20 tool calls of each recording. Tool outputs are cut to 300 tokens and replies to 128 tokens.
- **What is scored:** the model reads the real tool output and the real reply on top of the shrunk cache. Every reply token is compared with the exact cache.
- **Memory:** one exact token is 32.0 KB. One 2-bit token is 5.5 KB, 3-bit is 7.5 KB, 4-bit is 9.5 KB. These include the scale numbers that quantization needs.
- **Always exact:** the first 4 tokens and the newest 64 tokens, in every method including plain.
- **Ranges:** 95% ranges come from redrawing whole recordings (or whole turns when there are fewer than 5 recordings).
- It is a simulation in Hugging Face `transformers`. Numbers are rounded as if stored in few bits but kept in 16-bit tensors. Sizes are calculated.

## What is still open

- **No memory saving.** Our 2-bit is not as good as plain 3-bit, and our 3-bit is not as good as plain 4-bit.
- **Only the 1B model in this folder.** The method was later run on the 8B model, see below. A 1B guesser for the 8B model was not tested.
- **One guess against several.** We always used 4 guesses. We did not compare with 1.
- **Time.** The guesser takes about 2.3 seconds per turn on a T4. Real tool-call times were measured later, see below.
- **No serving system.** Nothing here runs in vLLM, and there are no speed or throughput numbers.
- **Best setting differs by size.** Past + guesser is best at 2-bit, guesser alone is best at 3-bit.

## What was done after these experiments

- **The 8B model.** Key bits and guessed value bits were run on Llama-3.1-8B on 31 tool calls. Key bits remove about half of the damage of plain 2-bit. The guess gives the lowest damage of everything that can be built, but the gain over key bits is not statistically clear there, and nothing reaches plain 3-bit quality with less memory. Results: [`kv_manager/results/gate_mixkvq/`](../kv_manager/results/gate_mixkvq/).
- **Tool-call time.** In the 719 recorded tool calls the median call lasts 0.15 seconds. One round of guesses takes about 6.3 seconds on the 8B model, so it fits in 2 of 31 tested calls.

The whole project, in order, is in the [project overview](../README.md) and in [Step 8](../8_phase5_mixkvq_and_timing_on_8B/).

## How to run any of them

1. Open the notebook from the experiment's folder in Google Colab.
2. Runtime > Change runtime type > a GPU (T4 or L4).
3. Runtime > Run all.
4. Results are saved under `/content/...` and copied to Google Drive. The folder names are in each README.

The large per-token result files are not in this repository. Running the notebook creates them again.
