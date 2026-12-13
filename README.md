# Speculation and Quantization for KV Cache Management in LLM Agents

CSE 585, University of Michigan, Fall 2026

**Team:** Rohit Puthucode, Kushagra Mishra, Jatin Shihora, Arihan Iyer

| Final report | Poster | Proposal | Final results and code |
|---|---|---|---|
| [Final_Report.pdf](Final_Report.pdf) | [Poster.pdf](Poster.pdf) | [Proposal.pdf](01_Proposal/Proposal.pdf) | [09_Final_Results/](09_Final_Results/) |

[![Poster](09_Final_Results/Poster_Preview.jpg)](Poster.pdf)

The folders are numbered in the order the project happened. Read them from 01 to 09 to follow the story.

## The problem

An LLM agent keeps a **KV cache**: a stored key and value for every token it has read. On Llama-3.1-8B that is
128 KB per token, about 4 GB for one 32k-token conversation. In every turn the agent waits for a tool, and
during that wait the cache sits idle in GPU memory. This limits how many agents one GPU can serve.

Storing the cache in fewer bits frees memory. Plain 2-bit storage saves 80% of it, but the model's next words
change.

**Our question:** can a guess of the agent's next reply, made while the tool runs, tell us which parts of the
cache deserve more bits?

## The project step by step

| Step | Folder | What we asked | What we found |
|---|---|---|---|
| 1 | [`01_Proposal/`](01_Proposal/) | | **The idea:** a small model guesses what the agent says next. Tokens the guesses look at stay exact (16-bit); the rest are stored in 2 or 4 bits |
| 2 | [`02_Baseline_Profiling/`](02_Baseline_Profiling/) | Is the KV cache really a problem for agents? | Yes. Memory grows in a straight line with the context, and decoding slows |
| 3 | [`03_Consensus_Scoring/`](03_Consensus_Scoring/) | Do guesses find the tokens the next reply needs? | Yes: 52% of them, against 32% for looking back. Storing tokens roughly does 7 to 18 times less damage than deleting them |
| 4 | [`04_System_Design/`](04_System_Design/) | How can this run in a real serving engine? | New design: move the cache to CPU memory during the tool call and choose the precision when it is reloaded. A vLLM plugin was built |
| 5 | [`05_Gate_Experiment/`](05_Gate_Experiment/) | On the 8B model, does the idea beat plain 4-bit storage? | **No.** Plain 4-bit and 3-bit are almost lossless, so keeping some tokens exact cannot win |
| 6 | [`06_Fetch_Study/`](06_Fetch_Study/) | What if exact tokens are fetched from the CPU for every word? | It beats plain 2-bit, but only by moving about 42 times more data |
| 7 | [`07_Bit_Allocation_1B/`](07_Bit_Allocation_1B/) | With no exact token at all, where should the bits go? | **Key bits** remove 73% of the damage of plain 2-bit. **Value bits chosen with a guess** remove 19% more |
| 8 | [`08_Bit_Allocation_8B/`](08_Bit_Allocation_8B/) | Does that hold on the 8B model, and does it fit in a tool call? | Key bits remove about half of the damage. A guess takes 6.3 s; half of all tool calls end within 0.15 s |
| 9 | [`09_Final_Results/`](09_Final_Results/) | | The final method, the final numbers, the poster and the report |

## Where the code is

| Step | Code | Results |
|---|---|---|
| 2 | [`02_Baseline_Profiling/code/`](02_Baseline_Profiling/code/) | [`02_Baseline_Profiling/results/`](02_Baseline_Profiling/results/) |
| 3 | [`03_Consensus_Scoring/code/`](03_Consensus_Scoring/code/) | [`03_Consensus_Scoring/results/`](03_Consensus_Scoring/results/) |
| 4 | [`kv_manager/kvm/`](kv_manager/kvm/) (the vLLM plugin), [`kv_manager/tests/`](kv_manager/tests/) | Built and tested on CPU; not run on a GPU |
| 5 | [`kv_manager/experiments/gate/run_gate.py`](kv_manager/experiments/gate/run_gate.py) | [`kv_manager/results/gate/`](kv_manager/results/gate/), [`kv_manager/results/gate_uniform/`](kv_manager/results/gate_uniform/) |
| 6 | [`kv_manager/experiments/gate/run_fetch.py`](kv_manager/experiments/gate/run_fetch.py), [`fetch_attn.py`](kv_manager/experiments/gate/fetch_attn.py) | [`kv_manager/results/gate_fetch/`](kv_manager/results/gate_fetch/) |
| 7 | One notebook per experiment: [`1`](07_Bit_Allocation_1B/1_Pool_and_Guesser/code/), [`2`](07_Bit_Allocation_1B/2_Key_Bits_One_Recording/code/), [`3`](07_Bit_Allocation_1B/3_Key_Bits_Ten_Recordings/code/), [`4`](07_Bit_Allocation_1B/4_Value_Bits_Four_Recordings/code/), [`5 (final method)`](07_Bit_Allocation_1B/5_Final_Method/code/) | A `results/` folder next to each notebook; final: [`5_Final_Method/results/`](07_Bit_Allocation_1B/5_Final_Method/results/) |
| 8 | [`kv_manager/experiments/gate/run_mixbits.py`](kv_manager/experiments/gate/run_mixbits.py), [`mixbits.py`](kv_manager/experiments/gate/mixbits.py) | [`kv_manager/results/gate_mixkvq/`](kv_manager/results/gate_mixkvq/) |
| 9 | [`09_Final_Results/code/`](09_Final_Results/code/) (figures) | [`09_Final_Results/`](09_Final_Results/) |

Steps 4, 5, 6 and 8 all run on the 8B model and share one codebase, [`kv_manager/`](kv_manager/). The later
steps reuse the code and the list of test cases of the earlier ones, so that code is kept together in one
folder. The README of each step lists exactly which files belong to it.

## The final method

No token is kept exact. The old cache is stored at an average of 2 bits, the same memory as plain 2-bit
storage, but the bits are spread unevenly.

1. **While the tool runs,** the model writes 4 short guesses (32 tokens each) of what comes next.
2. **Key bits:** each number inside a key gets 0 to 6 bits. Numbers that past queries used heavily get more.
3. **Value bits:** each old token gets 1 to 6 bits. Tokens that the guesses and the past replies looked at get
   more.
4. The cache is shrunk with those bits before the tool returns.

## Final results

Damage is how far the model's next-word probabilities move from those with the exact cache (KL divergence),
measured on the real next reply. Lower is better.

**On the 1B model, key bits remove 73% of the damage. The guess removes 19% more.**

![Damage at 2-bit memory on the 1B model](09_Final_Results/figures/Figure_1_Damage_1B_Model.png)

**On the 8B model the order is the same. Only a perfect guess reaches 3-bit quality.**

![Damage against memory on the 8B model](09_Final_Results/figures/Figure_2_Damage_vs_Memory_8B_Model.png)

**A guess takes 6.3 seconds. Half of all tool calls end within 0.15 seconds.**

![How long tool calls last](09_Final_Results/figures/Figure_3_Tool_Call_Time.png)

| | Llama-3.2-1B (200 tool calls) | Llama-3.1-8B (31 tool calls) |
|---|---|---|
| Plain 2-bit | 0.0991 | 0.0265 |
| Key bits | 0.0265 (73% less) | 0.0129 (51% less) |
| Key bits + value bits from past attention and the guess | 0.0215 (19% less again) | 0.0092 (not statistically clear) |
| Best case: value bits from the real next reply | 0.0098 | 0.0024 |
| Plain 3-bit, for comparison | 0.0102 | 0.0025 |

All tables, per-recording numbers and the pass rules are in [`09_Final_Results/`](09_Final_Results/).

## What we learned

- Which key numbers matter is stable across queries, so past queries are a cheap guide for key bits.
- Which values matter depends on the tool output and the reply, which do not exist yet when the guess is made.
- Reading a new tool output over an already shrunk history adds error before the reply starts.
- Plain 3-bit quantization is a high bar. No mixed-precision or speculative scheme that we could build beats it
  at lower memory.
- Tool-call time is very uneven. The 4% of calls that last longer than a guess hold 77% of all waiting time, so
  guessing should be done only when a call is expected to be long.

## Next steps

- Guess only on long tool calls.
- Predict value bits right after the tool output arrives, with a fast draft model that can see it.
- Fused kernels for mixed-bit packing, and plain 3-bit reload inside vLLM to measure real time to first token.
- Task completion on SWE-bench and longer agent runs, to check that next-word damage translates to accuracy.

## How to run

| Step | How |
|---|---|
| 2 | [`02_Baseline_Profiling/README.md`](02_Baseline_Profiling/README.md) |
| 3 | Open the notebook in [`03_Consensus_Scoring/code/`](03_Consensus_Scoring/code/) in Google Colab with a T4 GPU and run all cells |
| 7 | Open the notebook of an experiment in Google Colab (T4 or L4) and run all cells |
| 5, 6, 8 | [`kv_manager/README.md`](kv_manager/README.md) and the [fetch study runbook](06_Fetch_Study/RUNBOOK_fetch_study.md). These need a GPU with 40 GB or more |
| Unit tests | `cd kv_manager && python -m pytest tests -q` (CPU) |

## Data, models and hardware

- **Data:** 10 recorded runs of mini-SWE-agent on SWE-bench Verified, the longest run from each of 10 projects
  (18k to 56k tokens, 41 to 106 turns).
- **Models:** `unsloth/Llama-3.2-1B-Instruct` and `unsloth/Llama-3.1-8B-Instruct`.
- **Hardware:** Google Colab T4 and L4 for the 1B model; NVIDIA A40 (48 GB) on the Great Lakes cluster and two
  A100 (80 GB) cards for the 8B model.

## Limits

- All quality results are offline, with the real recorded text fed to the model. There are no speed or
  throughput numbers from a running serving system.
- Quality is measured on the next words, not on whether the agent still solves its task.
- The 8B results use 31 tool calls, and several differences are close to the noise.
- The timing numbers are upper bounds from code that was not optimized.

## Note on branches

Everything is on the `main` branch. The final report mentions the branches `fetch-study` and `mixkvq`; their
work is Step 6 and Step 8 here.

## References

- KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. ICML 2024.
- SpeCache: Speculative Key-Value Caching for Efficient Generation of LLMs. ICML 2025.
- MixKVQ: Query-Aware Mixed-Precision KV Cache Quantization for Long-Context Reasoning. 2025.

More related work: [`04_System_Design/design/07-related-work.md`](04_System_Design/design/07-related-work.md).
