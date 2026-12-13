# Speculation and Quantization for KV Cache Management in LLM Agents

CSE 585, University of Michigan, Fall 2026

**Team:** Rohit Puthucode, Kushagra Mishra, Jatin Shihora, Arihan Iyer

**Final report:** [report/final_report.pdf](report/final_report.pdf)  |  **Poster:** [poster/poster.pdf](poster/poster.pdf)  |  **Proposal:** [proposal/proposal.pdf](proposal/proposal.pdf)

[![Poster](poster/poster_preview.jpg)](poster/poster.pdf)

## What this project is about

An LLM agent keeps a **KV cache**: a stored key and value for every token it has read. The cache grows with
every token (128 KB per token on Llama-3.1-8B, so about 4 GB for a 32k-token conversation). In every turn the
agent waits for a tool, and during that wait the cache sits idle in GPU memory. This limits how many agents one
GPU can serve.

Storing the cache in fewer bits (quantization) frees memory. Plain 2-bit storage saves 80% of the memory, but it
changes what the model says next.

**Our question:** can a guess of the agent's next reply, made while the tool runs, tell us which parts of the
cache deserve more bits?

## Main findings

1. **Plain 3-bit and 4-bit storage are almost lossless on the 8B model.** The damage appears below 3 bits: from
   3-bit to 2-bit it rises about 10 times.
2. **Keeping the guessed tokens exact (16-bit) and the rest at 2-bit does not work.** It never beat plain 4-bit
   on the 8B model.
3. **Fetching exact tokens from the CPU at every step can beat plain 2-bit, but only by moving about 42 times
   more data.**
4. **Giving the numbers inside a key different bits works and is cheap.** At the same memory it removes 73% of
   the damage of plain 2-bit on the 1B model and about half on the 8B model. Past queries are enough to choose
   the bits; a guess adds nothing here.
5. **A guess is the best way we found to choose bits per token for the values.** On the 1B model it removes
   another 19% of the damage. On the 8B model it points the same way, but the gain is not statistically clear.
6. **Nothing we can build reaches plain 3-bit quality with less memory.** Only bits chosen with the real next
   reply (not possible in practice) do: 3-bit quality with about 20% less memory.
7. **The guess is too slow for most tool calls.** One round of guesses takes about 6.3 s on the 8B model. Half
   of all recorded tool calls end within 0.15 s. But the 4% of calls that last longer than a guess hold 77% of
   all waiting time.

## How the project went

```mermaid
flowchart TD
    P[Proposal<br/>guess ahead, keep needed tokens exact,<br/>store the rest in 2 or 4 bits] --> P0[Phase 0<br/>baseline profiling]
    P0 --> P1[Phase 1<br/>real recordings and a first test<br/>of consensus scoring]
    P1 --> D[Change of design<br/>choose precision when the cache is<br/>reloaded after a tool call]
    D --> M1[vLLM connector<br/>built, tested on CPU]
    D --> G{Phase 2 gate<br/>8B model}
    G -- NO-GO --> U[Uniform-only test<br/>3-bit is almost lossless]
    U --> F[Fetch study, runs 1 to 5<br/>beats 2-bit only with 42x more data moved]
    F --> E[Bit-allocation experiments, 1B model<br/>key bits, then value bits with a guess]
    E --> X[MixKVQ study, 8B model<br/>key bits work, nothing beats 3-bit]
    X --> T[Timing study<br/>a guess does not fit a typical tool call]
    T --> R[Poster]
```

| # | Step | Question | Result | Where |
|---|---|---|---|---|
| 0 | Proposal | | Guess ahead with a small draft model, keep the needed tokens at 16-bit and the rest at 2 or 4 bits | [`proposal/proposal.pdf`](proposal/proposal.pdf) |
| 1 | Phase 0 | Is a plain KV cache a problem under agent-like load? | Yes. Memory grows in a straight line, PyTorch reserves far more than it uses, decoding slows | [`Phase_0/`](Phase_0/) |
| 2 | Phase 1 | What does the full real conversation cost? Do guesses find the tokens that matter? | 32 KB per token on the 1B model; decoding 13x slower at 56k tokens. Guesses find 52% of the needed tokens (looking back: 32%). Quantizing does 7 to 18x less damage than evicting | [`Phase_1/`](Phase_1/) |
| 3 | Design v2 and the system | Can precision be chosen at reload time, inside an unmodified serving engine? | A vLLM connector that parks the cache in CPU memory during a tool call and reloads it. Built and tested on CPU; not run on a GPU | [`docs/`](docs/), [`kv_manager/kvm/`](kv_manager/kvm/) |
| 4 | Phase 2 gate | On the 8B model, does draft-guided precision beat plain 4-bit at equal bytes? | **NO-GO.** Plain 4-bit is almost lossless; even perfect knowledge of the next reply does not beat it | [`kv_manager/results/gate/`](kv_manager/results/gate/) |
| 5 | Uniform-only test | How good is plain low-bit storage? | Plain 3-bit is effectively lossless on Llama-3.1-8B | [`kv_manager/results/gate_uniform/`](kv_manager/results/gate_uniform/) |
| 6 | Fetch study | Can a 1-bit or 2-bit cache plus exact tokens fetched at every step beat plain low-bit storage? | Yes against 2-bit at equal GPU memory, but it moves about 42x more data. Four ideas to make it cheaper all failed | [`kv_manager/results/gate_fetch/`](kv_manager/results/gate_fetch/) |
| 7 | Bit-allocation experiments (1B) | With no exact token at all, where should a fixed number of bits go? | Key bits: 73% less damage than plain 2-bit. Value bits with a guess: 19% less on top | [`Experiments/`](Experiments/) |
| 8 | MixKVQ study (8B) | Does the same hold on the 8B model? | Key bits remove about half of the damage. Nothing that can be built beats plain 3-bit | [`kv_manager/results/gate_mixkvq/`](kv_manager/results/gate_mixkvq/) |
| 9 | Timing | Does the work fit inside a tool call? | Key bits: yes, about as often as plain 2-bit. The guess: in 2 of 31 tested calls | [`kv_manager/results/gate_mixkvq/`](kv_manager/results/gate_mixkvq/) |
| 10 | Poster and final report | | The whole project written up | [`poster/`](poster/), [`report/`](report/) |

The phases are described one by one in [`docs/04-phases.md`](docs/04-phases.md), and the full write-up is the
[final report](report/final_report.pdf).

## The final method

No token is kept at 16-bit. The old cache is stored at an average of 2 bits, the same memory as plain 2-bit, but
the bits are spread unevenly:

1. **While the tool runs,** the model writes 4 short guesses (32 tokens each) of what comes next. It cannot see
   the tool output yet.
2. **Keys:** each of the numbers inside a key gets 0 to 6 bits. Numbers that past queries used heavily get more.
   This part is close to MixKVQ.
3. **Values:** each old token gets 1 to 6 bits. Tokens that the guesses and the past replies looked at get more.
4. The cache is shrunk with those bits before the tool returns.

Details and every combination that was tested: [`Experiments/5_final_mix_keys_and_values/`](Experiments/5_final_mix_keys_and_values/).

## Results

Damage is the KL divergence between the model's next-word probabilities with the shrunk cache and with the
exact cache, measured on the real next reply. Lower is better. All rows in one column use the same memory.

### Llama-3.2-1B, 10 recordings, 200 tool calls

| Method | 2-bit memory | 3-bit memory |
|---|---|---|
| Plain quantization | 0.0991 | 0.0102 |
| Key bits | 0.0265 | 0.0036 |
| Key bits + value bits from past attention | 0.0257 | 0.0043 |
| Key bits + value bits from the guess | 0.0297 | **0.0029** |
| Key bits + value bits from past attention and the guess (final method) | **0.0215** | 0.0038 |
| Best case: value bits from the real next reply | 0.0098 | 0.0018 |

Plain 4-bit: 0.0020. The final method is better than key bits alone in 9 of 10 recordings at 2-bit.

### Llama-3.1-8B, 31 tool calls

| Method | Memory (share of the exact cache) | Damage (KL) |
|---|---|---|
| Plain 2-bit | 20.0% | 0.0265 |
| Plain 3-bit | 26.3% | 0.0025 |
| Plain 4-bit | 32.5% | 0.0009 |
| Key bits (MixKVQ, 2.3 bits) | 21.0% | 0.0129 |
| Key bits + value bits from past attention | 21.0% | 0.0113 |
| Key bits + value bits from the guess | 21.0% | 0.0079 |
| Key bits + value bits from past attention and the guess | 21.0% | 0.0092 |
| Best case: value bits from the real next reply | 21.0% | 0.0024 |

On the pre-registered measure (extra negative log-likelihood) the gain of the guess over key bits is not
statistically clear on these 31 tool calls.

### Time (Llama-3.1-8B, one A40, not optimized)

| | Time |
|---|---|
| Median length of a recorded tool call (719 calls) | 0.15 s |
| 90th percentile | 1.26 s |
| Choosing key bits | 19 ms |
| Whole key-bit pipeline (choose, quantize, move to CPU) | 0.28 s, fits in 19 of 31 tested calls |
| One round of guesses | 6.3 s, fits in 2 of 31 tested calls |

## What we learned

- Which key numbers matter is stable across queries, so past queries are a cheap guide for key bits.
- Which values matter depends on the tool output and the reply, which do not exist yet when the guess is made.
- Reading a new tool output over an already shrunk history adds error before the reply starts.
- Plain 3-bit quantization is a high bar that no mixed-precision or speculative scheme we could build beats at
  lower memory.
- Tool-call time is very uneven, so guessing should be done only when a call is expected to be long.

## Next steps

- Guess only on long tool calls.
- Predict value bits right after the tool output arrives, with a fast draft model that can see it.
- Fused kernels for mixed-bit packing, and plain 3-bit reload inside vLLM to measure real time to first token.
- Task completion on SWE-bench and longer agent runs, to check that next-word damage translates to accuracy.

## Repository map

| Path | Contents |
|---|---|
| [`proposal/`](proposal/) | The course proposal, PDF and LaTeX source (first version of the idea, titled "Speculative KV Cache Quantization for Agentic Serving") |
| [`Phase_0/`](Phase_0/) | Baseline profiling: script, tool-output data, results |
| [`Phase_1/`](Phase_1/) | Replay of 10 real agent recordings and the first test of consensus scoring: notebook, results, write-up |
| [`docs/`](docs/) | Problem, idea, goals, phases, benchmarks, architecture, related work, glossary |
| [`kv_manager/`](kv_manager/) | The vLLM connector and all experiments on the 8B model: gate, uniform-only test, fetch study, MixKVQ study |
| [`Experiments/`](Experiments/) | Five Colab experiments on the 1B model, in order, each with its notebook, results and a README |
| [`poster/`](poster/) | The final poster |
| [`report/`](report/) | The final report |

Everything is on the `main` branch. The final report mentions the branches `fetch-study` and `mixkvq`; their
work (the fetch study and the MixKVQ study) is now part of `main`, under [`kv_manager/`](kv_manager/).

## How to run

| Part | How |
|---|---|
| Phase 0 | [`Phase_0/README.md`](Phase_0/README.md) |
| Phase 1 | Open [`Phase_1/Part1_KV_Cache_Experiment_1_and_2.ipynb`](Phase_1/Part1_KV_Cache_Experiment_1_and_2.ipynb) in Google Colab with a T4 GPU and run all cells |
| Experiments on the 1B model | Open the notebook in each folder of [`Experiments/`](Experiments/) in Google Colab (T4 or L4) and run all cells |
| Gate, uniform-only test, fetch study, MixKVQ study | [`kv_manager/README.md`](kv_manager/README.md) and [`docs/RUNBOOK_fetch_study.md`](docs/RUNBOOK_fetch_study.md). These need a GPU with 40 GB or more |
| Unit tests | `cd kv_manager && python -m pytest tests -q` (CPU) |

## Data and models

- **Data:** 10 recorded runs of mini-SWE-agent on SWE-bench Verified, the longest run from each of 10 projects
  (18k to 56k tokens, 41 to 106 turns).
- **Models:** `unsloth/Llama-3.2-1B-Instruct` and `unsloth/Llama-3.1-8B-Instruct`. The uniform-only test also
  used Llama-3.2-3B and Qwen3-8B.
- **Hardware:** Google Colab T4 and L4 for the 1B model; NVIDIA A40 (48 GB) on the Great Lakes cluster and two
  A100 (80 GB) cards for the 8B model.

## Limits

- All quality results are offline, with the real recorded text fed to the model. There are no speed or
  throughput numbers from a running serving system.
- Quality is measured on the next words, not on whether the agent still solves its task.
- The 8B results use 31 tool calls, and several differences are close to the noise.
- The timing numbers are upper bounds from code that was not optimized.

## References

- KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. ICML 2024.
- SpeCache: Speculative Key-Value Caching for Efficient Generation of LLMs. 2025.
- MixKVQ: Query-Aware Mixed-Precision KV Cache Quantization for Long-Context Reasoning. 2025.

More related work is in [`docs/07-related-work.md`](docs/07-related-work.md).
