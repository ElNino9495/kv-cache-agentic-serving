# 4. Phases

This page is an index. Each phase has its own folder at the top of the repository, with its code, its results
and a full write-up.

| Phase | Question | Answer | Folder |
|---|---|---|---|
| 0 | Is a plain KV cache a problem under agent-like load? | Yes | [Step 2](../../2_phase0_baseline/) |
| 1 | What does the real conversation cost, and do draft guesses find the tokens that matter? | 32 KB/token; guesses find 52% of the needed tokens; quantizing beats evicting 7–18× | [Step 3](../../3_phase1_real_traces_and_guess_scoring/) |
| 2 | Does draft-guided precision at reload beat uniform 4-bit on the 8B model? | No (NO-GO) | [Step 5](../../5_phase2_gate_on_8B/) |
| 2b | How good is uniform low-bit reload? | int3 is effectively lossless on Llama-3.1-8B | [Step 5](../../5_phase2_gate_on_8B/) |
| 3 | Can a low-bit base plus per-step fetching of exact tokens beat uniform low-bit reload? | It beats int2 at equal GPU memory, but moves ~42× more data | [Step 6](../../6_phase3_fetch_study_on_8B/) |
| 4 | With no exact token, where should a fixed number of bits go? (1B model) | Key bits remove 73% of int2's damage; value bits chosen with a guess remove 19% more | [Step 7](../../7_phase4_bit_allocation_on_1B/) |
| 5 | Does that hold on the 8B model, and does the work fit in a tool call? | Key bits remove about half; nothing that can be built beats uniform int3; a guess fits in 2 of 31 pauses | [Step 8](../../8_phase5_mixkvq_and_timing_on_8B/) |

Final method and results: [Step 9](../../9_final_results/).

## Phase 0

Baseline profiling of a plain KV cache on agent-like load. See [Step 2](../../2_phase0_baseline/).

## Phase 1

Replay of 10 real agent recordings and the first test of consensus scoring. See
[Step 3](../../3_phase1_real_traces_and_guess_scoring/).

## Phase 2: gate experiment

The go / no-go test of draft-guided precision on the 8B model, and the uniform-only follow-up. See
[Step 5](../../5_phase2_gate_on_8B/).

## Phase 3: per-step fetch study

A low-bit cache on the GPU with exact tokens fetched at every step. See
[Step 6](../../6_phase3_fetch_study_on_8B/).

## Phase 4: bit allocation on the 1B model

Five experiments on where a fixed number of bits should go. See
[Step 7](../../7_phase4_bit_allocation_on_1B/).

## Phase 5: MixKVQ study on the 8B model

Key bits and guessed value bits on Llama-3.1-8B, and the timing study. See
[Step 8](../../8_phase5_mixkvq_and_timing_on_8B/).

## M1: vLLM system without the draft

A working offload-and-reload plugin for vLLM 0.27.1 with uniform precision modes. Built, and the unit tests
pass on CPU. A code review against the vLLM source found four bugs, all fixed. **Not run on a GPU.** See
[Step 4](../README.md) and [Architecture](06-architecture.md).

## M2: the draft inside vLLM (skipped after the gate NO-GO)

The design is fixed (see [Architecture](06-architecture.md#m2-the-draft-inside-the-connector)). It was to be
built only if the gate said GO; the gate said NO-GO, so it was skipped.

## M3: evaluation (not started)

Planned: concurrency sweeps for all systems, ablations, and quality inside vLLM through forced decoding. No
speed, throughput or time-to-first-token numbers from a running serving system exist.
