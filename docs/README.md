# Project documentation

This is a research project on serving LLM *agents* efficiently. It targets the
**KV cache**, the per-token memory a language model keeps while it works. These pages describe the design
that was built after the midterm: when an agent pauses for a tool call, the system parks that cache in CPU
memory. When the tool returns, a small *draft* model predicts which parts of the history the next step will
need. Those parts are reloaded at full precision and everything else at 2-bit. No token is ever thrown away,
and the system is a plain plugin for [vLLM](https://github.com/vllm-project/vllm) 0.27.1: no fork, no custom
GPU kernels.

The gate experiment rejected the draft-guided part of this design. What was tried after that, and the final
results, are in [Phases](04-phases.md) and in the [project overview](../README.md).

If you are new here, read the pages in this order:

| # | Page | What you will learn |
|---|---|---|
| 1 | [The problem](01-problem.md) | What the KV cache is, why agents make it a bottleneck, and why existing fixes fall short |
| 2 | [The idea](02-idea.md) | How the system works turn by turn, and why it is designed this way |
| 3 | [Goals](03-goals.md) | Research questions, hypotheses, success criteria, non-goals and risks |
| 4 | [Phases](04-phases.md) | What has been done, what each phase found, and what comes next |
| 5 | [Benchmarks](05-benchmarks.md) | Datasets, models, metrics, baselines and how every experiment is run |
| 6 | [Architecture](06-architecture.md) | How the system plugs into vLLM, data formats and correctness rules |
| 7 | [Related work](07-related-work.md) | How this differs from H2O, SnapKV, KIVI, SpecKV, SpecPrefill, TriForce, Continuum and others |
| – | [Glossary](glossary.md) | Every term and abbreviation used in these docs |
| – | [Runbook: fetch study](RUNBOOK_fetch_study.md) | What happened after the gate NO-GO, and how to run the fetch study on your own A100s |

## Status at a glance

| Phase | Question | Status |
|---|---|---|
| 0. Baseline profiling | Is the KV cache really a problem for agents? | Done |
| 1. Real traces and scoring proof of concept | Can a draft model find the tokens that matter? Is quantizing better than evicting? | Done |
| 2. Gate experiment | Does draft-guided precision beat plain uniform 4-bit? | Done: NO-GO |
| 2b. Uniform-only gate | How good is uniform low-bit reload? | Done: 3-bit is almost lossless on the 8B model |
| 3. Per-step fetch study | Can a low-bit cache plus exact tokens fetched at every step beat uniform reload? | Done: only by moving about 42x more data |
| 4. Bit allocation (1B model) | Where should a fixed number of bits go? | Done: key bits and guessed value bits reduce damage at the same memory |
| 5. MixKVQ study (8B model) | Does that hold on the 8B model? | Done: key bits help; nothing that can be built beats uniform 3-bit |
| M1. vLLM system, no draft | Offload at tool pauses and reload at uniform 16, 4 or 2 bits | Built, CPU-tested only |
| M2. vLLM system with draft | Draft scoring inside vLLM and load-then-upgrade | Skipped after the gate NO-GO |
| M3. Evaluation | Concurrency sweeps, ablations, quality measured inside vLLM | Not started |

Details are in [Phases](04-phases.md).

## Repository map

| Path | Contents |
|---|---|
| [`proposal/`](../proposal/) | The original course proposal (PDF and LaTeX), which describes the first version of the idea |
| [`Phase_0/`](../Phase_0/) | Phase 0: baseline profiling scripts, traces and results |
| [`Phase_1/`](../Phase_1/) | Phase 1: Colab notebook, results and a detailed write-up |
| [`kv_manager/`](../kv_manager/) | The vLLM connector and the experiments on the 8B model (gate, uniform-only gate, fetch study, MixKVQ study, replay benchmark, environment). Its [README](../kv_manager/README.md) has the commands |
| [`Experiments/`](../Experiments/) | Phase 4: five Colab experiments on the 1B model |
| [`poster/`](../poster/) | The final poster |
| [`report/`](../report/) | The final report |
| [`docs/`](./) | These pages |

## Where to start, by role

- **Want the idea in five minutes?** Read [The problem](01-problem.md) and the first two sections of [The idea](02-idea.md).
- **Running experiments?** Read [Benchmarks](05-benchmarks.md), then follow [`kv_manager/README.md`](../kv_manager/README.md).
  To run the fetch study on your own GPUs, follow the [runbook](RUNBOOK_fetch_study.md).
- **Changing the code?** Read [Architecture](06-architecture.md). Run the CPU tests with
  `cd kv_manager && python -m pytest tests -q`.
- **Writing the paper?** Read [Goals](03-goals.md), [Phases](04-phases.md) and [Related work](07-related-work.md).
