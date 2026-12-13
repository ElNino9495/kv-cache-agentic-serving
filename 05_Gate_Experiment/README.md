# Step 5: the gate on the 8B model (Phase 2)

[Project overview](../README.md) | Before: [Step 4, system design](../04_System_Design/) | After: [Step 6, the fetch study](../06_Fetch_Study/)

This step tests the design of Step 4 on the real 8B model before building more. It has two parts: the gate
itself, and a follow-up that looks at plain quantization alone.

## Question

At equal reload bytes, does precision guided by a draft model beat plain 4-bit storage?

## Code

| File | What it does |
|---|---|
| [`experiments/gate/run_gate.py`](experiments/gate/run_gate.py) | The gate. With `--uniform-only` it runs the follow-up |
| [`experiments/gate/data.py`](experiments/gate/data.py) | Downloads the recordings, formats them, picks the 31 tool-call pauses |
| [`experiments/gate/fakequant.py`](experiments/gate/fakequant.py) | 3-bit and 1-bit quantization without bit packing |
| [`experiments/gate/plot_gate.py`](experiments/gate/plot_gate.py) | Plots, the paired 95% ranges, and the go / no-go verdict |
| [`experiments/gate/summarize_uniform.py`](experiments/gate/summarize_uniform.py) | Summary table of the follow-up |
| [`kvm/quant.py`](kvm/quant.py) | The quantization library (the same file as in Step 4) |
| [`experiments/gate/greatlakes.sbatch`](experiments/gate/greatlakes.sbatch), [`greatlakes_uniform.sbatch`](experiments/gate/greatlakes_uniform.sbatch), [`run_on_gpu.sh`](experiments/gate/run_on_gpu.sh) | Job files for the cluster and for a single GPU |
| [`tests/`](tests/) | Unit test (runs on CPU) |

## Results

| Folder | What it holds |
|---|---|
| [`results/gate/`](results/gate/) | The gate: [`REPORT.md`](results/gate/REPORT.md), [`summary.md`](results/gate/summary.md), `metrics.csv`, two plots, the run log, and `samples.csv` (the 31 pauses every later 8B step reuses) |
| [`results/gate_uniform/`](results/gate_uniform/) | The follow-up: one folder per model and [`summary.md`](results/gate_uniform/summary.md) |

## How the test works

- **Samples:** each of the 10 recordings is cut at the first tool call whose history reaches 8k, 16k, 24k and
  32k tokens. This gives 31 pauses with histories of 8.0k to 33.8k tokens.
- **For each pause:** the history is rebuilt at a given precision scheme, the tool output is read on top, and
  the real next agent message is fed in. Damage is how much worse the model predicts that message (ΔNLL).
- **Scorers:** consensus of 4 guesses (the proposal), draft attention from the tool output only, SpecPrefill's
  scoring, recency, random, and an oracle that uses the real next message.
- **Schemes:** the top 5, 10, 20 or 40% of blocks exact (or at 4-bit), the rest at 2-bit; and plain 4-bit and
  plain 2-bit with no draft.
- **Pass rule, fixed in code before the run:** a guided scheme passes if it moves no more bytes than plain
  4-bit and halves its damage, or moves at most 75% of those bytes and is not worse.

## Result of the gate: NO-GO

One A40 GPU (48 GB), 31 pauses, about 40 minutes.

| Scheme (block 16) | Bytes vs. exact | ΔNLL |
|---|---|---|
| Plain 4-bit | 0.325 | +0.0009 |
| Plain 2-bit | 0.200 | +0.0332 |
| Consensus guess, top 10% exact, rest 2-bit | 0.280 | +0.0091 |
| SpecPrefill scoring, top 10% exact | 0.280 | +0.0079 |
| Oracle, top 10% exact | 0.280 | +0.0154 |
| Random, top 10% exact | 0.280 | +0.0296 |

No guided scheme passed.

- **Plain 4-bit is almost lossless** on the 8B model, so there is almost nothing left to win.
- **The limit is the 2-bit floor, not the scorer.** Even the oracle does not beat plain 4-bit: the damage on
  the 90% of blocks left at 2-bit is larger than what plain 4-bit loses everywhere.
- **The guesses do find the right blocks:** 58% of the oracle's top blocks, against 22% for recency and 10% for
  random.

## Follow-up: plain quantization alone

Same 31 pauses, no draft model, three models.

| Model | Plain 4-bit | Plain 3-bit | Plain 2-bit |
|---|---|---|---|
| Llama-3.1-8B | +0.0009 | **−0.0001** | +0.0332 |
| Llama-3.2-3B | +0.0006 | +0.0055 | +0.0347 |
| Qwen3-8B (27 pauses) | −0.0061 | −0.0036 | −0.0134 |

**Plain 3-bit is effectively lossless on Llama-3.1-8B**, at 26% of the exact cache. The Qwen numbers are not
comparable: the recorded agent text is unusual for that model.

## What this changed

- The draft model was not built into the plugin.
- Plain 3-bit became the bar every later idea had to beat.
- Damage only appears below 3 bits, so the following steps look at 2-bit and 1-bit storage.

## How to run

Run from this folder. It needs a GPU with 40 GB or more, and Python with `torch`, `transformers` and `pandas`
(the environment of [Step 4](../04_System_Design/) also works).

```bash
python -m experiments.gate.data                                    # download the recordings (CPU)
CUDA_VISIBLE_DEVICES=0 python -m experiments.gate.run_gate --max-samples 1 --hist-lens 4000   # smoke test
CUDA_VISIBLE_DEVICES=0 python -m experiments.gate.run_gate         # the gate: results/gate/
python -m experiments.gate.plot_gate                               # results/gate/summary.md and plots

# follow-up: plain quantization alone, three models
for m in unsloth/Llama-3.1-8B-Instruct unsloth/Llama-3.2-3B-Instruct Qwen/Qwen3-8B; do
  CUDA_VISIBLE_DEVICES=0 python -m experiments.gate.run_gate --uniform-only --target $m
done
python -m experiments.gate.summarize_uniform                       # results/gate_uniform/summary.md

python -m pytest tests -q                                          # unit test, CPU
```
