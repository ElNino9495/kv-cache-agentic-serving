# Step 5: the gate on the 8B model (Phase 2)

[Project overview](../README.md) | Before: [Step 4, the new design](../4_new_design_after_midterm/) | Next: [Step 6, the fetch study](../6_phase3_fetch_study_on_8B/)

This step tests the design of Step 4 on the real 8B model before building more. It has two parts: the gate
itself, and a follow-up that looks at plain quantization alone.

## Question

At equal reload bytes, does precision guided by a draft model beat plain 4-bit storage?

## Code

The code lives in the shared 8B code folder, [`kv_manager/`](../kv_manager/).

| File | What it does |
|---|---|
| [`kv_manager/experiments/gate/run_gate.py`](../kv_manager/experiments/gate/run_gate.py) | The gate. With `--uniform-only` it runs the follow-up |
| [`kv_manager/experiments/gate/data.py`](../kv_manager/experiments/gate/data.py) | Downloads the recordings, formats them, picks the 31 tool-call pauses |
| [`kv_manager/experiments/gate/fakequant.py`](../kv_manager/experiments/gate/fakequant.py) | 3-bit and 1-bit quantization without bit packing |
| [`kv_manager/experiments/gate/plot_gate.py`](../kv_manager/experiments/gate/plot_gate.py) | Plots and the paired 95% ranges |
| [`kv_manager/experiments/gate/summarize_uniform.py`](../kv_manager/experiments/gate/summarize_uniform.py) | Summary table of the follow-up |
| [`kv_manager/experiments/gate/greatlakes.sbatch`](../kv_manager/experiments/gate/greatlakes.sbatch), [`greatlakes_uniform.sbatch`](../kv_manager/experiments/gate/greatlakes_uniform.sbatch) | Cluster job files |

## Results

| Folder | What it holds |
|---|---|
| [`kv_manager/results/gate/`](../kv_manager/results/gate/) | The gate: [`REPORT.md`](../kv_manager/results/gate/REPORT.md), `summary.md`, `metrics.csv`, plots, and `samples.csv` (the 31 pauses every later 8B step reuses) |
| [`kv_manager/results/gate_uniform/`](../kv_manager/results/gate_uniform/) | The follow-up: one folder per model and [`summary.md`](../kv_manager/results/gate_uniform/summary.md) |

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

- The draft model was not built into the serving system.
- Plain 3-bit became the bar every later idea had to beat.
- Damage only appears below 3 bits, so the next steps look at 2-bit and 1-bit storage.

## How to run

See [`kv_manager/README.md`](../kv_manager/README.md). It needs a GPU with 40 GB or more.
