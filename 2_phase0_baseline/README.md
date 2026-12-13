# Step 2: baseline profiling (Phase 0)

[Project overview](../README.md) | Before: [Step 1, the proposal](../1_proposal/) | Next: [Step 3, real traces and guess scoring](../3_phase1_real_traces_and_guess_scoring/)

## Question

Does a plain KV cache with no optimizations really become a problem under an agent-like workload?

## Code

| File | What it does |
|---|---|
| [`code/baseline_experiment.py`](code/baseline_experiment.py) | Runs the model like an agent and logs memory and speed every turn |
| [`code/plot_baseline.py`](code/plot_baseline.py) | Plots memory and latency against context length from a result file |
| [`code/convert_swe_trajectories.py`](code/convert_swe_trajectories.py) | Turns SWE-bench agent trajectories into the tool-output format the script reads |
| [`requirements.txt`](requirements.txt) | Python packages |

## Data and results

| Folder | What it holds |
|---|---|
| [`data/`](data/) | Tool outputs: two SWE-bench runs, ALFWorld, and a small sample |
| [`results/`](results/) | One result CSV and one plot per run |

## What was done

The script loads Llama-3.2-1B-Instruct with Hugging Face `transformers` and no KV cache optimizations. It then
acts like an agent:

- each turn adds one tool output to the context;
- the KV cache from earlier turns is kept, so it keeps growing;
- the model writes 64 tokens of its own reply, which stay in the context;
- every turn logs the context length, prefill time, decode time and speed, and allocated and reserved GPU memory.

| Run | Data | Turns | Final context |
|---|---|---|---|
| SWE-bench (django-10554) | tool outputs from one real coding-agent run | 126 | 35,293 tokens |
| SWE-bench (sympy-14248) | tool outputs from one real coding-agent run | 108 | 34,993 tokens |
| ALFWorld | 36 household-task games joined together | 514 | 48,030 tokens |
| Synthetic | filler text (smoke test only) | 500 | 144,000 tokens |

## Findings

- GPU memory in use grows in a straight line with context length: from about 2.3 GB (model weights) to about
  3.4 GB at 35k tokens.
- PyTorch reserves far more than it uses. On ALFWorld it reserved 19.1 GB for 3.8 GB in use.
- Decoding slows as the context grows: from 124 to 74 tokens per second at 144k tokens (synthetic run).

## What it left open

- The context held only the tool outputs, not the task or the agent's real messages.
- The KV cache size was not measured directly, only total GPU memory.
- Only a few recordings were used.

Step 3 fixed these.

## How to run

Run from this folder.

```bash
pip install -r requirements.txt

# smoke test with synthetic filler text
python code/baseline_experiment.py \
    --model meta-llama/Llama-3.2-1B-Instruct \
    --num-turns 5 --gen-len 16

# SWE-bench (django)
python code/baseline_experiment.py \
    --model meta-llama/Llama-3.2-1B-Instruct \
    --tool-outputs data/real_single_task.jsonl \
    --num-turns 126 --gen-len 64 --out results/baseline_real.csv
python code/plot_baseline.py --csv results/baseline_real.csv --out results/baseline_real_plot.png

# SWE-bench (sympy)
python code/baseline_experiment.py \
    --model meta-llama/Llama-3.2-1B-Instruct \
    --tool-outputs data/real_single_task_sympy.jsonl \
    --num-turns 108 --gen-len 64 --out results/baseline_sympy.csv
python code/plot_baseline.py --csv results/baseline_sympy.csv --out results/baseline_sympy_plot.png

# ALFWorld
python code/baseline_experiment.py \
    --model meta-llama/Llama-3.2-1B-Instruct \
    --tool-outputs data/real_alfworld.jsonl \
    --num-turns 514 --gen-len 64 --out results/baseline_alfworld.csv
python code/plot_baseline.py --csv results/baseline_alfworld.csv --out results/baseline_alfworld_plot.png
```
