# Step 6: the fetch study on the 8B model (Phase 3)

[Project overview](../README.md) | Before: [Step 5, the gate](../05_Gate_Experiment/) | After: [Step 7, bit allocation on the 1B model](../07_Bit_Allocation_1B/)

Step 5 chose a precision once, when the cache is reloaded. This step tries the idea of the SpeCache paper
instead: keep a very rough cache on the GPU and fetch exact tokens from the CPU for every new word.

## Question

Can a 1-bit or 2-bit cache on the GPU, plus a few exact tokens fetched at every step, beat plain low-bit storage?

## Code

| File | What it does |
|---|---|
| [`experiments/gate/fetch_attn.py`](experiments/gate/fetch_attn.py) | The core: attention with per-step fetching, all selection schemes, the prefill fetch, memory estimates |
| [`experiments/gate/run_fetch.py`](experiments/gate/run_fetch.py) | Runs the study on the 31 pauses |
| [`experiments/gate/summarize_fetch.py`](experiments/gate/summarize_fetch.py) | Tables, paired 95% ranges, and the verdicts for run 5 |
| [`experiments/gate/greatlakes_fetch.sbatch`](experiments/gate/greatlakes_fetch.sbatch), [`local_fetch.sh`](experiments/gate/local_fetch.sh), [`cloudlab_fetch.sh`](experiments/gate/cloudlab_fetch.sh) | Job files for the cluster and for other machines |
| [`experiments/gate/run_gate.py`](experiments/gate/run_gate.py), [`data.py`](experiments/gate/data.py), [`fakequant.py`](experiments/gate/fakequant.py), [`plot_gate.py`](experiments/gate/plot_gate.py), [`kvm/quant.py`](kvm/quant.py) | Code from Steps 4 and 5 that this study builds on (model loading, the recordings, quantization, statistics). The same files as there |
| [`tests/`](tests/) | Unit tests of the fetch code (run on CPU) |
| [`RUNBOOK_fetch_study.md`](RUNBOOK_fetch_study.md) | Step-by-step instructions to run the study on your own GPUs |

## Results

All under [`results/gate_fetch/`](results/gate_fetch/). Each run folder has `summary.md`, `metrics.csv` and
`samples.csv`.

| Run | Folder |
|---|---|
| 1 | [`llama-3.1-8b-instruct/`](results/gate_fetch/llama-3.1-8b-instruct/) |
| 2 | [`llama-3.1-8b-instruct-base2/`](results/gate_fetch/llama-3.1-8b-instruct-base2/), [`-base1/`](results/gate_fetch/llama-3.1-8b-instruct-base1/) |
| 3 | [`-base2-pf128/`](results/gate_fetch/llama-3.1-8b-instruct-base2-pf128/), [`-base1-pf128/`](results/gate_fetch/llama-3.1-8b-instruct-base1-pf128/) |
| 4 | [`-base1-pf512/`](results/gate_fetch/llama-3.1-8b-instruct-base1-pf512/), [`-base1-pf128-self-T0/`](results/gate_fetch/llama-3.1-8b-instruct-base1-pf128-self-T0/), [`-base1-pf128-self-T0.7/`](results/gate_fetch/llama-3.1-8b-instruct-base1-pf128-self-T0.7/) |
| 5 | The code is here; the result files were not committed. The outcome is in the table below |

Also here: [`results/fetch_logs/`](results/fetch_logs/) (job logs), [`results/gate_fetch_smoke/`](results/gate_fetch_smoke/)
(one-pause test runs), and [`results/gate/samples.csv`](results/gate/samples.csv) (the list of 31 pauses from
Step 5, which this study reads).

## How the test works

1. The history is reloaded at 2-bit or 1-bit. The first block and the newest 64 tokens are exact.
2. The tool output is read in on top of it.
3. The first 64 tokens of the real next message are fed in one at a time.
4. At every step, each scheme swaps its chosen top-k history tokens to exact values for that step only.

Names used in the result files:

| Name | Meaning |
|---|---|
| `s2` | Pick tokens with the current word's query over the rough keys (fresh selection) |
| `s1`, `sens` | Reuse the previous step's choice (stale selection) |
| `spec` | Guess the current word from the real previous word |
| `spec_chain` | Guess one step ahead from the previous guess, as SpeCache does |
| `oracle` | The best possible set, with the true query and exact keys |
| `fetch_all` | Fetch every token at every step: the ceiling |
| `@match` | Fetch as many tokens as make the GPU memory equal to a plain cache one bit higher |
| `pf128`, `pf512` | Also fetch the top 128 or 512 history tokens while the tool output is read in |
| `self-T0`, `self-T0.7` | Target text written by the model itself instead of the recorded text |

## What each run found

| Run | What changed | Finding |
|---|---|---|
| 1 | 2-bit base, per-step fetching | Nothing beats plain 3-bit. Fresh selection recovers about two thirds of 2-bit's damage; reusing the previous step's choice barely helps |
| 2 | 1-bit base added; comparison at equal GPU memory | Nothing beats the plain cache one bit higher. Reading the tool output over a 1-bit history alone costs more than plain 2-bit does |
| 3 | Fetching while the tool output is read in | The ceiling rises clearly: on the 2-bit base, fetching everything now equals plain 3-bit |
| 4 | A bigger prefill fetch; text written by the model itself | **First clear win:** 1-bit plus fresh fetching beats plain 2-bit at equal GPU memory, in all three jobs |
| 5 | Four ideas to make it cheaper, each with a pass rule written before the run | All four failed |

Run 4 in numbers (ΔNLL; a negative difference means less damage than plain 2-bit):

| Job | Plain 2-bit | Fresh fetching at equal memory | Difference [95% range] |
|---|---|---|---|
| Prefill 128, recorded replies | +0.0302 | +0.0179 | −0.0123 [−0.0296, +0.0047] |
| Prefill 512, recorded replies | +0.0302 | +0.0081 | −0.0221 [−0.0415, −0.0044] |
| Prefill 128, model's own text, T=0 | +0.0334 | +0.0159 | −0.0174 [−0.0284, −0.0061] |
| Prefill 128, model's own text, T=0.7 | +0.0358 | +0.0148 | −0.0210 [−0.0330, −0.0077] |

**The price:** about 5.9 GB moved per turn, 42 times the extra data of reloading a plain cache once.

Run 5:

| Idea | Result |
|---|---|
| Several guesses per step | FAIL: closed only 12 to 38% of the gap to fresh selection; the rule needed 50% |
| Sharper keys for choosing tokens (2-bit keys, 1-bit values) | FAIL: choosing became nearly perfect, but at equal memory it only tied the 1-bit base |
| Keep fetched tokens on the GPU in a pool | FAIL: traffic fell to about one plain reload, but the quality gain went with it |
| A smaller pool | FAIL: not shown to be as good as plain 2-bit |

## What this step taught

1. Plain low-bit storage is the strong baseline.
2. The choice of tokens must be fresh at every step. Any set chosen ahead of time goes stale.
3. Guessing ahead can come close to fresh selection but never beats it.
4. The quality gain comes from the data moved. Cut the traffic and the gain goes away.
5. One thing specific to agents works well: fetching while the tool output is read in.

## What this changed

Exact tokens are too expensive, whether they are kept or fetched. Step 7 keeps no exact token at all and asks a
different question: with the same memory as plain storage, where should the bits go?

## How to run

Run from this folder. It needs a GPU with 40 GB or more. Full instructions for a new machine are in
[`RUNBOOK_fetch_study.md`](RUNBOOK_fetch_study.md).

```bash
python -m experiments.gate.data                                            # download the recordings (CPU)
CUDA_VISIBLE_DEVICES=0 python -m experiments.gate.run_fetch                 # 2-bit base: results/gate_fetch/<model>-base2/
CUDA_VISIBLE_DEVICES=0 python -m experiments.gate.run_fetch --base-bits 1   # 1-bit base: results/gate_fetch/<model>-base1/
CUDA_VISIBLE_DEVICES=0 python -m experiments.gate.run_fetch --base-bits 1 --prefill-fetch-k 128   # with the prefill fetch
python -m experiments.gate.summarize_fetch --dir results/gate_fetch/<run folder>   # tables and 95% ranges

bash experiments/gate/local_fetch.sh                                        # any Linux machine with A100s: setup and full run
ACCOUNT=<your_account> bash experiments/gate/greatlakes_fetch.sbatch        # the cluster jobs

python -m pytest tests -q                                                   # unit tests, CPU
```
