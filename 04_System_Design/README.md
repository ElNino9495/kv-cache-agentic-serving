# Step 4: system design and the vLLM plugin

[Project overview](../README.md) | Before: [Step 3, real traces and guess scoring](../03_Consensus_Scoring/) | After: [Step 5, the gate on the 8B model](../05_Gate_Experiment/)

## Question

How can the idea run inside a real serving engine, without changing the engine?

## Code

| Folder or file | What it is |
|---|---|
| [`kvm/connector.py`](kvm/connector.py) | The plugin that vLLM loads (a KV connector for vLLM 0.27.1) |
| [`kvm/quant.py`](kvm/quant.py) | Quantization of KV blocks (KIVI style), packing, byte counting |
| [`kvm/sched.py`](kvm/sched.py) | Which blocks are stored where, and at which precision each is reloaded |
| [`kvm/transfer.py`](kvm/transfer.py) | Copies between GPU and pinned CPU memory |
| [`bench/replay.py`](bench/replay.py) | Benchmark client: replays the recordings as many agents at once |
| [`bench/serve.sh`](bench/serve.sh), [`bench/run_systems.sh`](bench/run_systems.sh) | Start a server for one system; run the benchmark for several systems |
| [`experiments/gate/data.py`](experiments/gate/data.py) | Downloads and formats the agent recordings (used by the benchmark) |
| [`tests/`](tests/) | Unit tests for the plugin (run on CPU) |
| [`envt/`](envt/) | Environment setup with pinned package versions |

## Results

The plugin was built and all its unit tests pass on CPU. It was **not run on a GPU**, so this step has no result
files: there are no speed or throughput numbers from a running server. The part that would put the draft model
inside the plugin was not built, because the test in [Step 5](../05_Gate_Experiment/) said no.

## Why the design changed

Step 3 showed two things that did not fit the proposal:

- Plain 2-bit storage of everything was already close to full precision, so there was less to win on the GPU
  than we expected.
- Mixing precisions inside GPU memory needs custom attention code, which we did not want to write.

So the idea moved to the moment an agent's cache is **reloaded after a tool call**. Before the model reads it,
every block is turned back into ordinary 16-bit numbers, so no custom GPU code is needed.

## The design in short

1. **Tool call starts.** The agent's KV cache is copied to CPU memory, once exact and once in 2 bits. The GPU
   memory is free for other agents.
2. **Tool returns.** A small draft model (Llama-3.2-1B for a Llama-3.1-8B target) reads the tool output, writes
   4 short guesses of the agent's next message, and scores every 16-token block of history by how much the
   guesses look at it.
3. **Reload.** Every block comes back in 2 bits first. Then the top-scored blocks are replaced by their exact
   copies. The first block and the newest 64 tokens always come back exact.

The risk was clear from the start: reloading everything in plain 4-bit moves about the same bytes as
"10 to 20% exact plus the rest in 2 bits", and needs no draft model. So before building the draft into the
plugin, we wrote down a go / no-go test. That test is [Step 5](../05_Gate_Experiment/).

## Design documents

| File | What it covers |
|---|---|
| [`design/01-problem.md`](design/01-problem.md) | The KV cache, why agents make it a bottleneck, what a serving engine can do during a tool call |
| [`design/02-idea.md`](design/02-idea.md) | The design turn by turn, where the saving comes from, alternatives that were rejected |
| [`design/03-goals.md`](design/03-goals.md) | Research questions, hypotheses, the pass rule, non-goals, risks |
| [`design/05-benchmarks.md`](design/05-benchmarks.md) | Data, models, measures, and how each benchmark is run |
| [`design/06-architecture.md`](design/06-architecture.md) | How the plugin fits into vLLM, storage format, correctness rules |
| [`design/07-related-work.md`](design/07-related-work.md) | How this relates to H2O, SnapKV, KIVI, SpecKV, SpecPrefill, TriForce, Continuum and others |
| [`design/glossary.md`](design/glossary.md) | Terms and abbreviations |
| [`design/04-phases.md`](design/04-phases.md) | A one-page index of the phases, pointing to the step folders |

## Midterm presentation

[`Midterm_Presentation.pptx`](Midterm_Presentation.pptx): the motivation, the four-step approach, the results of
Step 3, and the move to CPU offload.

## How to run

Run from this folder. It needs Linux and an NVIDIA GPU with driver 580 or newer.

```bash
# environment (Python 3.12, vLLM 0.27.1, all versions pinned)
bash envt/setup_env.sh
source envt/.venv/bin/activate

# unit tests, CPU only
python -m pytest tests -q

# the plugin in a server, and the benchmark
DRY_RUN=1 bash bench/serve.sh kvm_int2            # print the exact vllm serve command
CUDA_VISIBLE_DEVICES=0 bash bench/run_systems.sh "vllm vllm_offload kvm_bf16 kvm_int4 kvm_int2" --agents 16
```

| System | What it is |
|---|---|
| `vllm` | Plain vLLM |
| `vllm_offload` | vLLM with its own CPU offload plugin |
| `kvm_bf16`, `kvm_int4`, `kvm_int2` | Our plugin, reloading everything exact, in 4 bits, or in 2 bits |
