# Step 4: a new design after the midterm, and the vLLM plugin

[Project overview](../README.md) | Before: [Step 3, real traces and guess scoring](../3_phase1_real_traces_and_guess_scoring/) | Next: [Step 5, the gate on the 8B model](../5_phase2_gate_on_8B/)

## Why the design changed

Step 3 showed two things that did not fit the proposal:

- Plain 2-bit storage of everything was already close to full precision, so there was less to win on the GPU
  than we expected.
- Mixing precisions inside GPU memory needs custom attention code, which we did not want to write.

So the idea moved to the moment an agent's cache is **reloaded after a tool call**. Before the model reads it,
every block is turned back into ordinary 16-bit numbers, so no custom GPU code is needed.

## The new design in short

1. **Tool call starts.** The agent's KV cache is copied to CPU memory, once exact and once in 2 bits. The GPU
   memory is free for other agents.
2. **Tool returns.** A small draft model (Llama-3.2-1B for a Llama-3.1-8B target) reads the tool output, writes
   4 short guesses of the agent's next message, and scores every 16-token block of history by how much the
   guesses look at it.
3. **Reload.** Every block comes back in 2 bits first. Then the top-scored blocks are replaced by their exact
   copies. The first block and the newest 64 tokens always come back exact.

The risk was clear from the start: reloading everything in plain 4-bit moves about the same bytes as
"10 to 20% exact plus the rest in 2 bits", and needs no draft model. So before building the draft into the
serving system, we wrote down a go / no-go test. That test is [Step 5](../5_phase2_gate_on_8B/).

## Code: the vLLM plugin

The plugin is a KV connector for vLLM 0.27.1, with no change to vLLM itself.

| File | What it does |
|---|---|
| [`kv_manager/kvm/connector.py`](../kv_manager/kvm/connector.py) | The connector that vLLM loads |
| [`kv_manager/kvm/quant.py`](../kv_manager/kvm/quant.py) | Quantization of KV blocks (KIVI style), packing, byte counting |
| [`kv_manager/kvm/sched.py`](../kv_manager/kvm/sched.py) | Which blocks are stored where, and at which precision each is reloaded |
| [`kv_manager/kvm/transfer.py`](../kv_manager/kvm/transfer.py) | Copies between GPU and pinned CPU memory |
| [`kv_manager/bench/`](../kv_manager/bench/) | A replay benchmark with many agents at once, and server launch scripts |
| [`kv_manager/tests/`](../kv_manager/tests/) | Unit tests (run on CPU) |
| [`kv_manager/envt/`](../kv_manager/envt/) | Environment setup with pinned package versions |

**Status:** built, and all unit tests pass on CPU. It was never run on a GPU, so there are no speed or
throughput numbers from a running server. The draft-model part was not built, because the test in Step 5 said
no.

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

[`midterm_presentation.pptx`](midterm_presentation.pptx): the motivation, the four-step approach, the results of
Step 3, and the move to CPU offload.
