# 4. Phases

```mermaid
flowchart LR
    P0[Phase 0<br/>baseline profiling<br/>done] --> P1[Phase 1<br/>real traces +<br/>scoring proof of concept<br/>done]
    P1 --> G{Phase 2<br/>gate experiment<br/>run: NO-GO}
    P1 --> M1[M1<br/>vLLM connector,<br/>uniform precision<br/>built, CPU-tested]
    G -. GO, not taken .-> M2[M2<br/>draft inside vLLM<br/>skipped]
    G -- NO-GO --> U[Phase 2b<br/>uniform-only gate<br/>done: int3 ~lossless]
    U --> FS[Phase 3<br/>per-step fetch study<br/>runs 1 to 5 done]
    FS --> BA[Phase 4<br/>bit allocation, 1B model<br/>done]
    BA --> MK[Phase 5<br/>MixKVQ study, 8B model<br/>done]
    MK --> T[Timing study<br/>done]
```

Each phase answers one question and decides what the next phase does.

| Phase | Question | Answer |
|---|---|---|
| 0 | Is a plain KV cache a problem under agent-like load? | Yes |
| 1 | What does the real conversation cost, and do draft guesses find the tokens that matter? | 32 KB/token; guesses find 52% of the needed tokens; quantizing beats evicting 7–18× |
| 2 | Does draft-guided precision at reload beat uniform 4-bit on the 8B model? | No (NO-GO) |
| 2b | How good is uniform low-bit reload? | int3 is effectively lossless on Llama-3.1-8B |
| 3 | Can a low-bit base plus per-step fetching of exact tokens beat uniform low-bit reload? | It beats int2 at equal GPU memory, but moves ~42× more data |
| 4 | With no exact token, where should a fixed number of bits go? (1B model) | Key bits remove 73% of int2's damage; value bits chosen with a guess remove 19% more |
| 5 | Does that hold on the 8B model? | Key bits remove about half; nothing that can be built beats uniform int3 |
| Timing | Does the work fit inside a tool call? | Key bits: yes, about as often as uniform int2. The guess: in 2 of 31 pauses |

---

## Phase 0

**Question:** does a plain, unoptimized KV cache really become a problem under an agent-like
workload?

**What was done.** [`Phase_0/src/baseline_experiment.py`](../Phase_0/src/baseline_experiment.py) loads
Llama-3.2-1B-Instruct with Hugging Face `transformers` and no KV optimizations. It then simulates
an agent: each turn appends a real tool output to the context, keeps the KV cache, and generates
64 tokens.

| Run | Data | Turns | Final context |
|---|---|---|---|
| SWE-bench (django-10554) | tool outputs from one real coding-agent run | 126 | 35,293 tokens |
| SWE-bench (sympy-14248) | tool outputs from one real coding-agent run | 108 | 34,993 tokens |
| ALFWorld | 36 household-task games joined together | 514 | 48,030 tokens |
| Synthetic | filler text (smoke test only) | 500 | 144,000 tokens |

**Findings**
- GPU memory in use grows linearly with context: 2.3 GB of weights to 3.4 GB at 35k tokens.
- PyTorch *reserves* far more than it uses. On ALFWorld it reserved 19.1 GB for 3.8 GB in use.
  The fragmentation comes from temporary attention buffers.
- Decoding slows as context grows: 124 to 74 tokens/s at 144k (synthetic).

**Limitations.** The context held only tool outputs, not the task or the agent's real messages,
and the KV size was not measured directly. Phase 1 fixed both.

**Code and results:** [`Phase_0/`](../Phase_0/).

---

## Phase 1

**Questions:** (1) how do memory and speed behave with the full, real agent conversation?
(2) Can draft guesses identify the tokens that matter, and is quantizing better than evicting?

**Setup:** Google Colab T4 GPU, `unsloth/Llama-3.2-1B-Instruct` in fp16. Data: 10 real
mini-SWE-agent runs on SWE-bench Verified, the longest run from each of 10 projects, 18k–56k
tokens (see [Benchmarks](05-benchmarks.md#workload-real-agent-recordings)).

**Experiment 1: full-conversation replay.** Each run is replayed turn by turn with the system
prompt, task, the agent's real messages and the real tool outputs.
- The KV cache is exactly **32 KB/token** on every turn of every run (1.71 GB at 56k).
- Decoding slows from about **42 to 3.3 tokens/s** at 56k, about 13×. Reading 1,000 new tokens
  costs about 200 ms early on and about 1,400–1,500 ms at 40k–55k.
- About 14 GB is reserved for about 4 GB in use.
- The Phase 0 method undercounts real context by about 12%.

**Experiment 2: consensus scoring proof of concept.** Three runs were cut at about 2k–5k tokens,
giving 12 contexts, each just before a real agent message. Each method chose the top 5/10/20/40%
of tokens. The rest were either quantized to 2-bit or evicted, and the damage to the real next
message was measured. The draft was the same 1B model as the target.

| Result | Number |
|---|---|
| Share of the truly needed tokens found (top 10%) | consensus N=4: **52%**; SnapKV-style (look back): 32%; random: 10% |
| Damage, keep 10%: quantize vs. evict (consensus N=4) | +0.043 vs. +0.317 ΔNLL (**7×** less) |
| Damage, keep 20% | +0.007 vs. +0.123 (**18×** less) |
| Everything at 2-bit, nothing kept | +0.054 ΔNLL |
| More guesses (N=1 to 8) | Helps under eviction, little effect under quantization |
| Where the important tokens are | The agent's own recent messages: 40–42% of the top 10%, though only 8–19% of the context |

**What it changed:** quantizing beats evicting (keep every token), and lookahead scoring works.
But uniform 2-bit is already cheap, so a draft must earn its cost. That led to the gate and to the
v2 design ([The idea](02-idea.md#how-the-idea-evolved)).

**Code and results:** [`Phase_1/`](../Phase_1/). Its README has every graph explained.

---

## Phase 2: gate experiment

**Question:** at equal reload bytes, does draft-guided precision beat uniform 4-bit, with the
real 8B target and 1B draft? This is RQ1 and RQ2 in [Goals](03-goals.md).

**What it does:** it replays 31 tool-call pauses (histories of 8k–34k tokens) offline in
`transformers`. For each pause it reloads the history at every precision scheme, reads the tool
output on top, and measures the damage to the real next agent message against the bytes. The
decision rule is fixed in code before any run. Full protocol:
[Benchmarks](05-benchmarks.md#benchmark-1-gate-experiment-offline).

**Status: run, NO-GO.** One A40 48 GB, 31 pauses, about 40 minutes.

| Result | Number |
|---|---|
| Uniform int4 (block 16) | ΔNLL **+0.0009** at 0.325 of the bf16 bytes, top-1 agreement 0.991 |
| Uniform int2 (block 16) | ΔNLL +0.0332 at 0.200 |
| Best draft-guided configuration | fails both parts of the rule; part (a) by ~10×, part (b) narrowly (top 40% at int4: 0.250 bytes vs. the 0.244 limit, CI upper bound +0.011 vs. +0.01) |
| Oracle (target's own attention) | never beats uniform int4 (every paired CI above 0) |
| Consensus vs. SpecPrefill scoring | statistically tied (every paired CI includes 0); both beat recency and random (recall vs. oracle at 10%: consensus 0.58, recency 0.22, random 0.10) |
| Draft scoring latency (A40, HF eager, median) | draft_window 81 ms, SpecPrefill 246 ms, consensus 701 ms |

**What it changed:** uniform 4-bit is almost lossless for the 8B target, and any scheme that puts most
blocks at int2 pays more than int4 costs everywhere. The limit is the 2-bit floor, not the scorer.
M2 (the draft inside vLLM) is skipped.

**Code:** [`kv_manager/experiments/gate/`](../kv_manager/experiments/gate/).
**Results:** [`kv_manager/results/gate/`](../kv_manager/results/gate/) (REPORT.md, summary.md).

---

## Phase 2b: uniform-only gate

**Question:** how much does uniform low-bit reload cost, including 3-bit, and does it depend on the model?

**What it does:** `run_gate.py --uniform-only` runs uniform int4, int3 and int2 plus a bf16 control (no draft)
on the same 31 pauses, for Llama-3.1-8B, Llama-3.2-3B and Qwen3-8B. int3 uses the same quantization
arithmetic without bit packing. Qwen3 drops 4 pauses that exceed its 32,768-token context.

| Model (block 16) | int4 | int3 | int2 |
|---|---|---|---|
| Llama-3.1-8B | +0.0009 (0.325) | **−0.0001 (0.262)** | +0.0332 (0.200) |
| Llama-3.2-3B | +0.0006 | +0.0055 | +0.0347 |
| Qwen3-8B (27 pauses) | −0.0061 | −0.0036 | −0.0134 |

**Findings:** uniform int3 is effectively lossless on Llama-8B, and at about the same bytes it beats the
gate's consensus and SpecPrefill rows (for example −0.013 nats against consensus with the top 5% at bf16).
Qwen3's negative ΔNLLs under added noise are suspicious: the recorded agent messages (written by another
model) are probably unusual text for Qwen, so its numbers are not comparable with Llama's.

**What it changed:** uniform int3 became the bar every later idea had to beat.

**Results:** [`kv_manager/results/gate_uniform/`](../kv_manager/results/gate_uniform/).

---

## Phase 3: per-step fetch study

**Question:** instead of choosing precision once at reload, can a 2-bit (or 1-bit) history plus a small set of
bf16 tokens fetched at every decoding step (as in SpeCache) beat uniform low-bit reload?

**What it does:** `run_fetch.py` reloads the history at the base precision (block 0, the last 64 tokens and the
partial tail block in bf16), prefills the tool output over it, then teacher-forces the first ≤64 tokens of the
real next message one at a time. At every step and layer each scheme swaps its own top-k history tokens per
KV head to bf16 for that step only. All schemes run as one batch on the same pause; a noise-floor control
(identical to bf16 in exact arithmetic) measures bf16 rounding.

Row names: `s2` picks tokens with the current step's query over the low-bit keys (fresh); `s1` and `sens` reuse
the previous step (stale); `spec` guesses the current token from the real previous one; `spec_chain` is
SpeCache's chained guess; `oracle` uses the true query and exact keys; `fetch_all` fetches every token;
`@match` fetches as many tokens as make the GPU memory equal to a uniform cache one bit higher.

### Run 1 (int2 base, A40, 31 pauses, 22 minutes)

| Result | Number |
|---|---|
| Uniform int3 | ΔNLL −0.0004; no fetch configuration beats it (every CI against int3 above 0) |
| Best fetch scheme: current-step int2 attention (s2), k=128 | +0.0080; oracle k=128 +0.0102 |
| Fetch every quantized token every step (ceiling) | +0.0059: the tool output prefilled over int2 already costs this much |
| Previous-step selection (s1 and its sensitivity variants) | barely helps; worse than plain int2 by more than noise on 10–12 pauses |
| Noise floor | s.d. 0.0045 per pause: per-pause differences under ~0.009 are rounding |

Selection has to be fresh at every step. A token set chosen once and held fixed goes stale.

### Run 2 (2× A100 80 GB, both bases, equal-memory comparison, no prefill fetch)

- **int2 + fetch vs. uniform int3 (+0.0019):** nothing beats int3. Best @match: s2sens_b +0.0072, s2 +0.0084,
  oracle +0.0091. `fetch_all` +0.0073.
- **int1 + fetch vs. uniform int2 (+0.0302):** nothing beats int2. Uniform int1 is +0.477. Best @match: s2 +0.0415
  (CI vs. int2 [−0.0024, +0.0257]). `fetch_all` +0.0440 is already above int2: the int1 tool-output prefill alone
  costs more, so a prefill fetch is required for int1 to win.
- **Cost:** @match moves 5.9 GB per turn, 42× int3's one-time extra reload.
- The chained guess was right 31–38% of the time on the int2 base and 24–34% on the int1 base.

### Run 3 (A40, both bases, prefill fetch k=128)

Adds a **prefill fetch**: while the tool output is read in, each chunk fetches its top 128 history tokens in bf16.
This situation is specific to agents; SpeCache reads its prompt at full precision.

| Base | `fetch_all` without prefill fetch | `fetch_all` with prefill fetch k=128 |
|---|---|---|
| int2 | +0.0051 | −0.0015 (= int3) |
| int1 | +0.0405 | +0.0165 |

- int2 + fetch @match ties int3 (best: s2sens_a −0.0002).
- int1 + fetch @match: s2 +0.0179, −0.0123 vs. int2 [−0.0296, +0.0047]. Not significant.
- The anchored guess (`spec`) was right 79–82% of the time; the chained guess 21–40%.

### Run 4 (A40, int1 base: prefill fetch 512, and targets written by the model itself)

| Job | int2 ΔNLL | s2@match ΔNLL | s2@match vs. int2 [95% CI] |
|---|---|---|---|
| Run 3, prefill 128, real targets | +0.0302 | +0.0179 | −0.0123 [−0.0296, +0.0047] |
| Prefill 512, real targets | +0.0302 | +0.0081 | −0.0221 [−0.0415, −0.0044] |
| Prefill 128, self targets T=0 | +0.0334 | +0.0159 | −0.0174 [−0.0284, −0.0061] |
| Prefill 128, self targets T=0.7 | +0.0358 | +0.0148 | −0.0210 [−0.0330, −0.0077] |

- **First significant win:** s2@match beats uniform int2 at equal GPU memory in all three jobs.
- **Speculation never beats fresh selection.** When the guess is right, `spec` ties s2; `spec_chain` loses to s2
  at every k.
- **The cost is unchanged:** 5.7–6.1 GB moved per turn (42–43× int2's extra reload).
- The recorded targets are off-distribution for Llama (bf16 NLL 0.74 per token vs. 0.24–0.36 on its own text),
  but the ranking of the schemes is the same on self-written targets.

### Run 5 (four improvement ideas, rules fixed before the run)

The code for run 5 is in the repository (`run_fetch.py`, row sets `a1`, `a2`, `c`). Its result files were not
committed; the outcome is summarized here.

| Rule | Idea | Result |
|---|---|---|
| R1 | Several guesses per step (probability-weighted scores of the top 3 next tokens) | FAIL: a significant gain over one guess, but it closed only 12% (real) and 38% (T=0.7) of the gap to fresh selection; the rule needed 50% |
| R2 | Sharper keys for scoring (int2 keys + int1 values) | FAIL: selection became nearly perfect, but at equal memory it tied the int1 base |
| R3 | Keep fetched tokens on the GPU in a pool the size of int2's memory | FAIL: traffic fell to about int2's reload, but quality fell behind s2@match by more than the noise allowance |
| R4 | A smaller pool (85% of int2's memory) | FAIL: not shown to be as good as int2 |

**What the fetch study showed**
1. Uniform low-bit quantization is the strong baseline.
2. Selection must be fresh; any set chosen ahead of time goes stale.
3. Speculation can approach fresh selection but not beat it.
4. The quality gain comes from the traffic. Cut the traffic to near int2's level and quality returns to int2's.
5. One agent-specific positive: fetching during the tool-output prefill lifts the quality ceiling.

**Code:** [`kv_manager/experiments/gate/`](../kv_manager/experiments/gate/) (`fetch_attn.py`, `run_fetch.py`,
`summarize_fetch.py`). **Results:** [`kv_manager/results/gate_fetch/`](../kv_manager/results/gate_fetch/).
**Run instructions:** [RUNBOOK_fetch_study.md](RUNBOOK_fetch_study.md).

---

## Phase 4: bit allocation on the 1B model

**Question:** if no token is kept exact, can a fixed number of bits be spent better than uniform quantization
does, and does a guess of the next reply help to decide?

**Setup:** Google Colab (T4 and L4), `unsloth/Llama-3.2-1B-Instruct`, the same 10 recordings, the first 20 tool
calls of each. Damage is the KL divergence from the exact cache on the real next reply. Every method in a column
uses the same memory.

Five experiments, in order:

| # | Experiment | Result |
|---|---|---|
| 1 | A pool of fetched bf16 tokens on the GPU plus a guesser | Fails on memory: 104.6 MB on the GPU against 95.6 MB for the exact cache and 35.3 MB for uniform int4 |
| 2 | Different bits for the numbers inside a key, one recording | About 70% less damage than uniform at the same memory |
| 3 | The same on ten recordings | Holds in 10 of 10 recordings. A guess is no better than past queries. Close to MixKVQ |
| 4 | Different bits per token for the values, four recordings | Past attention + guess: 19% less damage at 2-bit. The guess alone gives 0 bits to 44% of tokens and is unsafe |
| 5 | The final mix on ten recordings, with at least 1 bit per value | See the table below |

| Method (10 recordings, 200 turns) | 2-bit memory | 3-bit memory |
|---|---|---|
| Uniform | 0.0991 | 0.0102 |
| Key bits | 0.0265 | 0.0036 |
| Key bits + value bits from past attention | 0.0257 | 0.0043 |
| Key bits + value bits from the guess | 0.0297 | **0.0029** |
| Key bits + value bits from past attention and the guess | **0.0215** | 0.0038 |
| Best case: value bits from the real next reply | 0.0098 | 0.0018 |

**Findings**
- Key bits remove 73% of uniform 2-bit's damage. Which key numbers matter hardly changes from word to word, so
  past queries are enough.
- Value bits from past attention alone add nothing. With a guess they remove another 19% at 2-bit (9 of 10
  recordings).
- It is a quality gain at the same memory, not a memory saving: the best 2-bit result (0.0215) is still about
  twice the damage of uniform 3-bit (0.0102).
- The best case shows room: with the real next reply known, 2-bit is as good as uniform 3-bit.

**Code and results:** [`Experiments/`](../Experiments/). Each experiment has its own README.

---

## Phase 5: MixKVQ study on the 8B model

**Question:** do key bits and guessed value bits hold on Llama-3.1-8B, and can they match uniform int3 with
fewer bytes?

**What it does:** `run_mixbits.py` runs on the gate's 31 pauses. Keys use MixKVQ tiers at an average of 2.3 or
2.7 key bits. Value bits come from past attention, from the tool output's attention, from a guesser (the 8B
model writes 4 guesses of 32 tokens during the pause), or from the real reply (best case). Three jobs, each with
decision rules written down before the run.

| Rule | Question | Verdict |
|---|---|---|
| R1 | Do MixKVQ keys at 2.7 bits beat uniform int2? | PASS: −0.0156 [−0.0333, −0.0024] |
| R2 | MixKVQ keys + value bits from past attention not worse than int3, with fewer bytes? | FAIL: +0.0219 [+0.0093, +0.0365] |
| R3 | Do value bits from past attention help on top of the keys? | FAIL: +0.0021 [−0.0075, +0.0131] |
| R4 | Is there room for a guesser? | PASS: the best case is within +0.0044 of int3 at 20% fewer bytes |
| R5 | Are value bits from the tool output's attention enough? | FAIL: +0.0149 [+0.0063, +0.0241] vs. int3 |
| R6 | Do value bits from past attention + guess beat keys only? | FAIL: −0.0017 [−0.0106, +0.0081] |
| R7 | Is that not worse than int3, with fewer bytes? | FAIL: +0.0168 [+0.0059, +0.0301] |
| R8 | Does it close half of the gap from keys only to the best case? | FAIL: it closes 11% |

| Row (31 pauses, real targets) | Mean ΔNLL | Mean KL | Bytes / bf16 |
|---|---|---|---|
| Uniform int2 | +0.0332 | 0.0265 | 0.2004 |
| Uniform int3 | −0.0001 | 0.0025 | 0.2625 |
| Uniform int4 | +0.0009 | 0.0009 | 0.3246 |
| MixKVQ keys 2.3 | +0.0184 | 0.0129 | 0.2095 |
| + value bits from past attention | +0.0204 | 0.0113 | 0.2095 |
| + value bits from the guess | +0.0154 | 0.0079 | 0.2095 |
| + value bits from past attention and the guess | +0.0166 | 0.0092 | 0.2095 |
| + value bits from the real reply (best case) | +0.0027 | 0.0024 | 0.2095 |

**Findings**
- Key bits remove about half of uniform int2's damage at almost the same bytes. The key allocators saturate: the
  damage that is left is in the int2 values.
- Every source of value bits that is available before the reply loses to uniform int3. Only the reply's own
  attention ties it, at about 20% fewer bytes.
- The guesser gives the lowest damage of everything that can be built, and its bits agree with the best case
  most often (70% of tokens, against 54% for past attention), but the gain over keys only is not statistically
  clear on 31 pauses.
- Compressing after the tool output has been read helps a little (−0.0045).

**Code:** [`kv_manager/experiments/gate/`](../kv_manager/experiments/gate/) (`mixbits.py`, `run_mixbits.py`,
`summarize_mixbits.py`). **Results:** [`kv_manager/results/gate_mixkvq/`](../kv_manager/results/gate_mixkvq/)
(the `RULES*.md` files hold the rules, each `summary.md` the full tables).

---

## Timing study

**Question:** does the work fit inside a tool call?

The recordings carry timestamps, so the length of every tool call is known: 719 calls, median 0.153 s,
90th percentile 1.26 s, maximum 60 s. Work times are from one A40 in plain PyTorch, so they are upper bounds.

| Work | Median time | Fits in its own pause |
|---|---|---|
| Uniform int2 (quantize + offload) | 257 ms | 20 of 31 |
| MixKVQ key bits (select + quantize + offload) | 279 ms (selection 19 ms) | 19 of 31 |
| One round of guesses | 6.3 s | 2 of 31 |

Key-bit selection is cheap. A round of guesses does not fit a typical tool call. The 4% of calls that last
longer than a guess hold 77% of all waiting time, which is why the next step is to guess only on long calls.

**Data:** `pauses_all.csv` and the timing tables in each `summary.md` under
[`kv_manager/results/gate_mixkvq/`](../kv_manager/results/gate_mixkvq/).

---

## M1: vLLM system without the draft

**Goal:** a working offload-and-reload system inside vLLM 0.27.1, with uniform precision modes
(`bf16`, `uniform_int4`, `uniform_int2`) and the benchmark harness.

**Built:**
- `AgentKVConnector`, a vLLM KV connector plugin: save at request end, asynchronous
  mixed-precision reload, CPU slots keyed by vLLM's block hashes.
- Shared quantization code with the gate.
- A replay benchmark of N concurrent agents.
- Launch scripts for both baselines.

Details are in [Architecture](06-architecture.md).

**Status:**
- The unit tests pass on CPU.
- A code review against the vLLM source found four bugs, all fixed: an abort-during-load crash,
  blocking transfers, oversized pinned memory, and lossy blocks overwriting originals.
- **Not run on a GPU.** The first step would be `run_systems.sh "vllm kvm_bf16" --agents 4`.

## M2: the draft inside vLLM (skipped after the gate NO-GO)

The design is fixed (see [Architecture](06-architecture.md#m2-the-draft-inside-the-connector)).
It was to be built only if the gate said GO; the gate said NO-GO, so it was skipped.

## M3: evaluation (not started)

Planned: concurrency sweeps for all systems, ablations, and quality inside vLLM through forced decoding.
No speed, throughput or time-to-first-token numbers from a running serving system exist.
