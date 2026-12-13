# MixKVQ study: pre-registered decision rules

## Rules (verbatim)

- R5 (memory saving without any guessing): mixkvq_k2.3_vtool (row (a): MixKVQ keys at 2.3 average key bits + per-token value bits from the tool-output queries' attention only, 1-bit floor, the same byte budget; the cache stays exact during the pause and is compressed after the tool returns) is not worse than uniform_int3: the 95% CI upper bound of mean dNLL(mixkvq_k2.3_vtool) - dNLL(uniform_int3) is below +0.01, AND its bytes are below uniform_int3's on every pause. PASS = a memory saving without any guessing.
- Judge R5 only on the rows named in it; do not substitute another row (mixkvq_k2.3_vtarget, mixkvq_k2.3_voracle or mixkvq_k2.3_v2_exactpf) after the fact.

## How they are tested

- The CI is a paired 95% bootstrap CI over pauses (plot_gate.paired_ci: 2000 resamples, seed 0); means are over pauses; uniform_int3 is rerun in the same job, so the comparison is within one run.
- The verdict is taken on the real-target job (the gate's recorded next agent messages, <= 256 tokens). The self-target job (run 4's T=0.7 targets, <= 64 tokens) is tested the same way and reported for information only.
- Rows are fixed in run_mixbits.py (--rows split) before the run. Rows (b) mixkvq_k2.3_vtarget, the combined mixkvq_k2.3_voracle and mixkvq_k2.3_v2_exactpf are diagnostics and enter no rule.

## Jobs

- llama-3.1-8b-instruct-real-split: real targets, 31 pauses, run id 20261130-142515-split-real
- llama-3.1-8b-instruct-self-T0.7-split: self targets, 31 pauses, run id 20261130-142515-split-self

## Verdicts

- **R5: FAIL**
  - llama-3.1-8b-instruct-real-split (real): FAIL
    - mixkvq_k2.3_vtool - uniform_int3 = +0.0149 [+0.0063, +0.0241]: CI upper < +0.01 -> no
    - bytes 0.2095 vs 0.2625 of bf16 (mean); fewer bytes on every pause -> yes
  - llama-3.1-8b-instruct-self-T0.7-split (self): FAIL (for information; not part of the verdict)
    - mixkvq_k2.3_vtool - uniform_int3 = +0.0098 [+0.0010, +0.0190]: CI upper < +0.01 -> no
    - bytes 0.2095 vs 0.2625 of bf16 (mean); fewer bytes on every pause -> yes
