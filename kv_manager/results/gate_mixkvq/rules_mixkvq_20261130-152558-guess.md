# MixKVQ study: pre-registered decision rules

## Rules (verbatim)

- R6 (does Kush's guesser help on the 8B): mixkvq_k2.3_vpastguess (Kush's final method: MixKVQ keys at 2.3 average key bits + per-token value bits from share(past attention) + share(guesser attention), 1-bit floor, the same byte budget; the 8B guesses for itself during the pause, 4 guesses x 32 tokens, top-p 0.95, half from the tool header and half from the assistant header) beats keys only: the 95% CI upper bound of mean dNLL(mixkvq_k2.3_vpastguess) - dNLL(mixkvq_k2.3) is below 0.
- R7 (memory saving with the guesser): mixkvq_k2.3_vpastguess is not worse than uniform_int3: the 95% CI upper bound of mean dNLL(mixkvq_k2.3_vpastguess) - dNLL(uniform_int3) is below +0.01, AND its bytes are below uniform_int3's on every pause.
- R8 (how much of the best case the guesser reaches): mixkvq_k2.3_vpastguess closes at least half of the gap from keys only to the best case: the 95% CI upper bound of mean [dNLL(mixkvq_k2.3_vpastguess) - (dNLL(mixkvq_k2.3) + dNLL(mixkvq_k2.3_voracle)) / 2] is below 0.
- Judge R6-R8 only on the rows named in them; do not substitute another row (mixkvq_k2.3_vguess, mixkvq_k2.3_vpast or mixkvq_k2.3_vpastguess_s1) after the fact. Timing is reported, not ruled on.

## How they are tested

- CIs are paired 95% bootstrap CIs over pauses (plot_gate.paired_ci: 2000 resamples, seed 0); means are over pauses; every row is rerun in the same job, so every comparison is within one run.
- The verdicts are taken on the real-target job (the gate's recorded next agent messages, <= 256 tokens). The self-target job (run 4's T=0.7 targets, <= 64 tokens) is tested the same way and reported for information only.
- Rows, guesser settings (Kush's Experiments/5: 4 x 32 tokens, top-p 0.95, seed 0 for the ruled rows) and algorithms are fixed in run_mixbits.py (--rows guess) before the run; nothing is tuned on these pauses. mixkvq_k2.3_vguess, mixkvq_k2.3_vpast and mixkvq_k2.3_vpastguess_s1 (guesser seed 1) are diagnostics.

## Jobs

- llama-3.1-8b-instruct-real-guess: real targets, 31 pauses, run id 20261130-152558-guess-real
- llama-3.1-8b-instruct-self-T0.7-guess: self targets, 31 pauses, run id 20261130-152558-guess-self

## Verdicts

- **R6: FAIL**
  - llama-3.1-8b-instruct-real-guess (real): FAIL
    - mixkvq_k2.3_vpastguess - mixkvq_k2.3 = -0.0017 [-0.0104, +0.0083]: CI upper < 0 -> no
  - llama-3.1-8b-instruct-self-T0.7-guess (self): PASS (for information; not part of the verdict)
    - mixkvq_k2.3_vpastguess - mixkvq_k2.3 = -0.0088 [-0.0162, -0.0022]: CI upper < 0 -> yes
- **R7: FAIL**
  - llama-3.1-8b-instruct-real-guess (real): FAIL
    - mixkvq_k2.3_vpastguess - uniform_int3 = +0.0168 [+0.0059, +0.0301]: CI upper < +0.01 -> no
    - bytes 0.2095 vs 0.2625 of bf16 (mean); fewer bytes on every pause -> yes
  - llama-3.1-8b-instruct-self-T0.7-guess (self): FAIL (for information; not part of the verdict)
    - mixkvq_k2.3_vpastguess - uniform_int3 = +0.0120 [+0.0049, +0.0196]: CI upper < +0.01 -> no
    - bytes 0.2095 vs 0.2625 of bf16 (mean); fewer bytes on every pause -> yes
- **R8: FAIL**
  - llama-3.1-8b-instruct-real-guess (real): FAIL
    - mixkvq_k2.3_vpastguess - (mixkvq_k2.3 + voracle) / 2 = +0.0061 [-0.0023, +0.0165]: CI upper < 0 -> no
    - (not tested) gap keys only - best case = +0.0157 [+0.0080, +0.0236]; closed by the guesser = +0.0017 [-0.0083, +0.0104] (11% of the mean gap)
  - llama-3.1-8b-instruct-self-T0.7-guess (self): FAIL (for information; not part of the verdict)
    - mixkvq_k2.3_vpastguess - (mixkvq_k2.3 + voracle) / 2 = +0.0011 [-0.0038, +0.0067]: CI upper < 0 -> no
    - (not tested) gap keys only - best case = +0.0200 [+0.0099, +0.0309]; closed by the guesser = +0.0088 [+0.0022, +0.0162] (44% of the mean gap)
