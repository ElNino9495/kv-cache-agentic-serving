# Step 1: the proposal

[Project overview](../README.md) | After: [Step 2, baseline profiling](../02_Baseline_Profiling/)

**Title at the time:** "Speculative KV Cache Quantization for Agentic Serving"

## Files

| File | What it is |
|---|---|
| [`Proposal.pdf`](Proposal.pdf) | The proposal as submitted |
| [`source/proposal.tex`](source/proposal.tex), [`source/references.bib`](source/references.bib) | LaTeX source |

## What we proposed

The KV cache of an LLM agent grows with every token and puts pressure on GPU memory. Two known fixes each have a
weakness:

- **Eviction** (H2O, SnapKV) deletes tokens for good, and an agent often needs old context again.
- **Uniform quantization** (KIVI) stores every token in the same few bits, important or not.

Our idea had four steps:

1. **Trigger.** When GPU memory gets tight, copy the context to a small draft model.
2. **Guess.** The draft model writes N short guesses (N = 4 to 8, 10 tokens each) of what the agent says next.
3. **Score.** Each old token gets a consensus score: the highest attention it received in each guess, averaged
   over the guesses.
4. **Compress.** The top-scored tokens stay exact (16-bit). All other tokens are stored in 4 or 2 bits. Nothing is
   deleted.

```
S_i = (1/N) * sum over guesses j of ( max over steps t of A_j[t, i] )
```

## What we expected

- A clear cut in memory, without the permanent loss that eviction causes.
- Several guesses would be safer than the single guess used by earlier work (SpecKV).
- The small draft model would add very little delay.

## What happened to this idea

The guessing part held up: guesses do find the tokens the next reply needs
([Step 3](../03_Consensus_Scoring/)). The "keep the guessed tokens exact" part did not: on the
8B model it never beat plain 4-bit storage ([Step 5](../05_Gate_Experiment/)). The final method keeps the guess
but uses it differently ([Step 9](../09_Final_Results/)).
