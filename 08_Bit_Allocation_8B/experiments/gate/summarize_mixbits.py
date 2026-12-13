"""Summary and pre-registered rules for the MixKVQ study (run_mixbits.py): R1-R4 (study), R5 (split), R6-R8 (guess).

    python -m experiments.gate.summarize_mixbits --write-rules            # results/gate_mixkvq/RULES.md (before running)
    python -m experiments.gate.summarize_mixbits --dir results/gate_mixkvq/llama-3.1-8b-instruct-real
    python -m experiments.gate.summarize_mixbits --rules <real dir> <self dir> --rules-out <file>
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.gate.plot_gate import paired_ci

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "results" / "gate_mixkvq"
KEY = ["instance_id", "turn"]

RULES_TEXT = [
    "R1: mixkvq_k2.7 (MixKVQ keys at 2.7 average key bits, values uniform int2) beats uniform_int2: the 95% paired "
    "bootstrap CI of mean dNLL(mixkvq_k2.7) - dNLL(uniform_int2) over pauses lies entirely below 0. Reported with it, "
    "not part of the test: both rows' bytes and mixkvq_k2.7 - uniform_int3.",
    "R2 (memory saving): mixkvq_k2.3_vpast (MixKVQ keys at 2.3 average key bits + per-token value bits from past "
    "attention) is not worse than uniform_int3: the 95% CI upper bound of mean dNLL(mixkvq_k2.3_vpast) - "
    "dNLL(uniform_int3) is below +0.01, AND its bytes are below uniform_int3's on every pause.",
    "R3: past-attention value bits help on top of MixKVQ keys: the 95% CI of mean dNLL(mixkvq_k2.3_vpast) - "
    "dNLL(mixkvq_k2.3) lies entirely below 0.",
    "R4 (is a guesser worth building next): mean dNLL(mixkvq_k2.3_vpast) - mean dNLL(mixkvq_k2.3_voracle) is larger "
    "than 2 x the s.d. over pauses of noise_ctrl's dNLL. PASS = the oracle leaves room, a guesser may be built next; "
    "FAIL = stop guesser work.",
    "Judge R1-R4 only on the rows named in them; do not substitute a better-looking row (e.g. kushdp_* or erronly_*) "
    "after the fact.",
]
RULES_HOW = [
    "CIs are paired 95% bootstrap CIs over pauses (plot_gate.paired_ci: 2000 resamples, seed 0); means are over "
    "pauses; every comparison is within one job.",
    "Verdicts are taken on the real-target job (the gate's recorded next agent messages, <= 256 tokens). The "
    "self-target job (run 4's T=0.7 targets, <= 64 tokens) is tested the same way and reported for information only.",
    "Rows and algorithms are fixed in mixbits.py / run_mixbits.py before the run. MixKVQ's tiers come from global "
    "percentiles hitting 2.3 / 2.7 average key bits, not from the paper's thresholds (1.44, 0.79), and nothing is "
    "tuned on these pauses.",
]
SETTINGS = [
    "MixKVQ tiers: global percentiles of A = I x S over every (layer, KV head, 128-token block, channel), set so the "
    "token-weighted average key code bits are 2.3 or 2.7 (bf16 counted as 16). The paper's thresholds "
    "(tau_BF16, tau_INT4) = (1.44, 0.79) were tuned with Optuna on GSM8K for R1-Distill-Llama-8B and are not used. "
    "The paper does not give the split between tiers: half of the bits above int2 go to bf16 channels, half to int4.",
    "I = mean |query| after RoPE per channel over every history query (the running accumulator of the paper's App. "
    "D.2, read at quantization time, which in this design is the pause), summed over the 4 query heads of each KV "
    "head. S = the channel's range over each 128-token block (the paper's residual length R = 128).",
    "Quantization groups: keys per channel over 16-token blocks, values per token (the gate's layout; the paper uses "
    "G = 32). bf16 everywhere: block 0 (16 tokens), the last 64 tokens and the partial tail block (the gate's pins; "
    "the paper's ablations use 32 sink tokens and R = 128). Values are uniform int2 in mixkvq_*, as in the paper.",
    "Bytes include fp16 scale + zero per quantized group, the bf16 channels' raw values, MixKVQ's tier map (2 bits per "
    "channel per head per 128-token block), Kush's bit map (3 bits per channel pair per head) and the 3-bit value tag "
    "per token and head (paid out of the value budget).",
    "Past attention: squared attention from the last 4096 history queries, divided by how many of them could see each "
    "token. Oracle: squared attention from the tool output and target queries (offline only).",
]
PAUSES = [
    "Pause = the tool message's `extra.timestamp` minus the preceding assistant message's `extra.timestamp` in the "
    "raw recordings (data/swe/raw/*.traj.json: the 10 mini-SWE-agent runs on SWE-bench Verified in data.INSTANCES, "
    "from john-b-yang/20260901_mini-v2.4.2_gemini-3-5-flash). The assistant timestamp is taken when the model's "
    "response is logged, the tool timestamp when the command's output is logged, so the gap is the command's run "
    "time in the SWE-bench Docker container plus harness overhead (commands time out at 60 s). Every assistant "
    "message issues exactly one command and is followed by exactly one tool message (719 pairs; the 10 final "
    "assistant messages end in `exit`). Gate turn k = the k-th assistant -> tool pair, as in data.conversation.",
    "These durations were measured on the machine that made the recordings, not on ours. 'Fits inside the pause' "
    "compares each pause's timed work with its own recorded pause; the share of all 719 recorded pauses that are at "
    "least as long is given too.",
]
TIMING = [
    "All times: one A40, plain PyTorch (unfused quantize -> dequantize, no bit packing, no custom kernels), so they "
    "are upper bounds for a packed implementation. pause_work = past_attn (vpast rows only) + alloc + quant + offload: "
    "the work that must finish before the tool returns. If it does not fit, the extra time before the first reply "
    "token is max(0, pause_work - pause). reload (host -> device) happens after the pause for every scheme and is "
    "shown separately.",
]
R5_TEXT = [
    "R5 (memory saving without any guessing): mixkvq_k2.3_vtool (row (a): MixKVQ keys at 2.3 average key bits + "
    "per-token value bits from the tool-output queries' attention only, 1-bit floor, the same byte budget; the cache "
    "stays exact during the pause and is compressed after the tool returns) is not worse than uniform_int3: the 95% CI "
    "upper bound of mean dNLL(mixkvq_k2.3_vtool) - dNLL(uniform_int3) is below +0.01, AND its bytes are below "
    "uniform_int3's on every pause. PASS = a memory saving without any guessing.",
    "Judge R5 only on the rows named in it; do not substitute another row (mixkvq_k2.3_vtarget, mixkvq_k2.3_voracle "
    "or mixkvq_k2.3_v2_exactpf) after the fact.",
]
R5_HOW = [
    "The CI is a paired 95% bootstrap CI over pauses (plot_gate.paired_ci: 2000 resamples, seed 0); means are over "
    "pauses; uniform_int3 is rerun in the same job, so the comparison is within one run.",
    "The verdict is taken on the real-target job (the gate's recorded next agent messages, <= 256 tokens). The "
    "self-target job (run 4's T=0.7 targets, <= 64 tokens) is tested the same way and reported for information only.",
    "Rows are fixed in run_mixbits.py (--rows split) before the run. Rows (b) mixkvq_k2.3_vtarget, the combined "
    "mixkvq_k2.3_voracle and mixkvq_k2.3_v2_exactpf are diagnostics and enter no rule.",
]
SPLIT_SETTINGS = [
    "Row (a) mixkvq_k2.3_vtool: the cache stays exact (bf16, on the GPU) during the tool pause and is compressed after "
    "the tool returns. The tool output is prefilled on the exact cache; the squared attention its queries give each "
    "history token sets the value bits (Kush's allocator, 1-6 bits, 1-bit floor, 3-bit tag paid from the int2 value "
    "budget); the history is then compressed (MixKVQ@2.3 keys, those value bits) and the reply runs on the compressed "
    "history plus the tool output's exact KV. Nothing is offloaded during the pause, so this design frees no GPU "
    "memory while the tool runs; the saving applies from the reply on.",
    "Row (b) mixkvq_k2.3_vtarget: value bits from the target queries' attention (the future; offline only). The "
    "combined row mixkvq_k2.3_voracle uses the sum of both, as in the first MixKVQ job. Both run in the old mode: the "
    "tool output is prefilled on the compressed history, as in every other row.",
    "mixkvq_k2.3_v2_exactpf (diagnostic): (a)'s mode with uniform int2 values, to separate the effect of prefilling "
    "the tool output on the exact cache from the effect of the value bits.",
    "Every pause checks that uniform maps through mixbits equal run_gate's uniform rows bit for bit on that pause's KV "
    "(kvm.quant for 2 and 4 bits, fakequant for 3); the job stops otherwise.",
]
AFTER_TIMING = [
    "after_tool = attention collection (the tool-output queries' attention over the history; row (a) only) + "
    "allocation (MixKVQ key tiers, value error tables, value-bit search) + quantization (unfused quantize -> "
    "dequantize of every layer's middle, writing the cache). All of it happens after the tool returns and before the "
    "first reply token, so it is added latency in full. Plain PyTorch on one A40: upper bounds.",
]
R6_TEXT = [
    "R6 (does Kush's guesser help on the 8B): mixkvq_k2.3_vpastguess (Kush's final method: MixKVQ keys at 2.3 average "
    "key bits + per-token value bits from share(past attention) + share(guesser attention), 1-bit floor, the same byte "
    "budget; the 8B guesses for itself during the pause, 4 guesses x 32 tokens, top-p 0.95, half from the tool header "
    "and half from the assistant header) beats keys only: the 95% CI upper bound of mean dNLL(mixkvq_k2.3_vpastguess) "
    "- dNLL(mixkvq_k2.3) is below 0.",
    "R7 (memory saving with the guesser): mixkvq_k2.3_vpastguess is not worse than uniform_int3: the 95% CI upper "
    "bound of mean dNLL(mixkvq_k2.3_vpastguess) - dNLL(uniform_int3) is below +0.01, AND its bytes are below "
    "uniform_int3's on every pause.",
    "R8 (how much of the best case the guesser reaches): mixkvq_k2.3_vpastguess closes at least half of the gap from "
    "keys only to the best case: the 95% CI upper bound of mean [dNLL(mixkvq_k2.3_vpastguess) - (dNLL(mixkvq_k2.3) + "
    "dNLL(mixkvq_k2.3_voracle)) / 2] is below 0.",
    "Judge R6-R8 only on the rows named in them; do not substitute another row (mixkvq_k2.3_vguess, "
    "mixkvq_k2.3_vpast or mixkvq_k2.3_vpastguess_s1) after the fact. Timing is reported, not ruled on.",
]
R6_HOW = [
    "CIs are paired 95% bootstrap CIs over pauses (plot_gate.paired_ci: 2000 resamples, seed 0); means are over "
    "pauses; every row is rerun in the same job, so every comparison is within one run.",
    "The verdicts are taken on the real-target job (the gate's recorded next agent messages, <= 256 tokens). The "
    "self-target job (run 4's T=0.7 targets, <= 64 tokens) is tested the same way and reported for information only.",
    "Rows, guesser settings (Kush's Experiments/5: 4 x 32 tokens, top-p 0.95, seed 0 for the ruled rows) and "
    "algorithms are fixed in run_mixbits.py (--rows guess) before the run; nothing is tuned on these pauses. "
    "mixkvq_k2.3_vguess, mixkvq_k2.3_vpast and mixkvq_k2.3_vpastguess_s1 (guesser seed 1) are diagnostics.",
]
GUESS_SETTINGS = [
    "Guesser (Kush's Experiments/5, ported): the 8B guesses for itself during the pause, starting from the exact bf16 "
    "history cache, without the real tool output. 4 guesses of 32 sampled tokens (top-p 0.95): 2 start with the tool "
    "header (imagine the tool output), 2 with the assistant header (imagine the next message). They run one after "
    "another on the shared history. Signal: squared attention from the 32 sampled tokens' queries over the history, "
    "summed over query heads per KV head and over guesses (Kush's importance). Seeds: per pause from (seed, instance, "
    "turn); seed 0 for vguess / vpastguess, seed 1 for vpastguess_s1. Guess texts in guesses.jsonl.",
    "Kush's final method: weight = share(past) + share(guess), share = each (layer, KV head)'s weights divided by their "
    "sum over the middle tokens. Past attention here is from the last 4096 history queries (as in the first job; Kush "
    "accumulated every past query over the replayed turns).",
    "Bit agreement with the best case (voracle): share of middle tokens (every layer and KV head) given the same value "
    "bits, and the mean |bit difference|, with the 1-bit floor on both sides (the rows that are run) and without it "
    "(0-6 bits on both sides, as in Kush's bit_agreement_summary.csv, where the guesser's 52-56% vs past attention's "
    "30-37% come from). Agreement enters no rule.",
]
GUESS_TIMING = [
    "guess = generating the 4 x 32 tokens with the 8B (plain transformers, one guess at a time, 132 forwards per seed) "
    "+ computing their squared attention from captured queries (in a real system the attention would come out of the "
    "decode kernels). It is part of pause_work for the guess rows: the work must finish before the tool returns, or "
    "it delays the first reply token. Upper bounds.",
]
AFTER_TOOL = ("mixkvq_k2.3_vtool", "mixkvq_k2.3_v2_exactpf")
RULE_IDS = {"study": ("R1", "R2", "R3", "R4"), "split": ("R5",), "guess": ("R6", "R7", "R8")}
ORDER = ["uniform_bf16", "noise_ctrl", "uniform_int2", "uniform_int3", "uniform_int4", "mixkvq_k2.3", "mixkvq_k2.7",
         "erronly_k2.3", "erronly_k2.7", "kushdp_k2.3", "kushdp_k2.7", "mixkvq_k2.3_vpast", "mixkvq_k2.3_vtool",
         "mixkvq_k2.3_vtarget", "mixkvq_k2.3_vguess", "mixkvq_k2.3_vpastguess", "mixkvq_k2.3_vpastguess_s1",
         "mixkvq_k2.3_voracle", "mixkvq_k2.3_v2_exactpf"]
STEPS = ["past_attn_ms", "guess_ms", "alloc_ms", "quant_ms", "offload_ms", "pause_work_ms", "reload_ms"]


def _paired(a: pd.Series, b: pd.Series):
    idx = a.index.intersection(b.index)
    d = (a.loc[idx] - b.loc[idx]).dropna().to_numpy()
    if not len(d):
        return None
    lo, up = paired_ci(d)
    return float(d.mean()), float(lo), float(up), d


def _fmt(t):
    return "n/a" if t is None else f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"


def pause_stats(p: np.ndarray) -> str:
    p = np.sort(p[~np.isnan(p)])
    q = lambda f: p[min(len(p) - 1, int(f * len(p)))]
    return (f"{len(p)} pauses: min {p[0]:.3f} s, p10 {q(.1):.3f}, median {q(.5):.3f}, p90 {q(.9):.3f}, "
            f"p99 {q(.99):.3f}, max {p[-1]:.2f} s")


def load(d: Path):
    m = pd.read_csv(d / "metrics.csv").set_index(KEY)
    s = pd.read_csv(d / "samples.csv")
    by = {r: g for r, g in m.groupby("row")}
    return m, s, by


def rule_parts(by: dict) -> list:
    """[(rule, passed, detail lines)] from one job's rows (only the rows named in each rule)."""
    out = []
    need = lambda *rs: all(r in by for r in rs)
    dn = lambda r: by[r].delta_nll
    if need("mixkvq_k2.7", "uniform_int2", "uniform_int3"):
        d = _paired(dn("mixkvq_k2.7"), dn("uniform_int2"))
        d3 = _paired(dn("mixkvq_k2.7"), dn("uniform_int3"))
        out.append(("R1", d[2] < 0, [
            f"mixkvq_k2.7 - uniform_int2 = {_fmt(d)}: CI entirely below 0 -> {'yes' if d[2] < 0 else 'no'}",
            f"(not tested) bytes: mixkvq_k2.7 {by['mixkvq_k2.7'].bytes_frac.mean():.4f}, uniform_int2 "
            f"{by['uniform_int2'].bytes_frac.mean():.4f}, uniform_int3 {by['uniform_int3'].bytes_frac.mean():.4f} of bf16; "
            f"mixkvq_k2.7 - uniform_int3 = {_fmt(d3)}"]))
    if need("mixkvq_k2.3_vpast", "uniform_int3"):
        d = _paired(dn("mixkvq_k2.3_vpast"), dn("uniform_int3"))
        bv, b3 = by["mixkvq_k2.3_vpast"].bytes, by["uniform_int3"].bytes
        idx = bv.index.intersection(b3.index)
        fewer = bool((bv.loc[idx] < b3.loc[idx]).all())
        a = d[2] < 0.01
        out.append(("R2", bool(a and fewer), [
            f"mixkvq_k2.3_vpast - uniform_int3 = {_fmt(d)}: CI upper < +0.01 -> {'yes' if a else 'no'}",
            f"bytes {by['mixkvq_k2.3_vpast'].bytes_frac.mean():.4f} vs {by['uniform_int3'].bytes_frac.mean():.4f} of "
            f"bf16 (mean); fewer bytes on every pause -> {'yes' if fewer else 'no'}"]))
    if need("mixkvq_k2.3_vpast", "mixkvq_k2.3"):
        d = _paired(dn("mixkvq_k2.3_vpast"), dn("mixkvq_k2.3"))
        out.append(("R3", d[2] < 0, [
            f"mixkvq_k2.3_vpast - mixkvq_k2.3 = {_fmt(d)}: CI entirely below 0 -> {'yes' if d[2] < 0 else 'no'}"]))
    if need("mixkvq_k2.3_vpast", "mixkvq_k2.3_voracle", "noise_ctrl"):
        gap = dn("mixkvq_k2.3_vpast").mean() - dn("mixkvq_k2.3_voracle").mean()
        thr = 2 * dn("noise_ctrl").std(ddof=1)
        out.append(("R4", bool(gap > thr), [
            f"mean dNLL vpast - voracle = {gap:+.4f}; 2 x s.d.(noise_ctrl) = {thr:.4f} -> gap larger: "
            f"{'yes (room for a guesser)' if gap > thr else 'no (stop guesser work)'}"]))
    if need("mixkvq_k2.3_vtool", "uniform_int3"):
        d = _paired(dn("mixkvq_k2.3_vtool"), dn("uniform_int3"))
        bv, b3 = by["mixkvq_k2.3_vtool"].bytes, by["uniform_int3"].bytes
        idx = bv.index.intersection(b3.index)
        fewer = bool((bv.loc[idx] < b3.loc[idx]).all())
        a = d[2] < 0.01
        out.append(("R5", bool(a and fewer), [
            f"mixkvq_k2.3_vtool - uniform_int3 = {_fmt(d)}: CI upper < +0.01 -> {'yes' if a else 'no'}",
            f"bytes {by['mixkvq_k2.3_vtool'].bytes_frac.mean():.4f} vs {by['uniform_int3'].bytes_frac.mean():.4f} of "
            f"bf16 (mean); fewer bytes on every pause -> {'yes' if fewer else 'no'}"]))
    pg = "mixkvq_k2.3_vpastguess"
    if need(pg, "mixkvq_k2.3"):
        d = _paired(dn(pg), dn("mixkvq_k2.3"))
        out.append(("R6", d[2] < 0, [
            f"{pg} - mixkvq_k2.3 = {_fmt(d)}: CI upper < 0 -> {'yes' if d[2] < 0 else 'no'}"]))
    if need(pg, "uniform_int3"):
        d = _paired(dn(pg), dn("uniform_int3"))
        bv, b3 = by[pg].bytes, by["uniform_int3"].bytes
        idx = bv.index.intersection(b3.index)
        fewer = bool((bv.loc[idx] < b3.loc[idx]).all())
        a = d[2] < 0.01
        out.append(("R7", bool(a and fewer), [
            f"{pg} - uniform_int3 = {_fmt(d)}: CI upper < +0.01 -> {'yes' if a else 'no'}",
            f"bytes {by[pg].bytes_frac.mean():.4f} vs {by['uniform_int3'].bytes_frac.mean():.4f} of bf16 (mean); "
            f"fewer bytes on every pause -> {'yes' if fewer else 'no'}"]))
    if need(pg, "mixkvq_k2.3", "mixkvq_k2.3_voracle"):
        d = _paired(dn(pg), (dn("mixkvq_k2.3") + dn("mixkvq_k2.3_voracle")) / 2)
        gap = _paired(dn("mixkvq_k2.3"), dn("mixkvq_k2.3_voracle"))
        closed = _paired(dn("mixkvq_k2.3"), dn(pg))
        frac = closed[0] / gap[0] if gap[0] else float("nan")
        out.append(("R8", d[2] < 0, [
            f"{pg} - (mixkvq_k2.3 + voracle) / 2 = {_fmt(d)}: CI upper < 0 -> {'yes' if d[2] < 0 else 'no'}",
            f"(not tested) gap keys only - best case = {_fmt(gap)}; closed by the guesser = {_fmt(closed)} "
            f"({frac:.0%} of the mean gap)"]))
    return out


def row_set(by: dict) -> str:
    return ("guess" if "mixkvq_k2.3_vpastguess" in by else "split" if "mixkvq_k2.3_vtool" in by else "study")


def rule_texts(by: dict):
    """(rules, how) for a job's row set: R1-R4 (study), R5 (split), R6-R8 (guess)."""
    return {"study": (RULES_TEXT, RULES_HOW), "split": (R5_TEXT, R5_HOW), "guess": (R6_TEXT, R6_HOW)}[row_set(by)]


def quality_table(by: dict, noise_sd: float) -> list:
    rows = [r for r in ORDER if r in by]
    lines = ["| row | mean dNLL | median dNLL | mean KL | top-1 | bytes / bf16 | key bits | value bits |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        g = by[r]
        lines.append(f"| {r} | {g.delta_nll.mean():+.4f} | {g.delta_nll.median():+.4f} | {g.kl.mean():.4f} | "
                     f"{g.top1_agree.mean():.3f} | {g.bytes_frac.mean():.4f} | {g.key_bits.mean():.3f} | "
                     f"{g.value_bits.mean():.3f} |")
    lines += ["", f"Paired differences (mean [95% CI] over pauses; wins / losses = pauses better / worse by more than "
                  f"2 x s.d.(noise_ctrl) = {2 * noise_sd:.4f}):", "",
              "| row | dNLL vs uniform_int2 | KL vs uniform_int2 | dNLL vs uniform_int3 | KL vs uniform_int3 | "
              "wins/losses vs int2 | wins/losses vs int3 |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r in ("uniform_bf16", "noise_ctrl"):
            continue
        cells = []
        for ref in ("uniform_int2", "uniform_int3"):
            cells += [_fmt(_paired(by[r].delta_nll, by[ref].delta_nll)), _fmt(_paired(by[r].kl, by[ref].kl))]
        wl = []
        for ref in ("uniform_int2", "uniform_int3"):
            t = _paired(by[r].delta_nll, by[ref].delta_nll)
            wl.append("n/a" if t is None else f"{int((t[3] < -2 * noise_sd).sum())} / {int((t[3] > 2 * noise_sd).sum())}")
        lines.append(f"| {r} | " + " | ".join(cells[:2] + cells[2:4]) + f" | {wl[0]} | {wl[1]} |")
    return lines


def timing_table(by: dict, all_pauses: np.ndarray) -> list:
    has_guess = any("guess_ms" in g and (g.guess_ms.fillna(0) > 0).any() for g in by.values())
    steps = [x for x in STEPS if x != "guess_ms" or has_guess]
    fit_steps = (["guess_ms"] if has_guess else []) + ["alloc_ms", "quant_ms", "offload_ms", "pause_work_ms"]
    lines = ["Per step, median / p90 / max over pauses (ms):", "",
             "| row | " + " | ".join(s[:-3] for s in steps) + " |", "|---|" + "---|" * len(steps)]
    for r in [x for x in ORDER if x in by]:
        g = by[r]
        cells = []
        for s in steps:
            v = g[s].dropna() if s in g else pd.Series(dtype=float)
            cells.append("n/a" if v.empty or (v == 0).all() and s in ("past_attn_ms", "guess_ms") else
                         f"{v.median():.0f} / {v.quantile(.9):.0f} / {v.max():.0f}")
        lines.append(f"| {r} | " + " | ".join(cells) + " |")
    lines += ["", "Fits inside the pause (pauses whose step time <= their own recorded pause, of the pauses with a "
                  "timing; share of all recorded pauses at least as long, averaged over this row's pause times), and "
                  "the extra time before the first reply token when it does not fit:", "",
              "| row | " + " | ".join(f"{x[:-3]} fits" for x in fit_steps) + " | pause_work vs all 719 | "
              "extra ms: mean / median / p90 / max |", "|---|" + "---|" * (len(fit_steps) + 2)]
    ap = np.sort(all_pauses[~np.isnan(all_pauses)])
    for r in [x for x in ORDER if x in by and x not in ("noise_ctrl",) + AFTER_TOOL]:
        g = by[r]
        pause_ms = g.pause_s * 1000
        cells = []
        for s in fit_steps:
            if s not in g or (s == "guess_ms" and not (g[s].fillna(0) > 0).any()):
                cells.append("n/a")
                continue
            ok = g[s].notna() & pause_ms.notna()
            cells.append("n/a" if not ok.any() else f"{int((g[s][ok] <= pause_ms[ok]).sum())}/{int(ok.sum())}")
        w = g.pause_work_ms.dropna() / 1000
        share = "n/a" if w.empty or not len(ap) else \
            f"{np.mean([1 - np.searchsorted(ap, t, side='left') / len(ap) for t in w]):.0%}"
        ex = (g.pause_work_ms - pause_ms).clip(lower=0).dropna()
        extra = "n/a" if ex.empty else f"{ex.mean():.0f} / {ex.median():.0f} / {ex.quantile(.9):.0f} / {ex.max():.0f}"
        lines.append(f"| {r} | " + " | ".join(cells) + f" | {share} | {extra} |")
    after = [x for x in AFTER_TOOL if x in by]
    if after:
        lines += ["", "Rows compressed after the tool returns (no work inside the pause; all of it delays the first "
                      "reply token), median / p90 / max over pauses (ms):", "",
                  "| row | attention collection | allocation | quantization | extra time before the first reply token |",
                  "|---|---|---|---|---|"]
        for r in after:
            g = by[r]
            att = g.after_tool_ms - g.alloc_ms - g.quant_ms
            f = lambda v: "n/a" if v.dropna().empty else f"{v.median():.0f} / {v.quantile(.9):.0f} / {v.max():.0f}"
            lines.append(f"| {r} | {f(att) if r == 'mixkvq_k2.3_vtool' else 'none'} | {f(g.alloc_ms)} | "
                         f"{f(g.quant_ms)} | {f(g.after_tool_ms)} |")
    return lines


def summarize(d: Path) -> str:
    m, s, by = load(d)
    noise = by["noise_ctrl"].delta_nll if "noise_ctrl" in by else pd.Series(dtype=float)
    noise_sd = float(noise.std(ddof=1)) if len(noise) > 1 else float("nan")
    src = s.target_source.iloc[0] if "target_source" in s else "real"
    run_id = (d / "run_id.txt").read_text().strip() if (d / "run_id.txt").exists() else ""
    allp = pd.read_csv(d / "pauses_all.csv").pause_s.to_numpy() if (d / "pauses_all.csv").exists() else np.array([])
    lines = [f"# MixKVQ study: {d.name}", "",
             f"Model {s.model.iloc[0]}, {src} targets, {len(s)} pauses" + (f", run id {run_id}" if run_id else "")
             + f"; peak memory {s.peak_gib.max():.1f} GiB; {s.seconds.sum() / 60:.0f} min of pause processing.", "",
             "## Pre-registered decision rules (verbatim)", ""] + [f"- {t}" for t in rule_texts(by)[0]] + [""] + \
            [f"- {t}" for t in rule_texts(by)[1]] + ["", f"### Verdicts from this job ({src} targets"
                                              + ("" if src == "real" else "; for information only") + ")", ""]
    for rule, ok, det in rule_parts(by):
        if rule not in RULE_IDS[row_set(by)]:
            continue
        lines.append(f"- **{rule}: {'PASS' if ok else 'FAIL'}**")
        lines += [f"  - {x}" for x in det]
    bf = by.get("uniform_bf16")
    lines += ["", "## Quality", "",
              f"Controls: uniform_bf16 max |dNLL| {bf.delta_nll.abs().max():.2e} (must be 0); noise_ctrl mean "
              f"{noise.mean():+.4f}, s.d. {noise_sd:.4f} over pauses." if bf is not None else "", ""]
    if "kvm_match" in s:
        lines += [f"kvm.quant check: uniform maps through mixbits equal run_gate's uniform rows bit for bit on "
                  f"{int(s.kvm_match.astype(str).eq('True').sum())}/{len(s)} pauses (every layer).", ""]
    lines += quality_table(by, noise_sd)
    split, guessj = row_set(by) == "split", row_set(by) == "guess"
    if guessj:
        lines += ["", "## Bit agreement with the best case (voracle)", "",
                  "Share of middle tokens (every layer and KV head) with the same value bits as the best case, and the "
                  "mean |bit difference|, mean over pauses. Floor = 1-6 bits on both sides (the rows that are run); no "
                  "floor = 0-6 bits on both sides (Kush's table).", "",
                  "| value bits from | same bits, floor | bits off, floor | same bits, no floor | bits off, no floor |",
                  "|---|---|---|---|---|"]
        for src in ("vpast", "vguess", "vpastguess"):
            c = [f"agree_floor_{src}", f"bitsoff_floor_{src}", f"agree_nofloor_{src}", f"bitsoff_nofloor_{src}"]
            if all(x in s for x in c):
                lines.append(f"| {src} | {s[c[0]].mean():.1%} | {s[c[1]].mean():.2f} | {s[c[2]].mean():.1%} | "
                             f"{s[c[3]].mean():.2f} |")
    lines += ["", "## Timing (upper bounds)", ""] + [f"- {t}" for t in TIMING + (AFTER_TIMING if split else [])
                                                     + (GUESS_TIMING if guessj else [])] + \
             [""] + timing_table(by, allp)
    lines += ["", "## Recorded tool pauses", ""] + [f"- {t}" for t in PAUSES]
    if len(allp):
        lines.append(f"- All recorded: {pause_stats(allp)}.")
    lines.append(f"- This job's pauses: {pause_stats(s.pause_s.to_numpy())}.")
    lines += ["", "## Settings", ""] + [f"- {t}" for t in (SPLIT_SETTINGS if split else [])
                                         + (GUESS_SETTINGS if guessj else []) + SETTINGS] + [""]
    text = "\n".join(lines)
    (d / "summary.md").write_text(text)
    return text


def rules_report(dirs, out: Path) -> str:
    got, used, texts = {}, [], None
    for d in dirs:
        m, s, by = load(d)
        src = s.target_source.iloc[0] if "target_source" in s else "real"
        run_id = (d / "run_id.txt").read_text().strip() if (d / "run_id.txt").exists() else ""
        used.append(f"- {d.name}: {src} targets, {len(s)} pauses" + (f", run id {run_id}" if run_id else ""))
        texts = texts or rule_texts(by)
        for rule, ok, det in rule_parts(by):
            if rule in RULE_IDS[row_set(by)]:
                got.setdefault(rule, {})[src] = (ok, det, d.name)
    rules_t, how_t = texts
    lines = ["# MixKVQ study: pre-registered decision rules", "", "## Rules (verbatim)", ""] + \
            [f"- {t}" for t in rules_t] + ["", "## How they are tested", ""] + [f"- {t}" for t in how_t] + \
            ["", "## Jobs", ""] + used + ["", "## Verdicts", ""]
    ids = {id(RULES_TEXT): RULE_IDS["study"], id(R5_TEXT): RULE_IDS["split"], id(R6_TEXT): RULE_IDS["guess"]}
    for rule in ids[id(rules_t)]:
        g = got.get(rule, {})
        verdict = ("PASS" if g["real"][0] else "FAIL") if "real" in g else "PENDING (real-target job)"
        lines.append(f"- **{rule}: {verdict}**")
        for src, (ok, det, name) in g.items():
            lines.append(f"  - {name} ({src}): {'PASS' if ok else 'FAIL'}"
                         + ("" if src == "real" else " (for information; not part of the verdict)"))
            lines += [f"    - {x}" for x in det]
    text = "\n".join(lines) + "\n"
    out.write_text(text)
    return text + f"wrote {out}"


def write_rules(out: Path, split: bool = False, guess: bool = False) -> str:
    """RULES.md before any run: the rules verbatim, how they are tested, settings, and where the pauses come from."""
    from experiments.gate.run_mixbits import recorded_pauses
    from experiments.gate import data
    rec = recorded_pauses(data.INSTANCES)
    gate = pd.read_csv(ROOT / "results" / "gate" / "samples.csv")
    gp = np.array([rec[(r.instance_id, int(r.turn))] for r in gate.itertuples()])
    rules_t, how_t = (R6_TEXT, R6_HOW) if guess else (R5_TEXT, R5_HOW) if split else (RULES_TEXT, RULES_HOW)
    lines = ["# MixKVQ study" + (" (guess job, R6-R8)" if guess else " (split job, R5)" if split else "")
             + ": rules fixed before the run", "",
             "Written by `python -m experiments.gate.summarize_mixbits --write-rules` before any GPU job; every "
             "summary.md repeats these rules verbatim with its verdicts.", "", "## Rules (verbatim)", ""] + \
            [f"- {t}" for t in rules_t] + ["", "## How they are tested", ""] + \
            [f"- {t}" for t in how_t] + \
            ["", "## Timing claims", ""] + [f"- {t}" for t in TIMING + (AFTER_TIMING if split else [])
                                            + (GUESS_TIMING if guess else [])] + \
            ["", "## Recorded tool pauses", ""] + \
            [f"- {t}" for t in PAUSES] + [f"- All recorded: {pause_stats(np.array(list(rec.values())))}.",
                                          f"- The gate's 31 pauses: {pause_stats(gp)}.", "",
                                          "## Settings", ""] + [f"- {t}" for t in (SPLIT_SETTINGS if split else [])
                                                                       + (GUESS_SETTINGS if guess else []) + SETTINGS] + [""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    return "\n".join(lines) + f"\nwrote {out}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=None)
    p.add_argument("--rules", nargs="+", default=None, metavar="DIR")
    p.add_argument("--rules-out", default=None)
    p.add_argument("--write-rules", nargs="?", const="study", choices=["study", "split", "guess"],
                   help="write RULES.md (study), RULES_R5.md (split) or RULES_R6.md (guess) before running")
    args = p.parse_args()
    if args.write_rules:
        name = {"study": "RULES.md", "split": "RULES_R5.md", "guess": "RULES_R6.md"}[args.write_rules]
        print(write_rules(OUT_ROOT / name, args.write_rules == "split", args.write_rules == "guess"))
    elif args.rules:
        dirs = [Path(x) for x in args.rules]
        print(rules_report(dirs, Path(args.rules_out) if args.rules_out else dirs[0].parent / "rules_mixkvq.md"))
    else:
        print(summarize(Path(args.dir or OUT_ROOT / "llama-3.1-8b-instruct-real")))


if __name__ == "__main__":
    main()
