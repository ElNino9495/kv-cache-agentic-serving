"""Summary and pre-registered rules (R1-R4) for the MixKVQ study (run_mixbits.py).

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
ORDER = ["uniform_bf16", "noise_ctrl", "uniform_int2", "uniform_int3", "uniform_int4", "mixkvq_k2.3", "mixkvq_k2.7",
         "erronly_k2.3", "erronly_k2.7", "kushdp_k2.3", "kushdp_k2.7", "mixkvq_k2.3_vpast", "mixkvq_k2.3_voracle"]
STEPS = ["past_attn_ms", "alloc_ms", "quant_ms", "offload_ms", "pause_work_ms", "reload_ms"]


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
    return out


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
    lines = ["Per step, median / p90 / max over pauses (ms):", "",
             "| row | " + " | ".join(s[:-3] for s in STEPS) + " |", "|---|" + "---|" * len(STEPS)]
    for r in [x for x in ORDER if x in by]:
        g = by[r]
        cells = []
        for s in STEPS:
            v = g[s].dropna()
            cells.append("n/a" if v.empty or (v == 0).all() and s == "past_attn_ms" else
                         f"{v.median():.0f} / {v.quantile(.9):.0f} / {v.max():.0f}")
        lines.append(f"| {r} | " + " | ".join(cells) + " |")
    lines += ["", "Fits inside the pause (pauses whose step time <= their own recorded pause, of the pauses with a "
                  "timing; share of all recorded pauses at least as long, averaged over this row's pause times), and "
                  "the extra time before the first reply token when it does not fit:", "",
              "| row | alloc fits | quant fits | offload fits | pause_work fits | pause_work vs all 719 | extra ms: "
              "mean / median / p90 / max |", "|---|---|---|---|---|---|---|"]
    ap = np.sort(all_pauses[~np.isnan(all_pauses)])
    for r in [x for x in ORDER if x in by and x not in ("noise_ctrl",)]:
        g = by[r]
        pause_ms = g.pause_s * 1000
        cells = []
        for s in ("alloc_ms", "quant_ms", "offload_ms", "pause_work_ms"):
            ok = g[s].notna() & pause_ms.notna()
            cells.append("n/a" if not ok.any() else f"{int((g[s][ok] <= pause_ms[ok]).sum())}/{int(ok.sum())}")
        w = g.pause_work_ms.dropna() / 1000
        share = "n/a" if w.empty or not len(ap) else \
            f"{np.mean([1 - np.searchsorted(ap, t, side='left') / len(ap) for t in w]):.0%}"
        ex = (g.pause_work_ms - pause_ms).clip(lower=0).dropna()
        extra = "n/a" if ex.empty else f"{ex.mean():.0f} / {ex.median():.0f} / {ex.quantile(.9):.0f} / {ex.max():.0f}"
        lines.append(f"| {r} | " + " | ".join(cells) + f" | {share} | {extra} |")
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
             "## Pre-registered decision rules (verbatim)", ""] + [f"- {t}" for t in RULES_TEXT] + [""] + \
            [f"- {t}" for t in RULES_HOW] + ["", f"### Verdicts from this job ({src} targets"
                                              + ("" if src == "real" else "; for information only") + ")", ""]
    for rule, ok, det in rule_parts(by):
        lines.append(f"- **{rule}: {'PASS' if ok else 'FAIL'}**")
        lines += [f"  - {x}" for x in det]
    bf = by.get("uniform_bf16")
    lines += ["", "## Quality", "",
              f"Controls: uniform_bf16 max |dNLL| {bf.delta_nll.abs().max():.2e} (must be 0); noise_ctrl mean "
              f"{noise.mean():+.4f}, s.d. {noise_sd:.4f} over pauses." if bf is not None else "", ""]
    lines += quality_table(by, noise_sd)
    lines += ["", "## Timing (upper bounds)", ""] + [f"- {t}" for t in TIMING] + [""] + timing_table(by, allp)
    lines += ["", "## Recorded tool pauses", ""] + [f"- {t}" for t in PAUSES]
    if len(allp):
        lines.append(f"- All recorded: {pause_stats(allp)}.")
    lines.append(f"- This job's pauses: {pause_stats(s.pause_s.to_numpy())}.")
    lines += ["", "## Settings", ""] + [f"- {t}" for t in SETTINGS] + [""]
    text = "\n".join(lines)
    (d / "summary.md").write_text(text)
    return text


def rules_report(dirs, out: Path) -> str:
    got, used = {}, []
    for d in dirs:
        m, s, by = load(d)
        src = s.target_source.iloc[0] if "target_source" in s else "real"
        run_id = (d / "run_id.txt").read_text().strip() if (d / "run_id.txt").exists() else ""
        used.append(f"- {d.name}: {src} targets, {len(s)} pauses" + (f", run id {run_id}" if run_id else ""))
        for rule, ok, det in rule_parts(by):
            got.setdefault(rule, {})[src] = (ok, det, d.name)
    lines = ["# MixKVQ study: pre-registered decision rules", "", "## Rules (verbatim)", ""] + \
            [f"- {t}" for t in RULES_TEXT] + ["", "## How they are tested", ""] + [f"- {t}" for t in RULES_HOW] + \
            ["", "## Jobs", ""] + used + ["", "## Verdicts", ""]
    for rule in ("R1", "R2", "R3", "R4"):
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


def write_rules(out: Path) -> str:
    """RULES.md before any run: the rules verbatim, how they are tested, settings, and where the pauses come from."""
    from experiments.gate.run_mixbits import recorded_pauses
    from experiments.gate import data
    rec = recorded_pauses(data.INSTANCES)
    gate = pd.read_csv(ROOT / "results" / "gate" / "samples.csv")
    gp = np.array([rec[(r.instance_id, int(r.turn))] for r in gate.itertuples()])
    lines = ["# MixKVQ study: rules fixed before the run", "",
             "Written by `python -m experiments.gate.summarize_mixbits --write-rules` before any GPU job; every "
             "summary.md repeats these rules verbatim with its verdicts.", "", "## Rules (verbatim)", ""] + \
            [f"- {t}" for t in RULES_TEXT] + ["", "## How they are tested", ""] + [f"- {t}" for t in RULES_HOW] + \
            ["", "## Timing claims", ""] + [f"- {t}" for t in TIMING] + ["", "## Recorded tool pauses", ""] + \
            [f"- {t}" for t in PAUSES] + [f"- All recorded: {pause_stats(np.array(list(rec.values())))}.",
                                          f"- The gate's 31 pauses: {pause_stats(gp)}.", "",
                                          "## Settings", ""] + [f"- {t}" for t in SETTINGS] + [""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    return "\n".join(lines) + f"\nwrote {out}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=None)
    p.add_argument("--rules", nargs="+", default=None, metavar="DIR")
    p.add_argument("--rules-out", default=None)
    p.add_argument("--write-rules", action="store_true")
    args = p.parse_args()
    if args.write_rules:
        print(write_rules(OUT_ROOT / "RULES.md"))
    elif args.rules:
        dirs = [Path(x) for x in args.rules]
        print(rules_report(dirs, Path(args.rules_out) if args.rules_out else dirs[0].parent / "rules_mixkvq.md"))
    else:
        print(summarize(Path(args.dir or OUT_ROOT / "llama-3.1-8b-instruct-real")))


if __name__ == "__main__":
    main()
