"""Draws the three result figures for the poster at their printed size.

    python make_figures.py <summary_1B.csv> <pauses_all.csv> <out_dir>

summary_1B.csv  7_phase4_bit_allocation_on_1B/5_final_mix_keys_and_values/results/summary.csv (1B model, 10 recordings)
pauses_all.csv  kv_manager/results/gate_mixkvq/llama-3.1-8b-instruct-real-guess/pauses_all.csv
The 8B numbers are typed in below from summary.md in that same folder.

Style follows the usual advice for poster graphs: direct labels and no legend box, no grid lines,
axis titles written horizontally, and nothing smaller than 24 pt at printed size."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

SUMMARY_1B, PAUSES, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)

W, H = 8.8, 6.0                      # inches on the poster
INK, INK2, AXIS = "#191919", "#555555", "#9a9a9a"
PLAIN, KEYS, GUESS = "#6f6f6f", "#257de0", "#f47230"
FS, FS_S = 27, 24                    # label and tick sizes in points (true size on the poster)

plt.rcParams.update({
    "font.family": "Calibri", "font.size": FS, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 1.5,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": FS_S, "ytick.labelsize": FS_S,
    "axes.spines.top": False, "axes.spines.right": False,
    "hatch.color": "#8d8d8d", "hatch.linewidth": 2.0,
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=300, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def y_title(fig, label):
    """Axis title written horizontally above the axis instead of rotated beside it."""
    fig.text(0.012, 0.975, label, ha="left", va="top", fontsize=FS_S, color=INK2)


# ---------------------------------------------------------------- figure 1: 1B model, 2-bit memory
rows = {r["method"]: r for r in csv.DictReader(open(SUMMARY_1B, encoding="utf-8"))}


def get(name):
    r = rows[name]
    return float(r["KL"]), float(r["KL_low"]), float(r["KL_high"])


bars = [
    ("Plain 2-bit", get("Plain 2-bit"), PLAIN, None, 0.0),
    ("Key bits", get("2-bit: smart keys only"), KEYS, None, 1.0),
    ("Key bits + guessed value bits", get("2-bit: smart keys + values by past + guesser, at least 1 bit"), GUESS, None, 2.0),
    ("Best case: the real reply is known", get("2-bit: smart keys + values by real next attention (best case)"), "white", "///", 3.0),
    ("Plain 3-bit, for comparison (36% more memory)", get("Plain 3-bit"), "#b9b9b9", None, 4.25),
]

fig, ax = plt.subplots(figsize=(W, H))
fig.subplots_adjust(left=0.03, right=0.97, top=0.995, bottom=0.2)
thick = 0.34
for label, (kl, lo, hi), color, hatch, pos in bars:
    y = -pos
    ax.barh(y, kl, height=thick, color=color, hatch=hatch,
            edgecolor="#8d8d8d" if hatch else "none", linewidth=1.5 if hatch else 0, zorder=3)
    ax.plot([lo, hi], [y, y], color=INK, linewidth=2.2, zorder=4, solid_capstyle="butt")
    ax.text(0, y + thick / 2 + 0.06, label, ha="left", va="bottom", fontsize=FS, color=INK)
    ax.text(hi + 0.0022, y, f"{kl:.3f}", ha="left", va="center", fontsize=FS, color=INK, fontweight="bold")
ax.plot([0, 0.123], [-3.56, -3.56], color=AXIS, linewidth=1.5, zorder=1)
ax.set_xlim(0, 0.123)
ax.set_ylim(-4.6, 0.72)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xticks([0, 0.02, 0.04, 0.06, 0.08, 0.10])
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:.2f}"))
ax.tick_params(length=6, width=1.5, color=AXIS, pad=6)
ax.set_xlabel("Damage (KL from the exact cache), lower is better", fontsize=FS_S, labelpad=8)
save(fig, "1_damage_1B_model.png")

# ---------------------------------------------------------------- figure 2: 8B model, damage against memory
plain8 = [(20.04, 0.0265, "Plain 2-bit"), (26.25, 0.0025, "Plain 3-bit"), (32.46, 0.0009, "Plain 4-bit")]
# value bits from past attention + guess, the same method as in figure 1 (guess alone: 0.0079)
ours8 = [(20.95, 0.0129, "Key bits", KEYS), (20.95, 0.0092, "+ guessed\nvalue bits", GUESS)]
best8 = (20.95, 0.0024, "Best case")

fig, ax = plt.subplots(figsize=(W, H))
fig.subplots_adjust(left=0.115, right=0.97, top=0.865, bottom=0.2)
y_title(fig, "Damage (KL), lower is better")
ax.plot([p[0] for p in plain8], [p[1] for p in plain8], color=PLAIN, linewidth=3.5, zorder=2)
ax.scatter([p[0] for p in plain8], [p[1] for p in plain8], s=420, color=PLAIN, edgecolor="white", linewidth=3, zorder=4)
ax.text(plain8[0][0] + 0.75, plain8[0][1] + 0.0002, plain8[0][2], ha="left", va="center", fontsize=FS, color=INK)
ax.text(plain8[1][0] - 0.35, plain8[1][1] + 0.0045, plain8[1][2], ha="left", va="center", fontsize=FS, color=INK)
ax.text(plain8[2][0] + 0.2, plain8[2][1] - 0.0036, plain8[2][2], ha="center", va="center", fontsize=FS, color=INK)
nudge = {"Key bits": 0.0017, "+ guessed\nvalue bits": -0.0004}
for x, y, label, color in ours8:
    ax.scatter([x], [y], s=380, color=color, edgecolor="white", linewidth=3, zorder=5)
    ax.text(x - 0.8, y + nudge.get(label, 0), label, ha="right", va="center", fontsize=FS_S + 1, color=INK,
            fontweight="bold", linespacing=0.92)
ax.scatter([best8[0]], [best8[1]], s=380, facecolor="white", edgecolor="#8d8d8d", hatch="////", linewidth=2.5, zorder=5)
ax.text(best8[0] - 0.8, best8[1] - 0.0009, best8[2], ha="right", va="center", fontsize=FS_S + 1, color=INK)
# the gap that matters: the best case has plain 3-bit quality with 20% less memory
YA = -0.0044
ax.annotate("", xy=(best8[0] + 0.1, YA), xytext=(plain8[1][0], YA),
            arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.7", color=INK2, linewidth=2.2))
ax.plot([plain8[1][0], plain8[1][0]], [YA, plain8[1][1] - 0.0018], color=INK2, linewidth=1.5)
ax.plot([best8[0], best8[0]], [YA, best8[1] - 0.002], color=INK2, linewidth=1.5)
ax.text((best8[0] + plain8[1][0]) / 2 + 0.6, YA - 0.0033, "same quality, 20% less memory", ha="center", va="center",
        fontsize=FS_S, color=INK2)
ax.set_xlim(15.2, 35.0)
ax.set_ylim(-0.0098, 0.0305)
ax.spines["left"].set_bounds(0, 0.03)
ax.set_xticks([20, 25, 30])
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax.set_yticks([0, 0.01, 0.02, 0.03])
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:.2f}"))
ax.tick_params(length=6, width=1.5, color=AXIS, pad=6)
ax.set_xlabel("Memory (share of the exact 16-bit cache)", fontsize=FS_S, labelpad=8)
save(fig, "2_damage_vs_memory_8B_model.png")

# ---------------------------------------------------------------- figure 3: how long tool calls last
pauses = sorted(float(r["pause_s"]) for r in csv.DictReader(open(PAUSES, encoding="utf-8")))
n = len(pauses)
total = sum(pauses)
GUESS_S = 6.293                                   # median time of one guess on the 8B, one A40
median = pauses[n // 2]
still = 100 * sum(p >= GUESS_S for p in pauses) / n
share_time = 100 * sum(p for p in pauses if p >= GUESS_S) / total
print(f"pauses {n}, median {median:.3f}s, >= guess {still:.1f}% of calls, {share_time:.1f}% of waiting time")

xs = [0.1] + pauses
ys = [100.0] + [100 * (n - i - 1) / n for i in range(n)]     # share still running just after each call ends
fig, ax = plt.subplots(figsize=(W, H))
fig.subplots_adjust(left=0.125, right=0.96, top=0.865, bottom=0.2)
y_title(fig, "Tool calls still running")
ax.axvspan(GUESS_S, 75, color=GUESS, alpha=0.12, linewidth=0, zorder=1)
ax.step(xs, ys, where="post", color=INK, linewidth=4, zorder=3)
ax.axvline(GUESS_S, color=GUESS, linewidth=4, zorder=2)
ax.scatter([median], [50], s=420, color=INK, edgecolor="white", linewidth=3, zorder=5)
ax.text(median * 1.28, 53, "half are over\nin 0.15 s", ha="left", va="bottom", fontsize=FS, color=INK, linespacing=1.0)
ax.text(GUESS_S * 0.86, 97, "the guess\nis ready\nat 6.3 s", ha="right", va="top", fontsize=FS, color=INK,
        fontweight="bold", linespacing=1.0)
ax.text(GUESS_S * 1.13, 60, f"{still:.0f}% of calls,\n{share_time:.0f}% of all\nwaiting time", ha="left", va="center",
        fontsize=FS_S, color=INK, linespacing=1.0)
ax.set_xscale("log")
ax.set_xlim(0.1, 75)
ax.set_ylim(0, 104)
ax.set_xticks([0.15, 1, 10, 60])
ax.set_xticklabels(["0.15 s", "1 s", "10 s", "60 s"])
ax.minorticks_off()
ax.set_yticks([0, 25, 50, 75, 100])
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax.tick_params(length=6, width=1.5, color=AXIS, pad=6)
ax.set_xlabel("Time since the tool call started", fontsize=FS_S, labelpad=8)
save(fig, "3_tool_call_time.png")
