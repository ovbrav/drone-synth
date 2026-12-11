"""Draw docs/results.png from results/summary.json (real-only vs + synthetic, two data budgets)."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"


def main(summary="results/summary.json", out="docs/results.png"):
    rows = {r["model"]: r for r in json.loads(Path(summary).read_text())}
    pairs = [("1,000 real photos", "1,000 real", "1,000 real + 5,000 synthetic (kites + label fix)"),
             ("All 22,000 real\n(v2 + 10 epochs)", "v2 + 10 more epochs (control)",
              "v2 + 10 epochs with synthetic (kites + label fix)")]
    panels = [("fa_025", "False alarms on drone-free photos\n(lower is better)"),
              ("recall", "Real drones found (recall)\n(higher is better)")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=200)
    w = 0.36
    for ax, (key, title) in zip(axes, panels):
        for i, (label, real, syn) in enumerate(pairs):
            for j, (name, col) in enumerate(((real, BLUE), (syn, ORANGE))):
                v = rows[name][key] * 100
                x = i + (j - 0.5) * (w + 0.03)
                ax.bar(x, v, w, color=col, edgecolor="white", linewidth=1)
                ax.text(x, v + 1, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_xticks(range(len(pairs)), [p[0] for p in pairs], fontsize=9, color=INK)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_ylim(0, 100 if key == "recall" else 25)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)]
    fig.legend(handles, ["Real photos only", "+ 5,000 synthetic images"], loc="upper center", ncol=2,
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, facecolor="white")
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
