"""Figure 7: realised failure rate per deployment under the adversarial stream (alpha = 0.10).
Reads results/7_shield_language_shift/summary.json and summary_posthoc_adversarial.json only.
Output: figures/fig7_shield_language.png and .pdf
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results", "7_shield_language_shift")
GUARANTEED, OTHER, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
METHODS = [("static", "Στατικό\nLTT", False), ("online_long_run", "Online\nμέσου όρου", False),
           ("shield_online", "Ασπίδα +\nonline", True), ("shield_static", "Ασπίδα +\nστατικό", True),
           ("always_fallback", "Πάντα\nεφεδρεία", True)]
ALPHA = 0.10


def panel(ax, prof, title):
    rng = np.random.default_rng(0)
    for i, (m, label, guaranteed) in enumerate(METHODS):
        r = np.array(prof[m]["per_seed_rate"])
        x = i + rng.uniform(-0.18, 0.18, len(r))
        ax.scatter(x, r, s=14, color=GUARANTEED if guaranteed else OTHER, alpha=0.45, linewidths=0)
        ax.plot([i - 0.26, i + 0.26], [np.median(r)] * 2, color=INK, lw=2)
        ax.text(i, 0.238, f"{int(round(prof[m]['share_le_alpha'] * len(r)))}/{len(r)}", ha="center", va="bottom",
                fontsize=10, color=INK)
    ax.axhline(ALPHA, color=INK2, lw=1.2, ls="--")
    ax.text(len(METHODS) - 0.5, ALPHA + 0.004, "α = 0,10", ha="right", va="bottom", fontsize=9, color=INK2)
    ax.set_xticks(range(len(METHODS)), [m[1] for m in METHODS], fontsize=9, color=INK)
    ax.set_ylim(0, 0.255)
    ax.set_title(title, fontsize=11, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def main():
    frozen = json.load(open(os.path.join(RES, "summary.json"), encoding="utf-8"))
    post = json.load(open(os.path.join(RES, "summary_posthoc_adversarial.json"), encoding="utf-8"))
    key = f"alpha_{ALPHA}"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    panel(axes[0], frozen["results"][key]["profiles"]["adversarial"],
          "Δυσμενής ροή (παγωμένη)· η εφεδρεία φτάνει 8,4% > p₀")
    panel(axes[1], post["results"][key]["profiles"]["adversarial"],
          "Δυσμενής ροή που σέβεται την F(p₀) (εκ των υστέρων)")
    axes[0].set_ylabel("Ποσοστό αποτυχίας ανά ανάπτυξη", color=INK, fontsize=10)
    handles = [plt.Line2D([], [], marker="o", ls="", color=GUARANTEED, label="εγγύηση αν ισχύει η F(p₀) (Θεώρημα D)"),
               plt.Line2D([], [], marker="o", ls="", color=OTHER, label="καμία εγγύηση ανά ανάπτυξη"),
               plt.Line2D([], [], color=INK, lw=2, label="διάμεσος")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ROOT, "figures", f"fig7_shield_language.{ext}"), dpi=200)
    print("saved figures/fig7_shield_language.png/.pdf")


if __name__ == "__main__":
    main()
