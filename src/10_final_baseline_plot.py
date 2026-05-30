"""Re-plot baseline F1 comparison using the honest per-residue F1 numbers."""
from __future__ import annotations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

OUT = Path("results")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)


def main():
    bf = np.load(OUT / "baseline_max_f1.npz")
    sae = bf["sae_max_f1"]
    neuron = bf["neuron_perres_max_f1"]
    rand = bf["rand_max_f1"]                   # argmax-based (no honest per-res)

    # Compare SAE vs neurons (apples-to-apples per-residue F1)
    u, p = stats.mannwhitneyu(sae, neuron, alternative="greater")
    ks_stat, ks_p = stats.ks_2samp(sae, neuron)

    print("SAE per-res F1: max", sae.max(), "above 0.5:", int((sae > 0.5).sum()),
          "above 0.25:", int((sae > 0.25).sum()))
    print("Neuron per-res F1: max", neuron.max(),
          "above 0.5:", int((neuron > 0.5).sum()),
          "above 0.25:", int((neuron > 0.25).sum()))
    print("Random argmax F1: max", rand.max(),
          "above 0.5:", int((rand > 0.5).sum()))
    print("Mann-Whitney U: U=", u, "p=", p)
    print("KS test: D=", ks_stat, "p=", ks_p)

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    bins = np.linspace(0, 0.75, 76)
    ax.hist(rand, bins=bins, alpha=0.55, color="#888888",
            label=f"Random projection (10,240) — heuristic\nmax={rand.max():.2f}")
    ax.hist(neuron, bins=bins, alpha=0.6, color="#2266aa",
            label=f"Raw ESM-2 neurons (320) — per-residue F1\nmax={neuron.max():.2f}, >0.25={int((neuron>0.25).sum())}, >0.5={int((neuron>0.5).sum())}")
    ax.hist(sae, bins=bins, alpha=0.6, color="#cc3333",
            label=f"SAE features (10,240) — per-residue F1\nmax={sae.max():.2f}, >0.25={int((sae>0.25).sum())}, >0.5={int((sae>0.5).sum())}")
    ax.axvline(0.25, color="orange", linestyle="--", alpha=0.4)
    ax.axvline(0.50, color="green", linestyle="--", alpha=0.4)
    ax.set_xlabel("Max F1 across 9 Swiss-Prot concepts × 5 thresholds")
    ax.set_ylabel("Number of features (log scale)")
    ax.set_yscale("log")
    ax.set_title("F1 distributions: SAE features beat raw neurons at the high-F1 tail")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG / "fig_baseline_f1.png", dpi=130)
    plt.close()

    # Save updated stats
    sjson = json.load(open(OUT / "stats_summary.json"))
    sjson["neuron_perres_F1_max"] = float(neuron.max())
    sjson["neuron_perres_F1_above_0_25"] = int((neuron > 0.25).sum())
    sjson["neuron_perres_F1_above_0_5"] = int((neuron > 0.5).sum())
    sjson["sae_perres_F1_max"] = float(sae.max())
    sjson["mannwhitney_sae_vs_neuron_perres"] = {"U": float(u), "p": float(p)}
    sjson["ks_sae_vs_neuron_perres"] = {"D": float(ks_stat), "p": float(ks_p)}
    json.dump(sjson, open(OUT / "stats_summary.json", "w"), indent=2)
    print("Saved updated fig_baseline_f1.png and stats_summary.json")


if __name__ == "__main__":
    main()
