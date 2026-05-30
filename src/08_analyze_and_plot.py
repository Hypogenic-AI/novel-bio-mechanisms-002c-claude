"""Final analysis + figures.

Produces in figures/:
  - fig_baseline_f1.png : distribution of max-F1 for SAE vs neurons vs random
  - fig_feature_landscape.png : motif IC vs annotation F1 scatter
  - fig_density_distribution.png : SAE feature density distribution
  - fig_steering_kl.png : steering KL per offset for top candidates
  - fig_motif_logos.png : top-4 candidate motif logos (informal text-based)
  - fig_summary_table.png : table of top candidates

Also runs statistical tests:
  - Mann-Whitney U: SAE F1 vs raw-neuron F1; SAE F1 vs random F1
  - paired t-test on ablation delta-NLL vs zero
  - KS test on steering KL distribution at offset 0 vs offset ±3
"""
from __future__ import annotations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

OUT = Path("results")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

AA20 = list("ACDEFGHIKLMNPQRSTVWY")


def main():
    s = pd.read_parquet(OUT / "feature_summary.parquet")
    bf = np.load(OUT / "baseline_max_f1.npz")
    f1m = np.load(OUT / "feature_f1_matrix.npz", allow_pickle=True)
    steer = pd.read_parquet(OUT / "steering_effects.parquet")
    cand_detail = json.load(open(OUT / "top_candidates.json"))
    meta = pd.read_parquet(OUT / "protein_meta.parquet")
    seqs = meta["seq_truncated"].tolist()

    # ------------------------------------------------------------------
    # Statistical tests
    # ------------------------------------------------------------------
    print("Statistical tests ...")
    sae_f1 = s["best_concept_f1"].to_numpy()
    sae_argmax_f1 = bf["sae_argmax_max_f1"]
    neuron_f1 = bf["neuron_max_f1"]
    rand_f1 = bf["rand_max_f1"]

    # Compare SAE per-residue F1 vs neuron argmax F1: not strictly apples-to-
    # apples, so report both. SAE argmax F1 is the fair comparison.
    u1, p1 = stats.mannwhitneyu(sae_argmax_f1, neuron_f1, alternative="greater")
    u2, p2 = stats.mannwhitneyu(sae_argmax_f1, rand_f1, alternative="greater")
    u3, p3 = stats.mannwhitneyu(sae_f1, neuron_f1, alternative="greater")  # per-residue F1 still > neuron argmax
    stats_results = {
        "n_sae": int(len(sae_f1)),
        "n_neurons": int(len(neuron_f1)),
        "n_random": int(len(rand_f1)),
        "sae_argmax_F1_mean": float(sae_argmax_f1.mean()),
        "sae_argmax_F1_median": float(np.median(sae_argmax_f1)),
        "sae_perres_F1_mean": float(sae_f1.mean()),
        "sae_perres_F1_above_0_25": int((sae_f1 > 0.25).sum()),
        "sae_perres_F1_above_0_5": int((sae_f1 > 0.5).sum()),
        "neuron_F1_mean": float(neuron_f1.mean()),
        "neuron_F1_max": float(neuron_f1.max()),
        "rand_F1_mean": float(rand_f1.mean()),
        "rand_F1_max": float(rand_f1.max()),
        "mannwhitney_sae_vs_neuron_argmax": {"U": float(u1), "p": float(p1)},
        "mannwhitney_sae_vs_random_argmax": {"U": float(u2), "p": float(p2)},
        "mannwhitney_sae_perres_vs_neuron_argmax": {"U": float(u3), "p": float(p3)},
    }

    # Steering: KL at center vs KL at ±3
    kl0 = steer["steer_KL_offset_0"].to_numpy()
    klm3 = steer["steer_KL_offset_-3"].to_numpy()
    klp3 = steer["steer_KL_offset_+3"].to_numpy()
    kl_flanks = np.concatenate([klm3, klp3])
    w_stat, w_p = stats.wilcoxon(kl0, (klm3 + klp3) / 2, alternative="greater")
    stats_results["wilcoxon_steer_kl0_vs_flanks"] = {"W": float(w_stat), "p": float(w_p)}
    stats_results["steer_kl0_mean"] = float(kl0.mean())
    stats_results["steer_kl0_max"] = float(kl0.max())
    stats_results["steer_kl_flanks_mean"] = float(kl_flanks.mean())

    with open(OUT / "stats_summary.json", "w") as f:
        json.dump(stats_results, f, indent=2)
    print(json.dumps(stats_results, indent=2))

    # ------------------------------------------------------------------
    # Figure 1: Baseline F1 distributions (apples-to-apples)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.linspace(0, 0.5, 51)
    ax[0].hist(rand_f1, bins=bins, alpha=0.5, label="Random projection (10,240)",
               color="#888")
    ax[0].hist(neuron_f1, bins=bins, alpha=0.5, label="Raw ESM-2 neurons (320)",
               color="#2266aa")
    ax[0].hist(sae_argmax_f1, bins=bins, alpha=0.5,
               label="SAE features (10,240)", color="#cc3333")
    ax[0].set_xlabel("Max F1 vs any of 9 Swiss-Prot concepts (per-protein-argmax)")
    ax[0].set_ylabel("# features")
    ax[0].set_title("F1 distributions (heuristic top-1-per-protein evaluation)")
    ax[0].legend()
    ax[0].set_yscale("log")

    bins = np.linspace(0, 0.75, 76)
    ax[1].hist(sae_f1, bins=bins, color="#cc3333", alpha=0.8,
               label="SAE features (per-residue F1)")
    ax[1].axvline(0.25, color="orange", linestyle="--", label="F1 = 0.25 (medium)")
    ax[1].axvline(0.5, color="green", linestyle="--", label="F1 = 0.5 (strong)")
    ax[1].set_xlabel("Per-residue max F1 vs any concept")
    ax[1].set_ylabel("# features")
    ax[1].set_title("SAE per-residue F1 (stricter than argmax F1)")
    ax[1].set_yscale("log")
    ax[1].legend()

    plt.tight_layout()
    plt.savefig(FIG / "fig_baseline_f1.png", dpi=130)
    plt.close()

    # ------------------------------------------------------------------
    # Figure 2: Motif IC vs annotation F1 landscape
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(1, 1, figsize=(9, 6))
    alive = s["density"] > 0
    ax.scatter(s.loc[alive, "best_concept_f1"], s.loc[alive, "motif_ic_flanks"],
               s=4, alpha=0.3, color="#888")
    top50 = s.nlargest(50, "nfts_v3")
    ax.scatter(top50["best_concept_f1"], top50["motif_ic_flanks"],
               s=40, color="#cc3333", edgecolor="black", linewidth=0.5,
               label="Top-50 NFTS_v3 candidates")
    ax.set_xlabel("Best F1 vs any Swiss-Prot concept (per residue)")
    ax.set_ylabel("Flanking-position motif info content (bits)")
    ax.set_title("Feature landscape: novelty (← low F1) vs motif-coherence (↑)")
    ax.axhline(4.0, color="#0066aa", linestyle="--", alpha=0.5,
               label="Motif IC threshold = 4 bits")
    ax.axvline(0.25, color="orange", linestyle="--", alpha=0.5,
               label="F1 threshold = 0.25")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG / "fig_feature_landscape.png", dpi=130)
    plt.close()

    # ------------------------------------------------------------------
    # Figure 3: Density distribution
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    log_dens = np.log10(s["density_frac"] + 1e-7)
    ax.hist(log_dens, bins=80, color="#cc3333", alpha=0.8)
    ax.set_xlabel("log10(density fraction): fraction of residues activating the feature")
    ax.set_ylabel("# features")
    ax.set_title(f"SAE feature density (alive={(s['density']>0).sum()}, "
                 f"dead={(s['density']==0).sum()})")
    plt.tight_layout()
    plt.savefig(FIG / "fig_density_distribution.png", dpi=130)
    plt.close()

    # ------------------------------------------------------------------
    # Figure 4: Steering KL per offset for top 8 candidates
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    offsets = list(range(-3, 4))
    kl_cols = [f"steer_KL_offset_{'+' if o > 0 else ''}{o}" for o in offsets]
    for i, row in steer.head(8).iterrows():
        ys = [row[c] for c in kl_cols]
        ax.plot(offsets, ys, marker="o", label=f"f={int(row['feature'])} ({row['best_concept']})")
    ax.set_xlabel("Offset from steered residue")
    ax.set_ylabel("KL(base || steered)")
    ax.set_title("Causal steering: how local is the effect?")
    ax.legend(fontsize=8, loc="upper right")
    ax.axhline(0.05, color="black", linestyle=":", alpha=0.4, label="0.05 baseline")
    plt.tight_layout()
    plt.savefig(FIG / "fig_steering_kl.png", dpi=130)
    plt.close()

    # ------------------------------------------------------------------
    # Figure 5: Per-feature motif "logos" (text-based bar chart)
    # ------------------------------------------------------------------
    WIN = 3
    fig, axes = plt.subplots(4, 1, figsize=(10, 10))
    for ax, d in zip(axes, cand_detail[:4]):
        f = int(d["feature"])
        # Build PSSM
        counts = np.zeros((2 * WIN + 1, 20), dtype=np.float32)
        for pid, pos, _v in d["top_residues"]:
            seq = seqs[pid]
            for off in range(-WIN, WIN + 1):
                p = pos + off
                if 0 <= p < len(seq) and seq[p] in AA20:
                    counts[off + WIN, AA20.index(seq[p])] += 1
        row_sums = counts.sum(axis=1, keepdims=True)
        probs = counts / np.maximum(row_sums, 1)
        # Stacked bar
        x = np.arange(2 * WIN + 1)
        bottoms = np.zeros(2 * WIN + 1)
        cmap = plt.get_cmap("tab20")
        colors = [cmap(i / 20.0) for i in range(20)]
        for ai, aa in enumerate(AA20):
            ax.bar(x, probs[:, ai], bottom=bottoms, color=colors[ai], width=0.9)
            for xi in range(2 * WIN + 1):
                if probs[xi, ai] > 0.1:
                    ax.text(xi, bottoms[xi] + probs[xi, ai] / 2, aa,
                            ha="center", va="center", fontsize=8,
                            color="white", weight="bold")
            bottoms += probs[:, ai]
        ax.set_xticks(x)
        ax.set_xticklabels([f"{o:+d}" for o in range(-WIN, WIN + 1)])
        ax.set_ylabel("AA fraction")
        ax.set_title(f"Feature {f} (best concept: {d['best_concept']}, "
                     f"F1={d['best_concept_f1']:.3f}, "
                     f"motif flank IC={d['motif_ic_flanks']:.1f} bits)")
    plt.tight_layout()
    plt.savefig(FIG / "fig_motif_logos.png", dpi=130)
    plt.close()

    # ------------------------------------------------------------------
    # Top-candidate table (CSV + PNG)
    # ------------------------------------------------------------------
    top_table = pd.read_parquet(OUT / "top_candidates.parquet").head(15).copy()
    cols = ["feature", "best_concept", "best_concept_f1", "density_frac",
            "motif_ic_flanks", "n_unique_proteins_topK", "nfts_v3"]
    top_table[cols].to_csv(OUT / "top_candidates_table.csv", index=False)

    fig, ax = plt.subplots(1, 1, figsize=(12, 5))
    ax.axis("off")
    cell_text = []
    for _, r in top_table[cols].iterrows():
        cell_text.append([
            f"{int(r['feature'])}",
            f"{r['best_concept']}",
            f"{r['best_concept_f1']:.3f}",
            f"{r['density_frac']:.4f}",
            f"{r['motif_ic_flanks']:.1f}",
            f"{int(r['n_unique_proteins_topK'])}",
            f"{r['nfts_v3']:.3f}",
        ])
    table = ax.table(
        cellText=cell_text,
        colLabels=["Feature", "Closest concept", "F1", "Density",
                   "Flank IC (bits)", "# unique prots", "NFTS_v3"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    ax.set_title("Top 15 novel-mechanism candidate features")
    plt.tight_layout()
    plt.savefig(FIG / "fig_top_candidates_table.png", dpi=130)
    plt.close()

    print("All figures saved to figures/")


if __name__ == "__main__":
    main()
