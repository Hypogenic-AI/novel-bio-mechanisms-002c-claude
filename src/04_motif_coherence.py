"""Compute multi-position motif information content (IC) for each feature.

For each feature, we extract a 7-residue window [pos-3, pos+3] around each of
the top-30 activating residues. We build a position-specific scoring matrix
(7, 20) of amino-acid frequencies and compute IC per position
(log2(20) - H_p). A feature that fires on a *motif* (e.g. CXXCXXC zinc-finger
spacing) will have IC concentrated at several positions; a feature that
fires on "any methionine" will have IC only at the center.

We also compute:
  - position_bias_score: how strongly the top-K residues cluster near
    sequence termini (signal-peptide features will be strongly biased).
  - structural_proxy_score: variance of activation values across the top-K
    (a "knife-edge" feature has low variance, whereas a "long tail" feature
    has high variance).
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = Path("results")
AA20 = list("ACDEFGHIKLMNPQRSTVWY")
AA20_IDX = {a: i for i, a in enumerate(AA20)}
LOG2_20 = np.log2(20)
WIN = 3                                 # half-window, total 2*WIN+1 = 7


def compute_motif_pssm(top_residues, seqs):
    """Return a (2*WIN+1, 20) frequency matrix + total info content."""
    counts = np.zeros((2 * WIN + 1, 20), dtype=np.float32)
    n = 0
    for pid, pos in top_residues:
        if pid < 0 or pos < 0:
            continue
        seq = seqs[pid]
        L = len(seq)
        for offset in range(-WIN, WIN + 1):
            p = pos + offset
            if 0 <= p < L:
                aa = seq[p]
                if aa in AA20_IDX:
                    counts[offset + WIN, AA20_IDX[aa]] += 1
        n += 1
    if n == 0:
        return counts, 0.0, np.zeros(2 * WIN + 1, dtype=np.float32)
    # Normalise per row
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums = np.maximum(row_sums, 1)
    probs = counts / row_sums                            # (W, 20)
    nz = np.where(probs > 0, probs, 1.0)
    ent = -(probs * np.log2(nz)).sum(axis=1)             # (W,) bits
    ic = LOG2_20 - ent                                   # (W,) per-position IC
    total_ic = float(ic.sum())
    return probs, total_ic, ic


def main():
    t0 = time.time()
    print("Loading feature stats ...", flush=True)
    f1m = np.load(OUT / "feature_f1_matrix.npz", allow_pickle=True)
    topk_protein = f1m["topk_protein"]                   # (F, K)
    topk_pos = f1m["topk_pos"]                           # (F, K)
    topk_val = f1m["topk_val"]                           # (F, K)
    F, K = topk_protein.shape

    print("Loading sequences ...", flush=True)
    seqs = pd.read_parquet(OUT / "protein_meta.parquet")["seq_truncated"].tolist()

    summary = pd.read_parquet(OUT / "feature_summary.parquet")

    # Compute motif IC per feature.
    print("Computing per-feature motif IC ...", flush=True)
    motif_ic = np.zeros(F, dtype=np.float32)
    motif_ic_center = np.zeros(F, dtype=np.float32)
    motif_ic_flanks = np.zeros(F, dtype=np.float32)
    pos_bias_score = np.zeros(F, dtype=np.float32)
    val_concentration = np.zeros(F, dtype=np.float32)
    n_unique_proteins = np.zeros(F, dtype=np.int32)
    n_terminal_top = np.zeros(F, dtype=np.int32)

    for f in range(F):
        residues = list(zip(topk_protein[f].tolist(), topk_pos[f].tolist()))
        residues = [(p, q) for (p, q) in residues if topk_val[f, residues.index((p, q))] > 0]
        if len(residues) == 0:
            continue
        # Motif IC
        probs, total_ic, ic_per_pos = compute_motif_pssm(residues, seqs)
        motif_ic[f] = total_ic
        motif_ic_center[f] = ic_per_pos[WIN]
        motif_ic_flanks[f] = ic_per_pos.sum() - ic_per_pos[WIN]

        # Position bias: how many top-K positions are within 25 residues of
        # either terminus?
        n_term = 0
        for pid, pos in residues:
            L = len(seqs[pid])
            if pos < 25 or (L - pos) < 25:
                n_term += 1
        n_terminal_top[f] = n_term
        pos_bias_score[f] = n_term / max(len(residues), 1)

        # Number of unique proteins in top-K
        n_unique_proteins[f] = len(set(p for p, _ in residues))

        # Value concentration: ratio of mean to max of top-K activations.
        # A "knife-edge" feature has mean / max ≈ 1; a "long tail" feature
        # has mean / max << 1.
        vals = topk_val[f]
        if vals.max() > 0:
            val_concentration[f] = float(vals.mean() / vals.max())

    print("Computing refined Novel-Feature Triage Score (NFTS_v2) ...", flush=True)
    # NFTS_v2 = annotation_gap × motif_flank_ic_norm × density_penalty
    # Why: motif_flank_ic > 0 means the feature responds to a *context*
    # beyond the single central residue. A pure AA-identity feature has
    # IC concentrated at the center.
    motif_flank_ic_norm = motif_ic_flanks / (2 * WIN * LOG2_20)   # in [0,1]
    motif_total_ic_norm = motif_ic / ((2 * WIN + 1) * LOG2_20)

    density_frac = summary["density_frac"].to_numpy()
    log_density = np.log10(density_frac + 1e-7)
    density_penalty = np.exp(-((log_density - (-2.0)) ** 2) / 2.0)
    annotation_gap = (1.0 - summary["best_concept_f1"].to_numpy())

    nfts_v2 = annotation_gap * motif_flank_ic_norm * density_penalty
    # Dead features
    nfts_v2[summary["density"].to_numpy() == 0] = 0.0
    # Very dense features → 0
    nfts_v2[density_frac > 0.5] = 0.0

    summary["motif_ic_total"] = motif_ic
    summary["motif_ic_center"] = motif_ic_center
    summary["motif_ic_flanks"] = motif_ic_flanks
    summary["motif_flank_ic_norm"] = motif_flank_ic_norm
    summary["motif_total_ic_norm"] = motif_total_ic_norm
    summary["pos_bias_score"] = pos_bias_score
    summary["val_concentration"] = val_concentration
    summary["n_unique_proteins_topK"] = n_unique_proteins
    summary["n_terminal_topK"] = n_terminal_top
    summary["nfts_v2"] = nfts_v2
    summary.to_parquet(OUT / "feature_summary.parquet", index=False)

    # Print quick stats
    print("Top 30 features by NFTS_v2:")
    cols = ["feature", "best_concept", "best_concept_f1", "density_frac",
            "top_aa", "motif_ic_center", "motif_ic_flanks",
            "pos_bias_score", "nfts_v2"]
    print(summary.nlargest(30, "nfts_v2")[cols].to_string())
    print()
    print("Distribution of motif_ic_flanks (alive features):")
    alive = summary[summary["density"] > 0]
    print(alive["motif_ic_flanks"].describe())
    print()
    print("Features with motif_ic_flanks > 3 bits & F1 < 0.25 (novel-mechanism candidates):")
    cand = alive[(alive["motif_ic_flanks"] > 3.0) & (alive["best_concept_f1"] < 0.25)]
    print(f"  count: {len(cand)}")
    print()
    print("Done in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
