"""Final selection of novel-mechanism candidate features.

Apply hard filters and rank by a refined NFTS_v3 that:
  - penalises position-biased features (N-/C-terminal Met-start etc.)
  - penalises features whose IC is concentrated at the centre amino acid
  - rewards features with strong *flanking* context but mixed centre AA.
Output a small short-list of candidates suitable for steering experiments
and LLM hypothesis generation.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results")


def main():
    s = pd.read_parquet(OUT / "feature_summary.parquet")
    f1m = np.load(OUT / "feature_f1_matrix.npz", allow_pickle=True)
    topk_protein = f1m["topk_protein"]
    topk_pos = f1m["topk_pos"]
    topk_val = f1m["topk_val"]

    # Final scoring
    LOG2_20 = np.log2(20)
    annotation_gap = 1.0 - s["best_concept_f1"]
    # Reward strong flank IC but penalise single-AA-at-center features.
    # A "context-driven" feature has flank_ic dominant over center_ic.
    # Note: motif_ic_center is in [0, log2(20) ≈ 4.32]; motif_ic_flanks is in
    # [0, 6 × log2(20) ≈ 25.9].
    flank_dominance = s["motif_ic_flanks"] / 6.0 - 0.4 * s["motif_ic_center"] / LOG2_20
    flank_dominance = flank_dominance.clip(lower=0) / LOG2_20  # to ~[0,1]
    # Penalise terminal bias (signal peptides etc. — those are well known)
    terminal_pen = (1.0 - 0.8 * s["pos_bias_score"]).clip(lower=0)
    # Density penalty as before
    density_frac = s["density_frac"]
    log_density = np.log10(density_frac + 1e-7)
    density_pen = np.exp(-((log_density - (-2.0)) ** 2) / 2.0)
    # Diversity bonus: more unique proteins in top-K = signal is general
    diversity = s["n_unique_proteins_topK"] / 30.0

    s["nfts_v3"] = (annotation_gap * flank_dominance * terminal_pen
                    * density_pen * diversity)

    # Hard filters
    alive = s["density"] > 0
    not_too_dense = density_frac < 0.3
    has_motif = s["motif_ic_flanks"] > 4.0
    has_diversity = s["n_unique_proteins_topK"] >= 15
    novel = s["best_concept_f1"] < 0.25
    not_pure_terminal = s["pos_bias_score"] < 0.7
    keep = alive & not_too_dense & has_motif & has_diversity & novel & not_pure_terminal
    s.loc[~keep, "nfts_v3"] = 0.0

    print(f"Candidates after hard filters: {int(keep.sum())} / {len(s)}")
    print()

    # Sort and pick top 50
    top50 = s[keep].nlargest(50, "nfts_v3").copy()
    # Add motif logo summary for each
    print("Top 30 final candidates:")
    cols = ["feature", "best_concept", "best_concept_f1", "density_frac",
            "top_aa", "motif_ic_center", "motif_ic_flanks", "pos_bias_score",
            "n_unique_proteins_topK", "nfts_v3"]
    print(top50.head(30)[cols].to_string())
    top50.to_parquet(OUT / "top_candidates.parquet", index=False)
    s.to_parquet(OUT / "feature_summary.parquet", index=False)

    # Save top 50 with detail for inspection
    detail_records = []
    for _, row in top50.iterrows():
        f = int(row["feature"])
        prots = topk_protein[f].tolist()
        poses = topk_pos[f].tolist()
        vals = topk_val[f].tolist()
        records = [(int(p), int(q), float(v)) for p, q, v in zip(prots, poses, vals) if v > 0]
        detail_records.append({
            "feature": f,
            "best_concept": row["best_concept"],
            "best_concept_f1": float(row["best_concept_f1"]),
            "density_frac": float(row["density_frac"]),
            "motif_ic_center": float(row["motif_ic_center"]),
            "motif_ic_flanks": float(row["motif_ic_flanks"]),
            "pos_bias_score": float(row["pos_bias_score"]),
            "n_unique_proteins_topK": int(row["n_unique_proteins_topK"]),
            "nfts_v3": float(row["nfts_v3"]),
            "top_residues": records[:30],
        })
    with open(OUT / "top_candidates.json", "w") as f:
        json.dump(detail_records, f, indent=2)
    print()
    print(f"Saved {len(detail_records)} candidate details to results/top_candidates.json")


if __name__ == "__main__":
    main()
