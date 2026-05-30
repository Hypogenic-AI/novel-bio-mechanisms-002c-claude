"""Compute per-feature F1 vs each Swiss-Prot concept and rank features
both as 'concept-aligned' (high F1) and 'novel' (low F1, high coherence).

Outputs in results/:
  - feature_f1_matrix.npz : (F, n_concepts) matrix of max-F1 per feature per
    concept (across thresholds), plus the threshold-of-max-F1 chosen.
  - feature_summary.parquet : one row per feature with density, max
    activation, best concept, best F1, AA-composition coherence, and the
    "novelty triage score" (NFTS).
  - baseline_max_f1.json: distribution of max F1 across all baselines.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sae_utils import ANNOTATION_COLUMNS

OUT = Path("results")
EPS = 1e-9
AA20 = list("ACDEFGHIKLMNPQRSTVWY")
AA20_SET = set(AA20)


def per_feature_max_f1(F1_tp, F1_fp, F1_fn):
    """Compute max F1 per (feature, concept) across thresholds."""
    precision = F1_tp / np.maximum(F1_tp + F1_fp, 1)
    recall = F1_tp / np.maximum(F1_tp + F1_fn, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, EPS)
    max_f1 = f1.max(axis=-1)                     # (F, n_concepts)
    best_t = f1.argmax(axis=-1)                  # (F, n_concepts)
    return f1, max_f1, best_t


def aa_composition_entropy(top_residues, seqs):
    """Shannon entropy of AA distribution over a set of (protein, position) pairs.

    Returns (entropy in bits, fraction-of-most-common-AA, top-1 AA).
    """
    counts = {a: 0 for a in AA20}
    total = 0
    for pid, pos in top_residues:
        if pid < 0 or pos < 0:
            continue
        seq = seqs[pid]
        if pos >= len(seq):
            continue
        aa = seq[pos]
        if aa in AA20_SET:
            counts[aa] += 1
            total += 1
    if total == 0:
        return float("nan"), float("nan"), "?"
    probs = np.array([counts[a] / total for a in AA20])
    nz = probs[probs > 0]
    entropy = -float((nz * np.log2(nz)).sum())
    max_idx = int(probs.argmax())
    return entropy, float(probs.max()), AA20[max_idx]


def main():
    t0 = time.time()

    print("Loading feature stats ...", flush=True)
    stats = np.load(OUT / "sae_feature_stats.npz", allow_pickle=True)
    pp_max = stats["per_prot_feat_max"]                # (P, F)
    pp_arg = stats["per_prot_feat_argmax"]             # (P, F)
    density = stats["density"]                          # (F,)
    fmax = stats["max"]                                 # (F,)
    F1_tp = stats["F1_tp"]                              # (F, C, T)
    F1_fp = stats["F1_fp"]
    F1_fn = stats["F1_fn"]
    concept_names = stats["concept_names"].tolist()
    thresholds = stats["thresholds"].tolist()
    n_residues_total = int(stats["n_residues"])
    n_proteins = int(stats["n_proteins"])
    F = density.shape[0]

    print(f"  features={F}, concepts={len(concept_names)}, thresholds={thresholds}")
    print(f"  total residues seen: {n_residues_total}, proteins: {n_proteins}")

    print("Computing per-feature F1 ...", flush=True)
    f1_3d, max_f1, best_t = per_feature_max_f1(F1_tp, F1_fp, F1_fn)
    # Per feature: best concept and its F1
    best_concept_idx = max_f1.argmax(axis=-1)           # (F,)
    best_concept_f1 = max_f1[np.arange(F), best_concept_idx]
    best_thr_idx = best_t[np.arange(F), best_concept_idx]

    # Per-feature top-K residues using per-protein max + argmax
    print("Building per-feature top-K residue list ...", flush=True)
    K = 30
    topk_protein = np.zeros((F, K), dtype=np.int32)
    topk_pos = np.zeros((F, K), dtype=np.int32)
    topk_val = np.zeros((F, K), dtype=np.float32)
    # For each feature, take the K proteins with highest per_prot_feat_max
    # (so top-K is at most one residue per protein → diverse).
    # argsort descending; argpartition would be faster but argsort is fine for 10240.
    order = np.argsort(-pp_max, axis=0)                 # (P, F): order[r, f] = pid
    for k in range(K):
        topk_protein[:, k] = order[k, :]
    # Get vals/positions:
    feat_ids = np.arange(F)[None, :]                    # (1, F)
    rank_ids = order[:K, :]                             # (K, F)
    topk_val = pp_max[rank_ids, feat_ids].T             # (F, K)
    topk_pos = pp_arg[rank_ids, feat_ids].T             # (F, K)
    topk_protein = order[:K, :].T                       # (F, K)

    # Compute AA composition entropy over top-K activating residues per feature
    print("Reading sequences and computing coherence (AA entropy) ...", flush=True)
    seqs = pd.read_parquet(OUT / "protein_meta.parquet")["seq_truncated"].tolist()

    aa_entropy = np.zeros(F, dtype=np.float32)
    aa_top_aa = np.full(F, "?", dtype="<U1")
    aa_top_frac = np.zeros(F, dtype=np.float32)

    for f in range(F):
        residues = list(zip(topk_protein[f].tolist(), topk_pos[f].tolist()))
        ent, frac, top_aa = aa_composition_entropy(residues, seqs)
        aa_entropy[f] = ent if not np.isnan(ent) else np.log2(20)
        aa_top_aa[f] = top_aa
        aa_top_frac[f] = frac if not np.isnan(frac) else 0.05

    print("Computing novelty triage score (NFTS) ...", flush=True)
    # Normalize
    density_frac = density / max(n_residues_total, 1)
    # NFTS components:
    #  - annotation_gap = 1 - max_f1 (higher = more novel)
    #  - coherence = 1 - aa_entropy / log2(20)
    #  - density_penalty: features active everywhere are usually trivial,
    #    very rare features are often noise; sweet spot 1e-4..5e-2
    log_density = np.log10(density_frac + 1e-7)
    density_penalty = np.exp(-((log_density - (-2.0)) ** 2) / 2.0)  # peak at 1% density
    # Coherence
    coherence = 1.0 - aa_entropy / np.log2(20)
    # Top-AA dominance (fraction of single-AA matches): strong indicator of
    # "single amino acid" features which are trivially explained; we want
    # *patterned* features, so we don't reward this alone.
    annotation_gap = 1.0 - best_concept_f1

    nfts = annotation_gap * coherence * density_penalty
    nfts[best_concept_f1 < 0.05] *= 1.0  # no penalty
    # Hard filter: drop features with density 0 (never fire) or that fire on
    # > 50% of residues (likely degenerate). They get NFTS=0.
    bad = (density == 0) | (density_frac > 0.5)
    nfts[bad] = 0.0

    print("Computing baseline distributions ...", flush=True)
    # We use a heuristic per-protein argmax F1: for each (feature, threshold),
    # a protein is "positive" if its max activation passes the threshold,
    # and the predicted positive residue is its argmax. We then compare
    # the predicted residue's concept label.
    # NOTE: This is identical to a per-protein top-1 evaluation. We apply the
    # *same* heuristic to the SAE for an apples-to-apples comparison.

    from sae_utils import parse_residue_positions
    raw_df = pd.read_csv("datasets/swissprot/subset_5k_proteins.tsv", sep="\t").iloc[:n_proteins].reset_index(drop=True)
    max_L = max(len(s) for s in seqs)
    # Concept lookup matrix (P, n_concepts, max_L) bool
    concept_lookup = np.zeros((n_proteins, len(concept_names), max_L), dtype=bool)
    pos_per_concept = np.zeros(len(concept_names), dtype=np.int64)
    for i in range(n_proteins):
        L = len(seqs[i])
        for ci, c in enumerate(concept_names):
            m = parse_residue_positions(raw_df.iloc[i].get(c, ""), L)
            concept_lookup[i, ci, :L] = m
            pos_per_concept[ci] += int(m.sum())

    thr_fracs = [0.0, 0.15, 0.5, 0.6, 0.8]

    def baseline_max_f1(pp_max_b, pp_arg_b):
        """Vectorized per-feature max F1 using the per-protein-argmax heuristic."""
        Pn, Fn = pp_max_b.shape
        # Per-feature global max:
        g_max = pp_max_b.max(axis=0)                      # (Fn,)
        # concept_label_at_arg[p, f, c] = concept_lookup[p, c, arg[p,f]]
        # Gather along the max_L axis.
        p_idx = np.arange(Pn)[:, None, None]              # (P,1,1)
        f_idx = np.arange(Fn)[None, :, None]              # (1,F,1)
        c_idx = np.arange(len(concept_names))[None, None, :]  # (1,1,C)
        pos = pp_arg_b[:, :, None]                        # (P,F,1)
        # Use np.take_along_axis along last dim of concept_lookup
        # concept_lookup[p_idx, c_idx, pos_idx]  → use advanced indexing
        # We do it per-concept to avoid (P, F, C) construction.
        f1_best = np.zeros(Fn, dtype=np.float32)
        for t_frac in thr_fracs:
            if t_frac == 0.0:
                active = pp_max_b > 0
            else:
                active = pp_max_b >= (t_frac * g_max)[None, :]
            f1_t = np.zeros((Fn, len(concept_names)), dtype=np.float32)
            for ci in range(len(concept_names)):
                # concept_lookup_at_arg[p, f] = concept_lookup[p, ci, pp_arg_b[p, f]]
                lookup_at = np.take_along_axis(
                    concept_lookup[:, ci, :],          # (P, max_L)
                    pp_arg_b.astype(np.int64),         # (P, F)
                    axis=1,
                )                                       # (P, F) bool
                tp = ((active & lookup_at).sum(axis=0)).astype(np.int64)
                pred_pos = active.sum(axis=0).astype(np.int64)
                fp = pred_pos - tp
                fn = pos_per_concept[ci] - tp
                prec = tp / np.maximum(tp + fp, 1)
                rec = tp / np.maximum(tp + fn, 1)
                f1 = 2 * prec * rec / np.maximum(prec + rec, EPS)
                f1_t[:, ci] = f1
            f1_best = np.maximum(f1_best, f1_t.max(axis=1))
        return f1_best

    print("  raw neurons ...", flush=True)
    neuron_stats = np.load(OUT / "neuron_stats.npz")
    pn_max = neuron_stats["per_prot_max"].astype(np.float32)
    pn_arg = neuron_stats["per_prot_argmax"].astype(np.int32)
    N = pn_max.shape[1]
    neuron_max_f1 = baseline_max_f1(pn_max, pn_arg)

    print("  random features ...", flush=True)
    rand_stats = np.load(OUT / "random_stats.npz")
    pr_max = rand_stats["per_prot_max"].astype(np.float32)
    pr_arg = rand_stats["per_prot_argmax"].astype(np.int32)
    R = pr_max.shape[1]
    rand_max_f1 = baseline_max_f1(pr_max, pr_arg)

    print("  SAE (per-protein-argmax heuristic, for apples-to-apples) ...", flush=True)
    sae_argmax_f1 = baseline_max_f1(pp_max, pp_arg.astype(np.int32))

    print("Saving feature_summary parquet and aggregate ...")
    summary = pd.DataFrame({
        "feature": np.arange(F),
        "density": density,
        "density_frac": density_frac,
        "max_activation": fmax,
        "best_concept": [concept_names[i] for i in best_concept_idx],
        "best_concept_f1": best_concept_f1,
        "best_threshold": [thresholds[i] for i in best_thr_idx],
        "aa_entropy_bits": aa_entropy,
        "coherence": coherence,
        "top_aa": aa_top_aa,
        "top_aa_frac": aa_top_frac,
        "annotation_gap": annotation_gap,
        "density_penalty": density_penalty,
        "novelty_score": nfts,
    })
    summary.to_parquet(OUT / "feature_summary.parquet", index=False)

    # Save the F1 matrix and top-K per feature
    np.savez_compressed(
        OUT / "feature_f1_matrix.npz",
        max_f1=max_f1, best_t=best_t,
        topk_protein=topk_protein, topk_pos=topk_pos, topk_val=topk_val,
        concept_names=np.array(concept_names),
        thresholds=np.array(thresholds),
    )

    np.savez_compressed(
        OUT / "baseline_max_f1.npz",
        neuron_max_f1=neuron_max_f1, rand_max_f1=rand_max_f1,
        sae_argmax_max_f1=sae_argmax_f1,
        sae_max_f1=best_concept_f1,
    )

    # Quick summary stats for stdout / JSON
    feats_high_f1 = (best_concept_f1 > 0.5).sum()
    feats_medium = ((best_concept_f1 > 0.25) & (best_concept_f1 <= 0.5)).sum()
    feats_low = ((best_concept_f1 <= 0.25) & (density > 0)).sum()
    feats_dead = (density == 0).sum()
    stats_summary = {
        "n_features": int(F),
        "features_F1_above_0_5": int(feats_high_f1),
        "features_F1_0_25_to_0_5": int(feats_medium),
        "features_F1_below_0_25_alive": int(feats_low),
        "features_dead": int(feats_dead),
        "neuron_features_F1_above_0_5": int((neuron_max_f1 > 0.5).sum()),
        "random_features_F1_above_0_5": int((rand_max_f1 > 0.5).sum()),
        "sae_argmax_features_F1_above_0_5": int((sae_argmax_f1 > 0.5).sum()),
        "neuron_F1_mean": float(neuron_max_f1.mean()),
        "rand_F1_mean": float(rand_max_f1.mean()),
        "sae_argmax_F1_mean": float(sae_argmax_f1.mean()),
        "sae_F1_mean": float(best_concept_f1.mean()),
        "novelty_score_top10_p10": float(np.percentile(summary["novelty_score"], 90)),
        "novelty_score_max": float(summary["novelty_score"].max()),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(OUT / "f1_summary.json", "w") as f:
        json.dump(stats_summary, f, indent=2)
    print(json.dumps(stats_summary, indent=2))
    print("Done in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
