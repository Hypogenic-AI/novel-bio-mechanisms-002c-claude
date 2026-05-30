"""Compute layer-4 ESM-2-8M activations, encode through the pretrained
InterPLM SAE, and accumulate per-feature statistics needed downstream.

Outputs in results/:
  - sae_feature_stats.npz: per-feature density/sum/max, F1 confusion counters
    against the 9 Swiss-Prot concept columns at 5 activation thresholds,
    per-protein max activation, per-protein argmax position.
  - neuron_stats.npz: raw layer-4 ESM-2 neurons, same statistics (baseline 1).
  - random_stats.npz: untrained random 320→10240 projection (baseline 2).
  - protein_meta.parquet: per-protein metadata for downstream lookup.
  - sparse_activations.npz: cached sparse (residue, feature, value) tuples
    per protein so we don't recompute embeddings for steering.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sae_utils import (
    ReLUSAE,
    ANNOTATION_COLUMNS,
    parse_residue_positions,
)

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

N_PROTEINS = 4000
MAX_LEN = 1022
BATCH_SIZE = 32
LAYER = 4
TOP_K = 30
F1_THRESHOLDS = [0.0, 0.15, 0.5, 0.6, 0.8]

PATHS = json.load(open("results/model_paths.json"))
ESM_PATH = PATHS["esm2_8m_path"]
SAE_PATH = PATHS["sae_layer4_normalized_path"]

OUT = Path("results")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    t0 = time.time()

    # ------------------------------------------------------------------
    print("[1/6] Loading Swiss-Prot subset ...", flush=True)
    df = pd.read_csv("datasets/swissprot/subset_5k_proteins.tsv", sep="\t")
    df = df.iloc[:N_PROTEINS].reset_index(drop=True)
    df["seq_truncated"] = df["Sequence"].str.slice(0, MAX_LEN)
    df["seq_len_used"] = df["seq_truncated"].str.len()
    print("   loaded", len(df), "proteins; mean length:", round(df["seq_len_used"].mean(), 1))

    print("[2/6] Parsing per-residue concept annotations ...", flush=True)
    concept_masks = {c: [] for c in ANNOTATION_COLUMNS}
    for _, row in df.iterrows():
        L = int(row["seq_len_used"])
        for c in ANNOTATION_COLUMNS:
            concept_masks[c].append(parse_residue_positions(row.get(c, ""), L))
    pos_per_concept = np.array(
        [int(sum(m.sum() for m in concept_masks[c])) for c in ANNOTATION_COLUMNS],
        dtype=np.int64,
    )
    print("   positives per concept:", dict(zip(ANNOTATION_COLUMNS, pos_per_concept.tolist())))

    print("[3/6] Loading ESM-2-8M and the InterPLM SAE ...", flush=True)
    from transformers import AutoTokenizer, EsmModel

    tokenizer = AutoTokenizer.from_pretrained(ESM_PATH)
    esm = EsmModel.from_pretrained(ESM_PATH, add_pooling_layer=False)
    esm.to(DEVICE).eval()
    sae = ReLUSAE.from_pretrained(SAE_PATH, device=DEVICE)
    print("   ESM-2-8M hidden_size:", esm.config.hidden_size,
          "| SAE dict_size:", sae.dict_size)

    F_DICT = sae.dict_size          # 10240
    F_NEURONS = esm.config.hidden_size  # 320
    n_concepts = len(ANNOTATION_COLUMNS)
    n_thresh = len(F1_THRESHOLDS)
    n_prot = len(df)

    # Untrained random SAE baseline (320 -> 10240).
    g = torch.Generator(device=DEVICE).manual_seed(SEED)
    rand_W = torch.randn(F_DICT, F_NEURONS, device=DEVICE, generator=g) * 0.05

    # Accumulators ------------------------------------------------------
    # Per-feature density/sum/max:
    sae_density = np.zeros(F_DICT, dtype=np.int64)
    sae_max_overall = np.zeros(F_DICT, dtype=np.float32)

    # Per-protein per-feature max activation and argmax position (uint16 OK).
    per_prot_feat_max = np.zeros((n_prot, F_DICT), dtype=np.float32)
    per_prot_feat_argmax = np.zeros((n_prot, F_DICT), dtype=np.int16)

    # Cached sparse activations for the F1 pass.
    cached_acts = []

    # Baselines per-protein max / argmax.
    per_prot_neuron_max = np.zeros((n_prot, F_NEURONS), dtype=np.float32)
    per_prot_neuron_argmax = np.zeros((n_prot, F_NEURONS), dtype=np.int16)
    per_prot_rand_max = np.zeros((n_prot, F_DICT), dtype=np.float32)
    per_prot_rand_argmax = np.zeros((n_prot, F_DICT), dtype=np.int16)

    # Track total residues processed for density normalization.
    total_residues = 0

    print("[4/6] Pass 1 — extract activations ...", flush=True)
    pbar = tqdm(range(0, n_prot, BATCH_SIZE))
    for batch_start in pbar:
        batch = df.iloc[batch_start:batch_start + BATCH_SIZE]
        seqs = batch["seq_truncated"].tolist()
        toks = tokenizer(seqs, return_tensors="pt", padding=True,
                         truncation=True, max_length=MAX_LEN + 2)
        toks = {k: v.to(DEVICE) for k, v in toks.items()}
        with torch.no_grad():
            out = esm(**toks, output_hidden_states=True)
            hidden = out.hidden_states[LAYER]
            for bi, seq in enumerate(seqs):
                pid = batch_start + bi
                L = len(seq)
                h = hidden[bi, 1:1 + L].contiguous()
                total_residues += L

                # ----- SAE encode -----
                feats = sae.encode(h)                       # (L, F_DICT)
                pf_max, pf_arg = feats.max(dim=0)
                per_prot_feat_max[pid] = pf_max.cpu().numpy()
                per_prot_feat_argmax[pid] = pf_arg.cpu().numpy().astype(np.int16)

                # Sparse activations
                nz = feats.nonzero(as_tuple=False)
                if nz.numel() > 0:
                    nz_vals = feats[nz[:, 0], nz[:, 1]]
                    cached_acts.append((
                        nz[:, 0].cpu().numpy().astype(np.int16),
                        nz[:, 1].cpu().numpy().astype(np.int32),
                        nz_vals.cpu().numpy().astype(np.float32),
                    ))
                else:
                    cached_acts.append((
                        np.zeros(0, dtype=np.int16),
                        np.zeros(0, dtype=np.int32),
                        np.zeros(0, dtype=np.float32),
                    ))

                # ----- Raw neuron baseline -----
                pn_max, pn_arg = h.abs().max(dim=0)
                per_prot_neuron_max[pid] = pn_max.cpu().numpy()
                per_prot_neuron_argmax[pid] = pn_arg.cpu().numpy().astype(np.int16)

                # ----- Random projection baseline -----
                rand_acts = torch.relu(h @ rand_W.T)
                pr_max, pr_arg = rand_acts.max(dim=0)
                per_prot_rand_max[pid] = pr_max.cpu().numpy()
                per_prot_rand_argmax[pid] = pr_arg.cpu().numpy().astype(np.int16)

        if batch_start % (BATCH_SIZE * 20) == 0:
            elapsed = time.time() - t0
            pbar.set_postfix(elapsed=f"{elapsed:.0f}s")

    # ------------------------------------------------------------------
    print("[5/6] Computing density / max / F1 ...", flush=True)
    # Per-feature overall max
    sae_max_overall = per_prot_feat_max.max(axis=0)
    # Density: count residues per feature with non-zero activation, divided
    # by total_residues. We'll compute it directly from cached sparse acts.
    for (res_idx, feat_idx, vals) in cached_acts:
        if feat_idx.size > 0:
            np.add.at(sae_density, feat_idx, 1)

    # F1 confusion matrices (per feature × concept × threshold).
    F1_tp = np.zeros((F_DICT, n_concepts, n_thresh), dtype=np.int32)
    F1_fp = np.zeros((F_DICT, n_concepts, n_thresh), dtype=np.int32)

    print("   building per-protein concept matrices ...")
    protein_concept_masks = []
    for i in range(len(df)):
        L = int(df.iloc[i]["seq_len_used"])
        mat = np.zeros((L, n_concepts), dtype=bool)
        for ci, c in enumerate(ANNOTATION_COLUMNS):
            mat[:, ci] = concept_masks[c][i]
        protein_concept_masks.append(mat)

    print("   accumulating TP/FP per threshold ...")
    for pid, (res_idx, feat_idx, vals) in enumerate(tqdm(cached_acts)):
        if feat_idx.size == 0:
            continue
        cm = protein_concept_masks[pid]                    # (L, n_concepts)
        f_max = sae_max_overall[feat_idx]                  # per-record feature max
        for t_idx, t_frac in enumerate(F1_THRESHOLDS):
            if t_frac == 0.0:
                positive_record = vals > 0
            else:
                positive_record = vals >= (f_max * t_frac)
            if not positive_record.any():
                continue
            pos_res = res_idx[positive_record]
            pos_feat = feat_idx[positive_record]
            for ci in range(n_concepts):
                conc = cm[pos_res, ci]
                if conc.any():
                    tp_feats = pos_feat[conc]
                    F1_tp[:, ci, t_idx] += np.bincount(tp_feats, minlength=F_DICT).astype(np.int32)
                if (~conc).any():
                    fp_feats = pos_feat[~conc]
                    F1_fp[:, ci, t_idx] += np.bincount(fp_feats, minlength=F_DICT).astype(np.int32)
    F1_fn = pos_per_concept.reshape(1, -1, 1) - F1_tp

    # ------------------------------------------------------------------
    print("[6/6] Saving ...", flush=True)
    np.savez_compressed(
        OUT / "sae_feature_stats.npz",
        density=sae_density,
        max=sae_max_overall,
        per_prot_feat_max=per_prot_feat_max,
        per_prot_feat_argmax=per_prot_feat_argmax,
        F1_tp=F1_tp, F1_fp=F1_fp, F1_fn=F1_fn,
        pos_per_concept=pos_per_concept,
        thresholds=np.array(F1_THRESHOLDS, dtype=np.float32),
        concept_names=np.array(ANNOTATION_COLUMNS),
        n_proteins=n_prot,
        n_residues=total_residues,
    )
    np.savez_compressed(
        OUT / "neuron_stats.npz",
        per_prot_max=per_prot_neuron_max,
        per_prot_argmax=per_prot_neuron_argmax,
    )
    np.savez_compressed(
        OUT / "random_stats.npz",
        per_prot_max=per_prot_rand_max,
        per_prot_argmax=per_prot_rand_argmax,
    )
    # Persist sparse activations (for F1 second-pass + steering exp.)
    # Concatenated arrays + a per-protein offset index.
    offsets = np.zeros(n_prot + 1, dtype=np.int64)
    res_all = []
    feat_all = []
    val_all = []
    for i, (r, f, v) in enumerate(cached_acts):
        offsets[i + 1] = offsets[i] + len(v)
        res_all.append(r)
        feat_all.append(f)
        val_all.append(v)
    res_all = np.concatenate(res_all) if res_all else np.zeros(0, dtype=np.int16)
    feat_all = np.concatenate(feat_all) if feat_all else np.zeros(0, dtype=np.int32)
    val_all = np.concatenate(val_all) if val_all else np.zeros(0, dtype=np.float32)
    np.savez_compressed(
        OUT / "sparse_activations.npz",
        offsets=offsets, res=res_all, feat=feat_all, val=val_all,
    )

    keep = df[["Entry", "seq_truncated", "seq_len_used", "Protein names"]].copy()
    keep.to_parquet(OUT / "protein_meta.parquet", index=False)

    with open(OUT / "extract_summary.json", "w") as fout:
        json.dump({
            "n_proteins": int(n_prot),
            "n_residues_total": int(total_residues),
            "sae_dict_size": int(F_DICT),
            "activation_dim": int(F_NEURONS),
            "elapsed_seconds": round(time.time() - t0, 1),
        }, fout, indent=2)
    print("Done in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
