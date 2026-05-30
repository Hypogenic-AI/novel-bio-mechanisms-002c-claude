"""Compute per-residue F1 for raw ESM-2 neurons honestly (matched to SAE
per-residue F1) so the baseline comparison in the report is apples-to-apples.

Strategy:
  - For each protein, re-run ESM-2-8M up through layer 4.
  - For each neuron at each threshold, count residues active and concept TP.

The 320 neurons × 4000 proteins × ~256 residues = ~328M operations per
threshold; doable in a few minutes on GPU.
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sae_utils import ANNOTATION_COLUMNS, parse_residue_positions

OUT = Path("results")
DEVICE = "cuda"
LAYER = 4
N_PROTEINS = 4000
MAX_LEN = 1022
BATCH_SIZE = 32
SEED = 42
F1_THRESHOLDS = [0.0, 0.15, 0.5, 0.6, 0.8]

PATHS = json.load(open(OUT / "model_paths.json"))
ESM_PATH = PATHS["esm2_8m_path"]


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    t0 = time.time()

    print("Loading data ...", flush=True)
    df = pd.read_csv("datasets/swissprot/subset_5k_proteins.tsv", sep="\t").iloc[:N_PROTEINS].reset_index(drop=True)
    df["seq_truncated"] = df["Sequence"].str.slice(0, MAX_LEN)
    n_prot = len(df)

    # Concept lookup
    concept_lookup = []   # list per protein of (L, n_concepts) bool
    for _, row in df.iterrows():
        L = len(row["seq_truncated"])
        m = np.zeros((L, len(ANNOTATION_COLUMNS)), dtype=bool)
        for ci, c in enumerate(ANNOTATION_COLUMNS):
            m[:, ci] = parse_residue_positions(row.get(c, ""), L)
        concept_lookup.append(m)
    pos_per_concept = np.array([sum(m[:, ci].sum() for m in concept_lookup)
                                 for ci in range(len(ANNOTATION_COLUMNS))],
                                dtype=np.int64)

    print("Loading ESM-2-8M ...", flush=True)
    from transformers import AutoTokenizer, EsmModel
    tokenizer = AutoTokenizer.from_pretrained(ESM_PATH)
    esm = EsmModel.from_pretrained(ESM_PATH, add_pooling_layer=False).to(DEVICE).eval()
    n_neurons = esm.config.hidden_size

    # First pass: compute global neuron max (absolute value).
    print("Pass 1: computing global per-neuron max ...", flush=True)
    neuron_global_max = torch.zeros(n_neurons, device=DEVICE)
    cached_hidden = []  # store layer-4 hidden states per protein for pass 2
    for batch_start in range(0, n_prot, BATCH_SIZE):
        seqs = df.iloc[batch_start:batch_start + BATCH_SIZE]["seq_truncated"].tolist()
        toks = tokenizer(seqs, return_tensors="pt", padding=True,
                         truncation=True, max_length=MAX_LEN + 2)
        toks = {k: v.to(DEVICE) for k, v in toks.items()}
        with torch.no_grad():
            out = esm(**toks, output_hidden_states=True)
            h = out.hidden_states[LAYER]                  # (B, T, 320)
            for bi, seq in enumerate(seqs):
                L = len(seq)
                hs = h[bi, 1:1 + L].abs().contiguous()
                m = hs.max(dim=0).values
                neuron_global_max = torch.max(neuron_global_max, m)
                cached_hidden.append(h[bi, 1:1 + L].cpu().abs().to(torch.float16))
    neuron_global_max = neuron_global_max.cpu().numpy()
    print(f"  pass 1 done in {time.time()-t0:.1f}s")

    print("Pass 2: accumulating TP / FP per (neuron, threshold, concept) ...", flush=True)
    n_concepts = len(ANNOTATION_COLUMNS)
    n_thresh = len(F1_THRESHOLDS)
    tp = np.zeros((n_neurons, n_concepts, n_thresh), dtype=np.int64)
    fp = np.zeros((n_neurons, n_concepts, n_thresh), dtype=np.int64)

    for pid, h_abs in enumerate(cached_hidden):
        h_np = h_abs.numpy().astype(np.float32)         # (L, 320)
        L = h_np.shape[0]
        cm = concept_lookup[pid]                          # (L, n_concepts) bool
        for ti, t_frac in enumerate(F1_THRESHOLDS):
            thr = t_frac * neuron_global_max
            active = h_np > thr[None, :] if t_frac > 0 else h_np > 0  # (L, N)
            # tp_lc[n, c] = sum over residues of (active[r, n] * cm[r, c])
            # = active.T @ cm  → (N, n_concepts)
            tp_lc = active.T.astype(np.int64) @ cm.astype(np.int64)
            fp_lc = active.sum(axis=0)[:, None].astype(np.int64) - tp_lc
            tp[:, :, ti] += tp_lc
            fp[:, :, ti] += fp_lc

    fn = pos_per_concept.reshape(1, -1, 1) - tp
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(tp + fn, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    neuron_perres_max_f1 = f1.max(axis=-1).max(axis=-1)  # (N,)
    print("  Neuron per-res F1: max", neuron_perres_max_f1.max(),
          "p99", np.percentile(neuron_perres_max_f1, 99),
          "mean", neuron_perres_max_f1.mean(),
          "above 0.25:", int((neuron_perres_max_f1 > 0.25).sum()),
          "above 0.5:", int((neuron_perres_max_f1 > 0.5).sum()))

    # Save and merge into baseline_max_f1.npz
    bf = dict(np.load(OUT / "baseline_max_f1.npz"))
    bf["neuron_perres_max_f1"] = neuron_perres_max_f1
    np.savez_compressed(OUT / "baseline_max_f1.npz", **bf)
    print("Saved neuron_perres_max_f1; done in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
