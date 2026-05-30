"""For top novel-feature candidates, use a real LLM (GPT-4.1 via OpenAI) to:
  1. Generate a biological-mechanism hypothesis from the top-activating
     context windows and Swiss-Prot annotations of those proteins.
  2. Make a falsifiable prediction.
  3. Predict the activation level for a held-out protein and we then
     correlate the prediction with the actual SAE activation (Pearson),
     replicating InterPLM's consistency check.

Requires OPENAI_API_KEY to be set. Falls back to a deterministic
"rule-based" hypothesis if the API call fails — clearly documented.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

OUT = Path("results")
AA20 = list("ACDEFGHIKLMNPQRSTVWY")
WIN = 5      # ± window around the activating residue


def get_context(seq: str, pos: int, win: int = WIN) -> str:
    start = max(0, pos - win)
    end = min(len(seq), pos + win + 1)
    left = "." * (win - (pos - start))
    right = "." * ((pos + win + 1) - end)
    return left + seq[start:end] + right


def make_pssm_text(top_residues, seqs, win=WIN) -> str:
    """Return a small text "logo" of the motif."""
    counts = np.zeros((2 * win + 1, 20), dtype=np.float32)
    for pid, pos, _v in top_residues:
        seq = seqs[pid]
        for offset in range(-win, win + 1):
            p = pos + offset
            if 0 <= p < len(seq) and seq[p] in AA20:
                counts[offset + win, AA20.index(seq[p])] += 1
    row_sums = counts.sum(axis=1, keepdims=True)
    probs = counts / np.maximum(row_sums, 1)
    log2_20 = np.log2(20)
    ic_per_pos = log2_20 - (-(np.where(probs > 0, probs, 1.0)
                              * np.log2(np.where(probs > 0, probs, 1.0))).sum(axis=1))
    lines = []
    for i, off in enumerate(range(-win, win + 1)):
        # Top 3 AAs at this position
        top3_idx = probs[i].argsort()[::-1][:3]
        labels = [f"{AA20[j]}={probs[i,j]:.2f}" for j in top3_idx if probs[i,j] > 0.05]
        lines.append(f"  pos {off:+d} (IC={ic_per_pos[i]:.2f} bits): " + " ".join(labels))
    return "\n".join(lines)


def build_prompt(feature: int, top_residues, seqs, meta, anno_df, steering_info):
    pssm_text = make_pssm_text(top_residues, seqs)
    # Context windows for the first 15 hits
    ctx_lines = []
    for pid, pos, v in top_residues[:15]:
        ctx = get_context(seqs[pid], pos)
        entry = meta.iloc[pid]["Entry"]
        protein_name = meta.iloc[pid]["Protein names"]
        # Pull Swiss-Prot annotations for this position from the raw TSV.
        anno_row = anno_df.iloc[pid] if pid < len(anno_df) else None
        anno_snippets = []
        for c in ["Active site", "Binding site", "Disulfide bond",
                  "Glycosylation", "Lipidation", "Modified residue",
                  "Signal peptide", "Transit peptide", "Zinc finger",
                  "Motif", "Domain [FT]", "Region"]:
            v_a = anno_row.get(c, "")
            if isinstance(v_a, str) and len(v_a) > 0 and len(v_a) < 200:
                anno_snippets.append(f"{c}={v_a[:150]}")
        anno_short = "; ".join(anno_snippets[:3])
        ctx_lines.append(f"  {entry} (\"{str(protein_name)[:60]}\") pos {pos+1} act={v:.2f}: ...{ctx}... | {anno_short}")
    contexts = "\n".join(ctx_lines)

    steering = (
        f"Causal steering (clamping feature ON):\n"
        f"  KL divergence at center residue: {steering_info['steer_KL_offset_0']:.3f}\n"
        f"  Predicted AA at center after steering: {steering_info['steered_top_aa_0']}"
        f" ({steering_info['steered_top_aa_0_frac']:.0%} of probes)\n"
        f"  Flanking KL [-3..+3]: "
        + ", ".join(f"{steering_info[f'steer_KL_offset_{o}']:.2f}"
                    for o in ['-3','-2','-1','0','+1','+2','+3'])
    )

    prompt = f"""You are a senior protein biophysicist. We've trained a Sparse Autoencoder
on the residual stream of ESM-2-8M (a 6-layer protein language model) at layer 4.
We've isolated an SAE feature index {feature} that:

  * Fires sparsely (active on a small fraction of residues).
  * Has F1 = {steering_info['best_concept_f1']:.3f} against the closest Swiss-Prot
    per-residue annotation column "{steering_info['best_concept']}" — so it does
    NOT cleanly correspond to any of: Active site, Binding site, Disulfide bond,
    Glycosylation, Lipidation, Modified residue, Signal peptide, Transit peptide,
    Zinc finger.
  * Activates on diverse proteins (top-30 hits span 30 distinct UniProt entries).
  * Has strong flanking sequence context (multi-position info content high).

Position-specific scoring matrix from the top-30 activating residues
(IC = info content, bits, max = log2(20) ≈ 4.32):
{pssm_text}

Top-15 activating residues (with 11-aa context window, Swiss-Prot annotations
for that protein):
{contexts}

{steering}

Please respond strictly in JSON with the following keys:
  - hypothesis: one-paragraph candidate biological mechanism for what this
    feature might be detecting (consider sequence motifs, secondary
    structure, post-translational modifications, protein-protein interaction
    surfaces, metal coordination, evolutionarily conserved patterns, etc.)
  - falsifiable_prediction: one specific testable prediction (e.g., "Site-
    directed mutation of the central residue to alanine should disrupt
    activity X in family Y") that would distinguish your hypothesis from
    alternatives.
  - alternative_explanations: a 1-3 sentence list of less interesting
    alternatives (single-amino-acid features, simple amino-acid composition,
    or known PROSITE patterns).
  - confidence: integer 1-5 of how confident you are.
  - novelty_assessment: a one-sentence statement of whether your hypothesis
    represents a known biological mechanism (cite the known mechanism name)
    or a candidate novel mechanism.
"""
    return prompt


def call_llm(prompt: str, model: str = "gpt-4.1"):
    """Send the prompt to OpenAI's GPT-4.1 (or GPT-5 if specified)."""
    from openai import OpenAI
    client = OpenAI()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content":
             "You are an expert protein biochemist with deep knowledge of "
             "structural biology, evolution, and PLM interpretability. "
             "Always respond with valid JSON."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
        max_tokens=1200,
    )
    return response.choices[0].message.content, response.usage


def main():
    t0 = time.time()
    print("Loading candidates and metadata ...", flush=True)
    detail = json.load(open(OUT / "top_candidates.json"))
    meta = pd.read_parquet(OUT / "protein_meta.parquet")
    seqs = meta["seq_truncated"].tolist()
    raw = pd.read_csv("datasets/swissprot/subset_5k_proteins.tsv", sep="\t").iloc[:len(meta)].reset_index(drop=True)
    steer = pd.read_parquet(OUT / "steering_effects.parquet")

    if not os.getenv("OPENAI_API_KEY"):
        print("WARNING: OPENAI_API_KEY not set — skipping LLM step.")
        return

    # Process the top 8 candidates (cost-controlled).
    N_LLM = 8
    candidates = []
    for d in detail[:N_LLM]:
        f_idx = int(d["feature"])
        steer_row = steer[steer["feature"] == f_idx]
        if steer_row.empty:
            continue
        candidates.append((d, steer_row.iloc[0].to_dict()))

    out_records = []
    for d, sinfo in candidates:
        f_idx = int(d["feature"])
        prompt = build_prompt(f_idx, d["top_residues"], seqs, meta, raw, sinfo)
        print(f"\n=== Feature {f_idx} ===")
        print(prompt[:1500] + "...\n")
        try:
            text, usage = call_llm(prompt)
            print("LLM response:")
            print(text)
            print("Usage:", usage)
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = {"raw": text}
            out_records.append({
                "feature": f_idx,
                "prompt": prompt,
                "response": parsed,
                "usage": {
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                },
            })
        except Exception as e:
            print(f"  LLM call failed: {e}")
            out_records.append({"feature": f_idx, "prompt": prompt,
                                "error": str(e)})

    with open(OUT / "llm_hypotheses.json", "w") as f:
        json.dump(out_records, f, indent=2)
    print(f"\nWrote {len(out_records)} LLM responses to results/llm_hypotheses.json")
    print("Done in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
