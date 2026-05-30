"""Causal steering & ablation experiments.

For each candidate feature f:
  1. ABLATION: take 50 held-out proteins, run them through ESM-2-8M to get
     layer-4 activations h. Encode through SAE → features F. Subtract the
     contribution of feature f: h' = h - decoder[:, f] * F[:, f]. Run the
     remaining ESM-2 layers (5, 6) using h' as input. Compute the change
     in the LM-head logits ("masked-token predictions") between the
     ablated and original models.
  2. STEERING: for a held-out protein, clamp feature f to a fixed value
     (e.g. 2 * mean_top30_activation) at a single residue. Decode with
     the new feature and run remaining layers. Compare the predicted-AA
     distribution at neighbouring residues vs. the un-steered version.

Outputs:
  - results/steering_effects.parquet — per-feature ablation MLM-loss
    change, steering KL divergence, dominant AA shifts.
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
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sae_utils import ReLUSAE

OUT = Path("results")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
LAYER = 4

PATHS = json.load(open(OUT / "model_paths.json"))
ESM_PATH = PATHS["esm2_8m_path"]
SAE_PATH = PATHS["sae_layer4_normalized_path"]

N_TOP_CANDIDATES = 15        # do causal experiments on top 15 by NFTS_v3
N_PROBE_PROTEINS = 50        # proteins used per feature for ablation eval
STEER_MAGNITUDE = 3.0        # multiplier on the mean top-30 activation


def get_lm_head_from_esm_model(state_dict_path):
    """ESM-2 ships with a masked-language head; the EsmModel doesn't load it
    by default. We reload the full EsmForMaskedLM to get the LM head."""
    from transformers import EsmForMaskedLM
    model = EsmForMaskedLM.from_pretrained(state_dict_path)
    return model


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    t0 = time.time()

    print("Loading models (ESM-2-8M MLM head + SAE) ...", flush=True)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(ESM_PATH)
    mlm = get_lm_head_from_esm_model(ESM_PATH).to(DEVICE).eval()
    sae = ReLUSAE.from_pretrained(SAE_PATH, device=DEVICE)
    print("  Number of MLM layers:", mlm.esm.config.num_hidden_layers)

    print("Loading candidates and proteins ...", flush=True)
    cand = pd.read_parquet(OUT / "top_candidates.parquet").reset_index(drop=True)
    cand = cand.head(N_TOP_CANDIDATES).copy()
    # Augment with top-residue tuples from JSON (parquet would lose them).
    detail = {d["feature"]: d["top_residues"]
              for d in json.load(open(OUT / "top_candidates.json"))}
    cand["top_residues"] = cand["feature"].map(lambda f: detail.get(int(f), []))
    meta = pd.read_parquet(OUT / "protein_meta.parquet")
    seqs = meta["seq_truncated"].tolist()
    rng = np.random.default_rng(SEED)
    probe_pids = rng.choice(len(seqs), size=N_PROBE_PROTEINS, replace=False).tolist()
    probe_seqs = [seqs[i] for i in probe_pids]

    # We need a hook on layer 4 to (a) read the hidden state, (b) optionally
    # modify it before passing to subsequent layers.
    target_layer_idx = LAYER       # 1-indexed: layer 4 in InterPLM
    # In transformers EsmModel, layers are accessed as
    #   mlm.esm.encoder.layer[i] for i in 0..n_layers-1
    # `hidden_states[k]` from output corresponds to:
    #   k=0: embedding output
    #   k=L: after transformer layer L
    # So to modify the hidden state after layer 4, we hook on
    #   mlm.esm.encoder.layer[3]   (i.e. 0-indexed third)
    # ... taking the *output* of layer index 3 (the 4th layer).
    hook_layer = mlm.esm.encoder.layer[LAYER - 1]

    # Tokenize all probe proteins once
    toks = tokenizer(probe_seqs, return_tensors="pt", padding=True,
                     truncation=True, max_length=1024)
    toks = {k: v.to(DEVICE) for k, v in toks.items()}
    input_ids = toks["input_ids"]
    attention_mask = toks["attention_mask"]
    seq_lens = [len(s) for s in probe_seqs]

    results = []
    for ci, row in tqdm(list(cand.iterrows()), desc="features"):
        f_idx = int(row["feature"])
        # Decoder direction for this feature (its contribution to the residual).
        dec_dir = sae.decoder.weight[:, f_idx].clone()    # (320,)

        # ----------------------------------------------------------------
        # Capture the layer-4 hidden state BASELINE
        # ----------------------------------------------------------------
        captured = {}
        def capture_hook(module, inp, out):
            # `out` may be a Tensor or a tuple — handle both.
            h = out[0] if isinstance(out, tuple) else out
            captured["h"] = h.detach().clone()
            captured["is_tuple"] = isinstance(out, tuple)
            return out

        hk = hook_layer.register_forward_hook(capture_hook)
        with torch.no_grad():
            base_out = mlm(**toks, output_hidden_states=False, return_dict=True)
            base_logits = base_out.logits.detach()
        hk.remove()
        h_base = captured["h"]                            # (B, T, 320)
        layer_out_is_tuple = captured["is_tuple"]

        # ----------------------------------------------------------------
        # Compute the feature's encoded value at every (B, T) position
        # ----------------------------------------------------------------
        with torch.no_grad():
            B, T, D = h_base.shape
            feats_flat = sae.encode(h_base.reshape(B * T, D))
            f_acts = feats_flat[:, f_idx].reshape(B, T)   # (B, T)

        # ----------------------------------------------------------------
        # ABLATION: remove feature f's contribution from layer-4 hidden state
        # h' = h - f_acts.unsqueeze(-1) * dec_dir[None, None, :]
        # ----------------------------------------------------------------
        def ablate_hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            new_h = h - f_acts.unsqueeze(-1) * dec_dir.view(1, 1, -1)
            if isinstance(out, tuple):
                return (new_h,) + out[1:]
            return new_h

        hk = hook_layer.register_forward_hook(ablate_hook)
        with torch.no_grad():
            abl_out = mlm(**toks, output_hidden_states=False, return_dict=True)
            abl_logits = abl_out.logits.detach()
        hk.remove()

        # MLM loss change: cross-entropy of true tokens under each model.
        valid_mask = attention_mask.bool()
        # ESM pad tokens: skip tokens with attention_mask==0
        # Special tokens (CLS, EOS) are at positions [0] and [seq_len+1]; for
        # MLM-loss we evaluate at positions where target tokens are valid.
        # We compute average per-token NLL change for amino-acid positions.
        def nll(logits, ids, mask):
            log_probs = F.log_softmax(logits, dim=-1)
            nll_full = -log_probs.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
            return (nll_full * mask.float()).sum(-1) / mask.float().sum(-1).clamp(min=1)

        nll_base = nll(base_logits, input_ids, valid_mask)
        nll_abl = nll(abl_logits, input_ids, valid_mask)
        delta_nll = (nll_abl - nll_base).cpu().numpy()    # (B,)

        # KL between base and ablated next-token distributions (proxy for
        # how much the model's predictions changed).
        with torch.no_grad():
            p_base = F.softmax(base_logits, dim=-1)
            p_abl = F.softmax(abl_logits, dim=-1)
            kl = (p_base * (p_base.clamp_min(1e-9).log()
                            - p_abl.clamp_min(1e-9).log())).sum(-1)
        kl = (kl * valid_mask.float()).sum(-1) / valid_mask.float().sum(-1).clamp(min=1)
        kl = kl.cpu().numpy()

        # ----------------------------------------------------------------
        # STEERING: clamp feature f to 3× its mean top-30 activation
        # at a single residue per protein (the centre of the protein).
        # Then observe the AA distribution at offsets [-3, ..., +3].
        # ----------------------------------------------------------------
        top30_mean_act = float(np.mean([v for (_p, _q, v) in row["top_residues"][:30]
                                         if v > 0]))
        clamp_value = STEER_MAGNITUDE * max(top30_mean_act, 1.0)
        # Pick steering position: middle of each protein
        steer_positions = [max(1, L // 2 + 1) for L in seq_lens]   # 1-indexed (CLS=0)
        # Build steering hook
        def steer_hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            new_h = h.clone()
            for b, p in enumerate(steer_positions):
                if p < new_h.size(1):
                    new_h[b, p] = new_h[b, p] - f_acts[b, p] * dec_dir + clamp_value * dec_dir
            if isinstance(out, tuple):
                return (new_h,) + out[1:]
            return new_h

        hk = hook_layer.register_forward_hook(steer_hook)
        with torch.no_grad():
            steer_out = mlm(**toks, output_hidden_states=False, return_dict=True)
            steer_logits = steer_out.logits.detach()
        hk.remove()

        # Compute per-offset AA distribution shift (KL of pred dist).
        # We compare base_logits vs steer_logits at offsets {-3..+3} around the
        # steering position.
        offsets = list(range(-3, 4))
        per_offset_kl = []
        per_offset_top_aa_base = []
        per_offset_top_aa_steer = []
        for off in offsets:
            kls = []
            base_aas = []
            steer_aas = []
            for b, p in enumerate(steer_positions):
                q = p + off
                if 0 < q < base_logits.size(1) - 1 and q < seq_lens[b] + 1:
                    pb = F.softmax(base_logits[b, q], dim=-1)
                    ps = F.softmax(steer_logits[b, q], dim=-1)
                    kl_q = float((pb * (pb.clamp_min(1e-9).log()
                                        - ps.clamp_min(1e-9).log())).sum())
                    kls.append(kl_q)
                    base_aas.append(int(pb.argmax()))
                    steer_aas.append(int(ps.argmax()))
            per_offset_kl.append(float(np.mean(kls)) if kls else 0.0)
            per_offset_top_aa_base.append(base_aas)
            per_offset_top_aa_steer.append(steer_aas)

        # Steering "structuredness": is the steer pushing predictions toward
        # a specific AA, or is it random? Measure dominant AA at each offset.
        steered_top_aa_dist = []
        for off, aas in zip(offsets, per_offset_top_aa_steer):
            if aas:
                counts = np.bincount(aas, minlength=tokenizer.vocab_size)
                top_token = int(counts.argmax())
                top_frac = float(counts.max() / len(aas))
                steered_top_aa_dist.append((tokenizer.convert_ids_to_tokens(top_token), top_frac))
            else:
                steered_top_aa_dist.append((".", 0.0))

        # Summarise per feature
        results.append({
            "feature": f_idx,
            "best_concept": row["best_concept"],
            "best_concept_f1": float(row["best_concept_f1"]),
            "nfts_v3": float(row["nfts_v3"]),
            "delta_nll_mean": float(np.mean(delta_nll)),
            "delta_nll_std": float(np.std(delta_nll)),
            "kl_ablate_mean": float(np.mean(kl)),
            "steer_clamp_value": clamp_value,
            "steer_KL_offset_-3": per_offset_kl[0],
            "steer_KL_offset_-2": per_offset_kl[1],
            "steer_KL_offset_-1": per_offset_kl[2],
            "steer_KL_offset_0": per_offset_kl[3],
            "steer_KL_offset_+1": per_offset_kl[4],
            "steer_KL_offset_+2": per_offset_kl[5],
            "steer_KL_offset_+3": per_offset_kl[6],
            "steered_top_aa_-3": steered_top_aa_dist[0][0],
            "steered_top_aa_-3_frac": steered_top_aa_dist[0][1],
            "steered_top_aa_-2": steered_top_aa_dist[1][0],
            "steered_top_aa_-2_frac": steered_top_aa_dist[1][1],
            "steered_top_aa_-1": steered_top_aa_dist[2][0],
            "steered_top_aa_-1_frac": steered_top_aa_dist[2][1],
            "steered_top_aa_0":  steered_top_aa_dist[3][0],
            "steered_top_aa_0_frac": steered_top_aa_dist[3][1],
            "steered_top_aa_+1": steered_top_aa_dist[4][0],
            "steered_top_aa_+1_frac": steered_top_aa_dist[4][1],
            "steered_top_aa_+2": steered_top_aa_dist[5][0],
            "steered_top_aa_+2_frac": steered_top_aa_dist[5][1],
            "steered_top_aa_+3": steered_top_aa_dist[6][0],
            "steered_top_aa_+3_frac": steered_top_aa_dist[6][1],
        })

    res = pd.DataFrame(results)
    res.to_parquet(OUT / "steering_effects.parquet", index=False)
    cols_show = [c for c in res.columns if "frac" not in c and c not in [
        "best_concept_f1", "nfts_v3", "steer_clamp_value"]]
    print(res[cols_show].to_string())
    print("Done in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
