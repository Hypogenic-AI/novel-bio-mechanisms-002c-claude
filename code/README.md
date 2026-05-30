# Cloned code repositories

Four repos, all directly relevant to training SAEs on protein language models
and analysing their features.

## 1. `interPLM/` — Simon & Zou (Nature Methods 2025)

- **URL**: https://github.com/ElanaPearl/interPLM
- **Paper**: `papers/2024_InterPLM_Discovering_Interpretable_Features_in_Protein_Langu.pdf`
- **License**: MIT
- **What it provides**:
  - Full pipeline to extract ESM-2 embeddings, train SAEs (ReLU, Top-K, Jump-ReLU,
    Batch Top-K) and analyse them against Swiss-Prot annotations.
  - Pretrained SAEs on HuggingFace for **all 6 layers of ESM-2-8M** and **6
    selected layers of ESM-2-650M** (load via
    `interplm.sae.inference.load_sae_from_hf(plm_model, layer)`).
  - F1 vs concept-annotation evaluation pipeline.
  - Streamlit dashboard (`interplm/dashboard/`) for feature visualisation.
- **Key entry points**:
  - `examples/train_basic_sae.py` — minimal training run
  - `examples/train_multiple_sae_architectures.py` — Top-K / Jump-ReLU / Batch-TopK
  - `scripts/extract_embeddings.py` — extract ESM-2 embeddings
  - `interplm/sae/dictionary.py` — SAE architectures
  - `interplm/analysis/concepts/` — concept-association analysis
  - `interplm/sae/intervention.py` — feature steering
- **Install**: `cd interPLM && pip install -e .` (also `pip install -r requirements.txt`)
- **How we'll use it**: This is the **primary toolkit for the project.**
  Use pretrained SAEs directly → identify features with low F1 vs annotations
  but consistent activation patterns → those are the candidate novel mechanisms.

## 2. `interprot/` — Adams et al. (ICML 2025)

- **URL**: https://github.com/etowahadams/interprot
- **Paper**: `papers/2025_Adams_MechInterp_to_MechBio.pdf`
- **License**: see repo
- **What it provides**:
  - TopK SAE implementation operating on the residual stream of ESM-2-650M.
  - InterProt: open-source web visualizer (https://interprot.com).
  - Methods for family-specificity classification of SAE latents.
  - Linear-probe training scripts for thermostability / subcellular localization /
    mammalian cell expression.
- **How we'll use it**: Complement InterPLM's 8M-focused approach with the
  larger ESM-2-650M model where features should better separate biology from
  generic patterns.

## 3. `esm/` — Facebook AI Research

- **URL**: https://github.com/facebookresearch/esm
- **Paper**: ESM-1 (Rives et al.) and ESM-2 (Lin et al.)
- **License**: MIT
- **What it provides**: Reference implementation of the ESM family
  (ESM-1b, ESM-2 from 8M to 15B parameters, ESM-MSA-1b, ESMFold).
- **Models we'll use**: ESM-2-8M (`facebook/esm2_t6_8M_UR50D`) and
  ESM-2-650M (`facebook/esm2_t33_650M_UR50D`). Available via HuggingFace
  `transformers` so no manual install of this repo is strictly required, but
  the code here provides the reference architecture and pretrained checkpoints.

## 4. `reticular-sae/` — SAEFold by Reticular

- **URL**: https://github.com/johnyang101/reticular-sae
- **Paper**: `papers/2025_Towards_Interpretable_Protein_Structure_Prediction_with_Spar.pdf`
- **License**: Apache 2.0
- **What it provides**:
  - Matryoshka SAE training code for ESM-2-3B.
  - CASP14 evaluation harness (RMSD, cross-entropy).
  - Pretrained models for the largest-scale SAE-on-PLM work to date.
- **How we'll use it**: A stretch target — if compute permits, use Matryoshka
  SAEs on a larger model for higher-quality concept discovery. Pretrained
  weights provide a turnkey starting point.

## Repo-level testing notes

- `interPLM/setup.py` uses Python ≥3.10. Heavy deps: `torch`, `huggingface_hub`,
  `nnsight`, `sae_lens`, `streamlit`, `py3Dmol`.
- `reticular-sae/dictionary_learning/` is a vendored copy of Marks et al. 2024
  dictionary_learning library.
- All three repos can be installed in the workspace `.venv` if dependencies
  permit; otherwise, the **pretrained SAEs from HuggingFace can be used directly
  with `transformers` + `torch` only**, which keeps the environment lean.

### Suggested minimal install (no GPU needed for *inference* with pretrained 8M SAEs)

```bash
source .venv/bin/activate
uv add torch transformers huggingface_hub h5py pandas scikit-learn matplotlib \
       py3Dmol biotite biopython
# Then for the interPLM helpers specifically:
uv pip install -e code/interPLM
```

## What was NOT cloned and why

- **github.com/edithvillegas/protein-sae** — repo not found / private at the URL
  inferred from the paper. The full method is described in the PDF.
- We did not clone bulky model-zoo repos (e.g. `huggingface/transformers` itself);
  those are dependencies pulled in by other tools.
