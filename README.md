# Discovering Novel Biological Mechanisms from Protein Language Models

A reproducible pipeline that converts a pretrained sparse autoencoder (SAE)
on ESM-2-8M into a stream of *candidate biological mechanisms* with
falsifiable predictions — built around the InterPLM SAE (Simon & Zou 2024)
and a Swiss-Prot 4K subset.

See **[REPORT.md](REPORT.md)** for the full research report.

## Key findings

- **Replication of concept-feature alignment.** Of 10,240 SAE features,
  **14 reach per-residue F1 > 0.5** against 9 Swiss-Prot concepts;
  **0 of 320 raw ESM-2 neurons** do (max neuron F1 = 0.30; KS test
  p < 10⁻³⁰⁰).
- **Novel-Feature Triage Score (NFTS_v3)** combines annotation gap,
  multi-position motif info content, position bias, density, and top-K
  protein diversity. Of 8,096 alive SAE features, **5,168 survive hard
  filters** (motif IC > 4 bits, ≥ 15 distinct proteins, F1 < 0.25, not
  terminal-biased).
- **Causal steering is structured and local.** Clamping a candidate
  feature ON shifts ESM-2 residue-prediction distributions by mean KL =
  0.42 at the steered position vs 0.07 at ±3 offset (Wilcoxon
  p = 3 × 10⁻⁵).
- **An LLM (GPT-4.1) names the underlying mechanism** in 6 of 8 top
  candidates — including the Rab-GTPase Switch II (WDTAGQ), GPCR CWxP and
  NPxxY motifs, serine-protease DSGGPL active site, and the kinase APE
  activation-loop motif — *none* of which are residue-annotated in
  Swiss-Prot but all of which are known PROSITE motifs. This shows the
  pipeline surfaces biology hidden in plain sight.

## Quick reproduction

```bash
source .venv/bin/activate      # already created
# Setup (one-time)
uv pip install torch transformers huggingface_hub openai \
   numpy pandas scipy scikit-learn matplotlib seaborn tqdm pyarrow einops

# Pipeline (≈ 5 minutes end-to-end on one A6000)
python src/01_download_models.py
python src/02_extract_sae_activations.py
python src/03_evaluate_f1.py
python src/04_motif_coherence.py
python src/05_select_candidates.py
python src/06_causal_steering.py
python src/07_llm_hypothesis.py            # needs OPENAI_API_KEY
python src/08_analyze_and_plot.py
python src/09_neuron_perres_f1.py
python src/10_final_baseline_plot.py
```

Hardware tested: 1× NVIDIA RTX A6000 (48 GB), Python 3.12, torch 2.12 +
CUDA 13.0, transformers 5.9.
Approximate OpenAI cost for the LLM hypothesis step: \$0.06 for 8
candidates.

## Directory map

```
src/                — pipeline scripts 01_…10_
results/            — saved artefacts (.npz, .parquet, .json)
figures/            — published figures
papers/             — research papers used in the literature review
datasets/swissprot/ — Swiss-Prot 5K subset + dense annotation file
code/               — pre-cloned InterPLM / InterProt / ESM / Reticular repos
planning.md         — Phase 0/1 plan, motivation, novelty assessment
literature_review.md — Phase 0 literature synthesis
REPORT.md           — primary research report
```

## Reading order

1. `REPORT.md` — full study with citations, results, and limitations.
2. `planning.md` — original plan, hypothesis decomposition, and
   methodology design.
3. `literature_review.md` — prior art and gap analysis.
4. `src/` — pipeline scripts (runnable independently).

## Key result files

- `results/top_candidates.json` — top-50 novel-mechanism candidates with
  PSSM, top-30 activating residues, and NFTS scores.
- `results/llm_hypotheses.json` — GPT-4.1 hypothesis + falsifiable
  prediction per candidate.
- `results/steering_effects.parquet` — ablation + steering KL per
  feature.
- `figures/fig_baseline_f1.png` — main "SAE vs raw neurons" comparison.
- `figures/fig_motif_logos.png` — top-4 candidate motif logos
  (visualising the WDTAGQ / DSGGPL / CWxP / NPxxY motifs the model
  recovers).
