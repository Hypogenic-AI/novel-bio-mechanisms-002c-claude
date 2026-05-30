# Downloaded papers

16 papers covering the literature on protein language model interpretability,
sparse autoencoder methods, and biological feature discovery. Top-3-relevance
results from a paper-finder diligent + fast search were prioritised; foundational
SAE-on-language-models work was added by hand.

## Most directly relevant ("deep read" tier)

| File | Authors / Year | Notes |
|---|---|---|
| `2024_InterPLM_Discovering_Interpretable_Features_in_Protein_Langu.pdf` | Simon & Zou, 2024 (arXiv 2412.12101, Nat Methods 2025) | **THE seminal SAE-on-PLM paper.** Trains 32× expansion ReLU SAEs on ESM-2-8M layers 1-6 (10,240 features). 50K Swiss-Prot eval set, F1 vs concept annotations, Claude-3.5 for auto-labelling, steering experiment. Pretrained SAEs on HuggingFace. Code: github.com/ElanaPearl/interPLM. |
| `2025_Adams_MechInterp_to_MechBio.pdf` | Adams et al., 2025 (ICML 2025) | TopK SAEs on ESM-2-650M residual stream (1M UniRef50 sequences). Introduces "family-specific" feature class, linear probes for thermostability / subcellular localization / CHO expression. InterProt visualizer at interprot.com. Concurrent and complementary to InterPLM. Code: github.com/etowahadams/interprot. |
| `2025_Interpreting_and_Steering_Protein_Language_Models_through_Sp.pdf` | Villegas Garcia & Ansuini, 2025 (arXiv 2502.09135) | L1-sparse SAE on ESM-2-8M (SCOPe 2.08, 15K seqs). Layer selection via intrinsic-dimension plateau. Successful steering toward zinc-finger generation. Precision/recall against UniProt annotations. |
| `2025_Towards_Interpretable_Protein_Structure_Prediction_with_Spar.pdf` | Parsan et al., 2025 (arXiv 2503.08764) | Scales SAEs to **ESM-2-3B** (the ESMFold base). Matryoshka SAE architecture. Demonstrates contact map prediction; steers solvent accessibility. Code: github.com/johnyang101/reticular-sae. |
| `2026_Protein_Circuit_Tracing_via_Cross-layer_Transcoders.pdf` | (arXiv 2602.12026, 2026) | Newer paper using **cross-layer transcoders** (Anthropic-style) instead of single-layer SAEs to recover *circuits* in ESM-2. |

## Strongly relevant (skim tier)

| File | Notes |
|---|---|
| `2025_PLM-eXplain_divide_and_conquer_the_protein_embedding_space.pdf` | "Divide and conquer" splits PLM embedding into interpretable subspaces (PLM-eXplain). |
| `2025_ProtSAE_Disentangling_and_Interpreting_Protein_Language_Mode.pdf` | Semantically-guided SAE using domain knowledge during training to reduce feature entanglement. |
| `2025_Sparse_Autoencoders_for_Low-N_Protein_Function_Prediction_an.pdf` | SAEs on fine-tuned ESM-2 for low-N fitness extrapolation; steering predictive latents. |
| `2025_FoldSAE_Learning_to_Steer_Protein_Folding_Through_Sparse_Rep.pdf` | Steering protein folding through learned sparse representations on structure models. |
| `2025_Automated_Neuron_Labelling_Enables_Generative_Steering_and_I.pdf` | Automated neuron labelling pipeline for protein LMs. |
| `2025_Mechanistic_Interpretability_of_Antibody_Language_Models_Usi.pdf` | SAEs applied to antibody-specific PLMs (AbLang etc.). |
| `2025_Two_for_the_Price_of_One_Integrating_Large_Language_Models_t.pdf` | Two-headed model integrating LLMs for biophysical interaction prediction. |
| `2025_Toward_the_Explainability_of_Protein_Language_Models.pdf` | Survey-style explainability paper. |
| `2026_Structural_Interpretations_of_Protein_Language_Model_Represe.pdf` | Structural interpretation via differentiable graph pooling. |

## Foundational background

| File | Notes |
|---|---|
| `2019_ESM1_biological_structure_function.pdf` | Rives et al., 2019 / PNAS 2021. The original ESM paper; structure/function emerge from scaling unsupervised learning to 250M sequences. **Required context for any PLM project.** |
| `2023_Cunningham_sparse_autoencoders_dict.pdf` | Cunningham et al., 2023 (arXiv 2309.08600). The foundational language-model SAE paper showing dictionary learning recovers interpretable features. **Methodological reference for SAE training.** |

## Paper-finder search records

Raw JSONL output from the paper-finder searches is in `../paper_search_results/`:

- `protein_language_model_ESM_mechanistic_interpretability_biological_features_*.jsonl` (fast, 71 papers)
- `discovering_novel_biological_motifs_evolutionary_constraints_from_protein_repres_*.jsonl` (fast, ~70 papers)
- Diligent-mode results are partially captured in the conversation logs.

In total **144 unique papers** were considered, of which **24 had relevance 3/3**;
all 24 were targeted for download. 13 were downloaded directly from arXiv; 3 more
were obtained via Europe PMC / PubMed Central (Adams et al.).

## Notable gaps (not downloaded due to anti-bot 403s)

These bioRxiv/PNAS papers were identified but couldn't be downloaded automatically:

- *Sparse autoencoders uncover biologically interpretable features in protein language model representations* — Gujral et al., PNAS 2025 (DOI 10.1073/pnas.2506316122)
- *Mechanistic evidence that motif-gated domain recognition drives contact prediction* — Nainani et al., bioRxiv 2025
- *MotifAE Reveals Functional Motifs from Protein Language Model* — Hou et al., bioRxiv 2025
- *Interpretable feature extraction and dimensionality reduction in ESM2 for protein localization* — Briefings in Bioinformatics 2024
- *Transformer protein language models are unsupervised structure learners* — Rao et al., bioRxiv 2020 (note: the **arXiv ID 1906.08230** for ESM1 was downloaded as a substitute)

If the experiment runner needs these, instructions: open the DOI/URL listed
above in a browser (interactive captcha pages block CLI tools).

## PDF chunker output

Selected papers were split for deep reading; chunks live in `pages/`:

- `2024_InterPLM_*_chunk_00{1..7}.pdf` (4 pages each) — fully read
- `2025_Adams_*_chunk_00{1..4}.pdf` — chunk 1 read
- `2025_Interpreting_*_chunk_00{1..3}.pdf` — chunk 1 read
- `2026_Protein_Circuit_*_chunk_00{1..6}.pdf` — chunked, available for runner
- `2025_PLM-eXplain_*_chunk_00{1..3}.pdf` — chunked
