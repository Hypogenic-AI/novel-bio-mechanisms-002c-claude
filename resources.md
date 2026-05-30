# Resources Catalogue

## Summary

Resources collected for the project on *Discovering Novel Biological Mechanisms
from Protein Language Models*.

- **16 papers** downloaded as PDFs (see `papers/`)
- **1 dataset** locally available (Swiss-Prot subset, ~110 MB compressed,
  with 5K-protein FASTA and 500-protein curated subset committed)
- **4 code repositories** cloned (see `code/`)
- Detailed synthesis: `literature_review.md`

## Papers

Total: 16. Full list with descriptions in `papers/README.md`.

| Title | Authors | Year | File | Why relevant |
|---|---|---|---|---|
| InterPLM | Simon & Zou | 2024 | `papers/2024_InterPLM_*.pdf` | **Primary methodological reference**: SAEs on ESM-2-8M, 143 Swiss-Prot concepts, pretrained SAEs available |
| From Mech Interp to Mech Biology | Adams et al. | 2025 | `papers/2025_Adams_MechInterp_*.pdf` | TopK SAEs on ESM-2-650M, family-specific features, linear probes |
| Interpreting/Steering PLMs (Villegas Garcia) | 2025 | `papers/2025_Interpreting_and_Steering_*.pdf` | Intrinsic-dimension layer selection, zinc-finger steering |
| Towards Interpretable Structure Prediction (Reticular) | Parsan et al. | 2025 | `papers/2025_Towards_Interpretable_Protein_*.pdf` | SAEs on ESM-2-3B / ESMFold, Matryoshka SAEs |
| Protein Circuit Tracing | — | 2026 | `papers/2026_Protein_Circuit_*.pdf` | Cross-layer transcoders for circuit discovery |
| PLM-eXplain | — | 2025 | `papers/2025_PLM-eXplain_*.pdf` | Divide-and-conquer subspace decomposition |
| ProtSAE | Liu et al. | 2025 | `papers/2025_ProtSAE_*.pdf` | Semantically-guided SAE |
| SAEs for Low-N | Tsui et al. | 2025 | `papers/2025_Sparse_Autoencoders_for_Low-N_*.pdf` | Fitness extrapolation via SAEs |
| FoldSAE | — | 2025 | `papers/2025_FoldSAE_*.pdf` | Steering protein folding |
| Automated Neuron Labelling | — | 2025 | `papers/2025_Automated_Neuron_Labelling_*.pdf` | LLM-based feature labelling |
| Antibody LM SAEs | — | 2025 | `papers/2025_Mechanistic_Interpretability_of_Antibody_*.pdf` | Domain-specific PLM interp |
| Two for the Price of One | — | 2025 | `papers/2025_Two_for_the_Price_of_One_*.pdf` | LLM + biophysics |
| Toward Explainability of PLMs | — | 2025 | `papers/2025_Toward_the_Explainability_*.pdf` | Survey-style overview |
| Structural Interpretations | — | 2026 | `papers/2026_Structural_Interpretations_*.pdf` | Differentiable graph pooling |
| Cunningham et al. (LLM SAEs) | 2023 | `papers/2023_Cunningham_*.pdf` | Foundational language-model SAE paper |
| ESM-1 / Rives et al. | 2019/2021 | `papers/2019_ESM1_*.pdf` | Foundational PLM paper |

Detailed annotations are in `papers/README.md`.

## Datasets

Total: 1 (multi-format). See `datasets/README.md` for download/refresh
instructions and `datasets/swissprot/README.md` for column documentation.

| Name | Source | Size | Task | Location | Notes |
|---|---|---|---|---|---|
| Swiss-Prot reviewed proteins (length 50–400) | UniProtKB REST API | 110 MB compressed (570K records) | Per-residue concept annotation eval | `datasets/swissprot/sample_annotated.tsv.gz` | Not in git |
| 5K-protein subset (as TSV) | derived from above | 9.6 MB / 5K records | Quick experiments | `datasets/swissprot/subset_5k_proteins.tsv` | Not in git |
| 5K-protein subset (as FASTA) | derived from TSV | 1.6 MB | SAE training / embedding extraction | `datasets/swissprot/subset_5k.fasta` | Not in git, length ≤ 1022 filter applied |
| Dense-annotated 500-protein subset | derived from 5K | 1.1 MB | Sample / illustration | `datasets/swissprot/dense_annotated_subset.tsv` | **Committed to git** as sample |
| Refresh script | n/a | <1 KB | Re-download | `datasets/swissprot/download.sh` | Committed |

**Annotation columns** (20): `Entry, Reviewed, Protein names, Length, Sequence,
EC number, Active site, Binding site, Cofactor, Disulfide bond, Glycosylation,
Lipidation, Modified residue, Signal peptide, Transit peptide, Zinc finger,
Function [CC], Domain [FT], Motif, Region`.

### Download instructions for additional data sources mentioned in papers

These are *not* yet downloaded but the experiment runner can fetch them on
demand. Most are < 100 MB.

| Resource | Download | Used by |
|---|---|---|
| UniRef50 sample (5M sequences, ~1 GB) | `wget https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz` then `interPLM/scripts/subset_fasta.py` | InterPLM SAE training |
| InterPro family file | https://www.ebi.ac.uk/interpro/download | Adams family-specificity |
| Pretrained InterPLM SAEs (HuggingFace) | `huggingface_hub.snapshot_download("Elana/InterPLM-esm2-8m")` | InterPLM analysis |
| Pretrained InterPLM SAEs 650M | `huggingface_hub.snapshot_download("Elana/InterPLM-esm2-650m")` | Adams/InterPLM analysis |
| ESM-2-8M weights | `transformers.AutoModel.from_pretrained("facebook/esm2_t6_8M_UR50D")` | All experiments |
| ESM-2-650M weights | `transformers.AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D")` | All experiments |
| TAPE secondary structure | `from tape.datasets import SecondaryStructureDataset` (or HuggingFace) | Adams downstream task |
| DeepLoc subcellular localization | http://www.cbs.dtu.dk/services/DeepLoc/data.php | Adams downstream task |
| FLIP thermostability | https://github.com/J-SNACKKB/FLIP | Adams downstream task |
| CASP14 | https://predictioncenter.org/casp14/ | Reticular evaluation |
| ProteinGym | https://github.com/OATML-Markslab/ProteinGym | Variant effect baselines |

## Code repositories

Total: 4 (see `code/README.md` for full descriptions).

| Name | URL | Purpose | Location | Notes |
|---|---|---|---|---|
| InterPLM | https://github.com/ElanaPearl/interPLM | Primary toolkit: SAE training, F1-vs-concept evaluation, Streamlit dashboard, pretrained SAEs | `code/interPLM/` | MIT, `pip install -e .` |
| InterProt | https://github.com/etowahadams/interprot | Adams et al. SAE on ESM-2-650M, linear probes, web visualizer | `code/interprot/` | — |
| ESM | https://github.com/facebookresearch/esm | Reference ESM family implementation + weights | `code/esm/` | MIT |
| Reticular-SAE / SAEFold | https://github.com/johnyang101/reticular-sae | SAE on ESM-2-3B, Matryoshka SAE, structure prediction | `code/reticular-sae/` | Apache 2.0 |

## Resource gathering notes

### Search strategy

Two paper-finder runs (diligent + fast) covering the queries:

1. *protein language model ESM mechanistic interpretability biological features*
   (71 hits, fast mode)
2. *discovering novel biological motifs evolutionary constraints from protein
   representations* (~70 hits, fast mode)
3. *interpretability of protein language models sparse autoencoders* (95 hits,
   diligent mode — partially recovered from truncated JSON)

Combined into 144 unique candidates. Top relevance-3 papers (24) were
prioritised for download.

### Selection criteria

- **Must-have**: any paper directly applying SAEs (or related sparse
  dictionary learning) to a PLM.
- **Strongly preferred**: papers with released code or pretrained weights
  (most of them do).
- **Foundational**: at least one paper for ESM (Rives 2019) and one for
  language-model SAEs (Cunningham 2023) for full grounding.
- **Excluded** in this round: review/survey papers (kept 1 for context),
  domain-specific applications (kinase prediction, peptide design) that
  don't advance interpretability methods.

### Challenges encountered

- **bioRxiv / Oxford Academic anti-bot**: 403 responses block direct PDF
  downloads. 5 highly-relevant papers (Gujral et al. PNAS, Nainani et al.
  bioRxiv, Hou MotifAE, Briefings-in-Bioinformatics localization paper, Rao
  Transformer bioRxiv) couldn't be auto-downloaded. The Adams et al. paper
  was rescued via Europe PMC (PMC ID 11839115).
- **Semantic Scholar rate limits (429)**: had to throttle. Batch endpoint
  worked best.
- **Wrong arXiv ID guess**: 2502.06060 turned out to be an unrelated paper
  on social-deduction LLMs, not the Adams et al. SAE paper. Was deleted and
  the correct PMC version was downloaded.
- **InterPLM bundled dataset (`swissprot_dense_annot_1k_subset.tsv.gz`)** is
  in the repo's `data/` directory but stored with git-LFS, so plain
  `git clone --depth 1` did not fetch it. The same data can be reconstructed
  from the locally downloaded Swiss-Prot subset; see
  `datasets/swissprot/dense_annotated_subset.tsv`.

### Gaps and workarounds

- **Lin et al. 2023 (Science) — ESM-2/ESMFold paper**: not downloadable
  automatically. The Rives 2019 paper covers most of the conceptual context
  needed; Lin et al.'s key novelty (scaling and ESMFold) is well summarised
  in InterPLM, Adams et al., and Parsan et al.
- **Gujral et al. (PNAS)** and **Hou et al. (MotifAE)** would be useful
  references to cite in any write-up; their abstracts are stored in the
  paper-finder JSONL output (`paper_search_results/`).

## Recommendations for experiment design

Based on resources gathered:

1. **Primary dataset**: Swiss-Prot 50K subset (length ≤ 1024) with the 20
   annotation columns documented in `datasets/swissprot/README.md`.
   Use `subset_5k.fasta` for quick iteration; scale to the full
   `sample_annotated.tsv.gz` once the pipeline is verified.
2. **Primary model**: Pretrained **InterPLM SAE on ESM-2-8M layer 4**
   (loaded via `interplm.sae.inference.load_sae_from_hf("esm2-8m", 4)`)
   plus the matching ESM-2-8M from HuggingFace. Optionally repeat with
   ESM-2-650M layer 24 for cross-model validation.
3. **Baselines**:
   - Raw ESM-2-8M neurons evaluated with the same F1 pipeline (InterPLM
     code does this out of the box).
   - SAE trained on **randomized-weights ESM-2-8M** as a "trivial features"
     baseline (InterPLM Section 4.1 method).
4. **Evaluation metrics**:
   - Domain-aware F1 vs each of 143 Swiss-Prot concepts (per-feature, per-threshold).
   - "Novelty score" = max F1 across concepts (low → unannotated).
   - Top-activating-protein coherence: do they share Pfam / InterPro family?
   - LLM-description back-prediction Pearson correlation.
   - Causal steering: clamp feature, measure shift in MLM token probabilities.
5. **Code to adapt / reuse**:
   - `code/interPLM/interplm/sae/inference.py` — load pretrained SAEs.
   - `code/interPLM/interplm/analysis/concepts/` — F1 evaluation pipeline.
   - `code/interPLM/interplm/sae/intervention.py` — steering experiments.
   - `code/interPLM/scripts/extract_embeddings.py` — generate fresh ESM-2 activations.
   - `code/interprot/` — alternative SAE checkpoints / probes for cross-model
     comparison.

The experiment can be structured around a single notebook that loads the
InterPLM SAE for ESM-2-8M layer 4, runs the F1 evaluation, ranks features by
novelty score, and produces a short list of candidate novel mechanisms with
top-activating proteins and LLM-generated descriptions. This is feasible
in a CPU-only environment (8M model fits in RAM; pretrained SAE is small)
and avoids any heavy training.
