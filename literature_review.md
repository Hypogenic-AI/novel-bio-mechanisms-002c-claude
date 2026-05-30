# Literature Review

**Topic**: Discovering Novel Biological Mechanisms from Protein Language Models
**Hypothesis**: Protein language models contain internal representations that
correspond to previously unknown biological mechanisms. Latent features or
circuits that strongly influence protein function predictions but do not align
with existing biological annotations may uncover new motifs, interaction patterns,
or evolutionary constraints not yet characterized experimentally.

## 1. Research-area overview

Protein language models (PLMs) — primarily the ESM family (Rives et al. 2019;
Lin et al. 2023) — are transformers trained by masked language modelling on
hundreds of millions of protein sequences from UniRef. Their internal
representations are known to encode structure, function, and evolutionary
information that probes can recover with high accuracy. Until 2024 the dominant
mode of "interpreting" PLMs was *attention map analysis* (Vig et al. 2021;
Rao et al. 2021) and *probing classifiers*. Both approaches start from a
biological hypothesis and ask whether the model encodes it.

The shift since 2024 has been to start from the model and ask, **what biology
does it encode that we haven't asked about?** This is enabled by **sparse
autoencoders (SAEs)** — a dictionary-learning approach pioneered for
mechanistic interpretability of LLMs (Bricken et al. 2023; Cunningham et al.
2023; Templeton et al. 2024). An SAE is a single-hidden-layer autoencoder
trained on PLM activations whose hidden dimension is much larger than the
activation dimension and whose activations are sparsified (L1 penalty, TopK,
or JumpReLU). The hidden units (called *latents*) often turn out to be
monosemantic, i.e. each one fires on a single interpretable concept rather than
the polysemantic mixture characteristic of raw neurons. This makes the SAE a
"reader" of features the PLM has learned.

Six interlocking lines of work have appeared in the last 18 months:

1. **Demonstrate that SAE features on PLMs are interpretable.**
   Concurrently and independently, Simon & Zou (InterPLM) and Adams et al.
   (InterProt) trained SAEs on ESM-2 and showed that thousands of latents per
   layer map to known Swiss-Prot concepts (active sites, zinc fingers,
   disulfide bonds, signal peptides, structural motifs).
2. **Scale to larger PLMs.** Parsan et al. (Reticular) trained SAEs on
   ESM-2-3B, the model behind ESMFold, using a Matryoshka SAE architecture.
3. **New architectures.** Top-K (Gao et al.), Matryoshka, semantically-guided
   (ProtSAE), divide-and-conquer (PLM-eXplain), cross-layer transcoders
   (Protein Circuit Tracing 2026).
4. **Steering & generation.** Activating an interpretable feature during a
   forward pass changes sequence generation in the expected direction
   (zinc-finger steering — Villegas Garcia & Ansuini; periodic glycine /
   collagen-like motifs — Simon & Zou; structure steering — Parsan et al.;
   variant effect — newer 2026 work).
5. **Downstream practical applications.** Fitness prediction in low-N regimes
   (Tsui et al., Aghazadeh), pathogenicity prediction (GOLF, glaucoma),
   thermostability probing (Adams et al.), antibody applications.
6. **Toward biological discovery.** Both InterPLM and InterProt explicitly note
   features that do *not* map onto Swiss-Prot annotations, hypothesize they
   represent unrecognized biology, and call for follow-up — but **neither has
   systematically pursued discovery as the central result.** That gap is
   exactly what our hypothesis targets.

## 2. Key papers

### 2.1 InterPLM (Simon & Zou, 2024) — arXiv 2412.12101 → Nat Methods 2025

- **Architecture**: Standard ReLU SAE with L1 sparsity, expansion factor 32×,
  so a 320-D ESM-2-8M layer → 10,240 latents.
- **Training data**: 5M UniRef50 sequences (matched to ESM-2's training
  distribution); activations from all 6 transformer layers of ESM-2-8M
  excluding `<cls>`/`<eos>`.
- **Hyperparameter sweep**: lr ∈ {1e-4 … 1e-8}, L1 penalty ∈ {0.07 … 0.2},
  500K steps × batch 2048; 20 SAEs per layer.
- **Concept-annotation evaluation**: 50K Swiss-Prot proteins (length ≤ 1024),
  split 25K valid / 25K test. Each binary/categorical annotation is converted
  to a residue-level binary label. A modified domain-aware F1 score is
  computed per (feature, concept) pair across 5 thresholds.
- **Result**: Up to **2,548 latent features per layer** strongly associate
  (F1 > 0.5) with one of **143 known biological concepts** — vs ≤ 46 neurons
  per layer in the baseline. Strong evidence for superposition.
- **Automated novel-feature interpretation**: Claude-3.5 Sonnet (new) takes
  the 24 highest-activating proteins per feature (plus metadata) and emits a
  description; the description is validated by having Claude *predict*
  activation levels on held-out proteins and comparing to measurements
  (Pearson correlation).
- **Result on novel features**: Examples of features that don't align with
  existing annotations but reliably activate on coherent sequence patterns,
  e.g. a feature suggesting potential Nudix-motif (later confirmed) and
  features predicting UDP/Mg²⁺ binding sites that *match* external databases
  but aren't yet in Swiss-Prot.
- **Steering**: Periodic-glycine features in collagen-like (GXXGXX) contexts
  reproduce the periodic glycine prediction *several residues downstream* of
  the manipulated position, even when activated on a single residue.
- **Resources**: Open code, InterPLM.ai live dashboard, **pretrained SAEs on
  HuggingFace** (`Elana/InterPLM-esm2-8m`, `Elana/InterPLM-esm2-650m`).

### 2.2 Adams et al. (2025) — *From Mechanistic Interpretability to Mechanistic Biology*

- **Architecture**: TopK SAE (Gao et al. style) with k ∈ {32, 64, ...} and
  expansion factor 4–16 (e.g. 1280D → 4096 latents). Allows direct control of
  the L0-norm via k.
- **Base PLM**: **ESM-2-650M** (33 transformer layers, 1280-D residual
  stream), substantially larger than InterPLM's 8M model.
- **Training data**: 1M UniRef50 sequences ≤ 1022 residues. Activations
  taken from the residual stream.
- **Key new finding — "family-specific" features**: A non-trivial fraction of
  SAE latents fire weakly on most proteins but strongly only on members of a
  single InterPro family. They are identified by computing per-latent F1 vs
  family membership using protein-level activations. Such latents constitute
  a learned model-internal protein taxonomy.
- **Effect of training choices**: Lower k (= higher sparsity) and larger
  expansion factor → more family-specific latents. Family-specific count
  peaks in middle layers; varies substantially layer-by-layer.
- **Downstream linear probes**: SAE features perform on par with raw ESM-2
  features for secondary structure, subcellular localization (DeepLoc),
  thermostability (Meltome / FLIP), and mammalian CHO-cell expression — but
  the probe weights are *interpretable*, identifying which features drive
  each property. Examples uncovered: signal peptides + N-terminal MTS for
  mitochondrial localization; helix-rich features for thermostability.
- **Human evaluation**: blinded rating of 100 random latents — ~80% of SAE
  latents rated "interpretable" vs ~20% of raw ESM neurons.
- **Resources**: github.com/etowahadams/interprot, interprot.com visualizer.

### 2.3 Villegas Garcia & Ansuini (2025) — arXiv 2502.09135

- **Architecture**: Standard SAE with ReLU + L1 loss + unit-norm decoder
  constraint. Trained on the final transformer block of **ESM-2-8M**.
- **Training data**: 15K non-redundant SCOPe 2.08 sequences (much smaller
  than InterPLM/Adams; demonstrates the method works at small scale).
- **Layer-selection heuristic**: Uses the **intrinsic-dimension estimator**
  of Facco et al. (2017) to find layers where the data manifold's intrinsic
  dimension plateaus — those layers have the most abstract representations
  and yield the cleanest SAE features. This is **a tool we can borrow** to
  decide which ESM-2 layer to focus on.
- **Steering**: Successful generation of sequences with zinc-finger motifs
  by clamping the corresponding SAE latent during iterative inference.
- **Concept-association**: Precision/recall against UniProt features, with a
  0.80 threshold for "associated".

### 2.4 Parsan et al. / Reticular (2025) — *Towards Interpretable Protein Structure Prediction with SAEs*

- **Scale**: SAEs on **ESM-2-3B**, the base model for ESMFold. First work
  to interpret a *structure-prediction-grade* PLM.
- **Matryoshka SAEs**: nested groups of latents reconstruct inputs
  independently → hierarchical features, comparable or better metric vs
  standard architecture.
- **Result**: SAEs at this scale outperform those on smaller PLMs for
  *biological concept discovery* (more annotated concepts captured) **and**
  improve contact-map prediction.
- **Steering case-study**: increasing solvent-accessibility-related features
  without changing the input sequence reliably modifies ESMFold output.
- **Resources**: github.com/johnyang101/reticular-sae, sae.reticular.ai
  visualiser, pretrained Matryoshka SAEs.

### 2.5 Cross-layer transcoders for protein circuits (2026)

- **Architecture**: Cross-layer transcoders (CLTs, Anthropic-style), which
  route information *across layers*, enabling explicit recovery of
  computational circuits (groups of features that compose to produce a
  specific behaviour like contact prediction or active-site identification).
- **Significance for our hypothesis**: a *feature* may not align with a known
  concept, but a *circuit of features* may collectively implement an
  unknown mechanism. CLTs are the natural tool to map such circuits.

### 2.6 Cunningham et al. (2023) — *Sparse Autoencoders Find Highly Interpretable Features*

- **Methodological foundation**: First convincing demonstration that SAEs
  applied to a transformer LM yield interpretable features that recover known
  circuits (the indirect-object identification circuit in GPT-2 small).
- Why we need it: any custom SAE training we do follows their recipe; their
  evaluation by *causal intervention* + *automated interpretability* is the
  template all PLM-SAE papers use.

### 2.7 ESM-1 / ESM-2 / ESMFold foundational papers

- Rives et al. (2019) — `2019_ESM1_biological_structure_function.pdf`.
  Trains a 650M-parameter transformer on 250M UniRef sequences. Shows
  that secondary structure, contacts, mutational effects, and remote
  homology are linearly recoverable from the embeddings. Provides the
  scientific case for treating PLM internals as biology.
- Lin et al. (2023, Science) — *Evolutionary-scale prediction of atomic-level
  protein structure*. Introduces ESM-2 (8M to 15B parameters) and ESMFold.
  Not downloaded due to anti-bot blocks on bioRxiv but is well-known;
  background needed only conceptually.

## 3. Common methodologies

The mature SAE-on-PLM workflow has converged to:

1. **Pick a base PLM** (ESM-2-8M / 650M / 3B; most experiments use 8M for
   speed and 650M for richness).
2. **Pick a layer**. Mid-to-late layers carry the most abstract features;
   InterPLM trains all layers, Adams scans, Villegas Garcia picks via
   intrinsic-dimension plateau. Middle layers around 1/2 to 2/3 depth are the
   typical sweet spot.
3. **Generate training activations** on 5K–5M sequences from UniRef50 /
   Swiss-Prot. For 5M sequences × 250 avg residues × 320–1280-D activations,
   this can reach hundreds of GB; data is sharded.
4. **Train an SAE**. Either:
   - ReLU + L1 (InterPLM, Villegas Garcia, Cunningham) — simple, hyperparameter
     sensitive.
   - TopK (Adams, Gao et al.) — directly controls L0, often better
     reconstruction at the same sparsity.
   - JumpReLU / Batch-TopK — recent improvements over both.
   Typical expansion factors: 4× to 32×.
5. **Normalise** the SAE so each latent has max ≈ 1 on a held-out set
   (eases threshold choice).
6. **Evaluate** along three axes:
   - **Reconstruction**: variance explained, fidelity = downstream MLM
     perplexity preservation.
   - **Sparsity**: L0 (mean active latents per token), dead-latent fraction.
   - **Interpretability**: F1 vs Swiss-Prot per-residue concept annotations
     (InterPLM, Villegas Garcia); F1 vs InterPro family membership at
     protein level (Adams); blinded human ratings (Adams); LLM-generated
     descriptions validated by Pearson correlation of LLM-predicted vs
     measured activations (InterPLM).
7. **Steer** to verify causal role: clamp a feature's activation during
   inference and check that the model's output changes in the expected
   direction (more glycine, more zinc-finger residues, higher solvent
   accessibility, etc.).
8. **Discover**. Look at features with high reconstruction contribution but
   no significant F1 with any concept. Inspect their top-activating
   proteins; have an LLM propose a description; correlate it with external
   databases (InterPro, Pfam, PROSITE, AlphaFoldDB, MobiDB for disorder, …).

## 4. Standard baselines

| Baseline | Purpose | Used by |
|---|---|---|
| Raw ESM-2 neurons (with same per-residue F1 pipeline) | Show that PLMs store info in superposition | InterPLM, Adams |
| Randomized ESM-2 weights → SAE | Confirm that learned PLM weights are necessary for non-trivial features | InterPLM |
| Linear probe on raw ESM-2 embedding | Show SAE features ≥ raw features for downstream tasks | Adams |
| Attention-map analyses (Vig et al., Rao et al.) | Prior interpretability paradigm | All |
| Categorical Jacobian (Zhang et al. 2024) | Alternative method for "what does the PLM use" | Adams cites |

## 5. Evaluation metrics

- **Domain-aware F1 (InterPLM)**:
  precision = TP / (TP + FP) at residue level
  recall = (#domains with ≥1 TP) / total domains.
  Threshold-swept (0, 0.15, 0.5, 0.6, 0.8 of normalised activation); max F1
  retained per pair.
- **Protein-level F1 vs family membership (Adams)**: family-specific if any
  threshold gives F1 > 0.7.
- **Reconstruction fidelity**: variance explained on held-out activations;
  downstream MLM loss when SAE-reconstructed activations are spliced back.
- **Sparsity**: L0-norm (# non-zero latents per token), dead-feature fraction.
- **Causal steering**: change in masked-token probability or downstream
  property (structure RMSD, fitness score) when latent is clamped.
- **Automated interp**: Claude / GPT generates description from top-activating
  examples; description is validated by predicting activation on held-out
  examples.

## 6. Datasets in the literature

| Dataset | Purpose | Used by |
|---|---|---|
| UniRef50 (5M sample) | SAE training activations | InterPLM, Adams, Reticular |
| UniProtKB / Swiss-Prot (50K, length-filtered) | Per-residue concept annotation eval | InterPLM, Villegas Garcia |
| SCOPe 2.08 (15K non-redundant) | Small-scale SAE training | Villegas Garcia |
| InterPro family memberships | Family-specific feature evaluation | Adams |
| AlphaFoldDB / PDB structures | Visualization, structural-context features | InterPLM, Reticular |
| TAPE secondary structure (3-class, 25% id split) | Linear probe | Adams |
| DeepLoc subcellular localization | Linear probe | Adams |
| Meltome Atlas / FLIP thermostability | Linear probe | Adams |
| CHO mammalian expression (Masson et al.) | Linear probe | Adams |
| CASP14 | Structure prediction eval | Reticular |
| ProteinGym | Variant-effect benchmark | Several recent works |

## 7. Gaps and opportunities

This is the core of the research opportunity:

1. **Systematic novel-feature characterisation.** Both InterPLM and Adams
   explicitly call out features that do not map onto known concepts and
   suggest that some represent unrecognized biology. **Neither has carried
   out a systematic, dataset-wide screen for novel features and triaged them
   into candidate hypotheses for biological mechanisms.** This is the most
   direct opening for our hypothesis.

2. **Validating novelty.** The natural pipeline is:
   *(a)* train SAE → *(b)* compute F1 vs every Swiss-Prot concept →
   *(c)* identify features with high activation entropy / non-trivial
   structural-or-sequential pattern but **no high-F1 concept** →
   *(d)* cross-reference top-activating proteins with **InterPro, Pfam,
   PROSITE, MobiDB, AlphaFoldDB**, none of which Swiss-Prot fully covers
   → *(e)* if still unannotated, generate an LLM-based description and
   propose an experimental test (e.g. site-directed mutagenesis, biophysical
   assay, ortholog conservation analysis).

3. **Circuits, not just features.** Cross-layer transcoders (2026 paper)
   offer a tool to combine features across layers into mechanism candidates.
   We have not yet seen a paper that combines this with novel-feature
   discovery — a paper-tier opportunity.

4. **Evolutionary constraint detection.** PLM activations on a multiple
   sequence alignment can reveal positions under selective constraint;
   InterPLM/Adams use activations on single sequences only. Combining SAE
   features with MSA-aware activations could reveal evolutionary constraints
   not captured by standard conservation scores.

5. **Causal validation in the lab.** Almost all causal tests so far are
   computational steering. The next step — and a strong scientific result —
   is **synthesise a few short peptides predicted by novel SAE features**
   and assay them. Out of scope for a computational thesis but valuable to
   flag.

6. **Cross-model agreement as a noise filter.** A novel mechanism should be
   replicable across architectures. Features that appear with similar
   activation profiles in both InterPLM-trained 8M SAEs and Adams-trained
   650M SAEs are more likely to reflect real biology, less likely to be
   model-specific quirks.

## 8. Recommendations for our experiment

Given the literature, the **lowest-risk highest-value plan** is:

- **Datasets**:
  - Swiss-Prot 50K subset (length ≤ 1024) with 20-column annotation TSV — for
    F1-vs-concept evaluation. Already in `datasets/swissprot/` as both raw
    TSV and 5K-protein FASTA.
  - InterPro family file — optional, for Adams-style family-specificity.
  - UniRef50 sample — only if we re-train SAEs from scratch (probably not).
- **Models**:
  - **Use pretrained InterPLM SAEs** (`Elana/InterPLM-esm2-8m`, layers 1–6,
    and `Elana/InterPLM-esm2-650m`, layers 1, 9, 18, 24, 30, 33) to avoid
    training cost. Both are available via `huggingface_hub`.
  - **Use ESM-2-8M and ESM-2-650M** from HuggingFace (`facebook/esm2_t6_8M_UR50D`,
    `facebook/esm2_t33_650M_UR50D`) as the embedders.
- **Baselines**:
  - Raw ESM-2 neurons with the same evaluation pipeline (zero work — InterPLM
    code already does this).
  - "Top-K of un-trained random latents" as a sanity check on the F1 metric.
- **Metrics**:
  - Domain-aware F1 against the 143 Swiss-Prot concepts InterPLM uses (their
    code provides the concept list).
  - **Novelty score**: max-F1-vs-any-concept (low = novel). Combine with a
    coherence score (e.g. correlation of top-activating proteins' Pfam /
    InterPro families) to filter out incoherent / noise features.
  - LLM-generated description + back-prediction Pearson correlation as a
    consistency check.
- **Methodology considerations**:
  - Many features map cleanly to single amino acids; filter those out
    (InterPLM does — the randomized-PLM baseline still finds them).
  - Domains-vs-residues granularity matters for F1; use the InterPLM
    pipeline's exact metric so results are comparable.
  - For "novel mechanism" claims, cross-reference with:
    - InterPro / Pfam (search top-activating proteins);
    - PROSITE patterns (often missed by Swiss-Prot per-residue annotation);
    - MobiDB (intrinsically disordered regions — many "unannotated" features
      may simply correspond to disorder);
    - AlphaFoldDB (structural context).
  - Apply *causal steering* on a candidate novel feature to validate. The
    InterPLM `interplm/sae/intervention.py` module already provides this.

### Plain-English plan for the experiment phase

1. **Download** the InterPLM pretrained SAE for ESM-2-8M layer 4 (the layer
   InterPLM finds most concept-rich) via HuggingFace. Same for ESM-2-650M
   layer 24.
2. **Reproduce** the F1-vs-concept evaluation on our 5K (or full 50K)
   Swiss-Prot subset.
3. **Identify** features with high activation coherence (consistent
   structural / sequential pattern) but max F1 < 0.2 across all 143
   concepts. These are the candidate novel mechanisms.
4. **For each candidate**: pull top-30 activating proteins, query InterPro /
   Pfam / PROSITE for any hit on the activated residues; generate an
   LLM description; report a "novelty triage" score combining annotation
   gap + cross-database miss + structural coherence + LLM-description
   confidence.
5. **Cross-model**: confirm the feature has an analogue in the 650M model
   (max cosine similarity of dictionary vectors > threshold).
6. **Causal**: steer the candidate feature on a synthetic input and observe
   sequence / structure change.
7. **Pick the top 3 candidates** and write up as concrete biological hypotheses.

This plan reuses the entire InterPLM toolkit, never requires SAE training
from scratch, and lands the project firmly within the "studying the model to
study the biology" framing that Adams et al. articulate.
