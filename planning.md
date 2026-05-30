# Research Plan: Discovering Novel Biological Mechanisms from Protein Language Models

## Motivation & Novelty Assessment

### Why This Research Matters
Protein language models (PLMs) such as ESM-2 have been shown to internally
encode rich biological information that probes can recover with high accuracy.
A *strong* version of this observation is that they may also encode biology
that humans have **not yet characterised** — motifs, evolutionary couplings,
or functional micro-modules absent from Swiss-Prot. If true, this would let
us use foundation models as *generative engines for biological hypotheses*,
not just predictive tools. Even one validated "novel" feature is a new
candidate biological mechanism worth experimental follow-up; a robust
*pipeline* for surfacing them turns the model into an open-ended discovery
instrument.

### Gap in Existing Work
Sparse autoencoders (SAEs) on PLMs (InterPLM, Adams et al., Reticular) have
demonstrated that thousands of latent features map to single Swiss-Prot
concepts and that *some* features have no concept match and may represent
unknown biology. **But none of these papers has systematically:**

1. Quantified what fraction of SAE features are *coherent* (sequence- or
   structure-specific) yet *unannotated*.
2. Triaged those features by a multi-criterion novelty score (coherence ×
   annotation gap × cross-database miss × causal strength).
3. Combined causal steering and LLM-generated hypotheses to propose
   concrete biological mechanisms for each candidate.

InterPLM hints at this with case studies (Nudix-like, UDP-binding); we
operationalise it into a **reproducible pipeline** and apply it to
**all 10,240 latents** of a pretrained PLM-SAE.

### Our Novel Contribution
1. A **Novel-Feature Triage Score (NFTS)** combining four signals:
   - Activation *coherence* (does the feature fire on consistent sequence
     contexts?), measured by k-mer / motif entropy of activated residues.
   - Annotation *gap* (max F1 vs 9 Swiss-Prot concept families, low ⇒ novel).
   - *Causal* importance (drop in MLM fidelity when the feature is ablated).
   - *Steering specificity* (does forcing the feature ON change
     model outputs in a *structured*, not random, way?).
2. A **discovery dashboard** of the top-K novel-mechanism candidates with
   their top-activating proteins, activated-region motif logos, ablation /
   steering effects, and an LLM-generated hypothesis.
3. **Cross-validation** of one or two candidates against external databases
   (InterPro / PROSITE / MobiDB) to demonstrate that the pipeline can
   *re-discover* features Swiss-Prot has yet to annotate.

### Experiment Justification
- **Exp 1 — Activation map at scale.** Required to compute everything else.
  We extract ESM-2-8M residual-stream activations at layer 4 and pass them
  through the pretrained InterPLM SAE on 4,000+ Swiss-Prot proteins.
- **Exp 2 — F1 vs concept evaluation.** Establishes the *annotated baseline*:
  which features map to known biology. This is the reference against which
  "novelty" is defined.
- **Exp 3 — Activation coherence.** A feature with low F1 *and* low coherence
  is just noise. We compute motif-logo information content over each
  feature's top-activating residues to filter noise out.
- **Exp 4 — Causal ablation & steering.** Tests that novel features are
  *load-bearing* in the model's computation. A feature that fits "novel +
  coherent" but is causally inert is not interesting.
- **Exp 5 — LLM hypothesis generation.** Closes the loop from "candidate
  feature" to "candidate biological hypothesis" — required by the user's
  prompt and validates the discovery framing.

## Research Question

**Do PLMs encode internal feature directions that (i) coherently fire on
specific sequence contexts, (ii) cannot be explained by existing Swiss-Prot
annotations, and (iii) causally influence model predictions in a structured
way?** If yes, those features are candidate novel biological mechanisms.

## Hypothesis Decomposition
- **H1**: Many SAE features map to known Swiss-Prot concepts (replication of
  InterPLM at a small scale).
- **H2**: A non-trivial fraction (≥ 5%) of SAE features have *coherent*
  activation patterns but *no* high-F1 concept match.
- **H3**: These "novel" features are not noise — ablating them measurably
  degrades MLM reconstruction fidelity.
- **H4**: Steering on a novel feature produces *structured* shifts in
  predicted residues (e.g. enriched for a specific amino-acid class), not
  uniform noise.
- **H5**: An LLM, shown top-activating contexts, can propose biologically
  plausible hypotheses with internally consistent back-prediction.

## Methodology

### Approach
We follow the InterPLM workflow but **operationalise the novel-feature
discovery step** as a quantitative pipeline. We deliberately *do not* train
new SAEs — pretrained ones already exist on HuggingFace and reproducing
them would consume the bulk of the time budget.

### Experimental Steps
1. **Setup**: install torch/transformers/huggingface_hub; download ESM-2-8M
   weights and InterPLM SAE for layer 4 (10,240 latents).
2. **Activation extraction**: tokenise Swiss-Prot 5K subset, run ESM-2-8M
   forward pass, capture residual-stream activations at layer 4, encode
   through SAE. Store sparse per-residue activations to disk.
3. **F1 vs concept**: For each of 9 Swiss-Prot residue-level annotation
   columns (Active site, Binding site, Disulfide bond, Glycosylation,
   Lipidation, Modified residue, Signal peptide, Transit peptide, Zinc
   finger), construct binary residue labels and compute domain-aware F1
   per feature at thresholds {0.0, 0.15, 0.5, 0.6, 0.8}. Max F1 per
   feature-concept pair is recorded.
4. **Per-feature statistics**: density, mean active activation, position
   bias (terminal vs. interior), per-residue amino-acid composition entropy.
5. **Coherence score**: For the top-30 activating residues of each feature,
   compute amino-acid composition Shannon entropy; lower entropy = higher
   coherence.
6. **Novelty score**:
   `novelty = (1 - max F1) × coherence × log10(density⁻¹+1)`
   Higher = more likely novel mechanism candidate.
7. **Causal ablation**: For top novel candidates, run the model with vs.
   without the feature (zero out its contribution at layer 4 via SAE
   reconstruction patching) and measure the L2 distance / MLM-loss change.
8. **Causal steering**: For top novel candidates, *clamp* the feature on
   for a single residue in a held-out protein and observe shifts in the
   neighbouring residues' MLM probabilities.
9. **LLM hypothesis**: For top-3 final candidates, format top-30 activating
   proteins + annotated context into a Claude prompt asking for a
   biological-mechanism hypothesis and a falsifiable prediction.

### Baselines
- **Raw ESM-2 neurons** at layer 4 (320 dims): same F1 pipeline → expected to
  yield far fewer well-aligned concepts (superposition effect).
- **Random feature directions** (10,240 random unit vectors at layer 4):
  same pipeline → expected to yield ~zero F1 with any concept; coherence
  near maximum entropy. Establishes the *null distribution* for our scores.

### Evaluation Metrics
- Per-feature max-F1 (across 9 concepts × 5 thresholds).
- Number of features with F1 > 0.5 vs any concept (replication metric).
- Activation density (fraction of residues active).
- Amino-acid composition Shannon entropy on top-30 activating residues.
- **Novelty score** (defined above) — primary triage metric.
- Ablation effect: ΔL2 distance between ESM-2 reconstructed and original
  activations.
- Steering effect: change in argmax-predicted residue and entropy of
  predicted residue at neighbouring positions.

### Statistical Analysis Plan
- For replication (H1): report distribution of max-F1 across features;
  compare against raw-neuron and random-feature baselines using Mann-Whitney U.
- For H2: fraction of features in "high coherence × low F1" quadrant;
  bootstrapped 95% CIs.
- For H3 (ablation): paired t-test on per-protein ΔL2 of ablated vs.
  un-ablated.
- For H4 (steering): Kolmogorov-Smirnov test comparing distribution of
  predicted residues with vs. without steering; expect significant shift
  *and* concentration on specific amino acids.
- For H5: LLM-generated description's predicted activations should
  correlate (Pearson) with actual SAE activations on held-out proteins.

## Expected Outcomes

- 1,000+ features replicate concept association (F1 > 0.5 vs ≥1 concept).
- 50–500 features score high on the NFTS.
- Top-3 candidates yield plausible biological hypotheses; at least one
  is corroborated by an external database (InterPro / PROSITE /
  MobiDB / Pfam) that Swiss-Prot per-residue annotation does not capture.
- Steering produces structured residue shifts.

## Timeline
- Setup & data verification: 15 min
- ESM-2 + SAE activation extraction: 25 min
- F1 evaluation + coherence + novelty scoring: 30 min
- Causal ablation/steering: 20 min
- LLM hypothesis generation: 15 min
- Analysis + plots: 25 min
- Report writing: 30 min
- Total target: ~ 2.5 hours

## Potential Challenges
- **Memory**: 5K proteins × 250 avg residues × 10,240 latents @ float32 ≈
  50 GB. Mitigation: keep SAE features sparse, store per-protein max
  activations on disk, never the full dense matrix.
- **Pretrained SAE migration**: InterPLM checkpoint may require
  `dummy_config.yaml`; the InterPLM `load_sae_from_hf` already handles this.
- **Domain-aware F1**: InterPLM's F1 has slight quirks (recall computed at
  domain level); we adopt a simple but consistent per-residue F1 to keep the
  pipeline transparent.
- **LLM API**: If `ANTHROPIC_API_KEY` not present, fall back to OpenRouter
  or skip LLM step with documented note.

## Success Criteria
- All five experiments run to completion.
- F1 evaluation produces a reasonable distribution of feature-concept matches.
- Novelty triage identifies ≥ 3 well-defined candidate features.
- Causal ablation and steering produce statistically detectable effects.
- REPORT.md documents the pipeline, findings, and at least two example
  candidate novel features with structural / sequence interpretation.
