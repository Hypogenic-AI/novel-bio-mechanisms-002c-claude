# Datasets

This directory holds datasets used in the project. Large/full files are excluded
from git via `.gitignore`; only small samples and download scripts are tracked.

## 1. Swiss-Prot (UniProtKB reviewed) — `swissprot/`

**Source**: UniProt REST API (https://rest.uniprot.org/uniprotkb/stream)

Sequence and rich functional annotations for ~571K manually curated proteins.
This is the standard dataset for evaluating PLM features against known biological
concepts (used in InterPLM and Adams et al.).

### Files

| File | Description | Tracked in git? |
|------|-------------|------|
| `sample_annotated.tsv.gz` | Full Swiss-Prot reviewed proteins length 50-400 with 20 annotation columns (~110MB compressed, ~570k records) | No |
| `subset_5k_proteins.tsv` | First 5,001 records of above as plain TSV (~10MB) | No |
| `subset_5k.fasta` | Same 5K proteins as FASTA, filtered to length 20-1022 (~1.6MB) | No |
| `dense_annotated_subset.tsv` | 500 proteins richly annotated with ≥3 annotation features (~1.1MB) | Yes (sample) |
| `download.sh` | Re-downloads the full file from UniProt | Yes |

### Annotation columns

`Entry, Reviewed, Protein names, Length, Sequence, EC number, Active site,
Binding site, Cofactor, Disulfide bond, Glycosylation, Lipidation, Modified
residue, Signal peptide, Transit peptide, Zinc finger, Function [CC],
Domain [FT], Motif, Region`

These are the "Swiss-Prot concept labels" that papers (InterPLM, Adams et al.)
align SAE features against.

### Re-download / refresh

```bash
bash datasets/swissprot/download.sh
```

### Loading

```python
import pandas as pd
df = pd.read_csv("datasets/swissprot/subset_5k_proteins.tsv", sep="\t",
                 dtype=str, keep_default_na=False)
print(df.columns.tolist())
print(df.iloc[0])
```

For SAE training, embedding generation, and analysis, use the FASTA file
`subset_5k.fasta` (filter applied: 20 ≤ length ≤ 1022).

## 2. Downstream / additional task data (download instructions)

The papers use these additional datasets — not pre-downloaded here, but available
via standard sources. Use them only if the experiment requires evaluation on
downstream protein property prediction.

| Dataset | Source | Used by | Loader |
|---|---|---|---|
| UniRef50 (5M sample) | https://www.uniprot.org/help/uniref | InterPLM (SAE training) | FASTA file via `wget` |
| TAPE Secondary Structure | https://github.com/songlab-cal/tape | Adams et al. (residue-level probe) | HuggingFace `tape_dataset` or direct |
| DeepLoc subcellular localization | http://www.cbs.dtu.dk/services/DeepLoc/data.php | Adams et al. | Direct |
| Meltome Atlas (FLIP thermostability) | https://github.com/J-SNACKKB/FLIP | Adams et al. | FLIP repo |
| InterPro families | https://www.ebi.ac.uk/interpro/download | Adams et al. (family specificity) | EBI download |
| ProteinGym (variant effect) | https://github.com/OATML-Markslab/ProteinGym | Variant effect work | HuggingFace |

### Quick install via HuggingFace `datasets`

```python
from datasets import load_dataset
# Sample: GLUE-style secondary structure dataset
# (TAPE secondary structure is mirrored at huggingface)
ds = load_dataset("LucasNDelorme/secondary_structure_3", split="test")
```

## 3. Pretrained SAE checkpoints (model "data")

These aren't sequence datasets but are pretrained checkpoints needed for many
experiments. Downloadable through HuggingFace:

| Model | HuggingFace | Loader |
|---|---|---|
| InterPLM SAE on ESM-2-8M (layers 1-6) | `Elana/InterPLM-esm2-8m` | `interplm.sae.inference.load_sae_from_hf("esm2-8m", layer)` |
| InterPLM SAE on ESM-2-650M (layers 1,9,18,24,30,33) | `Elana/InterPLM-esm2-650m` | `interplm.sae.inference.load_sae_from_hf("esm2-650m", layer)` |
| Adams et al. InterProt SAEs (ESM-2-650M residual stream) | https://github.com/etowahadams/interprot (model_weights link) | See repo |
| SAEFold (Reticular) Matryoshka SAE on ESM-2-3B | https://huggingface.co/reticularai/saefold | See `code/reticular-sae/` |

These give immediate access to *trained* sparse features without needing to
train from scratch — useful for the discovery experiments planned here.

## Notes

- Sequences are filtered to length ≤ 1022 for ESM-2 compatibility (BOS+EOS+seq ≤ 1024).
- For "novel mechanism" discovery, use proteins **with rich annotations** in
  Swiss-Prot to detect which SAE features fall outside annotated regions yet
  exhibit consistent activation patterns.
