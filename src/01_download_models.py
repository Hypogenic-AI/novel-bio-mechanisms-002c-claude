"""Download ESM-2-8M and the pretrained InterPLM SAE for ESM-2-8M layer 4."""
import os
import json
import time
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

OUT = Path("results")
OUT.mkdir(parents=True, exist_ok=True)

t0 = time.time()

# 1. Download InterPLM SAE for ESM-2-8M layer 4 (10240 latents).
print("Downloading InterPLM SAE for esm2-8m layer 4 ...", flush=True)
sae_normalized = hf_hub_download(
    repo_id="Elana/InterPLM-esm2-8m",
    filename="layer_4/ae_normalized.pt",
)
sae_unnorm = hf_hub_download(
    repo_id="Elana/InterPLM-esm2-8m",
    filename="layer_4/ae_unnormalized.pt",
)
print("SAE files:", sae_normalized, sae_unnorm, flush=True)

# 2. Download ESM-2-8M from HuggingFace.
print("Downloading ESM-2-8M model ...", flush=True)
esm_dir = snapshot_download(repo_id="facebook/esm2_t6_8M_UR50D")
print("ESM-2-8M directory:", esm_dir, flush=True)

# Record paths for later steps.
record = {
    "sae_layer4_normalized_path": sae_normalized,
    "sae_layer4_unnormalized_path": sae_unnorm,
    "esm2_8m_path": esm_dir,
    "elapsed_seconds": time.time() - t0,
}
with open(OUT / "model_paths.json", "w") as f:
    json.dump(record, f, indent=2)

print("Done in", round(time.time() - t0, 1), "s")
