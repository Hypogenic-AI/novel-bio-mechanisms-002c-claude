"""Minimal SAE class compatible with the pretrained InterPLM ESM-2-8M layer-4 SAE."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn as nn


class ReLUSAE(nn.Module):
    """Pre-bias + Linear-encoder + ReLU + Linear-decoder SAE.

    Matches the InterPLM normalized checkpoint:
      f(x) = ReLU( W_enc (x - b_pre) + b_enc )
      x_hat = W_dec f + b_pre
    """

    def __init__(self, activation_dim: int, dict_size: int):
        super().__init__()
        self.activation_dim = activation_dim
        self.dict_size = dict_size
        self.bias = nn.Parameter(torch.zeros(activation_dim))
        self.encoder = nn.Linear(activation_dim, dict_size, bias=True)
        self.decoder = nn.Linear(dict_size, activation_dim, bias=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.encoder(x - self.bias))

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return self.decoder(f) + self.bias

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f = self.encode(x)
        x_hat = self.decode(f)
        return x_hat, f

    @classmethod
    def from_pretrained(cls, path: str | Path, device: str = "cpu") -> "ReLUSAE":
        sd = torch.load(str(path), map_location=device, weights_only=True)
        dict_size, activation_dim = sd["encoder.weight"].shape
        m = cls(activation_dim, dict_size)
        m.load_state_dict(sd)
        m.to(device)
        m.eval()
        for p in m.parameters():
            p.requires_grad = False
        return m


# ----------------------------------------------------------------------------
# Annotation parsing helpers
# ----------------------------------------------------------------------------

# Map Swiss-Prot annotation column → feature keyword used in the row strings.
ANNOTATION_COLUMNS = [
    "Active site",
    "Binding site",
    "Disulfide bond",
    "Glycosylation",
    "Lipidation",
    "Modified residue",
    "Signal peptide",
    "Transit peptide",
    "Zinc finger",
]

# Regex to pull positions and ranges out of a Swiss-Prot annotation string.
# Matches "KEYWORD <pos>" or "KEYWORD <pos>..<pos>" (with optional trailing ;).
RANGE_RE = re.compile(r"\b(?:ACT_SITE|BINDING|DISULFID|CARBOHYD|LIPID|MOD_RES|SIGNAL|TRANSIT|ZN_FING)\s+(\d+)(?:\.\.(\d+))?")


def parse_residue_positions(annotation: str, seq_len: int) -> np.ndarray:
    """Return a boolean array of length seq_len marking annotated residues.

    The Swiss-Prot annotation strings use 1-indexed positions; we convert
    to 0-indexed numpy bool arrays. Ranges A..B are inclusive of both ends.
    """
    mask = np.zeros(seq_len, dtype=bool)
    if not isinstance(annotation, str) or not annotation:
        return mask
    for m in RANGE_RE.finditer(annotation):
        start = int(m.group(1)) - 1
        end = int(m.group(2)) - 1 if m.group(2) else start
        start = max(0, start)
        end = min(seq_len - 1, end)
        if end >= start:
            mask[start:end + 1] = True
    return mask
