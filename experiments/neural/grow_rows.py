"""grow_rows.py — grow a frozen model by ADDING sparse memory rows, never by overwriting what it knows.

A transformer keeps knowledge spread over all its weights, so any update can overwrite it (Phase 1 lost
everyday ability); "no loss" was only ever checked afterwards by benchmarks. Here the base is frozen and new
knowledge goes into added memory-row layers (product keys: each token fires its top-k of n*n rows and adds
their values to the residual stream after decoder layer L):
  exact at the start  values start at zero, so the grown model IS the old model until it learns
  exact when off      rows switched off -> outputs bit-for-bit the old model's (checked after training)
  sparse              a token fires 16 of 65,536 rows per layer, so new knowledge stays out of unrelated
                      contexts as far as the keys separate them (measured, not assumed: benchmarks with rows on)
Saved as jimsai_rows.pt next to the base model; maybe_attach() loads it wherever the model is loaded
(core, reader evaluation, citation margin), so every measurement sees the same model.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

ROWS_FILE = "jimsai_rows.pt"


class GrowRows(torch.nn.Module):
    def __init__(self, d: int, n_sub: int = 256, dk: int = 128, topk: int = 16, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.Wq = torch.nn.Parameter(torch.randn(d, 2 * dk, generator=g) / math.sqrt(d))
        self.K1 = torch.nn.Parameter(torch.randn(n_sub, dk, generator=g) / math.sqrt(dk))
        self.K2 = torch.nn.Parameter(torch.randn(n_sub, dk, generator=g) / math.sqrt(dk))
        self.values = torch.nn.Parameter(torch.zeros(n_sub * n_sub, d))
        self.n_sub, self.topk, self.enabled = n_sub, topk, True

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return h
        x = F.layer_norm(h.float(), h.shape[-1:])
        q1, q2 = (x @ self.Wq).chunk(2, -1)
        t1, i1 = (q1 @ self.K1.T).topk(self.topk, -1)
        t2, i2 = (q2 @ self.K2.T).topk(self.topk, -1)
        s = (t1[..., :, None] + t2[..., None, :]).flatten(-2)
        idx = (i1[..., :, None] * self.n_sub + i2[..., None, :]).flatten(-2)
        top, j = s.topk(self.topk, -1)
        w = torch.softmax(top, -1)
        rows = idx.gather(-1, j)
        # weighted sum of the fired rows without building a (tokens x 16 x d) table: the plain gather ran out of
        # GPU memory on 16 prompts of ~3,000 tokens (v3 evaluation, 2026-10-16)
        out = F.embedding_bag(rows.reshape(-1, self.topk), self.values, per_sample_weights=w.reshape(-1, self.topk).float(),
                              mode="sum").reshape(*h.shape[:-1], -1)
        return h + out.to(h.dtype)


def attach(model, layers: list[int], n_sub: int = 256, topk: int = 16) -> list[GrowRows]:
    d = model.config.hidden_size
    dev = next(model.parameters()).device
    mods = []
    for L in layers:
        m = GrowRows(d, n_sub=n_sub, topk=topk, seed=L).to(dev)

        def hook(_mod, _inp, out, m=m):
            if isinstance(out, tuple):
                return (m(out[0]),) + tuple(out[1:])
            return m(out)
        m._handle = model.model.layers[L].register_forward_hook(hook)
        m.layer = L
        mods.append(m)
    model._jimsai_rows = mods
    return mods


def set_enabled(model, on: bool) -> None:
    for m in getattr(model, "_jimsai_rows", []):
        m.enabled = on


def save(model, out_dir: str) -> None:
    mods = model._jimsai_rows
    torch.save({"layers": [m.layer for m in mods], "n_sub": mods[0].n_sub, "topk": mods[0].topk,
                "state": [{k: v.detach().half().cpu() for k, v in m.state_dict().items()} for m in mods]},
               Path(out_dir) / ROWS_FILE)


def maybe_attach(model, path: str) -> list[GrowRows]:
    """Attach saved rows if the model directory has them (a base without rows is returned unchanged)."""
    f = Path(path) / ROWS_FILE
    if not f.exists():
        return []
    ck = torch.load(f, map_location="cpu")
    mods = attach(model, ck["layers"], ck["n_sub"], ck["topk"])
    for m, st in zip(mods, ck["state"]):
        m.load_state_dict({k: v.float() for k, v in st.items()})
    return mods
