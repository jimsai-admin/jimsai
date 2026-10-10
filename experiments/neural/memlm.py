"""memlm.py — MLM - JimsAI (Memory Large Model): small core + memory cells as rows (base + personal).

The design (decided 2026-10-10): a small neural core does composition (attention); a
large table of memory ROWS holds knowledge, and for each word only the top-k rows FIRE
(product-key memory, Lample et al. 2019; memory layers at scale, Berges et al. 2024).
Training updates only the rows that fired (sparse gradients) — the property that lets a
model keep learning live without overwriting what it knew (continual learning via sparse
memory finetuning, Lin et al. 2025) and that makes CPU learning feasible: a step touches
k of N rows, not the whole network.

  base model      core + base memory rows, learned live from a stream
  personal model  a SEPARATE table of memory rows (same keys) added on top; only it learns
                  for one person/workspace; deleting it restores the base exactly
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MemoryCells(nn.Module):
    """Product-key memory: n_sub^2 rows addressed by two sub-key sets; top-k rows fire."""

    def __init__(self, d: int, n_sub: int = 256, k: int = 32, d_key: int = 64):
        super().__init__()
        self.n_sub, self.k, self.d_key = n_sub, k, d_key
        self.n_rows = n_sub * n_sub
        self.query = nn.Linear(d, 2 * d_key)
        self.sub1 = nn.Parameter(torch.randn(n_sub, d_key) / math.sqrt(d_key))
        self.sub2 = nn.Parameter(torch.randn(n_sub, d_key) / math.sqrt(d_key))
        self.values = nn.EmbeddingBag(self.n_rows, d, mode="sum", sparse=True)  # the rows
        nn.init.normal_(self.values.weight, std=0.02)
        self.personal: nn.EmbeddingBag | None = None  # optional personal rows (same addresses)
        self.last_rows: torch.Tensor | None = None     # which rows fired (inspectable)

    def add_personal(self) -> None:
        d = self.values.weight.shape[1]
        self.personal = nn.EmbeddingBag(self.n_rows, d, mode="sum", sparse=True)
        nn.init.zeros_(self.personal.weight)  # starts as "knows nothing extra"

    def drop_personal(self) -> None:
        self.personal = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, t, d = h.shape
        q = self.query(h).view(b * t, 2, self.d_key)
        s1 = q[:, 0] @ self.sub1.T                      # (bt, n_sub)
        s2 = q[:, 1] @ self.sub2.T
        v1, i1 = s1.topk(self.k, dim=-1)
        v2, i2 = s2.topk(self.k, dim=-1)
        cand = (v1[:, :, None] + v2[:, None, :]).view(b * t, -1)        # k*k candidate rows
        idx = (i1[:, :, None] * self.n_sub + i2[:, None, :]).view(b * t, -1)
        top_v, top_j = cand.topk(self.k, dim=-1)
        rows = idx.gather(1, top_j)                                      # the k rows that fire
        w = F.softmax(top_v, dim=-1)
        self.last_rows = rows.detach()
        out = self.values(rows, per_sample_weights=w)
        if self.personal is not None:
            out = out + self.personal(rows, per_sample_weights=w)
        return out.view(b, t, d)


class Block(nn.Module):
    def __init__(self, d: int, heads: int, memory: MemoryCells | None):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.memory = memory
        self.ff = None if memory is not None else nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        a = self.ln1(x)
        x = x + self.attn(a, a, a, attn_mask=mask, need_weights=False)[0]
        m = self.ln2(x)
        return x + (self.memory(m) if self.memory is not None else self.ff(m))


class MemLM(nn.Module):
    def __init__(self, vocab: int, d: int = 192, heads: int = 4, layers: int = 2,
                 n_sub: int = 256, k: int = 32, max_len: int = 128):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.memory = MemoryCells(d, n_sub=n_sub, k=k)
        # The last block's feed-forward is replaced by memory cells (Lample et al. 2019).
        self.blocks = nn.ModuleList([Block(d, heads, self.memory if i == layers - 1 else None) for i in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.max_len = max_len

        # Output is sparse too: an adaptive softmax resolves common words in a small head
        # and only reaches into rarer word groups when needed (Grave et al., 2017).
        self.out = nn.AdaptiveLogSoftmaxWithLoss(d, vocab, cutoffs=[2000, 10000], div_value=4.0)
        for name, p in self.named_parameters():
            if p.dim() >= 2 and "values" not in name and "personal" not in name:
                nn.init.normal_(p, std=0.02)  # small start: early predictions near uniform

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        b, t = ids.shape
        x = self.embed(ids) + self.pos(torch.arange(t, device=ids.device))[None]
        mask = torch.triu(torch.full((t, t), float("-inf"), device=ids.device), diagonal=1)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.ln(x)

    def loss(self, ids: torch.Tensor) -> torch.Tensor:
        """Next-word loss over a batch of token sequences (b, t+1)."""
        h = self.hidden(ids[:, :-1])
        return self.out(h.reshape(-1, h.shape[-1]), ids[:, 1:].reshape(-1)).loss

    def target_logprobs(self, ids: torch.Tensor) -> torch.Tensor:
        """log P(next word) for each position of one sequence (1, t+1) -> (t,)."""
        h = self.hidden(ids[:, :-1])
        return self.out(h.reshape(-1, h.shape[-1]), ids[:, 1:].reshape(-1)).output

    def dense_parameters(self):
        return [p for n, p in self.named_parameters() if "values" not in n and "personal" not in n]
