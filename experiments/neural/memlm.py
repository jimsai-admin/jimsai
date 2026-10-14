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

    def __init__(self, d: int, n_sub: int = 256, k: int = 32, d_key: int = 64,
                 heads: int = 1, qnorm: bool = False):
        super().__init__()
        self.n_sub, self.k, self.d_key, self.heads = n_sub, k, d_key, heads
        self.n_rows = n_sub * n_sub
        # Row utilisation (Lample et al. 2019): several query heads over the same rows, and a
        # normalised query. LayerNorm, not BatchNorm: a sentence's rows must not depend on the
        # rest of its batch (live one-sentence learning, exact unlearning by replay).
        self.query = nn.Linear(d, heads * 2 * d_key)
        self.qnorm = nn.LayerNorm(2 * d_key) if qnorm else None
        if heads == 1:
            self.sub1 = nn.Parameter(torch.randn(n_sub, d_key) / math.sqrt(d_key))
            self.sub2 = nn.Parameter(torch.randn(n_sub, d_key) / math.sqrt(d_key))
        else:
            self.sub1 = nn.Parameter(torch.randn(heads, n_sub, d_key) / math.sqrt(d_key))
            self.sub2 = nn.Parameter(torch.randn(heads, n_sub, d_key) / math.sqrt(d_key))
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
        H = self.heads
        q = self.query(h).view(b * t * H, 2 * self.d_key)
        if self.qnorm is not None:
            q = self.qnorm(q)
        q = q.view(b * t, H, 2, self.d_key)
        sub1 = self.sub1 if H > 1 else self.sub1[None]
        sub2 = self.sub2 if H > 1 else self.sub2[None]
        s1 = torch.einsum("nhd,hsd->nhs", q[:, :, 0], sub1)            # (bt, H, n_sub)
        s2 = torch.einsum("nhd,hsd->nhs", q[:, :, 1], sub2)
        v1, i1 = s1.topk(self.k, dim=-1)
        v2, i2 = s2.topk(self.k, dim=-1)
        cand = (v1[..., :, None] + v2[..., None, :]).view(b * t, H, -1)  # k*k candidates per head
        idx = (i1[..., :, None] * self.n_sub + i2[..., None, :]).view(b * t, H, -1)
        top_v, top_j = cand.topk(self.k, dim=-1)
        rows = idx.gather(2, top_j).view(b * t, H * self.k)              # the rows that fire
        w = F.softmax(top_v, dim=-1).view(b * t, H * self.k)
        self.last_rows = rows.detach()
        out = self.values(rows, per_sample_weights=w)
        if self.personal is not None:
            out = out + self.personal(rows, per_sample_weights=w)
        return out.view(b, t, d)


class Block(nn.Module):
    def __init__(self, d: int, heads: int, memory: MemoryCells | None, dropout: float = 0.0):
        super().__init__()
        self.drop = nn.Dropout(dropout)                 # residual dropout (off at eval)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.memory = memory
        self.ff = None if memory is not None else nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    # Fast attention (PyTorch scaled_dot_product_attention) computed with the SAME weights as
    # nn.MultiheadAttention: same function, faster kernels. False = the original path (for checks).
    fast_attention = True

    def attend(self, a: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not Block.fast_attention:
            return self.attn(a, a, a, attn_mask=mask, need_weights=False)[0]
        b, t, d = a.shape
        h = self.attn.num_heads
        q, k, v = F.linear(a, self.attn.in_proj_weight, self.attn.in_proj_bias).chunk(3, dim=-1)
        q, k, v = (z.view(b, t, h, d // h).transpose(1, 2) for z in (q, k, v))
        m = mask.view(b, h, t, t) if mask.dim() == 3 else mask
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=m.to(q.dtype))
        return self.attn.out_proj(o.transpose(1, 2).reshape(b, t, d))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        a = self.ln1(x)
        x = x + self.drop(self.attend(a, mask))
        m = self.ln2(x)
        return x + self.drop(self.memory(m) if self.memory is not None else self.ff(m))


class MemLM(nn.Module):
    def __init__(self, vocab: int, d: int = 192, heads: int = 4, layers: int = 2,
                 n_sub: int = 256, k: int = 32, max_len: int = 128,
                 mem_heads: int = 1, qnorm: bool = False, pos: str = "learned", dropout: float = 0.0):
        super().__init__()
        self.dropout = dropout
        self.embed = nn.Embedding(vocab, d)
        # Positions: "learned" embeddings (only as long as training windows), or ALiBi
        # (Press et al. 2022): a distance penalty in attention, no position table, so a model
        # trained on short windows can read longer ones.
        self.pos_kind, self.heads = pos, heads
        self.pos = nn.Embedding(max_len, d) if pos == "learned" else None
        if pos == "alibi":
            self.register_buffer("slopes", torch.tensor([2 ** (-8 * (h + 1) / heads) for h in range(heads)]), persistent=False)
        self.memory = MemoryCells(d, n_sub=n_sub, k=k, heads=mem_heads, qnorm=qnorm)
        # The last block's feed-forward is replaced by memory cells (Lample et al. 2019).
        self.blocks = nn.ModuleList([Block(d, heads, self.memory if i == layers - 1 else None, dropout) for i in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.max_len = max_len

        # Output is sparse too: an adaptive softmax resolves common words in a small head
        # and only reaches into rarer word groups when needed (Grave et al., 2017).
        self.out = nn.AdaptiveLogSoftmaxWithLoss(d, vocab, cutoffs=[2000, 10000], div_value=4.0)
        for name, p in self.named_parameters():
            if p.dim() >= 2 and "values" not in name and "personal" not in name:
                nn.init.normal_(p, std=0.02)  # small start: early predictions near uniform

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.embed.weight.device)          # callers may pass CPU tensors
        b, t = ids.shape
        causal = torch.triu(torch.full((t, t), float("-inf"), device=ids.device), diagonal=1)
        if self.pos is not None:
            x = self.embed(ids) + self.pos(torch.arange(t, device=ids.device))[None]
            mask = causal
        else:
            x = self.embed(ids)
            ar = torch.arange(t, device=ids.device)
            dist = (ar[:, None] - ar[None, :]).clamp(min=0).float()          # how far back each key is
            mask = (causal[None] - self.slopes[:, None, None] * dist[None])  # (heads, t, t)
            mask = mask.repeat(b, 1, 1)                                       # (b*heads, t, t)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.ln(x)

    @torch.no_grad()
    def before_memory(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Everything the memory block's rows cannot change: the residual stream entering the
        memory sublayer and its normalised input. The memory block is the LAST block, so for
        learning personal rows this is computed once instead of on every step (exactly)."""
        ids = ids.to(self.embed.weight.device)
        b, t = ids.shape
        causal = torch.triu(torch.full((t, t), float("-inf"), device=ids.device), diagonal=1)
        if self.pos is not None:
            x, mask = self.embed(ids) + self.pos(torch.arange(t, device=ids.device))[None], causal
        else:
            x = self.embed(ids)
            ar = torch.arange(t, device=ids.device)
            dist = (ar[:, None] - ar[None, :]).clamp(min=0).float()
            mask = (causal[None] - self.slopes[:, None, None] * dist[None]).repeat(b, 1, 1)
        for blk in self.blocks[:-1]:
            x = blk(x, mask)
        last = self.blocks[-1]
        x = x + last.drop(last.attend(last.ln1(x), mask))
        return x, last.ln2(x)

    def loss_after_memory(self, resid: torch.Tensor, m: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """The next-word loss given before_memory()'s output: memory rows -> norm -> output."""
        last = self.blocks[-1]
        h = self.ln(resid + last.drop(last.memory(m)))
        return self.out(h.reshape(-1, h.shape[-1]), targets.reshape(-1).to(h.device)).loss

    def loss(self, ids: torch.Tensor) -> torch.Tensor:
        """Next-word loss over a batch of token sequences (b, t+1)."""
        ids = ids.to(self.embed.weight.device)
        h = self.hidden(ids[:, :-1])
        return self.out(h.reshape(-1, h.shape[-1]), ids[:, 1:].reshape(-1)).loss

    def target_logprobs(self, ids: torch.Tensor) -> torch.Tensor:
        """log P(next word) for each position of one sequence (1, t+1) -> (t,)."""
        ids = ids.to(self.embed.weight.device)
        h = self.hidden(ids[:, :-1])
        return self.out(h.reshape(-1, h.shape[-1]), ids[:, 1:].reshape(-1)).output

    def grow(self, n_new: int) -> None:
        """Add n_new layers WITHOUT changing what the model computes (function-preserving growth).

        Each new block's output projections start at zero, so it adds exactly 0 to the residual
        stream: the grown model gives bit-identical predictions, keeps everything it learned, and
        the new layers then learn on top (cf. Net2Net, Chen et al. 2016; progressive stacking,
        Gong et al. 2019). New blocks go before the memory block, which stays last."""
        d = self.embed.weight.shape[1]
        dev = self.embed.weight.device
        new_blocks = []
        for _ in range(n_new):
            blk = Block(d, self.heads, None, getattr(self, "dropout", 0.0)).to(dev)
            for name, prm in blk.named_parameters():
                if prm.dim() >= 2:
                    nn.init.normal_(prm, std=0.02)
            with torch.no_grad():
                blk.attn.out_proj.weight.zero_()
                blk.attn.out_proj.bias.zero_()
                blk.ff[2].weight.zero_()
                blk.ff[2].bias.zero_()
            new_blocks.append(blk)
        blocks = list(self.blocks)
        self.blocks = nn.ModuleList(blocks[:-1] + new_blocks + blocks[-1:])

    def dense_parameters(self):
        return [p for n, p in self.named_parameters() if "values" not in n and "personal" not in n]


def load_checkpoint(path, default_vocab: dict | None = None):
    """(model, vocab, checkpoint) with the checkpoint's own vocabulary and shape when saved."""
    ck = torch.load(path, map_location="cpu")
    vocab = ck.get("vocab") or default_vocab
    cfg = ck.get("config", {})
    m = MemLM(len(vocab), d=cfg.get("d", 192), max_len=cfg.get("max_len", 128), layers=cfg.get("layers", 2), k=cfg.get("k", 32),
              mem_heads=cfg.get("mem_heads", 1), qnorm=cfg.get("qnorm", False), pos=cfg.get("pos", "learned"),
              dropout=cfg.get("dropout", 0.0))
    m.load_state_dict(ck["state"])
    m.eval()
    if torch.cuda.is_available():
        m = m.cuda()
    return m, vocab, ck
