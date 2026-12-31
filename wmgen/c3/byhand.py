"""One generation layer (tower.layer_forward) with its backward pass written out by hand.

When a layer's activations do not fit on the GPU, autograd runs its large matrices three times per training step: forward,
again to rebuild the graph, backward. Most of the time goes into these products, and part of the second run is not needed.
Here a layer keeps its input and the state after the attention (small), so the second run leaves out the two projections back to the
hidden size, and the outputs of the other five are kept for as many layers as fit. The normalisations, which autograd computes in
fp32 with many passes over the memory, take a few.

Values are those of tower.layer_forward up to rounding (tests/test_c3_byhand.py; on the GPU: python -m wmgen.c3.speed).
Tokens of all clips are one axis here: T = B * N. Only the silu layers of Cosmos3-Nano are covered.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

LARGE = ("q", "k", "v", "gate", "up")  # projections whose outputs the backward pass needs


@dataclass
class Trace:
    """What the forward pass of a layer leaves for its backward pass."""

    x: torch.Tensor  # input (T, D)
    mid: torch.Tensor  # after the attention (T, D)
    large: dict[str, torch.Tensor] | None  # outputs of LARGE, or None: compute them again


def kept_bytes(cfg, tokens: int) -> int:
    """Memory of Trace.large for this many tokens in bf16."""
    return 2 * tokens * (2 * cfg.inter + (cfg.heads + 2 * cfg.kv_heads) * cfg.head_dim)


def lower(lora, layer: int, name: str, dtype) -> tuple[torch.Tensor, torch.Tensor] | None:
    pair = lora.pair(layer, name) if lora is not None else None
    return None if pair is None else (pair[0].detach().to(dtype), pair[1].detach().to(dtype))


def project(h: torch.Tensor, w: torch.Tensor, pair, scale: float, onto: torch.Tensor | None = None) -> torch.Tensor:
    """h w' + scale (h a') b', added to a copy of `onto` if given."""
    y = h @ w.t() if onto is None else torch.addmm(onto, h, w.t())
    return y if pair is None else y.addmm_(h @ pair[0].t(), pair[1].t(), alpha=scale)


def project_back(g: torch.Tensor, h: torch.Tensor, w: torch.Tensor, pair, scale: float, into: torch.Tensor | None = None):
    """Gradient g of project's output -> gradient of h (added to `into` if given) and of the pair."""
    out = g @ w if into is None else into.addmm_(g, w)
    if pair is None:
        return out, None
    a, b = pair
    gb = g @ b
    return out.addmm_(gb, a, alpha=scale), ((gb.t() @ h).mul_(scale), (g.t() @ (h @ a.t())).mul_(scale))


def norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """x / rms(x) * w in the dtype of x, and x / rms(x), 1 / rms(x) in fp32."""
    s = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32).square_().div_(x.shape[-1]).add_(eps).rsqrt_()
    t = x * s
    return torch.mul(t, w, out=torch.empty_like(x)), (t, s)


def norm_back(g: torch.Tensor, saved: tuple[torch.Tensor, torch.Tensor], w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Gradient of norm's output -> gradients of x and of w."""
    t, s = saved
    p = g * t
    dot = (p @ w).unsqueeze(-1).div_(t.shape[-1])
    gw = p.flatten(0, -2).sum(0)
    r = torch.mul(g, w, out=p)
    r.addcmul_(t, dot, value=-1)
    return torch.mul(r, s, out=torch.empty_like(g)), gw


def turn(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """tower.rotate; x (B, N, heads, head_dim), cos and sin (N, 1, head_dim) or (B, N, 1, head_dim). With -sin it is undone, or
    applied to a gradient."""
    half = x.shape[-1] // 2
    out = torch.empty_like(x)
    x1, x2, o1, o2 = x[..., :half], x[..., half:], out[..., :half], out[..., half:]
    torch.mul(x1, cos[..., :half], out=o1).addcmul_(x2, sin[..., :half], value=-1)
    torch.mul(x2, cos[..., half:], out=o2).addcmul_(x1, sin[..., half:])
    return out


def mix(cfg, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, text_k: torch.Tensor, text_v: torch.Tensor) -> torch.Tensor:
    """Attention of the tokens to the text and to each other -> (T, heads * head_dim)."""
    from wmgen.c3.tower import attend  # tower uses this module

    b = len(q)
    k = torch.cat([text_k.expand(b, -1, -1, -1), k], dim=1)
    v = torch.cat([text_v.expand(b, -1, -1, -1), v], dim=1)
    return attend(q, k, v).flatten(0, 1)


def heads(cfg, b: int, large: dict[str, torch.Tensor], norms: dict[str, torch.Tensor], cos: torch.Tensor, sin: torch.Tensor):
    """Outputs of the q, k, v projections -> rotated q and k, v, and what the way back needs."""
    q, k, v = (large[n].view(b, -1, h, cfg.head_dim) for n, h in (("q", cfg.heads), ("k", cfg.kv_heads), ("v", cfg.kv_heads)))
    q, saved_q = norm(q, norms["nq"], cfg.eps)
    k, saved_k = norm(k, norms["nk"], cfg.eps)
    return turn(q, cos, sin), turn(k, cos, sin), v, saved_q, saved_k


@torch.no_grad()
def forward(cfg, x: torch.Tensor, mats: dict[str, torch.Tensor], norms: dict[str, torch.Tensor], lora, layer: int,
            text_k: torch.Tensor, text_v: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
            keep: bool = False) -> tuple[torch.Tensor, Trace]:
    """x (B, N, D) -> output (B, N, D) and the trace. keep: hold the outputs of the large projections."""
    b, n, d = x.shape
    x, cos, sin = x.reshape(-1, d), cos.unsqueeze(-2), sin.unsqueeze(-2)
    low = {m: lower(lora, layer, m, x.dtype) for m in mats}
    scale = lora.scale if lora is not None else 1.0
    large = {}
    h, _ = norm(x, norms["nin"], cfg.eps)
    for m in ("q", "k", "v"):
        large[m] = project(h, mats[m], low[m], scale)
    q, k, v, _, _ = heads(cfg, b, large, norms, cos, sin)
    mid = project(mix(cfg, q, k, v, text_k, text_v), mats["o"], low["o"], scale, onto=x)
    del q, k, v
    if not keep:
        large.clear()
    h, _ = norm(mid, norms["npost"], cfg.eps)
    for m in ("gate", "up"):
        large[m] = project(h, mats[m], low[m], scale)
    del h
    inner = F.silu(large["gate"], inplace=not keep).mul_(large["up"])
    y = project(inner, mats["down"], low["down"], scale, onto=mid)
    return y.view(b, n, d), Trace(x, mid, large if keep else None)


def add_grad(p: torch.nn.Parameter, g: torch.Tensor) -> None:
    if p.requires_grad:
        if p.grad is None:
            p.grad = g.to(p.dtype, copy=True).view_as(p)
        else:
            p.grad.add_(g.view_as(p))


def backward(cfg, g: torch.Tensor, trace: Trace, mats: dict[str, torch.Tensor], norms: dict[str, torch.Tensor], lora, layer: int,
             text_k: torch.Tensor, text_v: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Gradient g (B, N, D) of the output -> gradient of the input; adds the gradients of LoRA and norms to their .grad."""
    with torch.no_grad():
        b, n, d = g.shape
        g, cos, sin = g.reshape(-1, d), cos.unsqueeze(-2), sin.unsqueeze(-2)
        low = {m: lower(lora, layer, m, g.dtype) for m in mats}
        scale = lora.scale if lora is not None else 1.0
        large = trace.large or {}

        def back(name: str, gy: torch.Tensor, h: torch.Tensor, into: torch.Tensor | None = None) -> torch.Tensor:
            out, pair = project_back(gy, h, mats[name], low[name], scale, into)
            if pair is not None:
                for p, gp in zip(lora.pair(layer, name), pair):
                    add_grad(p, gp)
            return out

        # y = mid + down(silu(gate(h)) * up(h)), h = norm(mid)
        h, saved = norm(trace.mid, norms["npost"], cfg.eps)
        gate, up = (large.pop(m) if m in large else project(h, mats[m], low[m], scale) for m in ("gate", "up"))
        opened = F.silu(gate)
        g_inner = back("down", g, opened * up)
        g_gate = torch.ops.aten.silu_backward(up.mul_(g_inner), gate)
        g_up = opened.mul_(g_inner)
        del g_inner, gate, up
        g_h = back("up", g_up, h, back("gate", g_gate, h))
        del g_gate, g_up, opened, h
        g_mid, gw = norm_back(g_h, saved, norms["npost"])
        add_grad(norms["npost"], gw)
        g = g_mid.add_(g)
        del g_h, saved, g_mid

        # mid = x + o(attention(q, k, v)), all three from h = norm(x)
        h, saved = norm(trace.x, norms["nin"], cfg.eps)
        for m in ("q", "k", "v"):
            if m not in large:
                large[m] = project(h, mats[m], low[m], scale)
        q, k, v, saved_q, saved_k = heads(cfg, b, large, norms, cos, sin)
    leaves = [t.detach().requires_grad_(True) for t in (q, k, v)]
    with torch.enable_grad():
        mixed = mix(cfg, *leaves, text_k, text_v)
    with torch.no_grad():
        g_mixed = back("o", g, mixed.detach())
    g_q, g_k, g_v = torch.autograd.grad(mixed, leaves, g_mixed)
    with torch.no_grad():
        del mixed, g_mixed, leaves, q, k, v
        large.clear()
        g_q, gw = norm_back(turn(g_q, cos, -sin), saved_q, norms["nq"])
        add_grad(norms["nq"], gw)
        g_k, gw = norm_back(turn(g_k, cos, -sin), saved_k, norms["nk"])
        add_grad(norms["nk"], gw)
        g_h = None
        for m, gy in (("q", g_q), ("k", g_k), ("v", g_v)):
            g_h = back(m, gy.reshape(b * n, -1), h, g_h)
        g_x, gw = norm_back(g_h, saved, norms["nin"])
        add_grad(norms["nin"], gw)
        return g_x.add_(g).view(b, n, d)
