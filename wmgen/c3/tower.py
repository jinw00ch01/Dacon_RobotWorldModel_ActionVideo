"""Generation pathway of Cosmos3 on its own, with cached text keys/values, LoRA and streamed or resident weights.

Every decoder layer of diffusers' Cosmos3OmniTransformer holds two weight sets. The understanding set reads the text
causally and never attends to video or action tokens, so for a fixed prompt its keys and values are constants. They are
computed once (build_text_cache); after that only the generation set is needed, 6.95B of Nano's 15.2B parameters.

The layer weights either stay on the GPU (ResidentStore) or live in RAM and are copied ahead of use, a few layers at a
time (StreamStore), which is how an 8GB card can train LoRA on the unquantised bf16 model. Training runs layer by layer:
forward without a graph, then backward with recomputation, so the order of weight copies is known. The backward pass of a
Nano layer is written out in wmgen.c3.byhand, which has to compute less again than autograd.

Checked against diffusers' own forward pass in tests/test_c3_tower.py.
"""
from __future__ import annotations

import json
import math
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import get_timestep_embedding
from diffusers.models.transformers.transformer_cosmos3 import Cosmos3VLTextRotaryEmbedding
from diffusers.pipelines.cosmos.pipeline_cosmos3_omni import get_3d_mrope_ids_text_tokens, get_3d_mrope_ids_vae_tokens

from wmgen.c3 import byhand

ACTION_STEPS = 16
FPS = 6.0  # frame rate of the training videos
TEMPORAL = 4  # VAE frames per latent frame


@dataclass(frozen=True)
class C3Config:
    hidden: int = 4096
    inter: int = 12288
    heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    layers: int = 36
    act: str = "silu"
    eps: float = 1e-6
    qk_norm_for_text: bool = True
    und_k_norm_for_gen: bool = False
    rope_theta: float = 5e6
    rope_axes: tuple[int, int, int] = (24, 20, 20)
    base_fps: float = 24.0
    margin: int = 15000
    latent_channels: int = 48
    patch: int = 2
    action_dim: int = 64
    timestep_scale: float = 0.001
    vocab: int = 151936

    @classmethod
    def from_json(cls, path: Path) -> "C3Config":
        c = json.loads(Path(path).read_text(encoding="utf-8"))
        axes = c.get("rope_axes_dim") or (c.get("rope_scaling") or {}).get("mrope_section", [24, 20, 20])
        return cls(hidden=c["hidden_size"], inter=c["intermediate_size"], heads=c["num_attention_heads"],
                   kv_heads=c["num_key_value_heads"], head_dim=c["head_dim"], layers=c["num_hidden_layers"],
                   act=c.get("hidden_act", "silu"), eps=c["rms_norm_eps"], qk_norm_for_text=c.get("qk_norm_for_text", True),
                   und_k_norm_for_gen=c.get("use_und_k_norm_for_gen", False), rope_theta=c["rope_theta"],
                   rope_axes=tuple(axes), base_fps=float(c.get("base_fps", 24)),
                   margin=c.get("unified_3d_mrope_temporal_modality_margin", 15000),
                   latent_channels=c["latent_channel"], patch=c["latent_patch_size"], action_dim=c.get("action_dim") or 64,
                   timestep_scale=c.get("timestep_scale", 0.001), vocab=c["vocab_size"])

    def matrices(self) -> dict[str, tuple[str, tuple[int, int]]]:
        """short name -> (checkpoint suffix, (out, in)) of the large generation weights of one layer, in buffer order."""
        d, a, k = self.hidden, self.heads * self.head_dim, self.kv_heads * self.head_dim
        m = {"q": ("self_attn.add_q_proj.weight", (a, d)), "k": ("self_attn.add_k_proj.weight", (k, d)),
             "v": ("self_attn.add_v_proj.weight", (k, d)), "o": ("self_attn.to_add_out.weight", (d, a))}
        if self.act == "silu":
            m["gate"] = ("mlp_moe_gen.gate_proj.weight", (self.inter, d))
        m["up"] = ("mlp_moe_gen.up_proj.weight", (self.inter, d))
        m["down"] = ("mlp_moe_gen.down_proj.weight", (d, self.inter))
        return m

    def norms(self) -> dict[str, tuple[str, int]]:
        return {"nq": ("self_attn.norm_added_q.weight", self.head_dim), "nk": ("self_attn.norm_added_k.weight", self.head_dim),
                "nin": ("input_layernorm_moe_gen.weight", self.hidden),
                "npost": ("post_attention_layernorm_moe_gen.weight", self.hidden)}

    def layer_numel(self) -> int:
        return sum(math.prod(s) for _, s in self.matrices().values())


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return (h * weight.float()).to(x.dtype)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x (B, N, heads, head_dim); cos, sin (N, head_dim), or (B, N, head_dim) if they differ between the clips."""
    half = x.shape[-1] // 2
    turned = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos.unsqueeze(-2) + turned * sin.unsqueeze(-2)


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False) -> torch.Tensor:
    """q (B, N, heads, d), k and v (B, M, kv_heads, d) -> (B, N, heads * d); key/value heads are shared in groups."""
    groups = q.shape[2] // k.shape[2]
    if groups > 1:
        b, m, h, d = k.shape
        k = k[:, :, :, None].expand(b, m, h, groups, d).reshape(b, m, h * groups, d)
        v = v[:, :, :, None].expand(b, m, h, groups, d).reshape(b, m, h * groups, d)
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal)
    return out.transpose(1, 2).flatten(2)


class LoraSet(nn.Module):
    """LoRA pairs for the chosen matrices of every layer: fp32 parameters, applied in the compute dtype."""

    def __init__(self, cfg: C3Config, rank: int, alpha: float | None = None, targets: tuple[str, ...] | None = None):
        super().__init__()
        shapes = {n: s for n, (_, s) in cfg.matrices().items()}
        self.targets = tuple(targets or shapes)
        self.rank, self.scale = rank, (alpha if alpha is not None else rank) / rank
        self.a, self.b = nn.ParameterDict(), nn.ParameterDict()
        for i in range(cfg.layers):
            for n in self.targets:
                out, inp = shapes[n]
                self.a[f"{i}_{n}"] = nn.Parameter(torch.randn(rank, inp) / math.sqrt(inp))  # same step size per rank at any rank
                self.b[f"{i}_{n}"] = nn.Parameter(torch.zeros(out, rank))

    def pair(self, layer: int, name: str):
        key = f"{layer}_{name}"
        return (self.a[key], self.b[key]) if name in self.targets else None


def layer_forward(cfg: C3Config, x: torch.Tensor, mats: dict[str, torch.Tensor], norms: dict[str, torch.Tensor],
                  lora: LoraSet | None, layer: int, text_k: torch.Tensor, text_v: torch.Tensor,
                  cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """One generation-pathway layer. x (B, N, D); text_k, text_v (1, L, kv_heads, head_dim) from build_text_cache."""

    def lin(h: torch.Tensor, name: str) -> torch.Tensor:
        y = F.linear(h, mats[name])
        pair = lora.pair(layer, name) if lora is not None else None
        if pair is not None:
            a, b = pair
            y = y + F.linear(F.linear(h, a.to(h.dtype)), b.to(h.dtype)) * lora.scale
        return y

    b, n, _ = x.shape
    h = rms_norm(x, norms["nin"], cfg.eps)
    q = rms_norm(lin(h, "q").view(b, n, cfg.heads, cfg.head_dim), norms["nq"], cfg.eps)
    k = rms_norm(lin(h, "k").view(b, n, cfg.kv_heads, cfg.head_dim), norms["nk"], cfg.eps)
    v = lin(h, "v").view(b, n, cfg.kv_heads, cfg.head_dim)
    q, k = rotate(q, cos, sin), rotate(k, cos, sin)
    k = torch.cat([text_k.expand(b, -1, -1, -1), k], dim=1)
    v = torch.cat([text_v.expand(b, -1, -1, -1), v], dim=1)
    x = x + lin(attend(q, k, v), "o")
    h = rms_norm(x, norms["npost"], cfg.eps)
    if cfg.act == "silu":
        return x + lin(F.silu(lin(h, "gate")) * lin(h, "up"), "down")
    return x + lin(F.relu(lin(h, "up")).square(), "down")


# ---------------------------------------------------------------------------------------------------------------------
# where the layer weights live


def views(cfg: C3Config, flat: torch.Tensor) -> dict[str, torch.Tensor]:
    out, at = {}, 0
    for name, (_, shape) in cfg.matrices().items():
        n = math.prod(shape)
        out[name] = flat[at : at + n].view(shape)
        at += n
    return out


class ResidentStore:
    """Every layer's weights on the compute device."""

    def __init__(self, cfg: C3Config, flats: list[torch.Tensor], device):
        self.cfg = cfg
        self.views = [views(cfg, f.to(device)) for f in flats]

    def plan(self, order: list[int]) -> None:
        self.order, self.pos = list(order), 0

    def get(self) -> dict[str, torch.Tensor]:
        return self.views[self.order[self.pos]]

    def done(self) -> None:
        self.pos += 1


class StreamStore:
    """Layer weights in RAM; the next ones are copied to a few GPU slots while the current layer computes.

    Pinned buffers are copied directly. Pageable ones (or lists of memory-mapped matrices) go through two pinned
    staging buffers filled by a background thread, so only 0.8GB has to be pinned. flats may repeat the same buffer
    for several layers (bench).
    """

    def __init__(self, cfg: C3Config, flats: list, device, slots: int = 3):
        self.cfg, self.flats, self.device = cfg, flats, torch.device(device)
        n = cfg.layer_numel()
        self.stream = torch.cuda.Stream(self.device)
        self.slots = [torch.empty(n, dtype=torch.bfloat16, device=self.device) for _ in range(slots)]
        self.views = [views(cfg, s) for s in self.slots]
        self.holds: list[int | None] = [None] * slots
        self.loaded = [torch.cuda.Event() for _ in range(slots)]
        self.released: list[torch.cuda.Event | None] = [None] * slots
        self.pending: list[Future | None] = [None] * slots
        self.direct = all(isinstance(f, torch.Tensor) and f.is_pinned() for f in {id(f): f for f in flats}.values())
        if not self.direct:
            self.staging = [torch.empty(n, dtype=torch.bfloat16, pin_memory=True) for _ in range(2)]
            self.staged: list[torch.cuda.Event | None] = [None, None]
            self.turn = 0
            self.pool = ThreadPoolExecutor(1)
        self.order: list[int] = []
        self.pos = 0

    def plan(self, order: list[int]) -> None:
        self.order, self.pos = list(order), 0
        self._prefetch()

    def _send(self, s: int, source: torch.Tensor) -> None:
        with torch.cuda.stream(self.stream):
            if self.released[s] is not None:  # the layer computed from this slot must be finished first
                self.stream.wait_event(self.released[s])
            self.slots[s].copy_(source, non_blocking=True)
            self.loaded[s].record(self.stream)

    def _stage_and_send(self, s: int, layer: int) -> None:
        j, self.turn = self.turn, 1 - self.turn
        if self.staged[j] is not None:
            self.staged[j].synchronize()  # the earlier copy out of this staging buffer is done
        flat = self.flats[layer]
        if isinstance(flat, torch.Tensor):
            self.staging[j].copy_(flat)
        else:
            at = 0
            for m in flat:
                self.staging[j][at : at + m.numel()].copy_(m.reshape(-1))
                at += m.numel()
        self._send(s, self.staging[j])
        self.staged[j] = torch.cuda.Event()
        self.staged[j].record(self.stream)

    def _prefetch(self) -> None:
        window = self.order[self.pos : self.pos + len(self.slots)]
        for layer in window:
            if layer in self.holds:
                continue
            free = [s for s, h in enumerate(self.holds) if h not in window]
            if not free:
                return
            s = free[0]
            self.holds[s] = layer
            if self.direct:
                self._send(s, self.flats[layer])
            else:
                self.pending[s] = self.pool.submit(self._stage_and_send, s, layer)

    def get(self) -> dict[str, torch.Tensor]:
        s = self.holds.index(self.order[self.pos])
        if self.pending[s] is not None:
            self.pending[s].result()
            self.pending[s] = None
        torch.cuda.current_stream(self.device).wait_event(self.loaded[s])
        return self.views[s]

    def done(self) -> None:
        s = self.holds.index(self.order[self.pos])
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.device))
        self.released[s] = event
        self.pos += 1
        self._prefetch()


# ---------------------------------------------------------------------------------------------------------------------
# text cache and the model


@torch.no_grad()
def build_text_cache(cfg: C3Config, read, input_ids: list[int], device, dtype) -> dict[str, torch.Tensor]:
    """Keys and values of the understanding pathway for one prompt: {"k", "v"} (layers, L, kv_heads, head_dim).

    read(name) returns one checkpoint tensor. Layers are loaded one at a time.
    """
    ids = torch.tensor(input_ids, dtype=torch.long)
    x = read("embed_tokens.weight")[ids].to(device, dtype)[None]
    rope = Cosmos3VLTextRotaryEmbedding(cfg.head_dim, cfg.rope_theta, cfg.rope_axes)
    pos, _ = get_3d_mrope_ids_text_tokens(len(input_ids), 0, use_float_positions=True)
    cos, sin = (t.squeeze(0) for t in rope(pos.unsqueeze(1).to(device), device, dtype))
    keys, vals = [], []
    for i in range(cfg.layers):
        w = lambda s: read(f"layers.{i}.{s}.weight").to(device, dtype)
        h = rms_norm(x, w("input_layernorm"), cfg.eps)
        q = F.linear(h, w("self_attn.to_q")).view(1, -1, cfg.heads, cfg.head_dim)
        k = F.linear(h, w("self_attn.to_k")).view(1, -1, cfg.kv_heads, cfg.head_dim)
        v = F.linear(h, w("self_attn.to_v")).view(1, -1, cfg.kv_heads, cfg.head_dim)
        if cfg.qk_norm_for_text:
            q, k = rms_norm(q, w("self_attn.norm_q"), cfg.eps), rms_norm(k, w("self_attn.norm_k"), cfg.eps)
        for_gen = rms_norm(k, w("self_attn.k_norm_und_for_gen"), cfg.eps) if cfg.und_k_norm_for_gen and not cfg.qk_norm_for_text else k
        keys.append(rotate(for_gen, cos, sin)[0].cpu())
        vals.append(v[0].cpu())
        x = x + F.linear(attend(rotate(q, cos, sin), rotate(k, cos, sin), v, causal=True), w("self_attn.to_out"))
        h = rms_norm(x, w("post_attention_layernorm"), cfg.eps)
        if cfg.act == "silu":
            x = x + F.linear(F.silu(F.linear(h, w("mlp.gate_proj"))) * F.linear(h, w("mlp.up_proj")), w("mlp.down_proj"))
        else:
            x = x + F.linear(F.relu(F.linear(h, w("mlp.up_proj"))).square(), w("mlp.down_proj"))
    return {"k": torch.stack(keys), "v": torch.stack(vals)}


def patchify(x: torch.Tensor, p: int) -> torch.Tensor:
    """(B, C, T, H, W) -> (B, T H W / p^2, p^2 C)."""
    b, c, t, h, w = x.shape
    x = x.view(b, c, t, h // p, p, w // p, p)
    return torch.einsum("bcthpwq->bthwpqc", x).reshape(b, -1, p * p * c)


class GenModel(nn.Module):
    """Velocity prediction for the noisy latent frames given a clean first latent frame and 16 action steps.

    Trainable: LoRA, the action input projection, and (train_small) the norms and the input/output projections, which
    are fp32 parameters. The large layer matrices are not parameters; they come from the store.
    """

    def __init__(self, cfg: C3Config, store, small: dict[str, torch.Tensor], text: dict[str, torch.Tensor], text_len: int,
                 action_features: int, lora: LoraSet | None, dtype=torch.bfloat16, train_small: bool = False,
                 action_init: dict[str, torch.Tensor] | None = None, joint: bool = False, rough_numbers: int = 0):
        super().__init__()
        self.cfg, self.store, self.lora, self.dtype = cfg, store, lora, dtype
        self.by_hand = cfg.act == "silu"  # wmgen.c3.byhand; False: the same with autograd
        self.text_len = text_len
        self.register_buffer("text_k", text["k"].to(dtype), persistent=False)
        self.register_buffer("text_v", text["v"].to(dtype), persistent=False)
        self.small = nn.ParameterDict({k.replace(".", "/"): nn.Parameter(v.float().clone(), requires_grad=train_small)
                                       for k, v in small.items()})
        self.act_in = nn.Linear(action_features, cfg.hidden)
        nn.init.zeros_(self.act_in.weight)
        nn.init.zeros_(self.act_in.bias)
        if action_init is not None:
            self.act_in.weight.data.copy_(action_init["weight"])
            self.act_in.bias.data.copy_(action_init["bias"])
        self.act_out = None  # joint: the actions can also be noisy, and are then predicted together with the video
        if joint:
            self.act_out = nn.Linear(cfg.hidden, action_features)
            nn.init.zeros_(self.act_out.weight)
            nn.init.zeros_(self.act_out.bias)
        self.rough_in = None  # for the numbers that wmgen.c3.guide gives for every video token
        if rough_numbers:
            self.rough_in = nn.Linear(rough_numbers, cfg.hidden, bias=False)
            nn.init.zeros_(self.rough_in.weight)
        self._rope_key, self._rope = None, None

    def s(self, name: str) -> torch.Tensor:
        return self.small[name.replace(".", "/")]

    def norms(self, i: int) -> dict[str, torch.Tensor]:
        return {n: self.s(f"layers.{i}.{suffix}") for n, (suffix, _) in self.cfg.norms().items()}

    def rope(self, t: int, h: int, w: int, fps: float, device):
        """cos, sin for the video tokens followed by the action tokens, as Cosmos3OmniPipeline lays them out."""
        key = (t, h, w, fps, str(device))
        if key != self._rope_key:
            c = self.cfg
            offset = self.text_len + c.margin
            vid, _ = get_3d_mrope_ids_vae_tokens(t, h, w, offset, True, fps=fps, base_fps=c.base_fps,
                                                 temporal_compression_factor=TEMPORAL)
            act, _ = get_3d_mrope_ids_vae_tokens(ACTION_STEPS, 1, 1, offset, True, fps=fps, base_fps=c.base_fps,
                                                 temporal_compression_factor=1, base_temporal_compression_factor=TEMPORAL,
                                                 start_frame_offset=1)
            emb = Cosmos3VLTextRotaryEmbedding(c.head_dim, c.rope_theta, c.rope_axes)
            pos = torch.cat([vid, act], dim=1).unsqueeze(1).to(device)
            self._rope = tuple(x.squeeze(0) for x in emb(pos, device, self.dtype))
            self._rope_key = key
        return self._rope

    def places(self, t: int, h: int, w: int, fps: float, device, piece: tuple[tuple[int, int], torch.Tensor] | None = None):
        """cos, sin of the tokens of clips of t x h x w. piece: ((H, W), corner (B, 2)), all in tokens, if every clip is a part of a picture
        of H x W whose upper left token is at `corner` (wmgen.c3.window). Its tokens have the places that they have in there."""
        if piece is None:
            return self.rope(t, h, w, fps, device)
        (height, width), corner = piece
        cos, sin = self.rope(t, height, width, fps, device)
        rows, columns = (corner[:, k, None].to(device) + torch.arange(n, device=device) for k, n in enumerate((h, w)))  # (B, h), (B, w)
        frames = torch.arange(t, device=device)[None, :, None, None] * height * width
        video = (frames + rows[:, None, :, None] * width + columns[:, None, None, :]).flatten(1)
        actions = torch.arange(len(cos) - ACTION_STEPS, len(cos), device=device).expand(len(corner), -1)
        index = torch.cat([video, actions], dim=1)
        return cos[index], sin[index]

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        return patchify(x, self.cfg.patch)

    def unpatchify(self, x: torch.Tensor, t: int, h: int, w: int) -> torch.Tensor:
        p, c = self.cfg.patch, self.cfg.latent_channels
        x = x.view(-1, t, h, w, p, p, c)
        return torch.einsum("bthwpqc->bcthpwq", x).reshape(-1, c, t, h * p, w * p)

    def embed(self, xt: torch.Tensor, sigma: torch.Tensor, feats: torch.Tensor, noisy: torch.Tensor | None = None,
              rough: torch.Tensor | None = None) -> torch.Tensor:
        """Input tokens (B, N, D). xt: latents whose frame 0 is clean; sigma (B,) in 0..1; feats (B, 16, F); noisy (B,)
        bool: clips whose feats carry noise at the same level as the video, which the timestep embedding tells the model;
        rough (B, video tokens, numbers): see wmgen.c3.guide."""
        c, d = self.cfg, self.dtype
        t, h, w = xt.shape[2], xt.shape[3] // c.patch, xt.shape[4] // c.patch
        tok = F.linear(self.patchify(xt).to(d), self.s("proj_in.weight").to(d), self.s("proj_in.bias").to(d))
        emb = get_timestep_embedding(sigma.float() * 1000 * c.timestep_scale, 256, flip_sin_to_cos=True, downscale_freq_shift=0).to(d)
        emb = F.silu(F.linear(emb, self.s("time_embedder.linear_1.weight").to(d), self.s("time_embedder.linear_1.bias").to(d)))
        emb = F.linear(emb, self.s("time_embedder.linear_2.weight").to(d), self.s("time_embedder.linear_2.bias").to(d))
        tok = torch.cat([tok[:, : h * w], tok[:, h * w :] + emb[:, None]], dim=1)
        if rough is not None:
            tok = tok + F.linear(rough.to(d), self.rough_in.weight.to(d))
        act = F.linear(feats.to(d), self.act_in.weight.to(d), self.act_in.bias.to(d)) + self.s("action_modality_embed").to(d)
        if noisy is not None:
            act = act + emb[:, None] * noisy[:, None, None].to(d)
        return torch.cat([tok, act], dim=1)

    def head(self, x: torch.Tensor, t: int, h: int, w: int) -> torch.Tensor:
        """Velocity of latent frames 1..t-1 from the last hidden states."""
        d = self.dtype
        x = rms_norm(x[:, h * w : t * h * w], self.s("norm_moe_gen.weight"), self.cfg.eps)
        x = F.linear(x, self.s("proj_out.weight").to(d), self.s("proj_out.bias").to(d))
        return self.unpatchify(x, t - 1, h, w)

    def action_head(self, x: torch.Tensor) -> torch.Tensor:
        """Velocity of the 16 action steps (B, 16, F) from the last hidden states."""
        d = self.dtype
        x = rms_norm(x[:, -ACTION_STEPS:], self.s("norm_moe_gen.weight"), self.cfg.eps)
        return F.linear(x, self.act_out.weight.to(d), self.act_out.bias.to(d))

    def parts(self, i: int, mats, cos, sin) -> tuple:
        """What a layer needs besides its input."""
        return mats, self.norms(i), self.lora, i, self.text_k[i][None], self.text_v[i][None], cos, sin

    def layer(self, i: int, x: torch.Tensor, mats, cos, sin) -> torch.Tensor:
        return layer_forward(self.cfg, x, *self.parts(i, mats, cos, sin))

    @torch.no_grad()
    def velocity(self, xt: torch.Tensor, sigma: torch.Tensor, feats: torch.Tensor, fps: float = FPS,
                 rough: torch.Tensor | None = None) -> torch.Tensor:
        """Inference: velocity of latent frames 1.. (B, C, T-1, H, W)."""
        c = self.cfg
        t, h, w = xt.shape[2], xt.shape[3] // c.patch, xt.shape[4] // c.patch
        cos, sin = self.rope(t, h, w, fps, xt.device)
        x = self.embed(xt, sigma, feats, rough=rough)
        self.store.plan(list(range(c.layers)))
        for i in range(c.layers):
            mats = self.store.get()
            x = byhand.forward(c, x, *self.parts(i, mats, cos, sin))[0] if self.by_hand else self.layer(i, x, mats, cos, sin)
            self.store.done()
        return self.head(x, t, h, w)

    def loss_backward(self, xt: torch.Tensor, sigma: torch.Tensor, feats: torch.Tensor, loss_fn, fps: float = FPS,
                      keep: int = 0, noisy: torch.Tensor | None = None, rough: torch.Tensor | None = None,
                      piece: tuple[tuple[int, int], torch.Tensor] | None = None) -> torch.Tensor:
        """Forward, loss_fn(velocity) -> scalar, and backward into every trainable parameter; returns the loss.

        The first `keep` layers hold what the backward pass needs from the forward pass (more memory, no recomputation);
        with autograd that is not possible in a StreamStore. With `noisy` (see embed) loss_fn gets the velocity of the
        actions as its second argument. piece: see places.
        """
        c = self.cfg
        t, h, w = xt.shape[2], xt.shape[3] // c.patch, xt.shape[4] // c.patch
        cos, sin = self.places(t, h, w, fps, xt.device, piece)
        tokens = self.embed(xt, sigma, feats, noisy, rough)
        order = list(range(c.layers))
        self.store.plan(order + order[::-1])
        inputs, graphs = [], []  # by hand: the trace of every layer in the first, nothing in the second
        x = tokens.detach()
        for i in order:
            if self.by_hand:
                x, trace = byhand.forward(c, x, *self.parts(i, self.store.get(), cos, sin), keep=i < keep)
                self.store.done()
                inputs.append(trace)
                continue
            xi = x.requires_grad_(i < keep)
            with torch.set_grad_enabled(i < keep):
                y = self.layer(i, xi, self.store.get(), cos, sin)
            self.store.done()
            inputs.append(xi)
            graphs.append(y if i < keep else None)
            x = y.detach()
        last = x.detach().requires_grad_(True)
        loss = loss_fn(self.head(last, t, h, w), *([] if noisy is None else [self.action_head(last)]))
        loss.backward()
        grad = last.grad
        for i in order[::-1]:
            mats = self.store.get()
            if self.by_hand:
                grad = byhand.backward(c, grad, inputs.pop(), *self.parts(i, mats, cos, sin))
                self.store.done()
                continue
            xi, y = inputs.pop(), graphs.pop()
            if y is None:
                xi = xi.detach().requires_grad_(True)
                y = self.layer(i, xi, mats, cos, sin)
            torch.autograd.backward(y, grad)
            grad = xi.grad
            del y, xi
            self.store.done()
        tokens.backward(grad)
        return loss.detach()


SMALL = ("proj_in.weight", "proj_in.bias", "proj_out.weight", "proj_out.bias", "time_embedder.linear_1.weight",
         "time_embedder.linear_1.bias", "time_embedder.linear_2.weight", "time_embedder.linear_2.bias",
         "norm_moe_gen.weight", "action_modality_embed")


def small_names(cfg: C3Config) -> list[str]:
    return list(SMALL) + [f"layers.{i}.{suffix}" for i in range(cfg.layers) for suffix, _ in cfg.norms().values()]


def flatten_layer(cfg: C3Config, read, layer: int, dtype=torch.bfloat16) -> torch.Tensor:
    return torch.cat([read(f"layers.{layer}.{suffix}").to(dtype).flatten() for suffix, _ in cfg.matrices().values()])
