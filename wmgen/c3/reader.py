"""Reads the commanded motion from video latents at any noise level: x_t, sigma -> the clip's 16 x 6 relative actions.

Trained on cached latents of training clips only (rule 3). Three uses: the gradient of its log likelihood steers the
sampler towards videos that carry the commanded motion (classifier guidance, wmgen.c3.gen --reader-weight), its error on
finished latents chooses among several samples, and as a frozen judge it can add a motion loss to training.

Targets are relative, (a_t - a_0) / std, so a robot's joint zero does not matter. Latent frame 0 is the given image and
stays clean; latent frame k >= 1 covers video frames 4k-3..4k, i.e. actions 4k-4..4k-1. The reader has to work on robots
and cameras it has not seen, so it is validated on the holdout datasets (--val-latents, never used for training) or, while
a design is being judged, on a fifth of the users that are left out of its training. --fix-mirrored and --fix-wrist rewrite the
commands of the robots that count some joints in their own way (wmgen.c3.pose.Corrections), as the video model's options of the
same names do: a reader only serves a model that was trained with the same settings, because the two would disagree about the
direction of these joints.

python -m wmgen.c3.reader --latents C:/Dacon/WM_Shared/c3/latents_256x320 --plan C:/Dacon/WM_Shared/c3/runs/n1w/plan.npz \
    --val-latents C:/Dacon/WM_Shared/c3/latents_holdout_256x320.pt --out C:/Dacon/WM_Shared/c3/reader/reader_v1.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from wmgen.c3 import clips as cl
from wmgen.c3.pose import Corrections
from wmscore.data import load_action_stats

STEPS, JOINTS, PER_LATENT = 16, 6, 4
FIXES = ("fix_mirrored", "fix_wrist")  # settings that a reader and the video model must share
VAL_SIGMAS = (0.0, 0.3, 0.6, 0.8, 0.9, 0.96)


class Block(nn.Module):
    """Residual block: space, then time, with the noise level as scale and shift of the normalised features."""

    def __init__(self, c_in: int, c_out: int, stride: int, emb: int):
        super().__init__()
        self.norm = nn.GroupNorm(8, c_in)
        self.film = nn.Linear(emb, 2 * c_out)
        self.space = nn.Conv3d(c_in, c_out, (1, 3, 3), stride=(1, stride, stride), padding=(0, 1, 1))
        self.mid = nn.GroupNorm(8, c_out)
        self.time = nn.Conv3d(c_out, c_out, (3, 1, 1), padding=(1, 0, 0))
        self.out = nn.Conv3d(c_out, c_out, (1, 3, 3), padding=(0, 1, 1))
        self.skip = nn.Conv3d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.stride = stride
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.space(F.silu(self.norm(x)))
        scale, shift = self.film(emb)[:, :, None, None, None].chunk(2, dim=1)
        h = F.silu(self.mid(h) * (1 + scale) + shift)
        h = self.out(F.silu(h + self.time(h)))
        if self.stride > 1:
            x = F.avg_pool3d(x, (1, self.stride, self.stride), ceil_mode=True)
        return h + self.skip(x)


class Reader(nn.Module):
    """(B, C, 5, h, w) latents and (B,) noise levels -> mean and log scale of a Laplace distribution over (B, 16, 6)."""

    def __init__(self, c_in: int = 48, patch: int = 1, width: int = 128, dim: int = 256, blocks: int = 2, layers: int = 2,
                 grid: tuple[int, int] = (4, 5)):
        super().__init__()
        self.config = {"c_in": c_in, "patch": patch, "width": width, "dim": dim, "blocks": blocks, "layers": layers, "grid": tuple(grid)}
        emb = 128
        self.patch = patch
        self.level = nn.Sequential(nn.Linear(33, emb), nn.SiLU(), nn.Linear(emb, emb), nn.SiLU())
        self.register_buffer("freqs", torch.exp(torch.linspace(0, math.log(200), 16)), persistent=False)
        self.stem = nn.Conv3d(3 * c_in * patch * patch, width, (1, 3, 3), padding=(0, 1, 1))
        self.blocks = nn.ModuleList([Block(width, width, 2, emb), *(Block(width, width, 1, emb) for _ in range(blocks - 1)),
                                     Block(width, dim, 2, emb), *(Block(dim, dim, 1, emb) for _ in range(blocks - 1))])
        self.place = nn.Parameter(torch.zeros(1, 5, grid[0] * grid[1], dim))
        self.ask = nn.Parameter(torch.zeros(1, 5, 1, dim))
        nn.init.trunc_normal_(self.place, std=0.02)
        nn.init.trunc_normal_(self.ask, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, max(1, dim // 64), 2 * dim, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, PER_LATENT * JOINTS * 2))
        nn.init.zeros_(self.head[1].weight)
        nn.init.zeros_(self.head[1].bias)

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.patch > 1:
            b, c, t, h, w = x.shape
            p = self.patch
            x = x.reshape(b, c, t, h // p, p, w // p, p).permute(0, 1, 4, 6, 2, 3, 5).reshape(b, c * p * p, t, h // p, w // p)
        first = x[:, :, :1].expand_as(x)
        before = torch.cat([x[:, :, :1], x[:, :, :-1]], dim=2)
        angle = sigma[:, None] * self.freqs
        emb = self.level(torch.cat([sigma[:, None], angle.sin(), angle.cos()], dim=1))
        h = self.stem(torch.cat([x, x - first, x - before], dim=1))
        for block in self.blocks:
            h = block(h, emb)
        b, d, t = h.shape[:3]
        h = h.permute(0, 2, 3, 4, 1).reshape(b, t, -1, d) + self.place
        tokens = torch.cat([self.ask.expand(b, -1, -1, -1), h], dim=2).reshape(b, -1, d)
        out = self.mix(tokens).reshape(b, t, -1, d)[:, 1:, 0]  # the question tokens of the four coming latent frames
        mean, scale = self.head(out).reshape(b, STEPS, JOINTS, 2).unbind(-1)
        return mean, scale.clamp(-5, 2)


def relative_z(actions: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """(B, 16, 6) raw joint targets -> (a_t - a_0) / std."""
    return (actions - actions[:, :1]) / std


def nll(mean: torch.Tensor, scale: torch.Tensor, want: torch.Tensor, soft: float = 0.0) -> torch.Tensor:
    """Laplace negative log likelihood, averaged over steps 1.. and joints (step 0 is zero by definition) -> (B,)."""
    err = (mean - want).abs()
    if soft:
        err = torch.where(err < soft, err.square() / (2 * soft) + soft / 2, err)  # no jumps in the gradient near the target
    return (err * torch.exp(-scale) + scale)[:, 1:].mean(dim=(1, 2))


def even_loss(mean: torch.Tensor, scale: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
    """The mean learns every joint with the same weight, the scale learns how far off this mean is -> (B,). Under nll a joint that
    is hard to read gets a wide scale, and a wide scale takes the weight from its mean: the first reader gave up the gripper
    even on the clips that it learned from (docs/STATUS.md 51)."""
    off = F.smooth_l1_loss(mean[:, 1:], want[:, 1:], beta=0.05, reduction="none").mean(dim=(1, 2))
    return off + 0.1 * nll(mean.detach(), scale, want, soft=0.02)


def log_likelihood_grad(reader: Reader, x: torch.Tensor, sigma: torch.Tensor, want: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """d log p(actions | x_t) / d x_t and each clip's mean absolute error; the first latent frame gets no gradient."""
    with torch.enable_grad():
        x = x.detach().float().requires_grad_(True)
        mean, scale = reader(x, sigma.float())
        total = -(STEPS - 1) * JOINTS * nll(mean, scale, want, soft=0.05).sum()
        grad = torch.autograd.grad(total, x)[0]
    grad[:, :, 0] = 0
    return grad, (mean.detach() - want)[:, 1:].abs().mean(dim=(1, 2))


@torch.no_grad()
def error(reader: Reader, x: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
    """Mean absolute error of the motion read from finished latents -> (B,)."""
    mean, _ = reader(x.float(), torch.zeros(len(x), device=x.device))
    return (mean - want)[:, 1:].abs().mean(dim=(1, 2))


def load(path: Path, device, trained: dict = {}) -> Reader:
    """trained: the settings of the video model that the reader is to serve."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    for name in FIXES:
        if (str(state.get("args", {}).get(name)) == "True") != bool(trained.get(name)):
            raise SystemExit(f"{path} and the video model read the commands of some training robots differently: train the reader "
                             f"with{'' if trained.get(name) else 'out'} --{name.replace('_', '-')}")
    reader = Reader(**state["config"])
    reader.load_state_dict(state["ema"])
    return reader.to(device).eval().requires_grad_(False)


def clip_names(path: Path, shard: dict, plan: dict | None) -> list[str]:
    """user/dataset of every clip of a file. Three layouts: one file per dataset (wmgen.latent_cache), the files of
    --save-latents, whose clips are positions in the training plan, and files that carry the names (wmgen.c3.encode)."""
    if "names" in shard:
        return list(shard["names"])
    if "clip" in shard:
        return [str(n) for n in plan["names"][plan["dataset"][shard["clip"].numpy()]]]
    return [path.stem.replace("__", "/", 1)] * len(shard["actions"])


class Shards:
    """Cached latents of training clips.

    keep = 0 holds all of them in RAM. Otherwise a pool of `keep` clips is held and `renew` of them are exchanged at every
    call of draw(), all from one file: for a run beside another job that needs the RAM. Files are mapped only while they
    are being copied from: Windows counts a mapped file as memory in use.
    """

    def __init__(self, folders: list[Path], plan: Path | None = None, keep: int = 0, renew: int = 16,
                 use=lambda names, clips: np.ones(len(names), bool), seed: int = 0, fixes: tuple[bool, bool] = (False, False)):
        plan = dict(np.load(plan)) if plan is not None else None
        self.keep, self.renew, self.rng = keep, renew, np.random.default_rng(seed)
        self.rows, self.names, parts, seen = [], [], [], set()  # rows: file and position of every usable clip
        self.corrected = []  # for every file: how the commands of its clips are rewritten
        self.paths = [p for f in folders for p in ([Path(f)] if Path(f).is_file() else sorted(Path(f).glob("*.pt")))]
        for k, path in enumerate(self.paths):
            shard = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            clips = shard["clip"].tolist() if "clip" in shard else [-1] * len(shard["actions"])
            names = np.array(clip_names(path, shard, plan))
            self.corrected.append(Corrections(names, *fixes))
            good = use(names, np.array(clips))
            for i, c in enumerate(clips):  # a run that was stopped and resumed may have written a clip twice
                good[i] &= c < 0 or c not in seen
            seen.update(c for c in clips if c >= 0)
            pick = np.flatnonzero(good)
            self.rows += [(k, i) for i in pick]
            self.names += names[pick].tolist()
            if not keep and len(pick):
                parts.append(self.take(shard, k, pick))
            del shard
        self.rows, self.names = np.array(self.rows), np.array(self.names)
        if keep:
            chosen = self.rng.permutation(len(self.rows))[:keep]
            parts = [self.copy(k, self.rows[chosen][self.rows[chosen][:, 0] == k][:, 1]) for k in np.unique(self.rows[chosen][:, 0])]
            sizes = np.bincount(self.rows[:, 0], minlength=len(self.paths))
            self.share = sizes / sizes.sum()
        self.latents, self.actions = (torch.cat(t) for t in zip(*parts))

    def copy(self, k: int, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return self.take(torch.load(self.paths[k], map_location="cpu", mmap=True, weights_only=True), k, rows)

    def take(self, shard: dict, k: int, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return shard["latents"][rows].clone(), self.corrected[k](shard["actions"][rows].float(), rows)

    def draw(self, count: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """A random batch; with a pool, some of its clips are exchanged first."""
        if self.keep:
            k = self.rng.choice(len(self.paths), p=self.share)
            mine = self.rows[self.rows[:, 0] == k][:, 1]
            lat, act = self.copy(k, np.sort(self.rng.choice(mine, size=min(self.renew, len(mine), len(self.latents)), replace=False)))
            at = self.rng.choice(len(self.latents), size=len(lat), replace=False)
            self.latents[at], self.actions[at] = lat, act
        return self.fetch(self.rng.integers(len(self.latents), size=count), device)

    def fetch(self, at: np.ndarray, device) -> tuple[torch.Tensor, torch.Tensor]:
        return self.latents[at].to(device).float(), self.actions[at].to(device)


def noised(x0: torch.Tensor, sigma: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    s = sigma.view(-1, 1, 1, 1, 1)
    xt = (1 - s) * x0 + s * torch.randn(x0.shape, generator=gen, device=x0.device)
    xt[:, :, 0] = x0[:, :, 0]
    return xt


def draw_sigma(b: int, shift: float, clean: float, gen: torch.Generator, device) -> torch.Tensor:
    """Noise levels as the sampler visits them (uniform, shifted), and a share of nearly clean clips."""
    u = torch.rand(b, generator=gen, device=device)
    s = shift * u / (1 + (shift - 1) * u)
    return torch.where(torch.rand(b, generator=gen, device=device) < clean, 0.1 * u, s)


def moved(x: torch.Tensor, most: int, gen: torch.Generator) -> torch.Tensor:
    """Every clip shifted by up to `most` cells, edges repeated: the arm may stand anywhere in the image."""
    b, c, t, h, w = x.shape
    dy, dx = (torch.randint(-most, most + 1, (b, 1), generator=gen, device=x.device) for _ in range(2))
    ys = (torch.arange(h, device=x.device)[None] + dy).clamp(0, h - 1)
    xs = (torch.arange(w, device=x.device)[None] + dx).clamp(0, w - 1)
    pick = (ys[:, :, None] * w + xs[:, None, :]).view(b, 1, 1, h * w).expand(-1, c, t, -1)
    return x.flatten(3).gather(3, pick).view(b, c, t, h, w)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latents", type=Path, nargs="+", required=True)
    ap.add_argument("--plan", type=Path, default=None, help="plan.npz of the run that saved the latents")
    ap.add_argument("--clips", type=int, nargs=2, default=None, metavar=("FIRST", "LAST"), help="use only these plan positions")
    ap.add_argument("--val-latents", type=Path, default=None, help="clips to validate on (wmgen.c3.encode) instead of held-out users")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--minutes", type=float, default=0, help="end the schedule after this long instead of after --steps")
    ap.add_argument("--loss", choices=("nll", "even"), default="nll", help="even: every joint counts the same, see even_loss")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--clean", type=float, default=0.2, help="share of nearly clean clips")
    ap.add_argument("--move", type=int, default=2, help="largest random shift of a clip in latent cells")
    ap.add_argument("--holdout-users", type=float, default=0.2, help="share of the users whose clips only validate")
    ap.add_argument("--fix-mirrored", action="store_true", help="for a video model trained with this option")
    ap.add_argument("--fix-wrist", action="store_true", help="for a video model trained with this option")
    ap.add_argument("--skip-frozen", action="store_true", help="leave out clips whose picture stands still while the commands move")
    ap.add_argument("--pool", type=int, default=0, help="clips held in RAM at a time (0: all)")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--val-clips", type=int, default=512)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    fixes = (args.fix_mirrored, args.fix_wrist)
    frozen = cl.frozen_clips(dict(np.load(args.plan))) if args.skip_frozen else None

    def inside(clips: np.ndarray) -> np.ndarray:
        """Which of these plan positions may be used?"""
        good = np.ones(len(clips), bool) if args.clips is None else (clips >= args.clips[0]) & (clips < args.clips[1])
        return good if frozen is None else good & ~(frozen[clips] & (clips >= 0))  # -1: a clip without a plan position

    if args.val_latents is not None:
        val = Shards([args.val_latents], fixes=fixes)
        data = Shards(args.latents, args.plan, args.pool, use=lambda names, clips: inside(clips), seed=args.seed, fixes=fixes)
    else:
        every = np.unique([n.split("/")[0] for n in Shards(args.latents, args.plan, keep=1).names])
        held = np.random.default_rng(7).permutation(every)[: max(1, round(args.holdout_users * len(every)))]
        mine = lambda names: np.isin([n.split("/")[0] for n in names], held)
        val = Shards(args.latents, args.plan, args.val_clips, use=lambda names, clips: mine(names), seed=1, fixes=fixes)
        data = Shards(args.latents, args.plan, args.pool, use=lambda names, clips: ~mine(names) & inside(clips), seed=args.seed, fixes=fixes)
    _, std = load_action_stats()
    std_t = torch.from_numpy(std).float().to(device)
    c, h, w = val.latents.shape[1], *val.latents.shape[3:]
    patch = 2 if h > 20 else 1
    grid = tuple(math.ceil(math.ceil(n / patch / 2) / 2) for n in (h, w))
    model = Reader(c, patch, args.width, args.dim, args.blocks, args.layers, grid).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    decay = [p for p in model.parameters() if p.ndim > 1]
    rest = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay}, {"params": rest, "weight_decay": 0.0}], lr=args.lr,
                            betas=(0.9, 0.98), fused=device.type == "cuda")
    gen = torch.Generator(device).manual_seed(args.seed)
    amp = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    print(json.dumps({"train": len(data.rows), "datasets": len(np.unique(data.names)), "in_ram": len(data.latents),
                      "val": len(val.latents), "val_datasets": len(np.unique(val.names)),
                      "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2), "latents": [c, 5, h, w]}), flush=True)

    @torch.no_grad()
    def validate(net: Reader) -> dict:
        out: dict[str, list] = {f"{s:g}": [] for s in VAL_SIGMAS} | {"still": []}
        vgen = torch.Generator(device).manual_seed(99)
        for rows in np.array_split(np.arange(len(val.latents)), max(1, len(val.latents) // args.batch)):
            x0, act = val.fetch(rows, device)
            want = relative_z(act, std_t)
            out["still"].append(want[:, 1:].abs().mean(dim=(1, 2)).cpu())
            for s in VAL_SIGMAS:
                sigma = torch.full((len(x0),), s, device=device)
                with amp:
                    mean, _ = net(noised(x0, sigma, vgen), sigma)
                out[f"{s:g}"].append((mean.float() - want)[:, 1:].abs().mean(dim=(1, 2)).cpu())
        return {k: round(float(torch.cat(v).mean()), 4) for k, v in out.items()}

    t0, log, losses, step = time.time(), [], [], 0
    model.train()
    while True:
        done = max(step / args.steps, (time.time() - t0) / 60 / args.minutes if args.minutes else 0)
        if done >= 1:
            break
        lr = args.lr * min(1, (step + 1) / 200) * (0.5 * (1 + math.cos(math.pi * done)) * 0.98 + 0.02)
        for group in opt.param_groups:
            group["lr"] = lr
        x0, act = data.draw(args.batch, device)
        if args.move:
            x0 = moved(x0, args.move, gen)
        sigma = draw_sigma(len(x0), args.shift, args.clean, gen, device)
        with amp:
            mean, scale = model(noised(x0, sigma, gen), sigma)
        want = relative_z(act, std_t)
        loss = (even_loss(mean.float(), scale.float(), want) if args.loss == "even" else nll(mean.float(), scale.float(), want, soft=0.02)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        losses.append(float(loss.detach()))
        with torch.no_grad():
            d = min(args.ema, (1 + step) / (10 + step))
            for a, p in zip(ema.parameters(), model.parameters()):
                a.lerp_(p, 1 - d)
        if step % args.log_every == 0:
            log.append({"step": step, args.loss: round(float(np.mean(losses)), 4), "val": validate(ema), "sec": round(time.time() - t0)})
            losses = []
            print(json.dumps(log[-1]), flush=True)
    log.append({"step": step, "final": True, "val": validate(ema), "sec": round(time.time() - t0)})
    print(json.dumps(log[-1]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    torch.save({"ema": ema.state_dict(), "config": model.config, "args": {k: str(v) for k, v in vars(args).items()}, "log": log}, tmp)
    tmp.replace(args.out)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
