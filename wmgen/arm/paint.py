"""A small network that draws the arm of a rough video properly.

A rough video (wmgen.arm.rough) has the arm in the right place, but its pixels are cut out of the first picture: a part that has
turned shows its old side, places that were hidden get one colour, pieces that were not cut out stay behind, and nothing casts a
shadow. All SO-100 arms have the same shape, so what a place of the arm looks like from any side can be learned from the training
robots, while the colours come from the first picture. The network sees the rough frames, the first picture, and for every pixel
which place of which part the camera looks at. It draws its own frames and says for every pixel how much of them to use.

It learns from training robots only, with the clips and cameras of wmgen.c3.guide. No network of the submission kit takes part:
the loss compares pixels and features of torchvision's ResNet-18 (public ImageNet weights).

python -m wmgen.arm.paint --plan <plan.npz of a wmgen.c3 run> --out <folder>
Goes on from <folder>/resume.pt. The network for use is <folder>/paint.pt (the mean weights).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from wmgen.arm import body, cameras, rough
from wmgen.c3 import clips as cl
from wmgen.c3 import guide
from wmgen.c3.pose import FINGERS, Corrections, measured
from wmgen.video_io import NUM_FRAMES
from wmscore import data as wdata

SIZE = (256, 320)
MAPS = body.PARTS + 13
INPUTS = 3 + 3 + 4 + MAPS + 3 + 2 + 2 + body.PARTS  # rough frame, marks, `carried`, maps; of frame 0: picture, arm and hole, place, parts
GRIPPER, NEAR = 4, 0.1  # number of the part; metres around its fingers that `carried` moves along
WIDTHS = (32, 64, 128, 256, 384)  # channels at 1, 1/2, 1/4, 1/8, 1/16 of the size
SHARE = 0.002  # weight in the loss of how much of its own colours the network uses
# errors of the cameras in training: degrees; pixels of 640 and how much they differ from clip to clip (logarithm); logarithm; degrees of the joints
TURNED, MOVED, SPREAD, SCALED, ZERO = 2.0, 15.0, 0.7, 0.03, 1.0


# what the network sees

def below(q: torch.Tensor, camera: torch.Tensor, rays: torch.Tensor) -> torch.Tensor:
    """Joints (T, 6), rays (N, 3) -> (T, N, 2): is the place where the ray meets the table under the arm (1, less beside it), and how high
    above it the arm is there. A shadow is not far from it."""
    axes = body.rotation(camera[1:4])
    depth = camera[4:7] @ axes[:, 2] / (rays @ axes[:, 2])
    seen = (depth > 0.05) & (depth < 5)
    table = (rays * torch.where(seen, depth, 1.0)[:, None] - camera[4:7]) @ axes[:, :2]
    a, b = (x[:, None] for x in body.capsules(q))  # (T, 1, 7, 3)
    along = b - a
    s = (((table[None, :, None] - a[..., :2]) * along[..., :2]).sum(-1) / (along[..., :2] ** 2).sum(-1).clamp_min(1e-6)).clamp(0, 1)
    gap = (table[None, :, None] - a[..., :2] - s[..., None] * along[..., :2]).norm(dim=-1) - body.RADIUS.to(q)
    gap, k = gap.min(-1, keepdim=True)
    under = (-gap.clamp_min(0) / 0.03).exp() * seen[:, None]
    height = (a[..., 2] + s * along[..., 2]).gather(-1, k)
    return torch.cat([under, under * height / 0.2], -1)


def maps(q: torch.Tensor, camera: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Joints (T, 6) -> (T, MAPS, h, w), from the arm's capsules: how much of the pixel each part covers and how far its outline is; where
    a part covers it, the place in the part's own axes, the direction of the look in them, the surface's normal and its depth; `below`."""
    q, camera = q.float(), camera.float()
    rays, f = rough.View(camera, h, w).rays(q.device), camera[0].exp()
    ends = [body.to_camera(camera, x) for x in body.capsules(q)]  # (T, 7, 3) each
    shape, miss, z, along = rough.surface(rays[None], ends[0][:, None], ends[1][:, None], body.RADIUS.to(q))
    turn, origin = body.parts(q)
    cam = body.rotation(camera[1:4])
    turn, origin = cam @ turn, origin @ cam.T + camera[4:7]
    t = torch.arange(len(q), device=q.device)[:, None]
    part, x = body.PART.to(q.device)[shape], rays * z[..., None]
    own = turn[t, part].transpose(-1, -2)
    place = (own @ (x - origin[t, part])[..., None])[..., 0]
    look = (own @ F.normalize(rays, dim=-1)[None, :, :, None])[..., 0]
    a, b = ends[0][t, shape], ends[1][t, shape]
    normal = F.normalize(x - (a + (b - a) * along[..., None]), dim=-1)
    outside = miss * f * w / z.clamp_min(0.05)  # pixels
    covered = ((0.5 - outside).clamp(0, 1) * (z > 0.05))[..., None]
    depth = (z - origin[0, :, 2].mean())[..., None] / 0.2
    parts = torch.zeros(*shape.shape, body.PARTS, device=q.device).scatter_(-1, part[..., None], covered)
    out = torch.cat([parts, (-outside / 8).clamp(-1, 1)[..., None], covered * torch.cat([place * 8, look, normal, depth.clamp(-3, 3)], -1),
                     below(q, camera, rays)], -1)
    return out.transpose(1, 2).reshape(len(q), MAPS, h, w)


def carried(small: torch.Tensor, q: torch.Tensor, camera: torch.Tensor) -> torch.Tensor:
    """The first picture (h, w, 3) uint8 as if all that is near the gripper were a flat picture that moves with it: an object between the
    fingers, a camera on the wrist. Joints (T, 6) -> (T, 4, h, w): colours -1..1 and where there are any."""
    (h, w), q, camera = small.shape[:2], q.float(), camera.float()
    cam = body.rotation(camera[1:4])
    turn, origin = body.parts(q)
    turn, origin = cam @ turn[:, GRIPPER], origin[:, GRIPPER] @ cam.T + camera[4:7]
    middle = origin + turn[..., 2] * FINGERS / 2
    x = rough.View(camera, h, w).rays(q.device)[None] * middle[:, None, 2:]  # on the plane through the fingers that faces the camera
    before = (x - origin[:, None]) @ turn @ turn[0].T + origin[0]
    at = camera[0].exp() * before[..., :2] / before[..., 2:].clamp_min(0.05) * torch.tensor([2, 2 / body.ASPECT], device=q.device)
    good = ((x - middle[:, None]).norm(dim=-1) < NEAR) & (before[..., 2] > 0.05) & (at.abs() < 1).all(-1)
    first = (small.permute(2, 0, 1)[None].float() / 127.5 - 1).expand(len(q), -1, -1, -1)
    colours = F.grid_sample(first, at.reshape(len(q), h, w, 2), mode="bilinear", padding_mode="border", align_corners=False)
    good = good.reshape(len(q), 1, h, w).float()
    return torch.cat([colours * good, good], 1)


def inputs(scene: dict[str, torch.Tensor], frames: list[int], made: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """A scene of wmgen.c3.guide and frame numbers that begin with 0 -> (F, INPUTS, h, w), and where the arm is or was: (F, 1, h, w).
    made: the rough video and its marks for these frames, if they are there already."""
    h, w = scene["small"].shape[:2]
    q, camera = scene["q"][frames], scene["camera"]
    video, marks = rough.render(scene, q, camera) if made is None else made
    seen = maps(q, camera, h, w)
    kinds = torch.stack([marks == k for k in (rough.MOVED, rough.PAINTED, rough.FILLED)], 1).float()
    y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=q.device), torch.linspace(-1, 1, w, device=q.device), indexing="ij")
    still = torch.cat([scene["small"].permute(2, 0, 1) / 127.5 - 1, scene["arm"][None].float(), scene["hole"][None].float(), x[None], y[None],
                       seen[0, : body.PARTS]])
    x = [video.permute(0, 3, 1, 2) / 127.5 - 1, kinds, carried(scene["small"], q, camera), seen, still[None].expand(len(q), -1, -1, -1)]
    return torch.cat(x, 1), kinds.amax(1, keepdim=True)


# the network

class Norm(nn.GroupNorm):
    """Stays in the half precision of its input, for which autocast would make a copy in full precision."""

    def __init__(self, c: int):
        super().__init__(max(1, c // 16), c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            return F.group_norm(x, self.num_groups, self.weight.to(x.dtype), self.bias.to(x.dtype), self.eps)


class Block(nn.Module):
    """Two convolutions that know the time."""

    def __init__(self, c: int, told: int):
        super().__init__()
        self.n1, self.c1, self.n2, self.c2 = Norm(c), nn.Conv2d(c, c, 3, 1, 1), Norm(c), nn.Conv2d(c, c, 3, 1, 1)
        self.time = nn.Linear(told, 2 * c)
        nn.init.zeros_(self.time.weight), nn.init.zeros_(self.time.bias), nn.init.zeros_(self.c2.weight)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        scale, shift = self.time(t)[..., None, None].chunk(2, 1)
        return x + self.c2(F.relu(self.n2(self.c1(F.relu(self.n1(x)))) * (1 + scale) + shift))


class Look(nn.Module):
    """Every place of a frame looks at all places of the clip's first picture and, with `own`, of its own frame; then at the same place of
    the clip's other frames."""

    def __init__(self, c: int, own: bool):
        super().__init__()
        self.own, self.heads = own, c // 64
        self.n1, self.q, self.kv, self.o1 = Norm(c), nn.Linear(c, c), nn.Linear(c, 2 * c), nn.Linear(c, c)
        self.n2, self.qkv, self.o2 = Norm(c), nn.Linear(c, 3 * c), nn.Linear(c, c)
        nn.init.zeros_(self.o1.weight), nn.init.zeros_(self.o2.weight)

    def attend(self, q, k, v):
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in (q, k, v))
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)

    def forward(self, x: torch.Tensor, clips: int) -> torch.Tensor:
        n, c, h, w = x.shape
        y = self.n1(x).flatten(2).transpose(1, 2)
        first = y.unflatten(0, (clips, -1))[:, :1].expand(-1, n // clips, -1, -1).flatten(0, 1)
        k, v = self.kv(torch.cat([y, first], 1) if self.own else first).chunk(2, -1)
        x = x + self.o1(self.attend(self.q(y), k, v)).transpose(1, 2).reshape(n, c, h, w)
        y = self.n2(x).unflatten(0, (clips, -1)).flatten(3).permute(0, 3, 1, 2).flatten(0, 1)  # places of all clips, frames, c
        y = self.o2(self.attend(*self.qkv(y).chunk(3, -1)))
        return x + y.unflatten(0, (clips, h * w)).permute(0, 2, 3, 1).reshape(n, c, h, w)


class Painter(nn.Module):
    """Frames (clips * F, INPUTS, h, w), the first of every clip being its given picture, -> colours 0..1 and how much of them to use."""

    def __init__(self, widths: tuple[int, ...] = WIDTHS):
        super().__init__()
        self.widths, told = tuple(widths), 128
        self.time = nn.Sequential(nn.Linear(32, told), nn.SiLU(), nn.Linear(told, told), nn.SiLU())
        self.start, self.end = nn.Conv2d(INPUTS, widths[0], 3, 1, 1), nn.Conv2d(widths[0], 4, 3, 1, 1)
        nn.init.zeros_(self.end.weight), nn.init.zeros_(self.end.bias)
        with torch.no_grad():
            self.end.bias[3] = -1.0
        steps = list(zip(widths, widths[1:]))
        self.down = nn.ModuleList(nn.Conv2d(a, b, 2, 2) for a, b in steps)
        self.up = nn.ModuleList(nn.Sequential(nn.Conv2d(b, 4 * a, 1), nn.PixelShuffle(2)) for a, b in steps)
        self.join = nn.ModuleList(nn.Conv2d(2 * a, a, 1) for a, _ in steps)
        self.into = nn.ModuleList(nn.ModuleList(Block(b, told) for _ in range(2)) for _, b in steps)
        self.out = nn.ModuleList(nn.ModuleList(Block(a, told) for _ in range(2 if i else 1)) for i, (a, _) in enumerate(steps))
        self.look = nn.ModuleDict({str(i): Look(widths[i + 1], own=i == len(steps) - 1) for i in range(len(steps)) if i >= len(steps) - 2})
        self.last = nn.ModuleList([Block(widths[-1], told), Look(widths[-1], own=True), Block(widths[-1], told)])

    def forward(self, x: torch.Tensor, frame: torch.Tensor, clips: int) -> tuple[torch.Tensor, torch.Tensor]:
        rate = torch.exp(torch.linspace(0, -math.log(100), 16, device=x.device)) * 3
        t = self.time(torch.cat([(frame[:, None] * rate).sin(), (frame[:, None] * rate).cos()], -1))
        kept, h = [], self.start(x)
        for i, (down, blocks) in enumerate(zip(self.down, self.into)):
            kept.append(h)
            h = down(h)
            for block in blocks:
                h = block(h, t)
            if str(i) in self.look:
                h = self.look[str(i)](h, clips)
        h = self.last[2](self.last[1](self.last[0](h, t), clips), t)
        for i in reversed(range(len(self.up))):
            h = self.join[i](torch.cat([self.up[i](h), kept[i]], 1))
            for block in self.out[i]:
                h = block(h, t)
        h = self.end(F.relu(h)).float()
        base = torch.logit((x[:, :3].float() + 1) / 2, eps=0.02)
        return torch.sigmoid(base + h[:, :3]), torch.sigmoid(h[:, 3:])


def half(device: torch.device):
    return torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")


def painted(rough_frames: torch.Tensor, colour: torch.Tensor, share: torch.Tensor) -> torch.Tensor:
    return rough_frames + share * (colour - rough_frames)


# what it learns from

class Scenes(guide.Scenes):
    """Cameras with errors that put the arm as far beside its place as those found in a single picture do, but hardly change the way it
    moves: a network that is shown wrong ways draws blurred arms."""

    def __call__(self, clip: int, picture: np.ndarray, commands: torch.Tensor) -> dict[str, torch.Tensor]:
        known, rng = self.known[int(self.episode[clip])], np.random.default_rng([self.seed, clip, 1])
        commands = self.corrected(commands[None], [int(self.robot[clip])])[0]
        zero = known["zero"] + torch.from_numpy(rng.normal(size=6)) * ZERO * torch.tensor([0, 1, 1, 1, 1, 0])
        moved = MOVED * float(np.exp(rng.normal() * SPREAD))
        camera = cameras.wrong(measured(commands.double())[0] + zero, known["camera"], rng, TURNED, moved, SCALED)
        return guide.scene(picture, commands, camera, zero, self.size)


class Seen(nn.Module):
    """Features of a public image network at four sizes, for the loss."""

    def __init__(self):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval().requires_grad_(False)
        self.parts = nn.ModuleList([nn.Sequential(net.conv1, net.bn1, net.relu), nn.Sequential(net.maxpool, net.layer1), net.layer2, net.layer3])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[:, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[:, None, None])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x, out = (x - self.mean) / self.std, []
        for part in self.parts:
            x = part(x)
            out.append(F.normalize(x.float(), dim=1))
        return out


def recoloured(pictures: list[torch.Tensor], rng: np.random.Generator) -> list[torch.Tensor]:
    """uint8 pictures (..., 3) of one clip, all with the same other colours: arms of all colours have the same shape."""
    source, bend = rng.permutation(3) if rng.random() < 0.5 else np.arange(3), np.exp(rng.normal(size=3) * 0.3)
    table = torch.from_numpy((255 * (np.arange(256)[None] / 255) ** bend[:, None]).round().astype(np.uint8)).to(pictures[0].device)
    return [torch.stack([table[k][x[..., int(source[k])].long()] for k in range(3)], -1) for x in pictures]


@torch.no_grad()
def aligned(true: torch.Tensor, drawn: torch.Tensor, reach: int = 4, step: int = 2, cell: int = 8, price: float = 0.002) -> torch.Tensor:
    """The true frames, bent by up to `reach` pixels so that they lie on the drawn ones as well as possible. The commands do not say to the
    pixel where the arm is, and a network that is punished for that draws it blurred."""
    h, w = true.shape[-2:]
    wide, best, way = F.pad(true, [reach] * 4, mode="replicate"), None, None
    shifts = sorted(((dy, dx) for dy in range(-reach, reach + 1, step) for dx in range(-reach, reach + 1, step)), key=lambda s: s[0] ** 2 + s[1] ** 2)
    for dy, dx in shifts:
        moved = wide[..., reach + dy : reach + dy + h, reach + dx : reach + dx + w]
        cost = F.avg_pool2d((drawn - moved).abs().mean(1, keepdim=True), 2 * cell, cell, cell // 2, count_include_pad=False) + price * math.hypot(dx, dy)
        here = cost.new_tensor([dx, dy])[None, :, None, None].expand(-1, -1, *cost.shape[-2:])
        if best is None:
            best, way = cost, here.expand(len(cost), -1, -1, -1).clone()
        else:
            way = torch.where(cost < best, here, way)
            best = torch.minimum(cost, best)
    way = F.interpolate(F.avg_pool2d(F.pad(way, [1] * 4, mode="replicate"), 3, 1), size=(h, w), mode="bilinear", align_corners=False)
    y, x = torch.meshgrid(torch.arange(h, device=true.device) + 0.5, torch.arange(w, device=true.device) + 0.5, indexing="ij")
    grid = torch.stack([(x + way[:, 0]) / w, (y + way[:, 1]) / h], -1) * 2 - 1
    return F.grid_sample(true, grid, mode="bilinear", padding_mode="border", align_corners=False)


def losses(drawn: torch.Tensor, true: torch.Tensor, weight: torch.Tensor, seen: Seen) -> dict[str, torch.Tensor]:
    """drawn, true (N, 3, h, w) in 0..1, weight (N, 1, h, w) -> the error of the pixels and of the features."""
    weight = weight / weight.mean()
    with torch.no_grad():
        goal = seen(true)
    features = 0
    for a, b in zip(seen(drawn), goal):
        features = features + ((a - b).square().sum(1, keepdim=True) * F.adaptive_avg_pool2d(weight, a.shape[-2:])).mean()
    return {"pixels": ((drawn - true).abs() * weight).mean(), "features": features}


# training

class Check:
    """How far rough and drawn frames are from the true ones, in two groups of clips: `holdout`, windows of robots that are never trained on,
    with the cameras that wmgen.arm.look found in their first pictures, and `known`, clips of the training robots from episodes that are not
    trained on. Only to watch the training."""

    def __init__(self, root: Path, found: Path, count: int, data: cl.PlannedClips, later: list[int], device):
        from wmgen.arm import look
        from wmgen.video_io import read_mp4
        from PIL import Image

        records, self.device = json.loads(found.read_text(encoding="utf-8")), device
        names = [n for n in sorted(records) if look.trusted(records[n]) and (root / "gt_videos" / f"{n}.mp4").exists()]
        self.groups = {"holdout": [], "known": []}
        for n in [names[i] for i in np.linspace(0, len(names) - 1, min(count, len(names))).round().astype(int)]:
            camera, zero = (torch.tensor(records[n][k], dtype=torch.float64) for k in ("camera", "zero"))
            picture = np.asarray(Image.open(root / "images" / f"{n}.png").convert("RGB"))
            commands = torch.from_numpy(np.load(root / "actions" / f"{n}.npy"))  # these robots count as nearly all of the training robots do
            true = torch.from_numpy(cl.resize_clip(read_mp4(root / "gt_videos" / f"{n}.mp4")[:NUM_FRAMES], *SIZE))
            self.groups["holdout"].append((guide.scene(picture, commands, camera, zero, SIZE), true))
        for i in later:
            true, _, _, scene = data[i]
            self.groups["known"].append((scene, true))

    @torch.no_grad()
    def __call__(self, net: Painter, seen: Seen, frames=(0, 3, 6, 9, 12, 15)) -> dict[str, dict[str, float]]:
        out = {}
        for group, pairs in self.groups.items():
            rows = []
            for scene, true in pairs:
                x, arm = inputs({k: v.to(self.device) for k, v in scene.items()}, list(frames))
                goal = true[list(frames)].to(self.device).permute(0, 3, 1, 2).float() / 255
                with half(self.device):
                    colour, share = net(x, torch.tensor(frames, device=self.device).float(), 1)
                before = (x[:, :3] + 1) / 2
                weight, row = moving(goal, arm), {"share": float(share[1:].mean())}
                for name, v in (("rough", before), ("drawn", painted(before, colour, share))):
                    row.update({f"{name} {k}": float(e) for k, e in losses(v[1:].float(), goal[1:], weight[1:], seen).items()})
                rows.append(row)
            if rows:
                out[group] = {k: round(float(np.mean([r[k] for r in rows])), 5) for k in rows[0]}
        return out


def moving(true: torch.Tensor, arm: torch.Tensor) -> torch.Tensor:
    """Weights of the pixels: 4 around the arm and where the true frame differs from the clip's first one, else 1. The first is frame 0."""
    apart = ((true - true[:1]).abs().mean(1, keepdim=True) > 0.08).float()
    return 1 + 3 * F.max_pool2d(torch.maximum(F.avg_pool2d(apart, 3, 1, 1).round(), arm), 9, 1, 4)


RECIPE = ("plan", "first", "clips", "widths", "batch", "frames", "lr", "features", "reach", "recolour", "ema", "warmup", "seed")


def recipe(args: argparse.Namespace) -> dict:
    """All that decides what comes out of a training."""
    errors = {"turned": TURNED, "moved": MOVED, "spread": SPREAD, "scaled": SCALED, "zero": ZERO}
    chosen = {k: getattr(args, k) for k in RECIPE} | {"plan": hashlib.sha256(args.plan.read_bytes()).hexdigest(), "widths": list(args.widths)}
    return chosen | {"size": list(SIZE), "share": SHARE, "errors": errors}


def usable(plan: dict, scenes: guide.Scenes, first: int, count: int, without: frozenset[int] = frozenset()) -> list[int]:
    """The clips of the order from `first` on whose camera is known and whose video does not stand still, `without` these episodes."""
    frozen, out = cl.frozen_clips(plan), []
    for i in range(first, len(plan["start"])):
        if len(out) == count:
            break
        if scenes.known[int(plan["episode"][i])] is not None and not frozen[i] and int(plan["episode"][i]) not in without:
            out.append(i)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train-root", type=Path, default=wdata.TRAIN_ROOT)
    ap.add_argument("--check-root", type=Path, default=Path(r"C:\Dacon\WM_Shared\holdout_v1_sub64"))
    ap.add_argument("--check-cameras", type=Path, default=Path(r"C:\Dacon\WM_Shared\arm\look3\full\raw\cameras.json"))
    ap.add_argument("--check-clips", type=int, default=24)
    ap.add_argument("--first", type=int, default=0, help="place in the order of the clips")
    ap.add_argument("--clips", type=int, default=60_000, help="after so many clips the learning rate has come down and the training ends")
    ap.add_argument("--widths", type=int, nargs="+", default=WIDTHS)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--frames", type=int, default=6, help="frames of a clip that are drawn in a step")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--features", type=float, default=0.1, help="weight of the features in the loss")
    ap.add_argument("--reach", type=int, default=4, help="pixels by which the true frames may be bent, see aligned")
    ap.add_argument("--recolour", type=float, default=0.5, help="share of the clips that are shown in other colours")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-minutes", type=float, default=10)
    ap.add_argument("--check-every", type=int, default=1000, help="steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=1), encoding="utf-8")
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    def log(row: dict) -> None:
        print(json.dumps(row), flush=True)
        with (args.out / "log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    plan = dict(np.load(args.plan))
    corrected = Corrections(plan["names"], mirrored=True, wrist=True)
    scenes = Scenes(plan, corrected, SIZE, args.seed)
    order = usable(plan, scenes, args.first, args.clips)
    net, seen = Painter(args.widths).to(device, memory_format=torch.channels_last), Seen().to(device, memory_format=torch.channels_last)
    mean = {k: v.detach().clone() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01, fused=device.type == "cuda")
    step, resume, settings = 0, args.out / "resume.pt", recipe(args)
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        other = {k: (state["recipe"].get(k), v) for k, v in settings.items() if state["recipe"].get(k) != v}
        if other:
            raise SystemExit(f"{resume} was trained with other settings (saved, now): {other}")
        net.load_state_dict(state["net"]), opt.load_state_dict(state["opt"])
        mean, step = {k: v.to(device) for k, v in state["mean"].items()}, state["step"]
    total = len(order) // args.batch
    data = cl.PlannedClips(plan, args.train_root, *SIZE, scenes)
    loader = DataLoader(Subset(data, order[step * args.batch : total * args.batch]), batch_size=args.batch, num_workers=args.workers,
                        pin_memory=device.type == "cuda", drop_last=True, prefetch_factor=4 if args.workers else None)
    later = usable(plan, scenes, order[-1] + 1, args.check_clips, frozenset(plan["episode"][order].tolist()))
    check = Check(args.check_root, args.check_cameras, args.check_clips, data, later, device) if args.check_every else None
    log({"parameters_m": round(sum(p.numel() for p in net.parameters()) / 1e6, 2), "from_step": step, "steps": total, "clips": len(order)})

    def save() -> None:
        use = {"net": {k: v.half().cpu() for k, v in mean.items()}, "widths": net.widths, "step": step, "steps": total, "recipe": settings}
        all_of_it = {"net": net.state_dict(), "opt": opt.state_dict(), "mean": mean, "step": step, "recipe": settings}
        for name, state in (("resume.pt", all_of_it), ("paint.pt", use)):
            torch.save(state, args.out / f"{name}.tmp")
            (args.out / f"{name}.tmp").replace(args.out / name)

    def look() -> None:
        now = {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(mean)
        log({"step": step, "check": check(net, seen)})
        net.load_state_dict(now)

    sums, start, saved, mark, waited, fetch = {}, time.time(), time.time(), time.time(), 0.0, time.time()
    for frames, _, clips, scene in loader:
        waited += time.time() - fetch
        rng, rows = np.random.default_rng([args.seed, step]), []
        for i in range(len(clips)):
            picks = [0, *sorted(rng.choice(np.arange(1, NUM_FRAMES), args.frames, replace=False).tolist())]
            one, true = {k: v[i].to(device, non_blocking=True) for k, v in scene.items()}, frames[i, picks].to(device, non_blocking=True)
            if rng.random() < args.recolour:
                one["small"], one["big"], one["back"], true = recoloured([one["small"], one["big"], one["back"], true], rng)
            x, arm = inputs(one, picks)
            true = true.permute(0, 3, 1, 2).float() / 255
            rows.append((x, true, moving(true, arm), torch.tensor(picks, device=device).float()))
        x, true, weight, times = (torch.cat(t) for t in zip(*rows))
        for g in opt.param_groups:
            left = 0.5 + 0.5 * math.cos(math.pi * min(1.0, step / total))
            g["lr"] = args.lr * min(1.0, (step + 1) / args.warmup) * (0.05 + 0.95 * left)
        with half(device):
            colour, share = net(x.to(memory_format=torch.channels_last), times, len(clips))
            on = times > 0
            drawn = painted((x[on, :3] + 1) / 2, colour[on], share[on])
            goal = aligned(true[on], drawn.detach(), args.reach) if args.reach else true[on]
            parts = losses(drawn, goal, weight[on], seen)
            loss = parts["pixels"] + args.features * parts["features"] + SHARE * share[on].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        size = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if torch.isfinite(size):
            opt.step()
        step += 1
        with torch.no_grad():
            keep = min(args.ema, step / (step + 10))
            now = net.state_dict()
            torch._foreach_lerp_(list(mean.values()), [now[k] for k in mean], 1 - keep)
        for k, v in {**parts, "share": share[on].mean(), "size": size, "rough": ((x[on, :3] + 1) / 2 - goal).abs().mean()}.items():
            sums[k] = sums.get(k, 0) + v.detach().float()
        if step % 50 == 0 or step == total:
            n = 50 if step % 50 == 0 else step % 50
            seconds = time.time() - mark
            log({"step": step, **{k: round(float(v) / n, 5) for k, v in sums.items()}, "lr": round(opt.param_groups[0]["lr"], 7),
                 "clips_per_s": round(n * args.batch / seconds, 2), "waited": round(waited / seconds, 2),
                 "gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else 0})
            sums, mark, waited = {}, time.time(), 0.0
        if check is not None and step % args.check_every == 0:
            look()
        if time.time() - saved > args.save_minutes * 60:
            save()
            saved = time.time()
            if (args.out / "STOP").exists():
                raise SystemExit(f"stopped at step {step} because of {args.out / 'STOP'}")
        fetch = time.time()
    save()
    if check is not None:
        look()
    print(json.dumps({"done": step, "hours": round((time.time() - start) / 3600, 2)}), flush=True)


# use

def load(path: Path, device) -> Painter:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["step"] < state["steps"]:
        raise SystemExit(f"{path} is from the middle of a training: {state['step']} of {state['steps']} steps")
    net = Painter(state["widths"])
    net.load_state_dict({k: v.float() for k, v in state["net"].items()})
    return net.to(device).eval()


@torch.no_grad()
def better(net: Painter, scene: dict[str, torch.Tensor], video: torch.Tensor, marks: torch.Tensor) -> torch.Tensor:
    """A whole rough video (T, h, w, 3) uint8 with the arm that the network draws, for a model that takes rough videos as an input."""
    frames = list(range(len(video)))
    x, _ = inputs(scene, frames, (video, marks))
    with half(x.device):
        colour, share = net(x, torch.tensor(frames, device=x.device).clamp(max=NUM_FRAMES - 1).float(), 1)  # it knows no later frame
    out = (painted((x[:, :3] + 1) / 2, colour, share).clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1)
    out[0] = video[0]
    return out


@torch.no_grad()
def draw(net: Painter, picture: np.ndarray, commands: torch.Tensor, camera: torch.Tensor, zero: torch.Tensor, *more) -> np.ndarray:
    """The clip's NUM_FRAMES frames in the size of its picture (H, W, 3) uint8; frame 0 is the picture itself. more: camera and zero
    points of other arms that move too."""
    video, _ = rough.laid([drawn(net, picture, commands, *arm) for arm in ((camera, zero), *more)])
    return video.numpy()


def drawn(net: Painter, picture: np.ndarray, commands: torch.Tensor, camera: torch.Tensor, zero: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The video in which this arm moves, and what its pixels show (as of rough.rough_video)."""
    device, frames = next(net.parameters()).device, list(range(NUM_FRAMES))
    scene = guide.scene(picture, commands, camera, zero, SIZE)
    x, _ = inputs({k: v.to(device) for k, v in scene.items()}, frames)
    with half(device):
        colour, share = net(x, torch.tensor(frames, device=device).float(), 1)
    q = scene["q"][frames]
    full, marks = rough.rough_video(picture, q, scene["camera"], picture.shape[:2], source=1, device=str(device))
    full = full.permute(0, 3, 1, 2).float() / 255
    colour, share = (F.interpolate(t.float(), size=picture.shape[:2], mode="bicubic", align_corners=False).clamp(0, 1) for t in (colour, share))
    video = (painted(full, colour, share).clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu()
    video[0] = torch.tensor(picture)
    return video, marks.cpu()


if __name__ == "__main__":
    main()
