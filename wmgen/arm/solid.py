"""A solid model of the SO-100, learned from the training videos alone, and rough videos drawn with it (without a video model).

wmgen.arm.rough moves the arm's pixels of the first picture with seven capsules, so what the first picture does not show is painted
in flat colours and has no shape. Here every rigid part (the six of wmgen.arm.body and the base) is a grid of small cubes with a
density, a share of printed plastic and a brightness, found by wmgen.arm.solid_fit from pictures of training episodes whose
cameras are known; the robots differ in their colours. For a new clip the camera is moved a little until the model looks like the
arm in the first picture (`align`). Then every place of the arm in a later frame looks up where the same place of the surface was
in the first picture (`render`): if it was seen there, it has the picture's colour; if something else was seen there, the model is
wrong and nothing is drawn; if it was hidden or outside of the picture, it has the model's colour. Pixels of the arm that the model
does not have, such as things in the hand, move with the nearest part.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from wmgen.arm import body, finder, rough
from wmgen.arm.rough import FILLED, KEPT, MOVED, PAINTED

PARTS = body.PARTS + 1  # and the base, which stands still
# the boxes of the parts in their axes (wmgen.arm.body.parts), metres. Parts 0 to 3 and the base: along, to the robot's right, down
LOW = torch.tensor([[-0.07, -0.07, -0.17], [-0.05, -0.055, -0.05], [-0.05, -0.055, -0.065], [-0.045, -0.06, -0.06], [-0.09, -0.07, -0.04],
                    [-0.035, -0.035, -0.04], [-0.13, -0.07, -0.09]])
HIGH = torch.tensor([[0.10, 0.07, 0.0], [0.165, 0.055, 0.075], [0.175, 0.055, 0.05], [0.10, 0.06, 0.06], [0.07, 0.07, 0.125],
                     [0.045, 0.035, 0.105], [0.08, 0.07, 0.01]])
STILL = torch.tensor([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])  # the axes of the base
BASE = (torch.tensor([-0.07, 0, 0.035]), torch.tensor([0.01, 0, 0.035]), 0.04)  # a capsule inside the base: start, end, radius
OWNER = torch.cat([body.PART, torch.tensor([body.PARTS])])  # part of the eight capsules
SHARP = 400.0  # opacity per metre and unit of density
FAR = 1e3  # a depth behind everything
SMALL = (240, 320)  # size of the pictures to which the model is brought
# units of what `align` changes, so that one learning rate fits all: joints (degrees), gripper's gain (logarithm), lens, focal length
# (logarithm), turn (radians), shift (metres)
ZERO, OPEN, LENS, VIEW = 3.0, 0.2, 0.3, (0.03, 0.03, 0.01)
# `align` in a third of the time: the arm comes to lie 1.5 pixels (of 640) from where the full one puts it, which itself is 9 off
QUICK = {"steps": 40, "rays": 1024, "samples": 12, "pace": 2.5}
PAINTS = PARTS + 1  # colours of a robot: of the plastic of every part, and of everything else


class Solid(nn.Module):
    """The grids: for every part (1, 3, z, y, x) of density, share of plastic (logit) and brightness (logarithm)."""

    def __init__(self, grids: list[torch.Tensor], dark: torch.Tensor | None = None):
        super().__init__()
        self.grids = nn.ParameterList([nn.Parameter(g, requires_grad=False) for g in grids])
        self.register_buffer("dark", torch.full((3,), 0.12) if dark is None else dark)  # what is not plastic, to begin with
        self.sha256 = ""  # of its file
        self.seconds = {"found": 0.0, "drawn": 0.0}  # how long it has taken to bring it onto pictures, and to draw rough videos (`timed`)

    def march(self, rays: torch.Tensor, turn: torch.Tensor, origin: torch.Tensor, samples: int = 24,
              jitter: bool | torch.Generator = False):
        """rays (B, 3) with 1 metre of depth, turn (B, PARTS, 3, 3) and origin (B, PARTS, 3) of the parts in the camera's axes ->
        what they meet, and how much of what is behind is seen (B,). Of every part whose box some rays cross: its number, these rays
        (N,), and of the samples along each of them from near to far the weight, share of plastic, brightness and depth (N, samples).
        jitter: the samples lie anywhere in their steps, by this generator's numbers or by those of torch's own."""
        b, dev, rng = len(rays), rays.device, jitter if isinstance(jitter, torch.Generator) else None
        long, met = rays.norm(dim=1), []
        slot, slots = torch.zeros(b, dtype=torch.long, device=dev), []  # the how manieth box this is for a ray
        for p, grid in enumerate(self.grids):
            low, high = LOW[p].to(rays), HIGH[p].to(rays)
            o = -torch.einsum("bji,bj->bi", turn[:, p], origin[:, p])
            d = torch.einsum("bji,bj->bi", turn[:, p], rays)
            d = torch.where(d.abs() < 1e-6, torch.full_like(d, 1e-6), d)
            s, e = (low - o) / d, (high - o) / d
            near, far = torch.minimum(s, e).amax(1).clamp_min(0.05), torch.maximum(s, e).amin(1)
            at = (far > near + 1e-4).nonzero()[:, 0]
            if not len(at):
                continue
            u = (torch.arange(samples, device=dev) + (torch.rand(len(at), samples, device=dev, generator=rng) if jitter else 0.5)) / samples
            z = near[at, None] + (far - near)[at, None] * u
            x = (o[at, None] + z[..., None] * d[at, None] - low) / (high - low) * 2 - 1
            v = F.grid_sample(grid, x[None, :, None], mode="bilinear", align_corners=True, padding_mode="border")[0, :, :, 0]
            step = ((far - near) * long)[at, None] / samples
            met.append((p, at, -F.softplus(v[0]) * SHARP * step, torch.sigmoid(v[1]), v[2], z))
            slots.append(slot[at])
            slot = slot.index_add(0, at, torch.ones_like(at))
        if not met:
            return [], torch.ones(b, device=dev)
        # what is left of the light at every sample: all samples of a ray from near to far, whatever part they belong to
        boxes, i = int(slot.max()), torch.cat([m[1] for m in met])
        i = i * boxes + torch.cat(slots)
        thin = torch.cat([m[2] for m in met])
        depth = torch.full((b * boxes, samples), FAR, device=dev).index_copy(0, i, torch.cat([m[5] for m in met]).detach())
        order = depth.reshape(b, -1).argsort(1)
        through = torch.zeros(b * boxes, samples, device=dev).index_copy(0, i, thin).reshape(b, -1).gather(1, order).cumsum(1)
        after = torch.zeros_like(through).scatter(1, order, through).reshape(b * boxes, samples)[i]
        weight = ((after - thin).exp() * -torch.expm1(thin)).split([len(m[1]) for m in met])
        return [(p, at, w, share, shade, z) for (p, at, _, share, shade, z), w in zip(met, weight)], through[:, -1].exp()


def coloured(met: list[tuple], paint: torch.Tensor) -> torch.Tensor:
    """What the rays meet (Solid.march), in the colours paint (B, PAINTS, 3) in 0..1 of every ray's robot -> (B, 3)."""
    out = paint.new_zeros(len(paint), 3)
    for p, at, weight, share, shade, _ in met:
        light = weight * shade.clamp(-2, 1.2).exp()
        plastic = light * share
        out = out.index_add(0, at, plastic.sum(1, keepdim=True) * paint[at, p] + (light - plastic).sum(1, keepdim=True) * paint[at, -1])
    return out


def outside(part: int, x: torch.Tensor) -> torch.Tensor:
    """How far points (N, 3) in the axes of a part lie outside of its capsules (metres, negative: inside)."""
    q = torch.zeros(6)
    ends = [torch.cat([e, b[None]]) for e, b in zip(body.capsules(q), BASE[:2])]
    turn, origin = poses(q[None], torch.eye(3)[None], torch.zeros(1, 3))
    radius, out = torch.cat([body.RADIUS, torch.tensor([BASE[2]])]), torch.full((len(x),), 1.0)
    for k in (OWNER == part).nonzero()[:, 0].tolist():
        a, b = ((e[k] - origin[0, part]) @ turn[0, part] for e in ends)
        u = b - a
        t = ((x - a) @ u / (u @ u).clamp_min(1e-9)).clamp(0, 1)
        out = torch.minimum(out, (x - a - t[:, None] * u).norm(dim=1) - radius[k])
    return out


def corners(part: int, voxel: float) -> torch.Tensor:
    """(z, y, x, 3): the corners of the cubes of a part's grid, in its axes."""
    n = ((HIGH[part] - LOW[part]) / voxel).ceil().int() + 1
    x, y, z = (torch.linspace(float(LOW[part][i]), float(HIGH[part][i]), int(n[i])) for i in range(3))
    z, y, x = torch.meshgrid(z, y, x, indexing="ij")
    return torch.stack([x, y, z], -1)


@contextlib.contextmanager
def timed(solid: Solid, what: str):
    wait = torch.cuda.synchronize if solid.dark.is_cuda else lambda: None
    wait()
    begin = time.perf_counter()
    yield
    wait()
    solid.seconds[what] += time.perf_counter() - begin


def capsules(voxel: float = 0.01) -> list[torch.Tensor]:
    """Grids in the shape of the capsules, all of plastic: where the fit begins."""
    grids = []
    for p in range(PARTS):
        at = corners(p, voxel)
        far = outside(p, at.reshape(-1, 3)).reshape(at.shape[:3])
        grids.append(torch.stack([(-far / 0.008).clamp(-4, 1), torch.ones_like(far), torch.zeros_like(far)])[None])
    return grids


def load(path: Path, device) -> Solid:
    """The file that wmgen.arm.solid_fit writes."""
    raw = Path(path).read_bytes()
    with np.load(io.BytesIO(raw)) as z:
        grids = [torch.from_numpy(z[f"part{p}"].astype(np.float32)) for p in range(PARTS)]
        solid = Solid(grids, torch.from_numpy(z["dark"].astype(np.float32))).to(device).eval()
    solid.sha256 = hashlib.sha256(raw).hexdigest()
    return solid


def poses(q: torch.Tensor, turn: torch.Tensor, shift: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, 6) joints, rotations (B, 3, 3) and shifts (B, 3) from the robot's to the camera's axes -> rotations (B, PARTS, 3, 3) and
    origins (B, PARTS, 3) of the parts in the camera's axes."""
    r, o = body.parts(q)
    r = torch.cat([r, STILL.to(r).expand(len(q), 1, 3, 3)], 1)
    o = torch.cat([o, torch.zeros_like(o[:, :1])], 1)
    return turn[:, None] @ r, torch.einsum("bij,bpj->bpi", turn, o) + shift[:, None]


def rays_of(cells: torch.Tensor, h: int, w: int, focal: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    """Pixels (row * w + column) -> directions (..., 3) with 1 metre of depth. lens: how much farther out the edges look."""
    x = (cells % w + 0.5) / w - 0.5
    y = ((cells // w + 0.5) / h - 0.5) * body.ASPECT
    wide = (1 + lens * (x * x + y * y)) / focal
    return torch.stack([x * wide, y * wide, torch.ones_like(x)], -1)


def places(x: torch.Tensor, focal: torch.Tensor, lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The other way round: (N, 3) in the camera's axes -> places (N, 2) in picture widths from the middle, and depth."""
    u = focal * x[:, :2] / x[:, 2:].clamp_min(0.03)
    p = u
    for _ in range(4):
        p = u / (1 + lens * (p**2).sum(1, keepdim=True)).clamp_min(0.3)
    return p, x[:, 2]


def near_arm(q: torch.Tensor, camera: torch.Tensor, margin: float, h: int = 60, w: int = 80) -> tuple[torch.Tensor, torch.Tensor]:
    """(h, w): where a ray passes within `margin` metres of the capsules or the base, and the part that it hits (-1: none)."""
    a, b = (torch.cat([body.to_camera(camera, x)[None], body.to_camera(camera, y.to(q))[None, None]], 1)
            for x, y in zip(body.capsules(q), BASE[:2]))
    radius = torch.cat([body.RADIUS, torch.tensor([BASE[2]])]).to(q)
    shape, miss, _, _ = rough.surface(rough.View(camera, h, w).rays(q.device), a, b, radius)
    return (miss < margin).reshape(h, w), torch.where(miss < -0.006, OWNER.to(q.device)[shape], -1).reshape(h, w)


def spread(x: torch.Tensor, k: int) -> torch.Tensor:
    """(h, w) -> (h k * w k,): every value for k x k pixels."""
    return x.repeat_interleave(k, 0).repeat_interleave(k, 1).reshape(-1)


def align(solid: Solid, pictures: list[np.ndarray], q0: torch.Tensor, cameras: torch.Tensor, steps: int = 100, rays: int = 2048,
          seed: int = 0, samples: int = 24, pace: float = 1.0) -> dict[str, torch.Tensor]:
    """Brings the model onto the first pictures (H, W, 3) uint8 of some clips, whose joints q0 (B, 6) and cameras (B, 7) are roughly
    known -> camera (B, 7), zero (B, 6) and gain (B,) of the gripper's reading that fit better, lens (B,), paint (B, PAINTS, 3), and
    error (B, 2) before and after. A clip in which the arm is hardly in the picture keeps its camera. QUICK is a cheaper way."""
    (h, w), dev, b = SMALL, solid.dark.device, len(pictures)
    q0, cameras = q0.float().cpu(), cameras.float().cpu()
    cells, seen, behind, paint, usable = [], [], [], [], []
    for picture, q, camera in zip(pictures, q0, cameras):
        small = cv2.resize(picture, (w, h), interpolation=cv2.INTER_AREA)
        mask = rough.arm_mask(small, camera, q)
        hole = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8))
        fill = cv2.resize(cv2.inpaint(small[::2, ::2], hole[::2, ::2], 4, cv2.INPAINT_TELEA), (w, h), interpolation=cv2.INTER_CUBIC)
        back = torch.from_numpy(np.where(hole[..., None] > 0, fill, small)).reshape(-1, 3)
        near, part = (spread(x, h // 60) for x in near_arm(q, camera, 0.045))
        at, pixels, arm = near.nonzero()[:, 0], torch.from_numpy(small).reshape(-1, 3), torch.from_numpy(mask).reshape(-1)
        colour = torch.full((PAINTS, 3), 0.5)
        if arm.sum() > 40:
            colour[:] = pixels[arm].float().quantile(0.7, 0) / 255
        for p in range(PARTS):
            one = (part == p) & arm
            if one.sum() > 40:
                colour[p] = pixels[one].float().quantile(0.7, 0) / 255
        colour[-1] = solid.dark.cpu()
        usable.append(len(at) >= 100)
        cells.append(at if len(at) else torch.zeros(1, dtype=torch.long))
        seen.append(pixels)
        behind.append(back)
        paint.append(colour)
    seen, behind = (torch.stack(x).to(dev).float() / 255 for x in (seen, behind))
    start = torch.logit(torch.stack(paint).clamp(0.03, 0.97)).to(dev)
    look = start.clone().requires_grad_(True)
    move = torch.zeros(b, 15, device=dev, requires_grad=True)  # joints 6, gripper's gain 1, lens 1, focal length 1, turn 3, shift 3
    optimiser = torch.optim.Adam([{"params": [look]}, {"params": [move]}], betas=(0.9, 0.98))
    q0, cameras, errors = q0.to(dev), cameras.to(dev), []
    rng, jitter = torch.Generator().manual_seed(seed), torch.Generator(dev).manual_seed(seed)  # so that a clip's answer is its own
    with torch.enable_grad():
        for i in range(steps):
            for group, rate in zip(optimiser.param_groups, (0.05, 0.04)):
                group["lr"] = pace * rate * min(1.0, (steps - i) / (steps * 0.4))
            c = torch.stack([at[torch.randint(len(at), (rays,), generator=rng)] for at in cells]).to(dev)
            q, focal, turn, shift, lens = moved(q0, cameras, move)
            turn, origin = poses(q, turn, shift)
            k = torch.arange(b, device=dev).repeat_interleave(rays)
            r = rays_of(c, h, w, focal[:, None].exp(), lens[:, None]).reshape(-1, 3)
            met, clear = solid.march(r, turn[k], origin[k], samples, jitter)
            made = coloured(met, torch.sigmoid(look)[k]).reshape(b, rays, 3) + clear.reshape(b, rays, 1) * behind.gather(1, c[..., None].expand(-1, -1, 3))
            e = ((made - seen.gather(1, c[..., None].expand(-1, -1, 3))) ** 2 + 1e-4).sqrt().mean(-1).clamp_max(0.4).mean(1)
            kept = 1e-3 * (move**2 * move.new_tensor([0.5] * 6 + [3, 10] + [1 / 7] * 7)).sum(1) + 1e-3 * ((look - start) ** 2).mean((1, 2))
            optimiser.zero_grad()
            (e + kept).sum().backward()
            optimiser.step()
            errors.append(e.detach())
    use = torch.tensor(usable, device=dev)
    move = torch.where(use[:, None], move.detach(), torch.zeros_like(move))
    _, focal, turn, shift, lens = moved(q0, cameras, move)
    camera = torch.cat([focal[:, None], torch.stack([finder.rotation_vector(t.cpu()) for t in turn]).to(shift), shift], 1)
    few = min(5, steps)
    return {"camera": camera, "zero": move[:, :6] * ZERO, "gain": (move[:, 6] * OPEN).exp(), "lens": lens,
            "paint": torch.where(use[:, None, None], torch.sigmoid(look.detach()), torch.sigmoid(start)),
            "error": torch.stack([torch.stack(errors[:few]).mean(0), torch.stack(errors[-few:]).mean(0)], 1)}


def moved(q: torch.Tensor, camera: torch.Tensor, move: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """What `align` looks for: (B, 15) changes -> joints (B, 6), logarithm of the focal length (B,), rotation (B, 3, 3) and shift
    (B, 3) from the robot's to the camera's axes, lens (B,)."""
    turn = body.rotation(move[:, 9:12] * VIEW[1] + 1e-9) @ body.rotation(camera[:, 1:4])
    return (corrected(q, move[:, :6] * ZERO, (move[:, 6] * OPEN).exp()), camera[:, 0] + move[:, 8] * VIEW[0], turn,
            camera[:, 4:7] + move[:, 12:15] * VIEW[2], move[:, 7] * LENS)


def corrected(q: torch.Tensor, zero: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    """(..., 6) joint readings with better zero points and another gain of the gripper's."""
    q = q + zero
    return torch.cat([q[..., :5], q[..., 5:] * gain[..., None]], -1)


def fitted(solid: Solid, pictures: list[np.ndarray], q0: torch.Tensor, cameras: torch.Tensor, **how) -> list[dict[str, torch.Tensor]]:
    """`align` and `masks` for the first pictures of some clips -> for every clip what wmgen.c3.guide.scene needs, on the CPU."""
    found = align(solid, pictures, q0, cameras, **how)
    masked = masks(solid, pictures, q0, found)
    return [{**{k: v[i].cpu() for k, v in found.items()}, "mask": torch.from_numpy(m)} for i, m in enumerate(masked)]


class Seen:
    """The model at the frames of one clip, whose camera (7,), lens () and paint (PAINTS, 3) are known."""

    def __init__(self, solid: Solid, q: torch.Tensor, camera: torch.Tensor, lens: torch.Tensor, paint: torch.Tensor):
        self.solid, self.focal, self.lens, self.paint = solid, camera[0].exp(), lens, paint
        turn = body.rotation(camera[1:4])
        self.turn, self.origin = poses(q, turn.expand(len(q), 3, 3), camera[4:7].expand(len(q), 3))  # (T, PARTS, ...)

    def look(self, frame: torch.Tensor, cells: torch.Tensor, h: int, w: int, samples: int = 24, chunk: int = 32768):
        """Pixels of pictures of h x w at some frames, both (N,) -> how much of them the model covers, the part, its depth, its colour in
        0..1 (N, 3)."""
        out = []
        for f, c in zip(frame.split(chunk), cells.split(chunk)):
            r = rays_of(c, h, w, self.focal, self.lens)
            met, clear = self.solid.march(r, self.turn[f], self.origin[f], samples)
            much, depth = r.new_zeros(len(c), PARTS), r.new_full((len(c), PARTS), FAR)
            for p, at, weight, _, _, z in met:
                mine = weight.cumsum(1)
                middle = (mine < 0.5 * mine[:, -1:]).sum(1, keepdim=True).clamp_max(samples - 1)
                much[at, p], depth[at, p] = mine[:, -1], z.gather(1, middle)[:, 0]
            own = much.argmax(1)
            colour = coloured(met, self.paint.expand(len(c), -1, -1)) / (1 - clear).clamp_min(1e-3)[:, None]
            out.append((1 - clear, own, depth.gather(1, own[:, None])[:, 0], colour))
        return tuple(torch.cat(x) for x in zip(*out))

    def around(self, h: int, w: int, step: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
        """The frames and pixels (N,) at and near which the model covers anything, from a coarse look."""
        hh, ww, frames = h // step, w // step, len(self.turn)
        cells = torch.arange(hh * ww, device=self.turn.device)
        cover = self.look(torch.arange(frames, device=cells.device).repeat_interleave(len(cells)), cells.repeat(frames), hh, ww, 16)[0]
        near = F.max_pool2d(cover.reshape(frames, 1, hh, ww), 3, 1, 1)[:, 0] > 0.02
        frame, row, col = near.repeat_interleave(step, 1).repeat_interleave(step, 2).nonzero(as_tuple=True)
        return frame, row * w + col

    def carry(self, x: torch.Tensor, part: torch.Tensor, before: torch.Tensor | int, after: torch.Tensor | int) -> torch.Tensor:
        """Points (N, 3) of the parts (N,) at the frames `before`, in the camera's axes -> where they are at the frames `after`."""
        x = torch.einsum("nji,nj->ni", self.turn[before, part], x - self.origin[before, part])
        return torch.einsum("nij,nj->ni", self.turn[after, part], x) + self.origin[after, part]

    def places(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return places(x, self.focal, self.lens)


def cut_out(small: np.ndarray, cover: np.ndarray) -> np.ndarray:
    """The arm's pixels in the first picture (h, w, 3) uint8, starting from how much of them the model covers: colours decide near its
    outline."""
    k = np.ones((3, 3), np.uint8)
    sure = cv2.erode((cover > 0.85).astype(np.uint8), k, iterations=2)
    m = np.full(cover.shape, cv2.GC_BGD, np.uint8)
    m[cv2.dilate((cover > 0.3).astype(np.uint8), k, iterations=7) > 0] = cv2.GC_PR_BGD
    m[cover > 0.5] = cv2.GC_PR_FGD
    m[sure > 0] = cv2.GC_FGD
    if sure.sum() > 30:
        try:
            cv2.setRNGSeed(0)
            cv2.grabCut(small, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            pass
    arm = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8)
    return (cv2.morphologyEx(arm, cv2.MORPH_OPEN, k) > 0) | (sure > 0)


@torch.no_grad()
def agreement(solid: Solid, pictures: list[np.ndarray], q0: torch.Tensor, found: dict[str, torch.Tensor]) -> list[tuple[float, float]]:
    """How well the model that `align` has brought onto the arms agrees with the pictures: for each the correlation between the colours of the
    picture and those of the model before what is around it, at the arm and up to four pixels beside it, and the share of the picture (SMALL)
    that this is. 0 and 0 where the model is not to be seen."""
    out, (h, w), dev = [], SMALL, solid.dark.device
    for i, picture in enumerate(pictures):
        q = corrected(q0[i : i + 1].float().to(dev), found["zero"][i : i + 1], found["gain"][i : i + 1])
        seen = Seen(solid, q, found["camera"][i], found["lens"][i], found["paint"][i])
        cover, colour = torch.zeros(h * w, 1, device=dev), torch.zeros(h * w, 3, device=dev)
        frame, cells = seen.around(h, w)
        if len(cells):
            much, _, _, colour[cells] = seen.look(frame, cells, h, w)
            cover[cells] = much[:, None]
        cover, colour = cover.reshape(h, w, 1).cpu().numpy(), colour.reshape(h, w, 3).cpu().numpy()
        near = cv2.dilate((cover[..., 0] > 0.3).astype(np.uint8), np.ones((9, 9), np.uint8))
        small = cv2.resize(picture, (w, h), interpolation=cv2.INTER_AREA)
        around = cv2.inpaint(small, near, 4, cv2.INPAINT_TELEA) / 255
        made, true = (around * (1 - cover) + colour * cover)[near > 0].ravel(), small[near > 0].ravel() / 255
        alike = float(np.corrcoef(made, true)[0, 1]) if near.any() and made.std() > 0 and true.std() > 0 else 0.0
        out.append((alike, float(near.mean())))
    return out


@torch.no_grad()
def masks(solid: Solid, pictures: list[np.ndarray], q0: torch.Tensor, found: dict[str, torch.Tensor]) -> list[np.ndarray]:
    """The arm's pixels (SMALL) in the first pictures of clips to which the model has been brought (`align`)."""
    out, (h, w), dev = [], SMALL, solid.dark.device
    for i, picture in enumerate(pictures):
        q = corrected(q0[i : i + 1].float().to(dev), found["zero"][i : i + 1], found["gain"][i : i + 1])
        seen = Seen(solid, q, found["camera"][i], found["lens"][i], found["paint"][i])
        cover = torch.zeros(h * w, device=dev)
        frame, cells = seen.around(h, w)
        if len(cells):
            cover[cells] = seen.look(frame, cells, h, w)[0]
        out.append(cut_out(cv2.resize(picture, (w, h), interpolation=cv2.INTER_AREA), cover.reshape(h, w).cpu().numpy()))
    return out


@torch.no_grad()
def render(solid: Solid, scene: dict[str, torch.Tensor], q: torch.Tensor, camera: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The rough video (T, h, w, 3) uint8 and its marks (T, h, w), like wmgen.arm.rough.render. scene: what wmgen.arm.rough.still makes
    of the first picture with the mask of `masks`, and "lens" and "paint" of `align`; q (T, 6) and camera (7,) are the better ones."""
    (h, w), frames, dev = scene["small"].shape[:2], len(q), q.device
    seen, cells = Seen(solid, q.float(), camera.float(), scene["lens"], scene["paint"]), h * w
    small, arm = scene["small"].reshape(-1, 3).float(), scene["arm"].reshape(-1)
    video, marks = scene["small"].expand(frames, -1, -1, -1).clone(), torch.zeros(frames, h, w, dtype=torch.uint8, device=dev)
    frame, cell = seen.around(h, w)
    if not len(cell) or not arm.any():
        return video, marks
    cover, part, depth, colour = seen.look(frame, cell, h, w)
    first = frame == 0

    # the surface that the first picture shows
    c0, x0 = cell[first], rays_of(cell[first], h, w, seen.focal, seen.lens) * depth[first][:, None]
    cover0 = torch.zeros(cells, device=dev).index_copy(0, c0, cover[first])
    depth0 = torch.full((cells,), FAR, device=dev).index_copy(0, c0, torch.where(cover[first] > 0.4, depth[first], FAR))
    # the arm's pixels that the model does not have go with the nearest capsule
    other = (arm & (cover0 < 0.4)).nonzero()[:, 0]
    r = rays_of(other, h, w, seen.focal, seen.lens)
    a, b = (body.to_camera(camera.float(), x)[None] for x in body.capsules(q[0].float()))
    shape, miss, z, _ = rough.surface(r, a, b, body.RADIUS.to(dev))
    near = miss < 0.05
    other, xo, po = other[near], (r * z[:, None])[near], body.PART.to(dev)[shape[near]]

    def paths(x: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Points of the first frame -> their places (T, N, 2) and depths (T, N) at all frames."""
        n = len(x)
        y = seen.carry(x.repeat(frames, 1), p.repeat(frames), 0, torch.arange(frames, device=dev).repeat_interleave(n))
        at, z = seen.places(y)
        return at.reshape(frames, n, 2), z.reshape(frames, n)

    gone = torch.zeros(cells, device=dev)
    own, _ = paths(x0, part[first])
    gone[c0[((own - own[:1]).norm(dim=-1).amax(0) * w > 1.2) & arm[c0]]] = 1
    loose, zo = paths(xo, po)
    apart = (loose - loose[:1]).norm(dim=-1).amax(0) * w > 1.2
    gone[other[apart]] = 1
    gone = F.max_pool2d(gone.reshape(1, 1, h, w), 5, 1, 2)
    soft = F.avg_pool2d(gone, 3, 1, 1).reshape(-1, 1)
    back = small * (1 - soft) + scene["back"].reshape(-1, 3).float() * soft
    gone = gone.reshape(-1) > 0

    # the model's colours meet those of the picture, part by part
    good = (cover[first] > 0.7) & arm[c0]
    there, mine, whose = small[c0], colour[first] * 255, part[first]
    gain = torch.ones(PARTS, 3, device=dev)
    if good.sum() > 100:
        gain[:] = there[good].mean(0) / mine[good].mean(0).clamp_min(8)
        for p in range(PARTS):
            one = good & (whose == p)
            if one.sum() > cells / 400:
                gain[p] = there[one].mean(0) / mine[one].mean(0).clamp_min(8)
    gain = gain.clamp(0.4, 2.5)

    # every place of the arm in the later frames looks up the first picture
    later = ~first
    frame, cell, cover, part, depth, colour = (x[later] for x in (frame, cell, cover, part, depth, colour))
    x = seen.carry(rays_of(cell, h, w, seen.focal, seen.lens) * depth[:, None], part, frame, 0)
    at, z = seen.places(x)
    here = torch.stack([(cell % w + 0.5) / w - 0.5, ((cell // w + 0.5) / h - 0.5) * body.ASPECT], -1)

    def lookup(image: torch.Tensor, mode: str = "bilinear") -> torch.Tensor:
        """(C, H, W) -> (N, C)"""
        where = torch.stack([at[:, 0] * 2, at[:, 1] / body.ASPECT * 2], -1)
        return F.grid_sample(image[None].float(), where[None, None], mode=mode, align_corners=False, padding_mode="border")[0, :, 0].T

    d = depth0.reshape(1, 1, h, w)
    front = -F.max_pool2d(-d, 3, 1, 1)[0]
    deep = F.max_pool2d(torch.where(d < FAR, d, 0.0), 3, 1, 1)[0]
    front, deep = (lookup(x, "nearest")[:, 0] for x in (front, deep))
    inside = (at[:, 0].abs() < 0.5) & (at[:, 1].abs() < body.ASPECT / 2) & (z > 0.05)
    shown = inside & (front < FAR) & (z < deep + 0.012) & (z > front - 0.02)  # the first picture shows this place
    is_arm = lookup(scene["arm"][None])[:, 0] >= 0.5
    wrong = inside & ~is_arm & (shown | (front >= FAR))
    known = shown & is_arm
    rest = ((at - here).norm(dim=1) * w < 0.75) & (shown | ~inside) & ~gone[cell]  # has not moved, and is still in the background
    alpha = ((cover - 0.3) / 0.4).clamp(0, 1) * ~wrong * ~rest
    source = scene["big"].permute(2, 0, 1)
    colour = torch.where(known[:, None], lookup(source), (colour * gain[part] * 255).clamp(0, 255))
    index = frame * cells + cell
    layer = torch.zeros(frames * cells, 3, device=dev).index_copy(0, index, colour)
    shares = torch.zeros(frames * cells, device=dev).index_copy(0, index, alpha)
    kind = torch.zeros(frames * cells, dtype=torch.uint8, device=dev).index_copy(0, index, torch.where(known, MOVED, PAINTED).to(torch.uint8))
    front = torch.full((frames * cells,), FAR, device=dev).index_copy(0, index, torch.where(alpha > 0.3, depth, FAR))

    # and the pixels without a place on the model are put where they go
    col, row = ((loose[..., 0] + 0.5) * w).floor().long(), ((loose[..., 1] / body.ASPECT + 0.5) * h).floor().long()
    good = (col >= 0) & (col < w) & (row >= 0) & (row < h) & (zo > 0.05) & apart
    good[0] = False
    t, n = good.nonzero(as_tuple=True)
    index, z = (t * h + row[t, n]) * w + col[t, n], zo[t, n]
    ok = z < front[index] + 0.02
    index, z, n = index[ok], z[ok], n[ok]
    if len(index):
        nearest = torch.full((frames * cells,), FAR, device=dev).scatter_reduce_(0, index, z, "amin")
        top = z < nearest[index] + 0.006
        put = torch.zeros(frames * cells, 4, device=dev)
        put.index_add_(0, index[top], torch.cat([small[other][n[top]], torch.ones_like(z[top])[:, None]], 1))
        blur = F.avg_pool2d(put.reshape(frames, h, w, 4).permute(0, 3, 1, 2), 3, 1, 1).permute(0, 2, 3, 1).reshape(-1, 4)
        there = put[:, 3] > 0
        image = torch.where(there[:, None], put[:, :3] / put[:, 3:].clamp_min(1), blur[:, :3] / blur[:, 3:].clamp_min(1e-6))
        on = (there | (blur[:, 3] > 0.4)) & (shares < 0.5)
        layer[on], shares[on], kind[on] = image[on], 1.0, MOVED

    # soft edges
    grid = torch.cat([layer * shares[:, None], shares[:, None]], 1).reshape(frames, h, w, 4).permute(0, 3, 1, 2)
    grid = F.avg_pool2d(grid, 3, 1, 1, count_include_pad=False).permute(0, 2, 3, 1).reshape(-1, 4)
    layer = torch.where(shares[:, None] > 0.5, layer, grid[:, :3] / grid[:, 3:].clamp_min(1e-3))
    shares = (shares * 0.7 + grid[:, 3] * 0.3)[:, None]
    video = back.repeat(frames, 1) * (1 - shares) + layer * shares
    video = video.round().clamp(0, 255).to(torch.uint8).reshape(frames, h, w, 3)
    still = torch.where(gone, FILLED, torch.where(arm, MOVED, KEPT)).to(torch.uint8).repeat(frames)  # the arm where it rests counts as moved
    marks = torch.where(shares[:, 0] > 0.5, kind, still).reshape(frames, h, w)
    video[0], marks[0] = scene["small"], KEPT
    return video, marks
