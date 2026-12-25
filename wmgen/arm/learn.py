"""Training of wmgen.arm.finder on single frames of the training robots.

Where the nine points are in a frame (wmgen.arm.frames) follows from the camera of its dataset (wmgen.arm.fit) and the joint
readings, so nobody has to mark anything. Every frame is changed at random before it is used: another direction, zoom and roll of the camera, which
is an exact new view of the same scene, the mirror image, other colours, pieces of other frames laid over it. Part of the pictures
show two arms: the arm of one frame, cut out, laid over a frame of the same robot in another pose or of another robot. The joint
readings are as often those of the arm that was laid over as those of the arm below it, so nothing else tells which one is meant.

python -m wmgen.arm.learn --frames C:/Dacon/WM_Shared/arm/episodes C:/Dacon/WM_Shared/arm/holdout --out <finder.pt> --steps 8000
--start <finder.pt> goes on from a trained network. The network in use was trained twice (docs/STATUS.md 48): 8,000 steps in which
the arm that was laid over was always the one that is meant, and with --start from there --lr 1e-4 --steps 4000 as written here.
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from wmgen.arm import body, finder, fit
from wmgen.arm.frames import HEIGHT as FH, WIDTH as FW, pictures
from wmgen.arm.rough import View, surface

ZERO_NOISE = 2.5  # degrees of noise on the joint readings that the network is told: the zero points of the fitted robots spread like that
UNSURE = 0.3  # share of the frames without the wrist roll, whose zero point is another one in a quarter of the training robots


class Frames:
    """The stored frames of the chosen datasets (at most `most` of each) from the episodes for which the camera holds: JPEG
    pictures and masks of what differs from the empty scene."""

    def __init__(self, folders: list[Path], table: dict, keys: list[str], most: int | None = None):
        self.keys, self.jpg, bits, q, true, camera, episode, self.by = keys, [], [], [], [], [], [], []
        for key in keys:
            z, row, n = fit.stored(folders, key), table[key], len(self.jpg)
            on = np.flatnonzero(np.isin(z["episode"], row["episodes"]))
            if most and len(on) > most:
                on = on[np.linspace(0, len(on) - 1, most).round().astype(int)]
            jpg = pictures(z)
            self.jpg += [jpg[i].copy() for i in on]
            bits.append(z["mask"][on])
            episode.append(z["episode"][on])
            q.append(z["q"][on])
            true.append(z["q"][on] + np.array(row["zero"], np.float32))
            camera.append(np.repeat(np.array(row["camera"], np.float32)[None], len(on), 0))
            self.by.append(np.arange(n, len(self.jpg)))
        self.bits, self.episode = np.concatenate(bits), np.concatenate(episode)
        self.q, self.true, self.camera = (torch.from_numpy(np.concatenate(x)).float() for x in (q, true, camera))

    def read(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        return cv2.imdecode(self.jpg[i], cv2.IMREAD_COLOR)[:, :, ::-1].copy(), np.unpackbits(self.bits[i]).reshape(FH, FW)

    def batch(self, index: np.ndarray, pool: ThreadPoolExecutor) -> dict[str, torch.Tensor]:
        pictures, masks = zip(*pool.map(self.read, index))
        return {"x": torch.from_numpy(np.stack(pictures)), "mask": torch.from_numpy(np.stack(masks)), "q": self.q[index],
                "true": self.true[index], "camera": self.camera[index]}


def ahead(frames: Frames, batch: int, steps: int, seed: int):
    """Pairs of batches of training frames, read by other threads: a random dataset for each place, then one of its frames, and a
    second frame to go with it, in three of five cases of the same dataset."""
    rng, out = np.random.default_rng(seed), queue.Queue(4)

    def work():
        try:
            with ThreadPoolExecutor(4) as pool:
                for _ in range(steps):
                    sets = rng.integers(0, len(frames.by), batch)
                    first = np.array([rng.choice(frames.by[d]) for d in sets])
                    same = rng.random(batch) < 0.6
                    other = np.array([rng.choice(frames.by[d if s else rng.integers(0, len(frames.by))]) for d, s in zip(sets, same)])
                    out.put((frames.batch(first, pool), frames.batch(other, pool)))
        except Exception as e:  # the training would wait for ever
            out.put(e)

    threading.Thread(target=work, daemon=True).start()
    for _ in range(steps):
        got = out.get()
        if isinstance(got, Exception):
            raise got
        yield got


def turns(yaw: torch.Tensor, pitch: torch.Tensor, roll: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros_like(yaw)
    x, y, z = (body.rotation(torch.stack(v, -1)) for v in ((pitch, zero, zero), (zero, yaw, zero), (zero, zero, roll)))
    return z @ x @ y


class Changes:
    """Random changes of a batch, on the GPU."""

    def __init__(self, device, seed: int):
        self.device, self.rng = device, torch.Generator(device).manual_seed(seed)

    def uniform(self, *shape) -> torch.Tensor:
        return torch.rand(*shape, device=self.device, generator=self.rng)

    def normal(self, *shape) -> torch.Tensor:
        return torch.randn(*shape, device=self.device, generator=self.rng)

    def camera(self, b: int) -> dict[str, torch.Tensor]:
        """How the cameras of b frames turn, zoom and roll, and which frames are seen in a mirror."""
        roll = self.normal(b) * 0.18 + (self.uniform(b) < 0.15) * (self.uniform(b) - 0.5) * 2 * math.pi
        return {"turn": turns(self.normal(b) * 0.14, self.normal(b) * 0.12, roll), "mirror": self.uniform(b) < 0.5,
                "zoom": (self.normal(b) * 0.22).clamp(-0.5, 0.5).exp()}

    def aside(self, c: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Changes that show a second arm beside one that is seen with the changes c: turned a little away in any direction, half of
        them also turned round. A third of them are free."""
        b, free = len(c["zoom"]), self.camera(len(c["zoom"]))
        way, far = self.uniform(b) * 2 * math.pi, 0.2 + 0.4 * self.uniform(b)
        near = turns(far * way.cos(), far * way.sin(), (self.uniform(b) < 0.5) * (self.uniform(b) - 0.5) * 2 * math.pi) @ c["turn"]
        any_way = self.uniform(b) < 1 / 3
        return {"turn": torch.where(any_way[:, None, None], free["turn"], near), **{k: torch.where(any_way, free[k], c[k]) for k in ("mirror", "zoom")}}

    def look(self, x: torch.Tensor, focal: torch.Tensor, c: dict[str, torch.Tensor], padding: str = "border"):
        """Pictures (B, C, 240, 320) taken with these focal lengths, seen by the changed cameras: (B, C, 256, 320) and where the
        changed picture shows something that the old one shows (B, 1, 256, 320)."""
        b = len(x)
        v, u = torch.meshgrid((torch.arange(finder.H, device=self.device) + 0.5 - finder.H / 2) / finder.W,
                              (torch.arange(finder.W, device=self.device) + 0.5 - finder.W / 2) / finder.W, indexing="ij")
        side = torch.where(c["mirror"], -1.0, 1.0)[:, None, None]
        new = (focal * c["zoom"])[:, None, None]
        rays = torch.stack([side * u / new, v / new, torch.ones_like(u).expand(b, -1, -1)], -1)
        old = torch.einsum("bhwj,bji->bhwi", rays, c["turn"])
        z = old[..., 2].clamp_min(0.05)
        grid = torch.stack([2 * focal[:, None, None] * old[..., 0] / z, 2 * focal[:, None, None] * old[..., 1] / z / body.ASPECT], -1)
        inside = ((grid.abs() <= 1).all(-1) & (old[..., 2] > 0.05))[:, None]
        return F.grid_sample(x, grid, mode="bilinear", padding_mode=padding, align_corners=False), inside.float()

    def places(self, points: torch.Tensor, camera: torch.Tensor, c: dict[str, torch.Tensor]) -> torch.Tensor:
        """(B, 9, 3) in the robot's axes -> places (B, 9, 2) in the changed pictures."""
        y = torch.einsum("bij,bkj->bki", body.rotation(camera[:, 1:4]), points) + camera[:, None, 4:7]
        y = torch.einsum("bij,bkj->bki", c["turn"], y)
        z = y[..., 2:]
        p = (camera[:, 0].exp() * c["zoom"])[:, None, None] * y[..., :2] / z.clamp_min(0.05)
        p = torch.where(z > 0.05, p, torch.full_like(p, 9.0))
        return p * torch.stack([torch.where(c["mirror"], -1.0, 1.0), torch.ones_like(c["zoom"])], -1)[:, None]

    def colours(self, x: torch.Tensor) -> torch.Tensor:
        b = len(x)
        eye = torch.eye(3, device=self.device)
        mix = eye + self.normal(b, 3, 3) * 0.12
        order = torch.stack([torch.randperm(3, device=self.device, generator=self.rng) for _ in range(b)])
        mix = torch.where((self.uniform(b) < 0.25)[:, None, None], eye[order], mix)
        x = torch.einsum("bij,bjhw->bihw", mix, x) * (self.normal(b, 1, 1, 1) * 0.22).exp() + self.normal(b, 3, 1, 1) * 0.06
        x = x.clamp(1e-4, 1) ** (self.normal(b, 1, 1, 1) * 0.25).exp()
        blurred = F.interpolate(F.avg_pool2d(x, 2), scale_factor=2, mode="bilinear", align_corners=False)
        x = torch.where(self.uniform(b, 1, 1, 1) < 0.3, blurred, x)
        return (x + self.normal(*x.shape) * self.uniform(b, 1, 1, 1) * 0.05).clamp(0, 1)

    def pieces(self, x: torch.Tensor) -> torch.Tensor:
        """Up to three rectangles of another picture of the batch laid over each."""
        b, _, h, w = x.shape
        other = x[torch.randperm(b, device=self.device, generator=self.rng)]
        rows, cols = torch.arange(h, device=self.device)[None, :, None], torch.arange(w, device=self.device)[None, None]
        for _ in range(3):
            size, at = 0.08 + 0.22 * self.uniform(b, 2, 1, 1), self.uniform(b, 2, 1, 1)
            on = ((rows - at[:, 0] * h).abs() < size[:, 0] * h / 2) & ((cols - at[:, 1] * w).abs() < size[:, 1] * w / 2)
            x = torch.where((on & (self.uniform(b, 1, 1) < 0.25))[:, None], other, x)
        return x


def arm_pixels(mask: torch.Tensor, true: torch.Tensor, camera: torch.Tensor) -> torch.Tensor:
    """(B, 240, 320) of what differs from the empty scene -> (B, 1, 240, 320) in 0..1: the arm. What lies under the capsules
    counts in any case (the shoulder hardly moves), what is far from them does not (moved things, people)."""
    a, b = body.capsules(true)  # (B, 7, 3)
    r = body.rotation(camera[:, 1:4])
    a, b = (torch.einsum("bij,bkj->bki", r, p) + camera[:, None, 4:7] for p in (a, b))
    grid = View(torch.zeros(7, device=mask.device), FH // 2, FW // 2).rays(mask.device)  # with focal length 1
    rays = torch.stack([grid[None, :, 0] / camera[:, :1].exp(), grid[None, :, 1] / camera[:, :1].exp(), grid[None, :, 2].expand(len(mask), -1)], -1)
    miss = surface(rays, a[:, None], b[:, None], body.RADIUS.to(mask.device))[1].reshape(len(mask), 1, FH // 2, FW // 2)
    miss = F.interpolate(miss, scale_factor=2, mode="bilinear", align_corners=False)
    return ((mask[:, None] > 0) & (miss < 0.05) | (miss < -0.004)).float()


def changed(ch: Changes, b: dict[str, torch.Tensor], other: dict[str, torch.Tensor], cut: float):
    """Two batches of `Frames` -> pictures (B, 3, 256, 320), the places of the nine points of b's arms in them (B, 9, 2), the joint
    readings that belong to them, the pixels of these arms (B, 1, 256, 320) and how each picture was made (B,): 0 from the frame of b
    alone, 1 with b's arm laid over the frame of `other`, 2 with the arm of `other` laid over the frame of b. At most `cut` of the
    pictures show two arms, 1 and 2 equally often: arms in the same pose or in the same place stay alone."""

    def seen(t, v):  # the frames t with the changes v: pictures, where they show anything, the pixels of the arms
        focal = t["camera"][:, 0].exp()
        return *ch.look(t["x"].permute(0, 3, 1, 2).float() / 255, focal, v), ch.look(arm_pixels(t["mask"], t["true"], t["camera"]), focal, v, "zeros")[0]

    n, c = len(b["x"]), ch.camera(len(b["x"]))
    x, inside, arm = seen(b, c)
    y, _, second = seen(other, ch.aside(c))
    x = torch.where((inside > 0) | (ch.uniform(n, 1, 1, 1) < 0.5), x, y)
    size = lambda a: a.sum((1, 2, 3))
    two = (size(arm * second) < 0.35 * torch.minimum(size(arm), size(second)).clamp_min(1)) & ((b["q"] - other["q"])[:, :4].abs().amax(1) > 10)
    how = (two & (ch.uniform(n) < cut)) * torch.where(ch.uniform(n) < 0.5, 1, 2)
    first, last = ((how == k)[:, None, None, None] for k in (1, 2))
    x = torch.where(first, x * arm + y * (1 - arm), torch.where(last, y * second + x * (1 - second), x))
    q = torch.where(c["mirror"][:, None], body.mirrored(b["q"]), b["q"])
    return ch.pieces(ch.colours(x)), ch.places(body.marks(b["true"]), b["camera"], c), q, torch.where(last, arm * (1 - second), arm), how


def errors(net: finder.Finder, frames: Frames, device, batch: int = 64, sure: bool = True) -> np.ndarray:
    """Distance in pixels of a 640 px wide picture between the found and the true places (frames, 9); nan for points outside of the
    picture. sure: is the wrist roll told?"""
    out = []
    with ThreadPoolExecutor(4) as pool, torch.no_grad():
        for s in range(0, len(frames.jpg), batch):
            b = {k: v.to(device) for k, v in frames.batch(np.arange(s, min(s + batch, len(frames.jpg))), pool).items()}
            x = F.pad(b["x"].permute(0, 3, 1, 2).float() / 255, (0, 0, 8, 8), mode="replicate")
            y = torch.einsum("bij,bkj->bki", body.rotation(b["camera"][:, 1:4]), body.marks(b["true"])) + b["camera"][:, None, 4:7]
            u = b["camera"][:, :1, None].exp() * y[..., :2] / y[..., 2:].clamp_min(0.05)
            seen = (u[..., 0].abs() < 0.5) & (u[..., 1].abs() < body.ASPECT / 2) & (y[..., 2] > 0.05)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logp, _ = net(x, finder.state(b["q"], torch.full((len(x),), sure, device=device)))
            found = torch.stack([finder.modes(p, 1)[0][:, 0] for p in logp])
            out.append(torch.where(seen, (found - u).norm(dim=-1) * 640, torch.nan).cpu().numpy())
    return np.concatenate(out)


def picked(net: finder.Finder, frames: Frames, device, batches: int = 12, batch: int = 32) -> dict[str, float]:
    """In pictures with two arms, the share of those in which the points are found on the arm whose joints are told (the median of the
    points within 40 pixels of a 640 px wide picture), when it was laid over the other one and when it lies below."""
    ch, near = Changes(device, 1), {1: [], 2: []}
    with torch.no_grad():
        for b, other in ahead(frames, batch, batches, 1):
            b, other = ({k: v.to(device) for k, v in t.items()} for t in (b, other))
            x, u, q, _, how = changed(ch, b, other, 1.0)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logp, _ = net(x, finder.state(q))
            far = (torch.stack([finder.modes(p, 1)[0][:, 0] for p in logp]).to(u) - u).norm(dim=-1).median(1).values * 640
            for k in near:
                near[k] += (far[how == k] < 40).tolist()
    return {name: round(float(np.mean(near[k])), 3) if near[k] else None for k, name in ((1, "above"), (2, "below"))}


def summary(e: np.ndarray, frames: Frames) -> dict:
    share = lambda limit: round(float(np.nanmean(np.where(np.isnan(e), np.nan, e < limit))), 3)
    return {"median": round(float(np.nanmedian(e)), 2), "under 10": share(10), "under 25": share(25),
            "points": dict(zip(body.MARKS, np.nanmedian(e, 0).round(1).tolist())),
            "sets": {k: round(float(np.nanmedian(e[i])), 1) for k, i in zip(frames.keys, frames.by)}}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=Path, nargs="+", required=True, help="folders of wmgen.arm.frames")
    ap.add_argument("--fits", type=Path, default=fit.TABLE)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--backbone", default=finder.BACKBONE)
    ap.add_argument("--start", type=Path, default=None, help="a trained network to go on from")
    ap.add_argument("--cut", type=float, default=0.5, help="share of the pictures with a second arm (fewer: see `changed`)")
    ap.add_argument("--every", type=int, default=1000, help="steps between checks on robots that are not trained on")
    ap.add_argument("--fold", default=None, help="k/K: leave out every K-th owner of datasets, the k-th part")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    return ap


def main() -> None:
    args = parser().parse_args()
    device = torch.device(args.device)
    table = json.loads(args.fits.read_text(encoding="utf-8"))
    keys = sorted(k for k, v in table.items() if v["episodes"] and v["split"] == "train")
    if args.fold:
        k, n = map(int, args.fold.split("/"))
        owners = sorted({x.split("/")[0] for x in keys})
        keys = [x for x in keys if owners.index(x.split("/")[0]) % n != k]
    frames = Frames(args.frames, table, keys)
    unseen = Frames(args.frames, table, sorted(k for k, v in table.items() if v["episodes"] and v["split"] == "holdout"), most=100)
    print(json.dumps({"datasets": len(keys), "frames": len(frames.jpg), "unseen datasets": len(unseen.keys), "unseen frames": len(unseen.jpg)}), flush=True)
    torch.manual_seed(args.seed)
    net = finder.Finder(args.backbone, pretrained=args.start is None).to(device)
    if args.start is not None:
        net.load_state_dict({k: v.float() if v.dtype.is_floating_point else v for k, v in torch.load(args.start, map_location=device, weights_only=False)["net"].items()})
    average = {k: v.detach().clone() for k, v in net.state_dict().items()}
    back = {id(p) for p in net.back.parameters()}
    opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) in back], "peak": 0.5 * args.lr},
                             {"params": [p for p in net.parameters() if id(p) not in back], "peak": 2 * args.lr}], lr=0.0, weight_decay=0.05)
    ch, log, start, recent = Changes(device, args.seed), [], time.time(), 0.0
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def check(step: int) -> None:
        """Errors of the averaged weights on robots that are not trained on; keeps these weights."""
        own = {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(average)
        net.eval()
        log.append({"step": step, "loss": round(recent, 3), "minutes": round((time.time() - start) / 60, 1), **summary(errors(net, unseen, device), unseen),
                    "the told arm of two": picked(net, unseen, device, batch=args.batch),
                    "without roll": dict(zip(body.MARKS, np.nanmedian(errors(net, unseen, device, sure=False), 0).round(1).tolist()))})
        print(json.dumps(log[-1]), flush=True)
        tmp = args.out.with_suffix(".tmp")
        torch.save({"net": {k: v.half().cpu() if v.dtype.is_floating_point else v.cpu() for k, v in average.items()}, "backbone": args.backbone,
                    "step": step, "args": {k: str(v) for k, v in vars(args).items()}, "datasets": keys, "log": log}, tmp)
        tmp.replace(args.out)
        net.load_state_dict(own)
        net.train()

    if args.start is not None:
        check(0)
    for step, (b, other) in enumerate(ahead(frames, args.batch, args.steps, args.seed), 1):
        scale = min(1.0, step / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for g in opt.param_groups:
            g["lr"] = g["peak"] * scale
        b, other = ({k: v.to(device, non_blocking=True) for k, v in t.items()} for t in (b, other))
        x, u, q, arm, how = changed(ch, b, other, args.cut)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            told = finder.state(q + ch.normal(len(x), 6) * ZERO_NOISE, ch.uniform(len(x)) > UNSURE)
            logp, seen = net(x, told, (ch.uniform(len(x)) > 0.1) | (how > 0))
        loss = -(finder.targets(u) * logp).sum(-1).mean()
        loss = loss + 0.5 * F.binary_cross_entropy_with_logits(seen.float(), F.avg_pool2d(arm, finder.CELL)[:, 0])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            keep = min(0.999, step / (step + 20))
            for k, v in net.state_dict().items():
                average[k].lerp_(v, 1 - keep) if v.dtype.is_floating_point else average[k].copy_(v)
        if step % 10 == 0:
            recent = loss.item() if step == 10 else 0.9 * recent + 0.1 * loss.item()
        if step % 100 == 0:
            print(json.dumps({"step": step, "loss": round(recent, 3), "minutes": round((time.time() - start) / 60, 1)}), flush=True)
        if step % args.every == 0 and step < args.steps:
            check(step)
    check(args.steps)


if __name__ == "__main__":
    main()
