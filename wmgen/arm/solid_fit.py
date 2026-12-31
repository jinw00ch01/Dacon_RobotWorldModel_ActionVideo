"""Learns the solid model of the arm (wmgen.arm.solid) from training videos, on the CPU (half an hour) or the GPU.

    python -m wmgen.arm.solid_fit shots --plan <plan.npz of a training> --out <shots.npz>
    python -m wmgen.arm.solid_fit fit --shots <shots.npz> --out <solid.npz>

shots: from every robot of the plan whose cameras are known (configs/arm_cameras.npz) some episodes; of each the frames in which the
arm is slowest, and the episode's picture without the arm: at every place the median of the frames in which neither the arm nor its
base is there, filled in from around where they always are. A robot that the split keeps for the tests may not be in the plan.
fit: one shape for all robots. Every robot has its own colours, zero points of the joints, gain of the gripper's reading and lens;
every episode a small change of its camera and of the light. Rays through the pixels near the arm are drawn with the model in front
of the picture without the arm and compared with the frames. The grids begin as the capsules of wmgen.arm.body and get finer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from wmgen.arm import cameras, solid
from wmgen.c3.pose import Corrections
from wmgen.wrist import FLIPPED
from wmscore import data as wdata

H, W = solid.SMALL
KEEP = 8192  # pixels of a frame that are kept
FRAMES = 32  # of a step
RATES = {"grids": 0.08, "looks": 0.02, "places": 0.01}
VOXELS = (0.0065, 0.0045, 0.0035)  # after 20, 35 and 50% of the steps; 1 cm before
LIGHT = 0.1  # unit of an episode's light (logarithm)


def pack(x: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def picture(shots: dict, kind: str, i: int) -> np.ndarray:
    a, b = shots[f"{kind}_at"][i : i + 2]
    return cv2.cvtColor(cv2.imdecode(shots[f"{kind}_bytes"][a:b], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def flat(xs: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    return np.frombuffer(b"".join(xs), np.uint8), np.concatenate([[0], np.cumsum([len(x) for x in xs], dtype=np.int64)])


def without_arm(frames: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """(T, H, W, 3) uint8 frames and (T, H, W) where the arm may be -> the picture behind it."""
    x = frames.astype(np.float32)
    x[hidden] = np.nan
    few = (~hidden).sum(0) < 2
    x[:, few] = 0
    back = np.nanmedian(x, 0).astype(np.uint8)
    if not few.any():
        return back
    size, k = (W // 2, H // 2), np.ones((3, 3), np.uint8)
    miss = cv2.dilate(cv2.resize(few.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST), k)
    fill = cv2.inpaint(cv2.resize(back, size, interpolation=cv2.INTER_NEAREST), miss, 4, cv2.INPAINT_TELEA)
    fill = cv2.resize(fill, (W, H), interpolation=cv2.INTER_LINEAR)
    return np.where(cv2.dilate(few.astype(np.uint8), k)[..., None] > 0, fill, back)


def shots_of(video: Path, state: np.ndarray, joints, known: dict, count: int) -> dict | None:
    """The slowest frame in each of `count` equal parts of an episode, and its picture without the arm. joints: recorded joints
    (N, 6) -> what wmgen.arm.body takes; known: the episode's camera."""
    n = len(state)
    if n < 40:
        return None
    speed, edges = np.abs(np.gradient(state, axis=0)).sum(1), np.linspace(2, n - 3, count + 1).astype(int)
    slow = sorted({int(a + speed[a : max(b, a + 1)].argmin()) for a, b in zip(edges[:-1], edges[1:])})
    spread, got = sorted(set(np.linspace(0, n - 1, 25).astype(int).tolist())), {}
    try:
        with av.open(str(video)) as c:
            stream = c.streams.video[0]
            stream.thread_type = "AUTO"
            for i, f in enumerate(c.decode(stream)):
                if i in slow or i in spread:
                    got[i] = cv2.resize(f.to_ndarray(format="rgb24"), (W, H), interpolation=cv2.INTER_AREA)
    except (av.error.FFmpegError, OSError):
        return None
    slow, spread = ([i for i in x if i in got] for x in (slow, spread))
    if not slow or len(spread) < 10:
        return None
    camera = known["camera"].float()
    hidden = [solid.near_arm(q, camera, 0.03)[0].numpy().astype(np.uint8) for q in joints(state[spread])]
    hidden = np.stack([cv2.resize(x, (W, H), interpolation=cv2.INTER_NEAREST) > 0 for x in hidden])
    return {"at": slow, "frames": [pack(got[i]) for i in slow], "back": pack(without_arm(np.stack([got[i] for i in spread]), hidden)),
            "q": joints(state[slow]).numpy(), "camera": camera.numpy()}


def collect(plan: dict, root: Path, out: Path, episodes: int, count: int, threads: int, split: str = "holdout_v1") -> None:
    if kept := sorted(set(map(str, plan["names"])) & set(wdata.load_split(split)["val_datasets"])):
        raise SystemExit(f"this plan has {len(kept)} robots that are kept for the tests, {kept[0]} for one: the model would know them")
    table, corrected = cameras.load_table(), Corrections(plan["names"], True, True)
    number = lambda e: int(re.search(r"episode_(\d+)", str(plan["video"][e]))[1])
    by = {}
    for e, d in dict(zip(plan["episode"].tolist(), plan["dataset"].tolist())).items():
        if (str(plan["names"][d]), number(e)) in table and str(plan["names"][d]) not in FLIPPED:  # no robot filmed in a mirror
            by.setdefault(d, []).append(e)
    jobs = [(d, sorted(by[d])[k]) for d in sorted(by)
            for k in np.unique(np.linspace(0, len(by[d]) - 1, min(episodes, len(by[d]))).astype(int))]
    print(f"{len(by)} robots, {len(jobs)} of {sum(map(len, by.values()))} episodes", flush=True)

    def one(job: tuple[int, int]) -> dict | None:
        d, e = job
        known = table[(str(plan["names"][d]), number(e))]
        state = np.stack(pd.read_parquet(root / str(plan["parquet"][e]), columns=["observation.state"])["observation.state"]).astype(np.float32)
        joints = lambda q: (corrected(torch.from_numpy(q)[:, None].repeat(1, 16, 1), [d] * len(q))[:, 0].double() + known["zero"]).float()
        found = shots_of(root / str(plan["video"][e]), state, joints, known, count)
        return found and {**found, "robot": d, "episode": e}

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    found, t0 = [], time.time()
    with ThreadPoolExecutor(threads) as pool:
        for i, r in enumerate(pool.map(one, jobs)):
            found += [r] if r else []
            if i % 200 == 0:
                print(i, f"{time.time() - t0:.0f} s", flush=True)
    frame_bytes, frame_at = flat([x for r in found for x in r["frames"]])
    back_bytes, back_at = flat([r["back"] for r in found])
    np.savez(out, names=plan["names"], **{k: np.array([r[k] for r in found]) for k in ("robot", "episode")},
             camera=np.stack([r["camera"] for r in found]), of=np.repeat(np.arange(len(found)), [len(r["at"]) for r in found]),
             at=np.concatenate([r["at"] for r in found]), q=np.concatenate([r["q"] for r in found]),
             frame_bytes=frame_bytes, frame_at=frame_at, back_bytes=back_bytes, back_at=back_at)
    print(f"{len(found)} episodes, {len(frame_at) - 1} frames, {time.time() - t0:.0f} s")


class Model(nn.Module):
    """The shape and what differs between robots and episodes, in units that fit one learning rate."""

    def __init__(self, paint: torch.Tensor, robots: torch.Tensor):
        """paint (robots, PAINTS, 3): first colours; robots (E,): of every episode."""
        super().__init__()
        n = len(paint)
        self.voxel = 0.01
        self.solid = solid.Solid(solid.capsules(self.voxel))
        self.paint = nn.Parameter(torch.logit(paint.clamp(0.03, 0.97)))
        self.zero, self.gain, self.lens = nn.Parameter(torch.zeros(n, 6)), nn.Parameter(torch.zeros(n)), nn.Parameter(torch.zeros(n))
        self.view, self.light = nn.Parameter(torch.zeros(len(robots), 7)), nn.Parameter(torch.zeros(len(robots), 3))
        self.register_buffer("robots", robots)

    def finer(self, voxel: float) -> None:
        self.voxel = voxel
        for p, g in enumerate(self.solid.grids):
            shape = solid.corners(p, voxel).shape[:3]
            self.solid.grids[p] = nn.Parameter(F.interpolate(g.data, size=shape, mode="trilinear", align_corners=True))

    def groups(self) -> list[dict]:
        self.solid.grids.requires_grad_(True)
        return [{"params": list(self.solid.grids), "name": "grids"}, {"params": [self.paint, self.light], "name": "looks"},
                {"params": [self.zero, self.gain, self.lens, self.view], "name": "places"}]

    def forward(self, q: torch.Tensor, camera: torch.Tensor, episode: torch.Tensor, cells: torch.Tensor, behind: torch.Tensor):
        """q (B, 6), camera (B, 7), episode (B,); cells and behind: N pixels of each, their colours without the arm (B, N, 3) in 0..1
        -> the drawn colours and how much of a pixel the model covers."""
        b, n, robot = *cells.shape, self.robots[episode]
        move = torch.cat([self.zero[robot], self.gain[robot, None], self.lens[robot, None], self.view[episode]], 1)
        q, focal, turn, shift, lens = solid.moved(q, camera, move)
        turn, origin = solid.poses(q, turn, shift)
        k = torch.arange(b, device=q.device).repeat_interleave(n)
        rays = solid.rays_of(cells, H, W, focal[:, None].exp(), lens[:, None]).reshape(-1, 3)
        met, clear = self.solid.march(rays, turn[k], origin[k], jitter=True)
        made = solid.coloured(met, torch.sigmoid(self.paint)[robot[k]]).reshape(b, n, 3)
        clear = clear.reshape(b, n)
        return made * (self.light[episode] * LIGHT).exp()[:, None] + clear[..., None] * behind, 1 - clear


def pixels_of(shots: dict) -> tuple[list[dict[str, torch.Tensor]], torch.Tensor]:
    """What the fit needs of every frame: some pixels near the arm, their colours in the frame and without the arm, and whether a capsule
    is there; and the first colours of the robots (robots, PAINTS, 3)."""
    robots, robot = np.unique(shots["robot"], return_inverse=True)
    seen = [[[] for _ in range(solid.PARTS)] for _ in robots]
    frames, last = [], -1
    for i, e in enumerate(shots["of"].tolist()):
        near, part = solid.near_arm(torch.from_numpy(shots["q"][i]).float(), torch.from_numpy(shots["camera"][e]).float(), 0.035)
        near, part = (solid.spread(x, H // 60) for x in (near, part))
        if e != last:
            last, back = e, torch.from_numpy(picture(shots, "back", e)).reshape(-1, 3)
        frame, at = torch.from_numpy(picture(shots, "frame", i)).reshape(-1, 3), near.nonzero()[:, 0]
        at = at[torch.randperm(len(at))[:KEEP]]
        frames.append({"at": at.int(), "seen": frame[at], "behind": back[at], "core": part[at] >= 0})
        for p in range(solid.PARTS):
            one = part[at] == p
            if one.sum() > 40:
                seen[robot[e]][p].append(frame[at][one].float().quantile(0.7, 0) / 255)
    paint = torch.full((len(robots), solid.PAINTS, 3), 0.5)
    for r, parts in enumerate(seen):
        if every := sum(parts, []):
            paint[r] = torch.stack(every).median(0).values
        for p, colours in enumerate(parts):
            if colours:
                paint[r, p] = torch.stack(colours).median(0).values
    paint[:, -1] = 0.12
    return frames, paint


def uneven(grid: torch.Tensor) -> torch.Tensor:
    """Mean difference between neighbouring cubes, in all three directions."""
    return sum(grid.diff(dim=d).abs().mean() for d in (2, 3, 4))


def fit(shots: dict, steps: int, rays: int = 4096, seed: int = 0, device: str = "cpu", voxels: tuple[float, ...] = VOXELS, say=print) -> tuple[Model, list[dict]]:
    torch.manual_seed(seed)
    frames, paint = pixels_of(shots)
    usable = torch.tensor([i for i, f in enumerate(frames) if len(f["at"]) > 200])
    robots = torch.from_numpy(np.unique(shots["robot"], return_inverse=True)[1])
    q, camera, of = (torch.from_numpy(np.asarray(shots[k])).to(device) for k in ("q", "camera", "of"))
    q, camera, of = q.float(), camera.float(), of.long()
    model, each, t0, log = Model(paint, robots).to(device), rays // FRAMES, time.time(), []
    finer = {int(steps * (0.2 + 0.15 * k)): v for k, v in enumerate(voxels)}

    def fresh() -> tuple[torch.optim.Optimizer, list[torch.Tensor]]:
        """An optimiser for the grids as they are now, and for each its cubes that lie more than 2 cm outside of the capsules."""
        at = [solid.corners(p, model.voxel) for p in range(solid.PARTS)]
        away = [(solid.outside(p, x.reshape(-1, 3)) > 0.02).reshape(x.shape[:3]).float().to(device) for p, x in enumerate(at)]
        return torch.optim.Adam(model.groups(), betas=(0.9, 0.98)), away

    optimiser, away = fresh()
    for step in range(steps):
        if step in finer:
            model.finer(finer[step])
            optimiser, away = fresh()
        late = max(0.0, (step / steps - 0.65) / 0.35)
        slow = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * late))
        for group in optimiser.param_groups:
            group["lr"] = RATES[group["name"]] * slow * (group["name"] != "places" or step > steps * 0.08)
        f = usable[torch.randint(len(usable), (FRAMES,))]
        pick = [torch.randint(len(frames[i]["at"]), (each,)) for i in f.tolist()]
        cells, seen, behind, core = (torch.stack([frames[i][k][s] for i, s in zip(f.tolist(), pick)]).to(device) for k in ("at", "seen", "behind", "core"))
        f, seen, behind, core = f.to(device), seen.float() / 255, behind.float() / 255, core.float()
        made, cover = model(q[f], camera[of[f]], of[f], cells.long(), behind)
        error, grids = ((made - seen) ** 2 + 1e-4).sqrt().mean(-1), list(model.solid.grids)
        loss = error.clamp_max(0.5).mean() + 0.01 * (cover * (1 - cover)).mean() + 0.01 * (core * (1 - cover)).mean()
        loss = loss + 3e-3 * sum(uneven(g[:, :1]) for g in grids) + 2e-3 * sum(uneven(g[:, 1:]) for g in grids)
        loss = loss + 5e-3 * sum((F.softplus(g[0, 0]) * a).mean() for g, a in zip(grids, away))
        loss = loss + 1e-4 * sum((x**2).mean() for x in (model.zero, model.view, model.light, model.lens))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        log.append({"error": error.mean().item(), "nothing": (behind - seen).abs().mean().item(), "arm": ((error * core).sum() / core.sum().clamp_min(1)).item()})
        if step % 200 == 0 or step == steps - 1:
            mean = {k: round(float(np.mean([x[k] for x in log[-200:]])), 4) for k in log[-1]}
            say(json.dumps({"step": step, **mean, "zero": round(model.zero.abs().mean().item() * solid.ZERO, 2), "seconds": round(time.time() - t0)}), flush=True)
    return model, log


def evened(grid: torch.Tensor) -> torch.Tensor:
    """A part's grid without the noise from cube to cube: the density is the mean of 3 x 3 x 3 cubes, plastic and brightness that of
    5 x 5 x 5, in which dense cubes count for more."""
    mean = lambda x, k: F.avg_pool3d(x, k, 1, k // 2, count_include_pad=False)
    much = F.softplus(grid[:, :1]) + 1e-3
    return torch.cat([mean(grid[:, :1], 3), mean(grid[:, 1:] * much, 5) / mean(much, 5)], 1)


def save(model: Model, out: Path) -> str:
    """The file for wmgen.arm.solid.load -> its sha256."""
    np.savez_compressed(out, dark=torch.sigmoid(model.paint[:, -1]).detach().median(0).values.cpu().numpy(),
                        **{f"part{p}": evened(g.detach().cpu().clamp(-20, 20).half().float()).half().numpy() for p, g in enumerate(model.solid.grids)})
    return hashlib.sha256(out.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["shots", "fit"])
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--root", type=Path, default=wdata.TRAIN_ROOT)
    ap.add_argument("--episodes", type=int, default=12, help="of every robot")
    ap.add_argument("--count", type=int, default=8, help="frames of every episode")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--shots", type=Path)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--rays", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.what == "shots":
        with np.load(args.plan) as z:
            collect(dict(z), args.root, args.out, args.episodes, args.count, args.threads)
        return
    torch.set_num_threads(args.threads)
    with np.load(args.shots) as z:
        shots = {k: z[k] for k in z.files}
    model, _ = fit(shots, args.steps, args.rays, args.seed, args.device)
    print(json.dumps({"out": str(args.out), "sha256": save(model, args.out)}))


if __name__ == "__main__":
    main()
