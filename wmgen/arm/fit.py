"""One camera and the errors of the joints' zero points for each dataset, found from the motion alone; nobody marks anything.

Two frames of an episode between which the arm moved differ where it is at the first time or at the second, and the empty scene
(the median of frames in which the arm stands in different places) says at which of them. The capsules of wmgen.arm.body, drawn
with soft edges, have to cover these pixels and no others. The search starts from 108 directions and distances with very soft
edges and keeps the better half after each step.

A dataset can hold several cameras, and the loss does not always tell a wrong camera from the right one. So every fit was looked
at (`sheet` draws the arm over the pictures), and the wrong ones are left out by name in configs/arm_fits_rejected.txt. An
episode of the others counts if what stands out from its empty scene covers the capsules.

python -m wmgen.arm.fit cameras --out C:/Dacon/WM_Shared/arm/fits --part 0/2          (CPU, about 45 s for a dataset)
python -m wmgen.arm.fit table --fits C:/Dacon/WM_Shared/arm/fits --frames C:/Dacon/WM_Shared/arm/episodes C:/Dacon/WM_Shared/arm/holdout
python -m wmgen.arm.fit sheet --fits C:/Dacon/WM_Shared/arm/fits --frames C:/Dacon/WM_Shared/arm/episodes --out sheet.jpg <dataset> ...
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import torch

from wmgen.arm import body
from wmgen.arm.frames import joints, pictures, spread
from wmgen.arm.rough import View, surface
from wmgen.c3.clips import CLIP, FROZEN_PATH
from wmgen.latent_cache import episodes_from_meta
from wmscore import data as wdata

REPO = Path(__file__).resolve().parents[2]
TABLE, REJECTED = REPO / "configs" / "arm_fits.json", REPO / "configs" / "arm_fits_rejected.txt"
WIDTH, HEIGHT = 160, 120
COARSE, FINE = (32, 24), (64, 48)
RADIUS = torch.tensor([0.031, 0.031, 0.031, 0.036, 0.020, 0.015])  # of the capsules without the shoulder, which hardly moves
OUTLIERS = 0.12  # share of the pixels that may be wrong about the arm
RATE = torch.tensor([0.015, 0.03, 0.03, 0.03, 0.012, 0.012, 0.02])  # steps of the camera's numbers
ZERO_ON, ZERO_SIGMA = torch.tensor([0.0, 1, 1, 1, 1.5, 1]), torch.tensor([1.0, 6, 6, 6, 8, 6])  # degrees; the pan's error is one of the camera
AT_ONCE = 24  # cameras in one backward pass
COVERED = 0.6  # of the capsules' area in an episode, or three quarters of what is usual in the dataset


def pairs(train_root: Path, episodes: pd.DataFrame, key: str, count: int = 16, per: int = 2, seed: int = 0) -> dict[str, np.ndarray]:
    """Two pairs of frames from each of 16 episodes: far enough apart in space, close in time, the arm slow at both."""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("a", "b", "qa", "qb", "empty")}
    for row in episodes.iloc[np.unique(np.linspace(0, len(episodes) - 1, count).round().astype(int))].itertuples():
        q, frames = joints(train_root, row.parquet, key).numpy(), []
        av.logging.set_level(None)
        with av.open(str(train_root / row.video)) as container:
            for f in container.decode(video=0):
                frames.append(cv2.resize(f.to_ndarray(format="rgb24"), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA))
        n = min(len(frames), len(q))
        q, frames = q[:n], np.stack(frames[:n])
        at = body.points(torch.from_numpy(q))
        at = torch.cat([at["tip"], at["elbow"]], -1).numpy()
        empty, used = np.median(frames[spread(at, 17)], 0).astype(np.uint8), []
        for _ in range(per):
            best = None
            for _ in range(60):
                a, b = sorted(rng.integers(0, n, 2))
                if b - a < 5 or any(abs(a - u) < 4 or abs(b - u) < 4 for u in used):
                    continue
                far = np.linalg.norm(at[a, :3] - at[b, :3])
                turning = max(np.abs(q[max(i - 1, 0) : i + 2] - q[i]).max() for i in (a, b))
                score = min(far, 0.18) - 0.004 * turning - 0.0004 * (b - a)
                if best is None or score > best[0]:
                    best = (score, a, b, far)
            if best is None or best[3] < 0.05:
                continue
            _, a, b, _ = best
            used += [a, b]
            for k, v in (("a", frames[a]), ("b", frames[b]), ("qa", q[a]), ("qb", q[b]), ("empty", empty)):
                out[k].append(v)
    return {k: np.stack(v) for k, v in out.items()}


def evidence(p: dict[str, np.ndarray], size: tuple[int, int]) -> torch.Tensor:
    """(P, 3, h * w) in 0..1: the pixel shows the arm at the first time, at the second, or changed without a sign of when."""
    soft = lambda x: cv2.GaussianBlur(x, (0, 0), 1.0).astype(np.float32)
    off = lambda d: np.abs(d - np.median(d.reshape(-1, 3), 0)).max(2)
    out = []
    for a, b, e in zip(p["a"], p["b"], p["empty"]):
        a, b, e = soft(a), soft(b), soft(e)
        moved, da, db = off(a - b) > 22, off(a - e), off(b - e)
        first, second = moved & (da > db + 8) & (db < 25), moved & (db > da + 8) & (da < 25)
        out.append(np.stack([cv2.resize(x.astype(np.float32), size, interpolation=cv2.INTER_AREA) for x in (first, second, moved & ~first & ~second)]))
    return torch.from_numpy(np.stack(out)).flatten(2)


def grid(w: int, h: int) -> torch.Tensor:
    y, x = torch.meshgrid((torch.arange(h) + 0.5) / w - h / w / 2, (torch.arange(w) + 0.5) / w - 0.5, indexing="ij")
    return torch.stack([x, y], -1).reshape(-1, 2).float()


def silhouettes(cameras: torch.Tensor, middle: torch.Tensor, q: torch.Tensor, places: torch.Tensor, soft: float) -> torch.Tensor:
    """(S, P, G): the arm in P poses, seen by S cameras whose origin is `middle`, with edges `soft` picture widths wide."""
    r, focal = body.rotation(cameras[:, 1:4]), cameras[:, 0].exp()[:, None, None]
    ends = []
    for x in body.capsules(q):
        y = torch.einsum("sij,plj->spli", r, x[:, 1:] - middle) + cameras[:, None, None, 4:7]
        ends.append((focal[..., None] * y[..., :2] / y[..., 2:].clamp_min(0.05), y[..., 2]))
    (ua, da), (ub, db) = ends
    along, to = ub - ua, places - ua[..., None, :]
    t = ((to * along[..., None, :]).sum(-1) / (along.pow(2).sum(-1)[..., None] + 1e-9)).clamp(0, 1)
    gap = (to - t[..., None] * along[..., None, :]).pow(2).sum(-1).add(1e-10).sqrt()
    depth = da[..., None] + t * (db - da)[..., None]
    inside = torch.sigmoid((focal[..., None] * RADIUS[:, None] / depth.clamp_min(0.05) - gap) / soft) * (depth > 0.05)
    return 1 - (1 - inside).clamp_min(1e-6).log().sum(2).exp()


def losses(cameras, middle, qa, qb, seen, places, soft: float, even: float = 1.0) -> torch.Tensor:
    """(S,): how badly the arm explains the evidence. even 1: every pixel counts the same; 0: the changed ones together as much as the others."""
    s = silhouettes(cameras, middle, torch.cat([qa, qb]), places, soft)
    a, b = s[:, : len(qa)], s[:, len(qa) :]
    nl = lambda x: -torch.log(OUTLIERS + (1 - OUTLIERS) * x)
    first, second, some = seen[None, :, 0], seen[None, :, 1], seen[None, :, 2]
    changed = first + second + some
    area = changed.mean(-1, keepdim=True).clamp_min(0.02)
    hit = first * (nl(a) + nl(1 - b)) / 2 + second * (nl(b) + nl(1 - a)) / 2 + some * nl(1 - (1 - a) * (1 - b))
    clear = (even / area + (1 - even)) * (1 - changed) * nl(1 - a * (1 - b) - b * (1 - a))
    return ((hit / area).mean(-1) + clear.mean(-1)).mean(1) + ((cameras[:, 0] - math.log(0.9)) / 0.25).pow(2) * 0.02


def descend(cameras, middle, qa, qb, seen, places, soft: float, steps: int, rate: float, even: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.zeros_like(cameras, requires_grad=True)
    opt = torch.optim.Adam([x], lr=rate, betas=(0.8, 0.95))
    groups = range(0, len(cameras), AT_ONCE)
    f = lambda k: losses(cameras[k : k + AT_ONCE] + x[k : k + AT_ONCE] * RATE, middle, qa, qb, seen, places, soft, even)
    for i in range(steps):
        opt.param_groups[0]["lr"] = rate * (1 - 0.8 * i / steps)
        opt.zero_grad()
        for k in groups:
            f(k).sum().backward()
        opt.step()
    with torch.no_grad():
        return (cameras + x * RATE).detach(), torch.cat([f(k) for k in groups])


def with_zeros(camera, middle, qa, qb, seen, places, steps: int = 50) -> tuple[torch.Tensor, torch.Tensor, float]:
    """The best camera (1, 7) once more, now together with the errors of the joints' zero points."""
    x, zero = torch.zeros(1, 7, requires_grad=True), torch.zeros(6, requires_grad=True)
    opt = torch.optim.Adam([x, zero], lr=0.6, betas=(0.8, 0.95))
    f = lambda soft: losses(camera + x * RATE, middle, qa + zero * ZERO_ON, qb + zero * ZERO_ON, seen, places, soft)[0]
    for i in range(steps):
        for g in opt.param_groups:
            g["lr"] = 0.6 * (1 - 0.85 * i / steps)
        loss = f(0.012) + (zero * ZERO_ON / ZERO_SIGMA).pow(2).sum() * 0.004
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (camera + x * RATE)[0], zero * ZERO_ON, float(f(0.01))


def starts(changed: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
    """Cameras around the arm that see its middle where most of the change is."""
    c = (changed[..., None] * places).sum((0, 1)) / changed.sum()
    out = []
    for azimuth in range(0, 360, 30):
        for height in (25, 55, 82):
            a, e = math.radians(azimuth), math.radians(height)
            look = -np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
            right = np.cross(look, [0, 0, 1.0])
            right /= np.linalg.norm(right)
            w = cv2.Rodrigues(np.stack([right, np.cross(look, right), look]))[0][:, 0]
            for z in (0.6, 0.95, 1.4):
                out.append(np.r_[math.log(0.9), w, float(c[0]) * z / 0.9, float(c[1]) * z / 0.9, z])
    return torch.tensor(np.stack(out), dtype=torch.float32)


def fit(p: dict[str, np.ndarray], seed: int = 0) -> dict:
    keep = evidence(p, FINE).sum(1).mean(1) > 0.008  # frozen or empty pairs say nothing
    if keep.sum() >= 6:
        p = {k: v[keep.numpy()] for k, v in p.items()}
    q = [torch.from_numpy(p[k]) for k in ("qa", "qb")]
    at = body.points(torch.cat(q))
    middle = (at["tip"].mean(0) + at["wrist"].mean(0)) / 2
    few = torch.from_numpy(np.sort(np.random.default_rng(seed).permutation(len(q[0]))[:10]))
    coarse, fine = ((evidence(p, s), grid(*s)) for s in (COARSE, FINE))
    c = starts(coarse[0].sum(1), coarse[1])
    for soft, even in ((0.09, 0.1), (0.05, 0.2), (0.03, 0.5)):
        c, l = descend(c, middle, q[0][few], q[1][few], coarse[0][few], coarse[1], soft, 22, 1.8, even)
        order = l.argsort()[: max(len(c) // 2, 24)]
        c, l = c[order], l[order]
    c, l = descend(c[:12], middle, *q, *coarse, 0.02, 45, 1.2)
    c, l = descend(c[l.argsort()[:4]], middle, *q, *fine, 0.01, 40, 0.6)
    camera, zero, loss = with_zeros(c[l.argmin()][None], middle, *q, *fine)
    camera[4:7] -= body.rotation(camera[1:4]) @ middle
    return {"camera": camera.numpy(), "zero": zero.numpy(), "loss": loss}


def cameras(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    eps = episodes_from_meta(args.train_root)
    eps["key"] = eps.user + "/" + eps.dataset
    frozen = set(json.loads(FROZEN_PATH.read_text(encoding="utf-8"))["videos"])
    split = wdata.load_split(args.split)
    eps = eps[eps.key.isin(set(split["train_datasets"]) | set(split["val_datasets"])) & (eps.rows >= CLIP) & ~eps.video.isin(frozen)]
    part, parts = map(int, args.part.split("/"))
    args.out.mkdir(parents=True, exist_ok=True)
    for key in args.only or sorted(eps.key.unique())[part::parts]:
        out, start = args.out / (key.replace("/", "__") + ".npz"), time.time()
        if out.exists():
            continue
        r = fit(pairs(args.train_root, eps[eps.key == key], key))
        np.savez(out, **r)
        print(json.dumps({"dataset": key, "loss": round(r["loss"], 3), "zero": r["zero"].round(1).tolist(), "seconds": round(time.time() - start)}), flush=True)


def stored(folders: list[Path], key: str) -> dict[str, np.ndarray] | None:
    for folder in folders:
        path = folder / (key.replace("/", "__") + ".npz")
        if path.exists():
            with np.load(path) as z:
                return {k: z[k] for k in z.files}
    return None


def coverage(z: dict[str, np.ndarray], camera: torch.Tensor, zero: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Of each frame: the capsules' area in cells of 4x4 pixels, and the part of it that stands out from the empty scene."""
    h, w = 60, 80
    rays = View(camera, h, w).rays()[None]
    a, b = (body.to_camera(camera, x)[:, None] for x in body.capsules(torch.from_numpy(z["q"]) + zero))
    area, hit = [], []
    for s in range(0, len(a), 32):
        _, miss, depth, _ = surface(rays, a[s : s + 32, :, 1:], b[s : s + 32, :, 1:], RADIUS)
        inside = (0.5 - miss * camera[0].exp() * w / depth.clamp_min(0.05)).clamp(0, 1).reshape(-1, h, w)
        bits = np.unpackbits(z["mask"][s : s + 32], axis=1).reshape(-1, 4 * h, 4 * w).astype(np.float32)
        out = torch.from_numpy(bits.reshape(-1, h, 4, w, 4).mean((2, 4)))
        area.append(inside.sum((1, 2)))
        hit.append((inside * out).sum((1, 2)))
    return torch.cat(area).numpy(), torch.cat(hit).numpy()


def table(args: argparse.Namespace) -> None:
    torch.set_num_threads(2)
    rejected = {line.split()[0] for line in REJECTED.read_text(encoding="utf-8").splitlines() if line.strip()}
    holdout, out = set(wdata.load_split(args.split)["val_datasets"]), {}
    for path in sorted(args.fits.glob("*.npz")):
        key = path.stem.replace("__", "/", 1)
        with np.load(path) as f:
            camera, zero, loss = torch.from_numpy(f["camera"]).float(), torch.from_numpy(f["zero"]).float(), float(f["loss"])
        z, episodes, usual = stored(args.frames, key), [], 0.0
        if z is not None and key not in rejected:
            area, hit = coverage(z, camera, zero)
            names = np.unique(z["episode"])
            share = np.array([hit[z["episode"] == e].sum() / max(area[z["episode"] == e].sum(), 40.0) for e in names])
            usual = float(np.median(share))
            episodes = names[share >= min(COVERED, 0.75 * usual)].tolist()
        out[key] = {"split": "holdout" if key in holdout else "train", "loss": round(loss, 3), "covered": round(usual, 2),
                    "camera": [round(float(x), 5) for x in camera], "zero": [round(float(x), 2) for x in zero], "episodes": episodes}
    args.out.write_text("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in out.items()) + "\n}\n", encoding="utf-8", newline="\n")
    print(json.dumps({"datasets": len(out), "used": sum(bool(v["episodes"]) for v in out.values()), "episodes": sum(len(v["episodes"]) for v in out.values())}))


def sheet(args: argparse.Namespace) -> None:
    """Six frames of each dataset with the arm's axes drawn over them."""
    colours = ((90, 110, 255), (0, 150, 255), (0, 200, 255), (0, 255, 0), (255, 255, 0), (255, 80, 80), (255, 0, 255))
    rows = []
    for key in args.only:
        z = stored(args.frames, key)
        with np.load(args.fits / (key.replace("/", "__") + ".npz")) as f:
            camera, zero = torch.from_numpy(f["camera"]).double(), torch.from_numpy(f["zero"]).double()
        jpg, row = pictures(z), []
        for n, i in enumerate(np.linspace(0, len(jpg) - 1, 6).round().astype(int)):
            i = min(i + n, len(jpg) - 1)
            x = cv2.resize(cv2.imdecode(jpg[i], cv2.IMREAD_COLOR), (256, 192))
            (a, da), (b, db) = (body.project(camera, e) for e in body.capsules(torch.from_numpy(z["q"][i]).double() + zero))
            for k in range(1, len(colours)):
                if min(da[k], db[k]) > 0.05:
                    cv2.line(x, *(tuple(int(v) for v in ((e[k] * 256) + torch.tensor([128.0, 96.0])).clamp(-2000, 2000)) for e in (a, b)), colours[k], 3, cv2.LINE_AA)
            row.append(x)
        row = np.concatenate(row, 1)
        cv2.putText(row, key, (4, 14), 0, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(row, key, (4, 14), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(row)
    cv2.imwrite(str(args.out), np.concatenate(rows))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("cameras")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-root", type=Path, default=wdata.TRAIN_ROOT)
    p.add_argument("--split", default="holdout_v1")
    p.add_argument("--part", default="0/1", help="k/K: the k-th of K parts of the datasets")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("only", nargs="*")
    p.set_defaults(run=cameras)
    p = sub.add_parser("table")
    p.add_argument("--fits", type=Path, required=True)
    p.add_argument("--frames", type=Path, nargs="+", required=True, help="folders of wmgen.arm.frames")
    p.add_argument("--split", default="holdout_v1")
    p.add_argument("--out", type=Path, default=TABLE)
    p.set_defaults(run=table)
    p = sub.add_parser("sheet")
    p.add_argument("--fits", type=Path, required=True)
    p.add_argument("--frames", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("only", nargs="+")
    p.set_defaults(run=sheet)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    args.run(args)


if __name__ == "__main__":
    main()
