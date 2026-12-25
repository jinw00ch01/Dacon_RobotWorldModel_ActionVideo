"""Cameras of all training episodes. The network of wmgen.arm.learn finds the arm in the pictures of every episode that
wmgen.arm.frames has stored, and one camera with one set of zero points has to explain them all.

A dataset can hold several cameras, and people move them between episodes, so every episode gets its own. An episode counts if
at least MIN_SHARE of its points agree with the camera.

python -m wmgen.arm.label peaks --finder <finder.pt> --frames <folder> --out <folder for peaks>          (GPU, a few minutes)
python -m wmgen.arm.label solve --frames <folder> --peaks <folder> --out <folder for cameras> --part 0/4        (CPU)
python -m wmgen.arm.label table --cameras <folder> [<folder>] --out configs/arm_cameras.npz
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from wmgen.arm import finder
from wmgen.arm.cameras import MIN_SHARE, TABLE
from wmgen.arm.look import Looker

KNOWN = 4  # cameras of the dataset's earlier episodes from which the search for the next one starts


def write(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


@torch.no_grad()
def peaks(args: argparse.Namespace) -> None:
    look = Looker(args.finder, args.device)
    for path in sorted(args.frames.glob("*.npz")):
        out = args.out / path.name
        if out.exists() or path.name.endswith(".tmp.npz"):
            continue
        with np.load(path) as z:
            jpg, q = np.split(z["jpg"], np.cumsum(z["size"])[:-1]), torch.from_numpy(z["q"])
        found, start = [], time.time()
        for s in range(0, len(jpg), args.batch):
            x = np.stack([cv2.imdecode(j, cv2.IMREAD_COLOR)[:, :, ::-1] for j in jpg[s : s + args.batch]])
            x = torch.from_numpy(x).to(look.device).permute(0, 3, 1, 2).float() / 255
            pad = (finder.H - x.shape[2]) // 2
            with torch.autocast(look.device.type, dtype=torch.bfloat16, enabled=look.device.type == "cuda"):
                logp, _ = look.net(F.pad(x, (0, 0, pad, pad), mode="replicate"), finder.state(q[s : s + args.batch]).to(look.device))
            found += [tuple(t.float().cpu().numpy() for t in finder.modes(p)) for p in logp]
        places, errors, mass = (np.stack(t).astype(np.float32) for t in zip(*found))
        write(out, places=places, errors=errors, mass=mass)
        print(json.dumps({"dataset": path.stem, "frames": len(jpg), "seconds": round(time.time() - start, 1)}), flush=True)


def cameras_of(q: np.ndarray, episode: np.ndarray, places: np.ndarray, errors: np.ndarray, mass: np.ndarray) -> dict[str, np.ndarray]:
    """One camera for each episode of a dataset, from the peaks in its pictures."""
    known, rows = [], []
    for e in np.unique(episode):
        on = episode == e
        seen = tuple(torch.from_numpy(x[on]) for x in (q, places, errors, mass))
        best = finder.solve(*seen, start=torch.stack(known[-KNOWN:]), steps=10) if known else None
        if best is None or float(best["share"].mean()) < MIN_SHARE:
            other = finder.solve(*seen)
            best = other if best is None or other["cost"] < best["cost"] else best
        share, start = float(best["share"].mean()), torch.cat([best["camera"], best["zero"][1:5]])
        if share >= MIN_SHARE:
            known = [k for k in known if float((k - start)[:7].abs().max()) > 0.02] + [start]
        rows.append((int(e), best["camera"].numpy(), best["zero"].numpy(), share, float(best["cost"]) / on.sum()))
    e, camera, zero, share, cost = zip(*rows)
    return {"episode": np.array(e, np.int32), "camera": np.stack(camera).astype(np.float32), "zero": np.stack(zero).astype(np.float32),
            "share": np.array(share, np.float32), "cost": np.array(cost, np.float32)}


def solve(args: argparse.Namespace) -> None:
    torch.set_num_threads(1)
    part, parts = map(int, args.part.split("/"))
    for path in sorted(args.peaks.glob("*.npz"))[part::parts]:
        if (args.out / path.name).exists() or path.name.endswith(".tmp.npz"):
            continue
        start = time.time()
        with np.load(args.frames / path.name) as z, np.load(path) as p:
            r = cameras_of(z["q"], z["episode"], p["places"], p["errors"], p["mass"])
        write(args.out / path.name, **r)
        print(json.dumps({"dataset": path.stem, "episodes": len(r["share"]), "found": int((r["share"] >= MIN_SHARE).sum()),
                          "share": round(float(np.median(r["share"])), 2), "seconds": round(time.time() - start)}), flush=True)


def table(args: argparse.Namespace) -> None:
    rows = {k: [] for k in ("dataset", "episode", "camera", "zero", "share")}
    names = []
    for folder in args.cameras:
        for path in sorted(folder.glob("*.npz")):
            with np.load(path) as z:
                rows["dataset"].append(np.full(len(z["episode"]), len(names), np.int16))
                for k in ("episode", "camera", "zero", "share"):
                    rows[k].append(z[k])
            names.append(path.stem.replace("__", "/", 1))
    out = {k: np.concatenate(v) for k, v in rows.items()}
    write(args.out, names=np.array(names), **out)
    print(json.dumps({"datasets": len(names), "episodes": len(out["episode"]), "found": int((out["share"] >= MIN_SHARE).sum()), "kb": args.out.stat().st_size // 1000}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("peaks")
    p.add_argument("--finder", type=Path, required=True)
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cuda")
    p.set_defaults(run=peaks)
    p = sub.add_parser("solve")
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--peaks", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", default="0/1", help="k/K: the k-th of K parts of the datasets")
    p.set_defaults(run=solve)
    p = sub.add_parser("table")
    p.add_argument("--cameras", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, default=TABLE)
    p.set_defaults(run=table)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
