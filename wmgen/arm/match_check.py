"""Does a second look with the network of wmgen.arm.match put the camera on the right one of two arms? (docs/STATUS.md 48 (퍼))

Stored frames of the holdout robots, whose cameras are known, without the episodes of the windows that serve the gates. For every frame
the first answer of wmgen.arm.look, the one without the first arm, the judge's scores, and which of the two is used. An answer is far if
it is trusted (look.SURE_POINTS) and its points lie more than FAR pixels (of a picture 640 wide) from where the known camera sees them,
in the median. Nobody uses an answer that is not trusted, so it does no harm.

python -m wmgen.arm.match_check --finder <finder.pt> --judge <judge.pt> --frames C:/Dacon/WM_Shared/arm/holdout --out <folder>
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from wmgen.arm import body, fit, learn, look, match
from wmgen.arm.finder import H, W

FAR = 100.0
TWO = "right_arm"  # the robot beside which another arm stands
HALF, TIMES, MORE = 0.5, 4, 0.005  # what is left of its far answers, right ones for each wrong one, how many more elsewhere


def off(r: dict[str, torch.Tensor], q: torch.Tensor, true: torch.Tensor, camera: torch.Tensor) -> float:
    """How far the points of an answer lie beside those that the known camera sees: median of the ones in the picture, in pixels."""
    want, depth = body.project(camera, body.marks(true))
    on = (want[:, 0].abs() < 0.5) & (want[:, 1].abs() < H / W / 2) & (depth > 0.05)
    found, _ = body.project(r["camera"], body.marks(q + r["zero"]))
    return float((found - want)[on].norm(dim=-1).median()) * 640 if on.any() else float("nan")


def frames_of(args: argparse.Namespace) -> tuple[learn.Frames, list[str]]:
    table = match.without(json.loads(args.fits.read_text(encoding="utf-8")), args.windows)
    keys = sorted(k for k, v in table.items() if v["episodes"] and v["split"] == "holdout")
    return learn.Frames([args.frames], table, keys, args.most), keys


def begin(args: argparse.Namespace) -> None:
    global seer, frames, names
    torch.set_num_threads(2)
    frames, keys = frames_of(args)
    names = {int(i): k for k, by in zip(keys, frames.by) for i in by}
    seer = look.Looker(args.finder, args.device, judge=args.judge)


def one(i: int) -> dict:
    picture, _ = frames.read(i)
    q, true, camera = (t[i].double() for t in (frames.q, frames.true, frames.camera))
    first, second, scores, other = seer.both(picture, q)
    row = {"frame": i, "robot": names[i], "episode": int(frames.episode[i]), "second": bool(other)}
    for name, r, score in (("first", first, scores[0]), ("second", second, scores[1])):
        row |= {f"off {name}": off(r, q, true, camera), f"used {name}": int(r["used"].sum()), f"cost {name}": float(r["cost"]), f"score {name}": score}
    return row


def read(rows: pd.DataFrame) -> dict:
    """The registered conditions; frames in which no point of the arm is to be seen do not count."""
    r = rows[rows["off first"].notna()]
    now = (r["off first"] > FAR) & (r["used first"] >= look.SURE_POINTS)
    then = pd.Series(np.where(r["second"], r["off second"] > FAR, now), r.index)
    two = r["robot"].str.contains(TWO)
    out = {"frames": len(r), "second used": int(r["second"].sum()), "trusted": [int((r["used first"] >= look.SURE_POINTS).sum()), int(((r["used first"] >= look.SURE_POINTS) | r["second"]).sum())],
           "fixed": int((now & ~then).sum()), "broken": int((~now & then).sum()),
           "far, two arms": [float(now[two].mean()), float(then[two].mean())], "far, others": [float(now[~two].mean()), float(then[~two].mean())],
           "robots": {k: {"frames": len(g), "far now": round(float(now[g.index].mean()), 3), "far then": round(float(then[g.index].mean()), 3),
                          "second used": int(g["second"].sum())} for k, g in r.groupby("robot")}}
    checks = {"two arms": out["far, two arms"][1] <= HALF * out["far, two arms"][0], "right ones": out["fixed"] >= max(TIMES * out["broken"], 1),
              "others": out["far, others"][1] <= out["far, others"][0] + MORE}
    return {**out, "checks": checks, "accepted": all(checks.values())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finder", type=Path, required=True)
    ap.add_argument("--judge", type=Path, required=True)
    ap.add_argument("--frames", type=Path, required=True, help="folder of wmgen.arm.frames --holdout")
    ap.add_argument("--fits", type=Path, default=fit.TABLE)
    ap.add_argument("--windows", type=Path, default=Path(r"C:\Dacon\WM_Shared\holdout_v1\windows.csv"))
    ap.add_argument("--most", type=int, default=100, help="frames of a robot")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    start, n = time.time(), len(frames_of(args)[0].jpg)
    if args.workers > 1:
        with get_context("spawn").Pool(args.workers, begin, (args,)) as pool:
            rows = list(pool.imap_unordered(one, range(n), chunksize=4))
    else:
        begin(args)
        rows = [one(i) for i in range(n)]
    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows).sort_values("frame")
    table.to_csv(args.out / "frames.csv", index=False)
    result = {"finder": str(args.finder), "judge": str(args.judge), "minutes": round((time.time() - start) / 60, 1), **read(table)}
    (args.out / "check.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
