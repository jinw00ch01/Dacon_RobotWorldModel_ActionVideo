"""Windows of robots that a training has learned, from episodes that it has never seen: how well does the model draw what it knows
(docs/STATUS.md 60)? The holdout only says how well it draws robots that are new to it.

An order of clips (wmgen.c3.clips) leaves some episodes of its robots unused in its first clips. From each robot that has such
episodes up to PER_ROBOT windows, each from another episode and drawn like those of the gate (make_split.py: every fourth start, the
commands get at least 0.05 standard deviations away from the first one). Videos that stand still are left out. A training that goes on
after these clips has to be kept from these episodes (wmgen.c3.clips --leave-out).

python -m tools.data_index.make_learned_windows --plan C:/Dacon/WM_Shared/c3/runs/r1/plan.npz --seen 64000      # writes configs/splits/learned_v1_windows.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tools.data_index.make_arm_windows import CLIP, SPLITS, STRIDE
from wmgen.c3.clips import frozen_clips
from wmscore import data as wdata

OUT = SPLITS / "learned_v1_windows.csv"
PER_ROBOT, MOVES, SEED = 2, 0.05, 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--seen", type=int, required=True, help="how many clips of the order the training has used")
    ap.add_argument("--train-root", type=Path, default=wdata.TRAIN_ROOT)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    plan = dict(np.load(args.plan))
    still = frozen_clips({**plan, "episode": np.arange(len(plan["video"]))})
    unused = np.flatnonzero((np.bincount(plan["episode"][: args.seen], minlength=len(plan["video"])) == 0) & ~still)
    robot = np.array(["/".join(str(plan["video"][e]).split("/")[:2]) for e in unused])
    rng, std, rows = np.random.default_rng(SEED), wdata.load_action_stats()[1], []
    for key in sorted(set(robot)):
        taken = 0
        for e in rng.permutation(unused[robot == key]):
            a = wdata.read_actions(args.train_root / str(plan["parquet"][e]))
            starts = np.arange(0, len(a) - CLIP, STRIDE)
            size = {int(s): float((np.abs(a[s : s + CLIP] - a[s]) / std).max()) for s in starts}
            moving = [s for s in size if size[s] >= MOVES]
            if not moving:
                continue
            s, (user, dataset) = int(rng.choice(moving)), key.split("/")
            rows.append({"user": user, "dataset": dataset, "episode_index": int(str(plan["video"][e])[-10:-4]), "start_frame": s, "num_frames": CLIP,
                         "max_motion_z": round(size[s], 4), "parquet": str(plan["parquet"][e]), "video": str(plan["video"][e])})
            taken += 1
            if taken == PER_ROBOT:
                break
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False, lineterminator="\n")
    print(len(out), "windows of", out.groupby(["user", "dataset"]).ngroups, "robots")


if __name__ == "__main__":
    main()
