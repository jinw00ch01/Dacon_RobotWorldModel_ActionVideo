"""Windows of robots that a training has learned, from episodes that it has never seen: how well does the model draw what it knows
(docs/STATUS.md 60)? The holdout only says how well it draws robots that are new to it.

An order of clips (wmgen.c3.clips) leaves some episodes of its robots unused in its first clips. From each robot that has such
episodes up to PER_ROBOT windows, each from another episode and by the rule of the gate (make_split.py: every fourth start, the
commands get at least 0.05 standard deviations away from the first one, in the mean of the six joints). Left out are videos that
stand still and the episodes that our motion judges have learned, which know these robots, too. A training that goes on after these
clips has to be kept from the episodes of this list (wmgen.c3.clips --leave-out).

python -m tools.data_index.make_learned_windows --plan C:/Dacon/WM_Shared/c3/runs/r1/plan.npz --seen 64000 --judges C:/Dacon/WM_Shared/idm_cache/manifest.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.data_index.make_arm_windows import CLIP, MOVES, SPLITS, STRIDE
from wmgen.c3.clips import frozen_clips
from wmscore import data as wdata

OUT = SPLITS / "learned_v1_windows.csv"
PER_ROBOT, SEED = 3, 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--seen", type=int, required=True, help="how many clips of the order the training has used")
    ap.add_argument("--judges", type=Path, required=True, help="manifest.json of wmscore.cache_frames")
    ap.add_argument("--train-root", type=Path, default=wdata.TRAIN_ROOT)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    plan, learned = dict(np.load(args.plan)), set(json.loads(args.judges.read_text(encoding="utf-8"))["train"])
    still = frozen_clips({**plan, "episode": np.arange(len(plan["video"]))})
    unused = np.flatnonzero((np.bincount(plan["episode"][: args.seen], minlength=len(plan["video"])) == 0) & ~still)
    (mean, std), rng, rows = wdata.load_action_stats(), np.random.default_rng(SEED), []
    of = {int(e): (*str(plan["video"][e]).split("/")[:2], int(str(plan["video"][e])[-10:-4])) for e in unused}
    of = {e: k for e, k in of.items() if "{}__{}__{:06d}".format(*k) not in learned}
    for user, dataset in sorted({k[:2] for k in of.values()}):
        taken = 0
        for e in rng.permutation([e for e, k in of.items() if k[:2] == (user, dataset)]):
            z = (wdata.read_actions(args.train_root / str(plan["parquet"][e])) - mean) / std
            size = {s: float(np.abs(z[s : s + CLIP] - z[s]).mean(1).max()) for s in range(0, len(z) - CLIP + 1, STRIDE)}
            moving = [s for s in size if size[s] >= MOVES]
            if not moving or taken == PER_ROBOT:
                continue
            s, taken = int(rng.choice(moving)), taken + 1
            rows.append({"user": user, "dataset": dataset, "episode_index": of[int(e)][2], "start_frame": s, "num_frames": CLIP,
                         "max_motion_z": round(size[s], 4), "parquet": str(plan["parquet"][e]), "video": str(plan["video"][e])})
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False, lineterminator="\n")
    print(len(out), "windows,", out.groupby(["user", "dataset"])["episode_index"].agg(["size", "nunique"]).to_string())


if __name__ == "__main__":
    main()
