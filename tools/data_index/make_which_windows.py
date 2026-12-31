"""New holdout windows for wmgen.c3.which_check (docs/STATUS.md 56): does the video model find the commanded one of two arms?

Drawn like the 192 windows of the gate (make_split.py: every fourth start, the commands get at least 0.05 standard deviations away from
the first one). Left out are the episodes of the gate and those with which the rule was thought out (DEVELOPED: its windows are the
144 of arm/match/dev/windows_144.csv), and in the others everything that overlaps with a window of the earlier test of two arms
(holdout_v1_arm_windows.csv). TWO_ARMS windows from each robot beside which another arm is to be seen, OTHERS from each of the rest.

python -m tools.data_index.make_which_windows --developed C:/Dacon/WM_Shared/arm/match/dev/windows_144.csv      # writes configs/splits/holdout_v1_which_windows.csv

--bent: other windows for another rule (docs/STATUS.md 64), which nothing here has overlapped with either. In these most come from the robot
in which the finder takes the wrong arm (WRONG), as only there the rule has something to put right. Writes holdout_v1_bent_windows.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.data_index.make_arm_windows import BESIDE, CLIP, MOVES, SPLITS, STRIDE
from tools.data_index.make_arm_windows import OUT as TESTED
from wmscore import data as wdata

OUT = SPLITS / "holdout_v1_which_windows.csv"
TWO_ARMS, OTHERS, SEED = 40, 4, 3
BENT = SPLITS / "holdout_v1_bent_windows.csv"
WRONG, FROM_WRONG, FROM_BESIDE, FROM_OTHERS, BENT_SEED = "bensprenger/right_arm_p_brick_in_box_with_y_noise_v0", 72, 24, 3, 4


def drawn(key: str, bent: bool) -> int:
    """How many windows of a robot."""
    if bent:
        return FROM_WRONG if key == WRONG else FROM_BESIDE if key.startswith(BESIDE) else FROM_OTHERS
    return TWO_ARMS if key.startswith(BESIDE) else OTHERS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--developed", type=Path, required=True, help="table with robot and episode of the windows with which the rule was made")
    ap.add_argument("--bent", action="store_true")
    args = ap.parse_args()
    split = json.loads((SPLITS / "holdout_v1.json").read_text(encoding="utf-8"))
    gate, made = pd.read_csv(SPLITS / "holdout_v1_val_windows.csv"), pd.read_csv(args.developed)
    tested = pd.concat([pd.read_csv(f) for f in ((TESTED, OUT, SPLITS / "holdout_v1_choice_windows.csv") if args.bent else (TESTED,))])
    gone = set(zip(gate["user"] + "/" + gate["dataset"], gate["episode_index"])) | set(zip(made["robot"], made["episode"]))
    shown = {k: g["start_frame"].to_numpy() for k, g in tested.groupby([tested["user"] + "/" + tested["dataset"], "episode_index"])}
    video = {f"{r.user}/{r.dataset}": r.video.split("/")[-2] for r in gate.itertuples()}  # the camera that the gate uses
    (mean, std), rng, rows = wdata.load_action_stats(), np.random.default_rng(BENT_SEED if args.bent else SEED), []
    for key in sorted(split["val_datasets"]):
        files = {int(f.stem.split("_")[-1]): f for f in (wdata.TRAIN_ROOT / key).glob("data/chunk-*/*.parquet")}
        found = []
        for e, f in sorted(files.items()):
            if (key, e) in gone:
                continue
            z = (wdata.read_actions(f) - mean) / std
            for s in range(0, len(z) - CLIP + 1, STRIDE):
                size = np.abs(z[s : s + CLIP] - z[s]).mean(1).max()
                if size >= MOVES and (np.abs(shown.get((key, e), np.array([-CLIP])) - s) >= CLIP).all():
                    found.append((e, s, round(float(size), 4)))
        user, dataset = key.split("/")
        for i in sorted(rng.choice(len(found), drawn(key, args.bent), replace=False)):
            e, s, size = found[i]
            f = files[e]
            rows.append({"user": user, "dataset": dataset, "episode_index": e, "start_frame": s, "num_frames": CLIP, "max_motion_z": size,
                         "parquet": f.relative_to(wdata.TRAIN_ROOT).as_posix(), "video": f"{key}/videos/{f.parent.name}/{video[key]}/{f.stem}.mp4"})
            assert (wdata.TRAIN_ROOT / rows[-1]["video"]).exists(), rows[-1]["video"]
    out = pd.DataFrame(rows)
    out.to_csv(BENT if args.bent else OUT, index=False, lineterminator="\n")
    print(len(out), "windows,", out.groupby(["user", "dataset"])["episode_index"].agg(["size", "nunique"]).to_string())


if __name__ == "__main__":
    main()
