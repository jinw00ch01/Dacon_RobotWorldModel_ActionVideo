"""New holdout windows for wmgen.arm.match_check (docs/STATUS.md 48 (노)): do rough videos get better if both arms of a picture move where
nobody knows which one is commanded?

Drawn like the 192 windows of the gate (make_split.py: every fourth start, the commands get at least 0.05 standard deviations away from
the first one), but from episodes of which none of these is, and only from every other one of them: the rest served to think the rule
out. TWO_ARMS windows from each robot beside which another arm is to be seen, OTHERS from each of the rest.

python -m tools.data_index.make_arm_windows      # writes configs/splits/holdout_v1_arm_windows.csv
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from wmscore import data as wdata

SPLITS = wdata.REPO / "configs" / "splits"
OUT = SPLITS / "holdout_v1_arm_windows.csv"
BESIDE = "bensprenger/"  # the uploader whose four robots have another arm beside them
TWO_ARMS, OTHERS, CLIP, STRIDE, MOVES, SEED = 48, 12, 16, 4, 0.05, 2


def main() -> None:
    split = json.loads((SPLITS / "holdout_v1.json").read_text(encoding="utf-8"))
    gate = pd.read_csv(SPLITS / "holdout_v1_val_windows.csv")
    used = set(zip(gate["user"] + "/" + gate["dataset"], gate["episode_index"]))
    video = {f"{r.user}/{r.dataset}": r.video.split("/")[-2] for r in gate.itertuples()}  # the camera that the gate uses
    (mean, std), rng, rows = wdata.load_action_stats(), np.random.default_rng(SEED), []
    for key in sorted(split["val_datasets"]):
        files = {int(f.stem.split("_")[-1]): f for f in (wdata.TRAIN_ROOT / key).glob("data/chunk-*/*.parquet")}
        z = {e: (wdata.read_actions(f) - mean) / std for e, f in sorted(files.items()) if (key, e) not in used}
        found = []
        for e in [e for e in z if len(z[e]) >= CLIP][1::2]:
            for s in range(0, len(z[e]) - CLIP + 1, STRIDE):
                size = np.abs(z[e][s : s + CLIP] - z[e][s]).mean(1).max()
                if size >= MOVES:
                    found.append((e, s, round(float(size), 4)))
        user, dataset = key.split("/")
        for i in sorted(rng.choice(len(found), TWO_ARMS if key.startswith(BESIDE) else OTHERS, replace=False)):
            e, s, size = found[i]
            f = files[e]
            rows.append({"user": user, "dataset": dataset, "episode_index": e, "start_frame": s, "num_frames": CLIP, "max_motion_z": size,
                         "parquet": f.relative_to(wdata.TRAIN_ROOT).as_posix(), "video": f"{key}/videos/{f.parent.name}/{video[key]}/{f.stem}.mp4"})
            assert (wdata.TRAIN_ROOT / rows[-1]["video"]).exists(), rows[-1]["video"]
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, lineterminator="\n")
    print(len(out), "windows,", out.groupby(["user", "dataset"])["episode_index"].agg(["size", "nunique"]).to_string())


if __name__ == "__main__":
    main()
