"""Holdout windows for choosing between two trainings of the same model: other episodes than those of the gate.

Eight windows from each of the twelve holdout datasets, one per episode, from episodes of which no window is in
holdout_v1_val_windows.csv (the 192 windows of the gate). The arm moves in each: the mean distance of the commands from
the first one is above 0.25 standard deviations over the first five joints, as in wmgen.c3.follow. Every window has the
17 frames of a training clip.

python -m tools.data_index.make_choice_windows      # writes configs/splits/holdout_v1_choice_windows.csv
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from wmscore import data as wdata

SPLITS = wdata.REPO / "configs" / "splits"
OUT = SPLITS / "holdout_v1_choice_windows.csv"
PER_DATASET, CLIP, MOVES, SEED = 8, 17, 0.25, 0


def main() -> None:
    split = json.loads((SPLITS / "holdout_v1.json").read_text(encoding="utf-8"))
    gate = pd.read_csv(SPLITS / "holdout_v1_val_windows.csv")
    used = set(zip(gate["user"] + "/" + gate["dataset"], gate["episode_index"]))
    video = {f"{r.user}/{r.dataset}": r.video.split("/")[-2] for r in gate.itertuples()}  # the camera that the gate uses
    std, rng, rows = wdata.load_action_stats()[1], np.random.default_rng(SEED), []
    for key in sorted(split["val_datasets"]):
        files = sorted((wdata.TRAIN_ROOT / key).glob("data/chunk-*/*.parquet"))
        found = 0
        for f in rng.permutation(np.array(files, dtype=object)):
            episode = int(f.stem.split("_")[-1])
            a = wdata.read_actions(f)
            if (key, episode) in used or len(a) < CLIP:
                continue
            motion = [np.abs((a[s : s + 16, :5] - a[s, :5]) / std[:5]).mean() for s in range(len(a) - CLIP + 1)]
            starts = np.flatnonzero(np.array(motion) > MOVES)
            if not len(starts):
                continue
            s = int(rng.choice(starts))
            user, dataset = key.split("/")
            rows.append({"user": user, "dataset": dataset, "episode_index": episode, "start_frame": s, "num_frames": 16,
                         "mean_motion_z": round(float(motion[s]), 4), "parquet": f.relative_to(wdata.TRAIN_ROOT).as_posix(),
                         "video": f"{key}/videos/{f.parent.name}/{video[key]}/{f.stem}.mp4"})
            assert (wdata.TRAIN_ROOT / rows[-1]["video"]).exists(), rows[-1]["video"]
            found += 1
            if found == PER_DATASET:
                break
        assert found == PER_DATASET, (key, found)
    out = pd.DataFrame(rows).sort_values(["user", "dataset", "episode_index"])
    out.to_csv(OUT, index=False, lineterminator="\n")
    print(len(out), "windows,", out["mean_motion_z"].describe().round(3).to_dict())


if __name__ == "__main__":
    main()
