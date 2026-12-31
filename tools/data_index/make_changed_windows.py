"""The windows of a set once more, in other colours and from another camera: robots that look like none of the provided ones.

When a model has learned all provided robots (docs/STATUS.md 61), no window is left that says how it draws a robot that is new to it. This
makes some. Every window gets one change of wmgen.c3.vary: the hues are turned by at least HUE degrees, light and contrast change as
between two cameras, and the camera is turned a little and nearer. The first picture and the true video change alike, the commands stay.
Such windows are for comparing two models with each other. They were made without looking at anything but training data.

python -m tools.data_index.make_changed_windows --set C:/Dacon/WM_Shared/c3/seen/set50 --out C:/Dacon/WM_Shared/c3/seen/set50c
"""
from __future__ import annotations

import argparse
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from wmgen.c3.vary import Change
from wmgen.video_io import read_mp4, write_mp4

HUE, SEED = 45, 0


def change_of(place: int) -> Change:
    rng = np.random.default_rng([SEED, place, 11])
    return replace(Change.draw(rng), hue=float(rng.uniform(HUE, 360 - HUE)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", type=Path, required=True, help="folder with images, actions, gt_videos and windows.csv")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    table, changes = pd.read_csv(args.set / "windows.csv"), []
    for sub in ("images", "actions", "gt_videos"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    for place, name in enumerate(table["sample_id"]):
        change = change_of(place)
        picture = np.asarray(Image.open(args.set / "images" / f"{name}.png").convert("RGB"))
        Image.fromarray(change.frames(picture[None])[0]).save(args.out / "images" / f"{name}.png")
        write_mp4(change.frames(read_mp4(args.set / "gt_videos" / f"{name}.mp4")), args.out / "gt_videos" / f"{name}.mp4")
        shutil.copyfile(args.set / "actions" / f"{name}.npy", args.out / "actions" / f"{name}.npy")
        changes.append({k: np.round(v, 4).tolist() for k, v in asdict(change).items()})
    pd.concat([table, pd.DataFrame(changes)], axis=1).to_csv(args.out / "windows.csv", index=False, lineterminator="\n")
    print(f"{len(table)} windows in {args.out}")


if __name__ == "__main__":
    main()
