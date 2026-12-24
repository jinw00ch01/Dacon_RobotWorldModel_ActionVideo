"""Find training datasets whose camera moves with the arm (CPU, well under a minute, training videos only).

A report only: the list is not used to choose training data. The idea came from seeing that the eval cameras are fixed,
and eval data must not shape training in any form (rule 3, docs/STATUS.md 25).

A wrist camera changes nearly the whole image whenever the arm moves, which teaches the generator to move the
background with the action. Per dataset we take a few episodes, compare frames 16 apart (one training window) and
report the median share of pixels that change by more than THRESHOLD (0-255, blurred, 160x120), for the whole image and
for a 12-pixel border, which a fixed camera leaves mostly alone. Datasets above --border are listed.

python tools/analysis/moving_camera.py --out work/moving_camera.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STRIDE, MAX_FRAME, BORDER, THRESHOLD = 16, 64, 12, 12.0


def changed_shares(video: Path) -> list[tuple[float, float]]:
    """(border share, whole-image share) of changed pixels for consecutive frames STRIDE apart."""
    frames = []
    with av.open(str(video)) as c:
        for i, f in enumerate(c.decode(c.streams.video[0])):
            if i > MAX_FRAME:
                break
            if i % STRIDE == 0:
                small = cv2.resize(f.to_ndarray(format="rgb24"), (160, 120), interpolation=cv2.INTER_AREA)
                frames.append(cv2.GaussianBlur(small, (0, 0), 1.5).astype(np.float32))
    out = []
    for a, b in zip(frames[:-1], frames[1:]):
        d = np.abs(a - b).mean(axis=2)
        edge = np.ones_like(d, bool)
        edge[BORDER:-BORDER, BORDER:-BORDER] = False
        out.append((float((d[edge] > THRESHOLD).mean()), float((d > THRESHOLD).mean())))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=ROOT / "open" / "data" / "train")
    ap.add_argument("--split", type=Path, default=ROOT / "configs" / "splits" / "holdout_v1.json")
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--border", type=float, default=0.6, help="list a dataset when its median border share is above this")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cv2.setNumThreads(1)
    rng = np.random.default_rng(1)
    tasks = []
    for ds in json.loads(args.split.read_text(encoding="utf-8"))["train_datasets"]:
        videos = sorted((args.train / ds / "videos").rglob("*.mp4"))
        tasks += [(ds, videos[int(k)]) for k in rng.choice(len(videos), min(args.episodes, len(videos)), replace=False)]
    shares: dict[str, list] = {}
    with ThreadPoolExecutor(12) as ex:
        for (ds, _), out in zip(tasks, ex.map(lambda t: changed_shares(t[1]), tasks)):
            shares.setdefault(ds, []).extend(out)
    rows = sorted(((float(np.median([b for b, _ in s])), float(np.median([a for _, a in s])), len(s), ds)
                   for ds, s in shares.items() if s), reverse=True)
    for r in rows[:15]:
        print("border %.2f  image %.2f  windows %d  %s" % r)
    moving = [r for r in rows if r[0] > args.border]
    print(f"{len(rows)} datasets, {len(moving)} with a moving camera; next highest border share {rows[len(moving)][0]:.2f}")
    if args.out:
        args.out.write_text(json.dumps({
            "name": args.out.stem, "reason": "camera mounted on the arm: the whole image moves with the action; eval cameras are fixed",
            "measure": f"tools/analysis/moving_camera.py, median border share > {args.border}",
            "border_share": {ds: round(b, 2) for b, _, _, ds in moving}, "next_highest": [rows[len(moving)][3], round(rows[len(moving)][0], 2)],
            "datasets": sorted(ds for _, _, _, ds in moving)}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
