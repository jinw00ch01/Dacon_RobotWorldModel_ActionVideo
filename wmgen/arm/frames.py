"""Small pictures of a few frames of every episode with the measured joints in them, for wmgen.arm.

The frames of an episode are chosen so that the arm stands in places far from each other; their median is then close to the empty
scene, and what stands out from it is the arm (and things it moved). Joint readings are the recorded states of the robot,
rewritten to the usual way of counting (wmgen.c3.pose.Corrections). One file per dataset: "jpg" (all pictures one after another),
"size" (bytes of each), "mask" (N, bytes of a 320x240 picture of bits), "q" (N, 6), "episode" and "frame" (N,).

python -m wmgen.arm.frames --out C:/Dacon/WM_Shared/arm/episodes --part 0/2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import torch

from wmgen.arm import body
from wmgen.c3.clips import CLIP, FROZEN_PATH
from wmgen.c3.pose import Corrections
from wmgen.latent_cache import episodes_from_meta
from wmscore import data as wdata

WIDTH, HEIGHT = 320, 240
STANDS_OUT = 22  # grey levels


def spread(x: np.ndarray, count: int) -> list[int]:
    """Rows of x that are far from each other, beginning with the first."""
    pick, far = [0], np.linalg.norm(x - x[0], axis=-1)
    while len(pick) < min(count, len(x)):
        pick.append(int(far.argmax()))
        far = np.minimum(far, np.linalg.norm(x - x[pick[-1]], axis=-1))
    return pick


def joints(train_root: Path, parquet: str, key: str) -> torch.Tensor:
    """(T, 6) recorded joint states of an episode in the usual way of counting."""
    states = pd.read_parquet(train_root / parquet, columns=["observation.state"])["observation.state"]
    states = torch.from_numpy(np.stack(states.to_numpy()).astype(np.float32))
    return Corrections([key], mirrored=True, wrist=True)(states[None], [0])[0]


def decoded(path: Path, wanted: list[int]) -> dict[int, np.ndarray]:
    out = {}
    av.logging.set_level(None)  # see wmscore.data.decode_frames
    with av.open(str(path)) as container:
        container.streams.video[0].thread_type = "SLICE"
        for i, frame in enumerate(container.decode(video=0)):
            if i in wanted:
                out[i] = cv2.resize(frame.to_ndarray(format="bgr24"), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
            if i >= max(wanted):
                break
    return out


def pictures(z: dict[str, np.ndarray]) -> list[np.ndarray]:
    return np.split(z["jpg"], np.cumsum(z["size"])[:-1])


def outstanding(frames: list[np.ndarray], empty: np.ndarray) -> list[np.ndarray]:
    """What differs from the empty scene in each frame, 0 or 1; a change of the light over the whole picture does not count."""
    soft = lambda x: cv2.GaussianBlur(x, (0, 0), 1.2).astype(np.float32)
    empty, out = soft(empty), []
    for f in frames:
        d = soft(f) - empty
        d = np.abs(d - np.median(d.reshape(-1, 3), 0)).max(2)
        m = cv2.morphologyEx((d > STANDS_OUT).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        out.append(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    return out


def masks(z: dict[str, np.ndarray]) -> np.ndarray:
    jpg, out = pictures(z), np.zeros((len(z["q"]), HEIGHT * WIDTH // 8), np.uint8)
    for e in np.unique(z["episode"]):
        on = np.flatnonzero(z["episode"] == e)
        frames = [cv2.imdecode(jpg[i], cv2.IMREAD_COLOR) for i in on]
        for i, m in zip(on, outstanding(frames, np.median(np.stack(frames), 0).astype(np.uint8))):
            out[i] = np.packbits(m)
    return out


def dataset(train_root: Path, episodes: pd.DataFrame, key: str, count: int) -> dict[str, np.ndarray]:
    jpg, q, episode, frame = [], [], [], []
    for row in episodes.itertuples():
        states = joints(train_root, row.parquet, key)[: row.rows]
        at = body.points(states)
        pick = spread(torch.cat([at["tip"], at["elbow"]], -1).numpy(), count)
        try:
            seen = decoded(train_root / row.video, pick)
        except av.FFmpegError as e:
            print(f"{row.video}: {e}", flush=True)
            continue
        for i in sorted(seen):
            jpg.append(cv2.imencode(".jpg", seen[i], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].reshape(-1))
            q.append(states[i].numpy())
            episode.append(row.episode_index)
            frame.append(i)
    return {"jpg": np.concatenate(jpg), "size": np.array([len(j) for j in jpg]), "q": np.stack(q), "episode": np.array(episode), "frame": np.array(frame)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train-root", type=Path, default=wdata.TRAIN_ROOT)
    ap.add_argument("--per-episode", type=int, default=8)
    ap.add_argument("--split", default="holdout_v1")
    ap.add_argument("--holdout", action="store_true", help="the holdout datasets, for tests, instead of the training datasets")
    ap.add_argument("--part", default="0/1", help="k/K: the k-th of K parts of the datasets")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    split = wdata.load_split(args.split)
    eps = episodes_from_meta(args.train_root)
    eps["key"] = eps.user + "/" + eps.dataset
    frozen = set(json.loads(FROZEN_PATH.read_text(encoding="utf-8"))["videos"])
    eps = eps[eps.key.isin(set(split["val_datasets" if args.holdout else "train_datasets"])) & (eps.rows >= CLIP) & ~eps.video.isin(frozen)]
    part, parts = map(int, args.part.split("/"))
    args.out.mkdir(parents=True, exist_ok=True)
    for key in sorted(eps.key.unique())[part::parts]:
        path, start, z = args.out / (key.replace("/", "__") + ".npz"), time.time(), None
        if path.exists():
            with np.load(path) as stored:
                if "mask" in stored.files:
                    continue
                z = {k: stored[k] for k in stored.files}
        z = z or dataset(args.train_root, eps[eps.key == key], key, args.per_episode)
        z["mask"] = masks(z)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **z)
        tmp.replace(path)
        print(json.dumps({"dataset": key, "frames": len(z["q"]), "seconds": round(time.time() - start, 1)}), flush=True)


if __name__ == "__main__":
    main()
