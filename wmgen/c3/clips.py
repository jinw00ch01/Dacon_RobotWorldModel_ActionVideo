"""Training clips for Cosmos3: one fixed random order of windows, decoded only when they are needed.

The order is drawn once (seeded): each position picks a dataset with probability ~ sqrt(its windows), then that
dataset's next window, where windows with more arm motion come earlier (weight 0.1 + motion, as in the v5 runs). A
window comes back only after its dataset has run out. So any prefix of the order is a balanced sample, a run that
trains on N samples encodes exactly N clips, and a stopped run continues at the next unseen clip.

python -m wmgen.c3.clips --out plan.npz        (needs only open/data/train; about a minute)
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from wmgen.latent_cache import CLIP, episodes_from_meta
from wmscore import data as wdata

STEPS = CLIP - 1
MOTION_FLOOR = 0.1


def train_episodes(train_root: Path, split: str, exclude: list[str]) -> pd.DataFrame:
    eps = episodes_from_meta(train_root)
    eps["key"] = eps.user + "/" + eps.dataset
    keep = set(wdata.load_split(split)["train_datasets"])
    unknown = set(exclude) - keep
    if unknown:
        raise ValueError(f"excluded datasets not in the split: {sorted(unknown)}")
    eps = eps[eps.key.isin(keep - set(exclude)) & (eps.rows >= CLIP)]
    return eps.sort_values(["key", "episode_index"]).reset_index(drop=True)


def window_motion(actions: np.ndarray, starts: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Mean over joints of max_t |a_t - a_0| in z units for each window."""
    idx = starts[:, None] + np.arange(STEPS)
    a = actions[idx]  # n, 16, 6
    return (np.abs(a - a[:, :1]).max(axis=1) / std).mean(axis=1)


def draw_order(dataset: np.ndarray, motion: np.ndarray, total: int, seed: int) -> np.ndarray:
    """Window indices in training order. dataset (n,) ints, motion (n,)."""
    rng = np.random.default_rng(seed)
    # weighted order without replacement (Efraimidis-Spirakis): larger weights tend to come first
    keys = np.log(rng.random(len(dataset))) / (MOTION_FLOOR + motion)
    groups = [np.flatnonzero(dataset == d) for d in range(dataset.max() + 1)]
    queues = [g[np.argsort(-keys[g], kind="stable")] for g in groups]
    p = np.sqrt([len(g) for g in groups])
    picks = rng.choice(len(groups), size=total, p=p / p.sum())
    used = np.zeros(len(groups), int)
    out = np.empty(total, int)
    for i, d in enumerate(picks):
        out[i] = queues[d][used[d] % len(queues[d])]
        used[d] += 1
    return out


def build_plan(train_root: Path, total: int, seed: int = 0, stride: int = 1, split: str = "holdout_v1",
               exclude: list[str] | None = None) -> dict:
    eps = train_episodes(train_root, split, exclude or [])
    _, std = wdata.load_action_stats()
    with ThreadPoolExecutor(8) as pool:
        actions = list(pool.map(lambda rel: wdata.read_actions(train_root / rel), eps.parquet))
    ep_of, start_of, motion = [], [], []
    for i, a in enumerate(actions):
        starts = np.arange(0, min(len(a), int(eps.rows[i])) - CLIP + 1, stride)
        if len(starts):
            ep_of.append(np.full(len(starts), i))
            start_of.append(starts)
            motion.append(window_motion(a, starts, std))
    ep_of, start_of, motion = np.concatenate(ep_of), np.concatenate(start_of), np.concatenate(motion)
    names, codes = np.unique(eps.key.to_numpy(), return_inverse=True)
    order = draw_order(codes[ep_of], motion, total, seed)
    zmean = np.stack([np.concatenate([a for a, c in zip(actions, codes) if c == d]).mean(axis=0)
                      for d in range(len(names))])
    return {"video": eps.video.to_numpy(str), "parquet": eps.parquet.to_numpy(str), "episode": ep_of[order].astype(np.int32),
            "start": start_of[order].astype(np.int32), "dataset": codes[ep_of][order].astype(np.int32), "names": names.astype(str),
            "pose_mean": zmean.astype(np.float32), "windows": np.int64(len(ep_of)), "seed": np.int64(seed), "stride": np.int64(stride)}


def pose_offsets(plan: dict, idx: np.ndarray, prob: float, max_scale: float, rng: np.random.Generator) -> np.ndarray:
    """(n, 6) raw offsets: with probability prob, the difference between another dataset's mean pose and the clip's own,
    scaled by U(0, max_scale). It changes only the absolute action channel (a robot whose joint zero differs)."""
    own = plan["dataset"][idx]
    other = rng.integers(len(plan["names"]), size=len(idx))
    scale = rng.uniform(0, max_scale, size=len(idx)) * (rng.random(len(idx)) < prob)
    return (plan["pose_mean"][other] - plan["pose_mean"][own]) * scale[:, None]


def resize_clip(frames: np.ndarray, height: int, width: int) -> np.ndarray:
    if frames.shape[1:3] == (height, width):
        return frames
    return np.stack([cv2.resize(f, (width, height), interpolation=cv2.INTER_AREA) for f in frames])


class PlannedClips(Dataset):
    """Item i of the plan: uint8 frames (17, H, W, 3), raw actions (16, 6), i."""

    def __init__(self, plan: dict, train_root: Path, height: int, width: int):
        self.plan, self.root, self.height, self.width = plan, Path(train_root).resolve(), height, width

    def __len__(self) -> int:
        return len(self.plan["start"])

    def __getitem__(self, i: int):
        cv2.setNumThreads(0)
        e, s = int(self.plan["episode"][i]), int(self.plan["start"][i])
        frames = wdata.decode_frames(self.root / str(self.plan["video"][e]), range(s, s + CLIP))
        actions = wdata.read_actions(self.root / str(self.plan["parquet"][e]))[s : s + STEPS]
        return torch.from_numpy(resize_clip(frames, self.height, self.width)), torch.from_numpy(actions.astype(np.float32)), i


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--total", type=int, default=400_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--split", default="holdout_v1")
    ap.add_argument("--train-root", type=Path, default=wdata.TRAIN_ROOT)
    ap.add_argument("--exclude-list", type=Path, default=None, help='JSON whose "datasets" are left out (default: none)')
    args = ap.parse_args()
    exclude = json.loads(args.exclude_list.read_text(encoding="utf-8"))["datasets"] if args.exclude_list else []
    plan = build_plan(args.train_root, args.total, args.seed, args.stride, args.split, exclude)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **plan)
    first = plan["episode"][:64_000].astype(np.int64) * 100_000 + plan["start"][:64_000]
    print(json.dumps({"episodes": len(plan["video"]), "datasets": len(plan["names"]), "windows": int(plan["windows"]),
                      "order": args.total, "unique_in_first_64k": int(len(np.unique(first)))}))


if __name__ == "__main__":
    main()
