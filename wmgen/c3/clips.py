"""Training clips for Cosmos3: one fixed random order of windows, decoded only when they are needed.

The order is drawn once (seeded): each position picks a dataset with probability ~ sqrt(its windows), then that
dataset's next window, where windows with more arm motion come earlier (weight 0.1 + motion, as in the v5 runs). A
window comes back only after its dataset has run out. So any prefix of the order is a balanced sample, a run that
trains on N samples encodes exactly N clips, and a stopped run continues at the next unseen clip.

python -m wmgen.c3.clips --out plan.npz        (needs only open/data/train; about a minute)

With --after a trained model goes on with all provided robots, also those that the split keeps for the tests (with_every_robot,
docs/STATUS.md 61). What such a model makes of the holdout says nothing about robots that it does not know. The episodes of
--leave-out stay unseen, and so do copies of them: some recordings were given twice, from two cameras.

python -m wmgen.c3.clips --after C:/Dacon/WM_Shared/c3/runs/r1/plan.npz --seen 64000 --total 16000 \
    --leave-out configs/splits/holdout_v1_val_windows.csv configs/splits/learned_v1_windows.csv --out <new run>/plan.npz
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

FROZEN_PATH = Path(__file__).resolve().parents[2] / "configs" / "frozen_videos.json"
STEPS = CLIP - 1
MOTION_FLOOR = 0.1


def train_episodes(train_root: Path, split: str, robots: str = "train_datasets") -> pd.DataFrame:
    eps = episodes_from_meta(train_root)
    eps["key"] = eps.user + "/" + eps.dataset
    eps = eps[eps.key.isin(set(wdata.load_split(split)[robots])) & (eps.rows >= CLIP)]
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


def build_plan(train_root: Path, total: int, seed: int = 0, stride: int = 1, split: str = "holdout_v1", eps: pd.DataFrame | None = None) -> dict:
    """eps: the episodes, if not all of the split's training datasets (train_episodes)."""
    eps = train_episodes(train_root, split) if eps is None else eps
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
    return {"video": eps.video.to_numpy(str), "parquet": eps.parquet.to_numpy(str), "episode": ep_of[order].astype(np.int32),
            "start": start_of[order].astype(np.int32), "dataset": codes[ep_of][order].astype(np.int32), "names": names.astype(str),
            "windows": np.int64(len(ep_of)), "seed": np.int64(seed), "stride": np.int64(stride)}


def and_copies(train_root: Path, episodes: set[str]) -> set[str]:
    """These episodes (parquet files) and all others that recorded the same commands from beginning to end."""
    files = episodes_from_meta(train_root).parquet.tolist()
    with ThreadPoolExecutor(8) as pool:
        commands = list(pool.map(lambda rel: wdata.read_actions(train_root / rel).round(3).tobytes(), files))
    known = {c for f, c in zip(files, commands) if f in episodes}
    return {f for f, c in zip(files, commands) if c in known}


def with_every_robot(old: dict, seen: int, total: int, train_root: Path, leave_out: set[str], split: str = "holdout_v1") -> dict:
    """The order in which a model that has learned the first `seen` clips of `old` goes on with `total` clips of all robots. As many
    of them show the robots that the split keeps for the tests as makes every robot come as often, in the end, as if all had been in
    the order from the beginning. The others are the next ones of the old order. leave_out: parquet files of episodes that stay unseen."""
    kept = train_episodes(train_root, split, "val_datasets")
    kept = kept[~kept.parquet.isin(leave_out)].reset_index(drop=True)
    weight = lambda eps: float(np.sqrt((eps.rows - CLIP + 1).groupby(eps.key).sum()).sum())  # as in draw_order
    share = weight(kept) / (weight(kept) + weight(train_episodes(train_root, split)))
    seed, stride, more = int(old["seed"]), int(old["stride"]), round(share * (seen + total))
    rest = np.arange(seen, len(old["start"]))
    rest = rest[~np.isin(old["parquet"], sorted(leave_out))[old["episode"][rest]]][: max(total - more, 0)]
    if more + len(rest) != total:
        raise SystemExit(f"{total} clips are too few or too many: {more} have to show the new robots, {len(rest)} are left of the old order")
    new = build_plan(train_root, more, seed, stride, split, kept)
    place, out = np.random.default_rng(seed).permutation(total) < more, {}
    for key, shift in (("episode", len(old["video"])), ("start", 0), ("dataset", len(old["names"]))):
        out[key] = np.empty(total, np.int32)
        out[key][place], out[key][~place] = new[key] + shift, old[key][rest]
    return {**{k: np.concatenate([old[k], new[k]]) for k in ("video", "parquet", "names")}, **out,
            "windows": old["windows"] + new["windows"], "seed": old["seed"], "stride": old["stride"]}


def frozen_clips(plan: dict) -> np.ndarray:
    """For every clip of the order: does its video stand still although the commands move (configs/frozen_videos.json)?"""
    return np.isin(plan["video"], json.loads(FROZEN_PATH.read_text(encoding="utf-8"))["videos"])[plan["episode"]]


def resize_clip(frames: np.ndarray, height: int, width: int) -> np.ndarray:
    if frames.shape[1:3] == (height, width):
        return frames
    return np.stack([cv2.resize(f, (width, height), interpolation=cv2.INTER_AREA) for f in frames])


class PlannedClips(Dataset):
    """Item i of the plan: uint8 frames (17, H, W, 3), raw actions (16, 6), i, and with `scenes` (wmgen.c3.guide.Scenes) the clip's
    scene. The frames of `without_video` clips, whose latents exist already, come back empty. vary: wmgen.c3.vary.Vary, which gives
    some of the clips other colours and another view."""

    def __init__(self, plan: dict, train_root: Path, height: int, width: int, scenes=None, vary=None):
        self.plan, self.root, self.height, self.width, self.scenes, self.vary = plan, Path(train_root).resolve(), height, width, scenes, vary
        self.without_video: set[int] = set()

    def __len__(self) -> int:
        return len(self.plan["start"])

    def __getitem__(self, i: int):
        cv2.setNumThreads(0)
        e, s = int(self.plan["episode"][i]), int(self.plan["start"][i])
        actions = torch.from_numpy(wdata.read_actions(self.root / str(self.plan["parquet"][e]))[s : s + STEPS].astype(np.float32))
        done = i in self.without_video
        if done and self.scenes is None:
            return torch.empty(0, dtype=torch.uint8), actions, i
        frames = wdata.decode_frames(self.root / str(self.plan["video"][e]), range(s, s + (1 if done else CLIP)))
        change = self.vary(i) if self.vary is not None else None
        if change is not None:
            frames = change.frames(frames)
        small = torch.empty(0, dtype=torch.uint8) if done else torch.from_numpy(resize_clip(frames, self.height, self.width))
        if self.scenes is None:
            return small, actions, i
        return small, actions, i, self.scenes(i, frames[0], actions, *([change] if change is not None else []))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--total", type=int, default=400_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--split", default="holdout_v1")
    ap.add_argument("--train-root", type=Path, default=wdata.TRAIN_ROOT)
    ap.add_argument("--after", type=Path, default=None, help="plan.npz of a training that is to go on with all robots")
    ap.add_argument("--seen", type=int, default=0, help="with --after: how many clips of that order the model has learned")
    ap.add_argument("--leave-out", type=Path, nargs="+", default=[], help="with --after: tables of windows (parquet) whose episodes stay unseen")
    args = ap.parse_args()
    unseen = set()
    if args.after is None:
        plan = build_plan(args.train_root, args.total, args.seed, args.stride, args.split)
    else:
        unseen = and_copies(args.train_root, {p for f in args.leave_out for p in pd.read_csv(f)["parquet"]})
        plan = with_every_robot(dict(np.load(args.after)), args.seen, args.total, args.train_root, unseen, args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **plan)
    first = plan["episode"][:64_000].astype(np.int64) * 100_000 + plan["start"][:64_000]
    kept = np.isin(plan["names"], wdata.load_split(args.split)["val_datasets"])
    print(json.dumps({"episodes": len(plan["video"]), "datasets": len(plan["names"]), "windows": int(plan["windows"]),
                      "order": args.total, "unique_in_first_64k": int(len(np.unique(first))), "episodes_left_out": len(unseen),
                      "clips_of_test_robots": {str(plan["names"][d]): int((plan["dataset"] == d).sum()) for d in np.flatnonzero(kept)}}))


if __name__ == "__main__":
    main()
