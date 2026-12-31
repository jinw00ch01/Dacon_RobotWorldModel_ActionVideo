"""The joints that the pictures of a clip show, worked out from its commands.

wmgen.c3.pose.measured is one linear filter for all robots, fitted to the joints that the arms recorded. Two things are not in it.
The pictures are late: the arm stands in a frame where the recorded joints were LAG frames before (docs/EXPERIMENTS.md, C3-DELAY).
And an arm follows its commands in its own way: it hangs lower the farther it reaches out, starts late and stops short. `late` puts
the first right; a small network says what is still missing. It has learned from the recorded joints of training robots.

    python -m wmgen.arm.shown --leave-out configs/splits/holdout_v1_val_windows.csv configs/splits/learned_v1_windows.csv --out <joints.pt>

takes a minute on the CPU. --leave-out: the episodes of these windows, on which models are compared, and copies of them teach nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from wmgen.c3 import clips as cl
from wmgen.c3.pose import Corrections, measured
from wmscore import data as wdata

LAG = 0.49  # frames
JOINTS = ("pan", "lift", "elbow", "flex", "roll", "gripper")
LIMIT = 15.0  # degrees that the network can add
STRANGE = 40.0  # degrees: a window in which a joint is so far from its command teaches nothing (somebody holds the arm, a servo is off)
WIDTH, DROPOUT = 192, 0.2


def late(commands: torch.Tensor) -> torch.Tensor:
    """(..., 16, 6) commands -> (..., 17, 6): the joints of `measured`, LAG frames earlier. Before the clip they went on as in its
    first step."""
    q = measured(commands)
    before = torch.cat([2 * q[..., :1, :] - q[..., 1:2, :], q[..., :-1, :]], -2)
    return LAG * before + (1 - LAG) * q


def features(commands: torch.Tensor, guess: torch.Tensor) -> torch.Tensor:
    """(B, 16, 6) commands and what `late` makes of them -> (B, N) numbers of size one: the movement, its steps and their
    direction, how the parts of the arm stand to the ground (their weight pulls on the joints), and the opening of the gripper."""
    lift, elbow, flex = (torch.deg2rad(guess[..., j]) for j in (1, 2, 3))
    angles = torch.stack([lift, lift - elbow, lift - elbow - flex], -1)
    ground, step = torch.cat([angles.cos(), angles.sin()], -1), commands[:, 1:] - commands[:, :-1]
    parts = [(commands - commands[:, :1]) / 20, step / 8, (step / 3).tanh(), ground, guess[..., 5:] / 30, (ground - ground[:, :1]) * 3]
    return torch.cat([x.flatten(1) for x in parts], 1).float()


class Shown(nn.Module):
    def __init__(self):
        super().__init__()
        frames, joints = cl.CLIP, len(JOINTS)
        n = features(torch.zeros(1, frames - 1, joints), torch.zeros(1, frames, joints)).shape[1]
        self.net = nn.Sequential(nn.Linear(n, WIDTH), nn.SiLU(), nn.Dropout(DROPOUT), nn.Linear(WIDTH, WIDTH), nn.SiLU(),
                                 nn.Linear(WIDTH, frames * joints))
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("spread", torch.ones(n))

    def missing(self, commands: torch.Tensor, guess: torch.Tensor) -> torch.Tensor:
        x = (features(commands, guess) - self.mean) / self.spread
        return self.net(x.clamp(-6, 6)).view(len(x), *guess.shape[1:])

    def forward(self, commands: torch.Tensor) -> torch.Tensor:
        """Like wmgen.c3.pose.measured: (..., 16, 6) commands -> (..., 17, 6) joints at the 17 frames of a clip."""
        one = commands.reshape(-1, *commands.shape[-2:])
        guess = late(one)
        return (guess + self.missing(one, guess).clamp(-LIMIT, LIMIT).to(guess)).reshape(*commands.shape[:-2], *guess.shape[1:])


def load(path: Path) -> Shown:
    net = Shown()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval().requires_grad_(False)


def windows(root: Path, episodes: pd.DataFrame, count: int, threads: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    """`count` windows from every episode (wmgen.c3.clips.train_episodes) -> their commands (N, 16, 6) and the joints that their 17
    pictures show (N, 17, 6), both in the way of counting that most robots have."""
    names = sorted(episodes.key.unique())
    corrected, robot = Corrections(names, True, True), {n: i for i, n in enumerate(names)}

    def of(one) -> list[tuple]:
        t = pd.read_parquet(root / one.parquet, columns=["action", "observation.state"])
        commands, joints = (np.stack(t[k]).astype(np.float32) for k in ("action", "observation.state"))
        last = min(len(commands), int(one.rows)) - cl.CLIP  # and a frame before the window
        starts = np.random.default_rng(int(one.Index)).integers(1, last + 1, count) if last >= 1 else []
        return [(robot[one.key], commands[s : s + cl.CLIP - 1], joints[s - 1 : s + cl.CLIP]) for s in starts]

    with ThreadPoolExecutor(threads) as pool:
        found = [x for some in pool.map(of, episodes.itertuples()) for x in some]
    which = [x[0] for x in found]
    commands, joints = (corrected(torch.from_numpy(np.stack([x[k] for x in found])), which).double() for k in (1, 2))
    seen = LAG * joints[:, :-1] + (1 - LAG) * joints[:, 1:]
    usual = (seen - late(commands)).abs().amax((1, 2)) < STRANGE
    return commands[usual], seen[usual]


def fit(commands: torch.Tensor, seen: torch.Tensor, passes: int = 16, batch: int = 512, seed: int = 0) -> Shown:
    torch.manual_seed(seed)
    net, guess = Shown(), late(commands)
    x, missing = features(commands, guess), (seen - guess).float().clamp(-LIMIT, LIMIT)
    net.mean.copy_(x.mean(0))
    net.spread.copy_(x.std(0).clamp_min(1e-3))
    steps = passes * (len(x) // batch)
    optimiser = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
    rate = torch.optim.lr_scheduler.OneCycleLR(optimiser, 2e-3, total_steps=steps)
    net.train()
    for _ in range(passes):
        for i in torch.randperm(len(x))[: len(x) // batch * batch].view(-1, batch):
            loss = (net.missing(commands[i], guess[i]) - missing[i]).abs().mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            rate.step()
    return net.eval().requires_grad_(False)


def errors(answer, commands: torch.Tensor, seen: torch.Tensor) -> dict[str, float]:
    """Mean absolute error of every joint, in degrees."""
    return {j: round(float(e), 2) for j, e in zip(JOINTS, (answer(commands) - seen).abs().mean((0, 1)))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=wdata.TRAIN_ROOT)
    ap.add_argument("--split", default="holdout_v1", help="its training robots; the others are not looked at")
    ap.add_argument("--leave-out", type=Path, nargs="+", default=[], help="tables of windows (parquet) whose episodes stay unseen, and copies of them")
    ap.add_argument("--count", type=int, default=6, help="windows from every episode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    episodes = cl.train_episodes(args.root, args.split)
    if args.leave_out:
        unseen = cl.and_copies(args.root, {p for f in args.leave_out for p in pd.read_csv(f)["parquet"]})
        episodes = episodes[~episodes.parquet.isin(unseen)]
    apart = np.arange(len(episodes)) % 10 == 0  # these only tell how good it is
    known, others = (windows(args.root, episodes[part], args.count) for part in (~apart, apart))
    net = fit(*known, seed=args.seed)
    torch.save(net.state_dict(), args.out)
    told = {name: errors(answer, *others) for name, answer in (("measured", measured), ("late", late), ("shown", net))}
    print(json.dumps({"episodes": len(episodes), "windows": [len(known[0]), len(others[0])], **told, "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
