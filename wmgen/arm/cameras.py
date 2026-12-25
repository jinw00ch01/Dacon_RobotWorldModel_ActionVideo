"""Cameras and joint zero points: the table of the training episodes, and what a single picture would have told about them.

configs/arm_cameras.npz holds for every episode a camera and the errors of the joints' zero points, found by wmgen.arm.label from
several of its pictures. At inference both come from the first picture alone (wmgen.arm.look) and are less exact, so a model
that learns from rough videos has to see such errors in training: `disturbed` finds the camera again from points with an error, or
takes a wrong one. Its numbers were set so that the errors are distributed like those of the cameras that wmgen.arm.look trusts in
the 64 windows of holdout_v1_sub64 (docs/STATUS.md 48).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from wmgen.arm import body, finder

TABLE = Path(__file__).resolve().parents[2] / "configs" / "arm_cameras.npz"
MIN_SHARE = 0.6  # of an episode's points have to agree with its camera
PIXELS, SPREAD = 15, 0.8  # error of the points in a picture 640 pixels wide: median, and the logarithm's standard deviation
WRONG = 0.1  # of the clips have a camera that belongs to something else than the arm:
TURNED, MOVED, SCALED = 40, 120, 0.3  # turned about the arm's middle by so many degrees, moved by pixels, farther or nearer (logarithm)


def load_table(path: Path = TABLE) -> dict[tuple[str, int], dict]:
    """(dataset, episode) -> {"camera": (7,), "zero": (6,)} of the episodes whose camera was found."""
    with np.load(path) as z:
        t = {k: z[k] for k in z.files}
    camera, zero = (torch.from_numpy(t[k]).double() for k in ("camera", "zero"))
    return {(str(t["names"][d]), int(e)): {"camera": camera[i], "zero": zero[i]}
            for i, (d, e, s) in enumerate(zip(t["dataset"], t["episode"], t["share"])) if s >= MIN_SHARE}


def disturbed(q: torch.Tensor, camera: torch.Tensor, zero: torch.Tensor, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """The camera and zero points that a single picture with the joint readings q (6,) would give. The nine points are off by
    some pixels, more outside of the picture; WRONG of the clips have a camera that has nothing to do with the arm."""
    if rng.random() < WRONG:
        return wrong(q + zero, camera, rng), zero
    pixels = PIXELS * float(np.exp(rng.normal() * SPREAD))
    u, depth = body.project(camera, body.marks(q + zero))
    beyond = (u.abs() - torch.tensor([0.5, body.ASPECT / 2])).clamp_min(0).sum(-1)
    error = (pixels + 80 * beyond) / 640
    on = (u[:, 0].abs() < 0.98) & (u[:, 1].abs() < 0.78) & (depth > 0.05)
    found = finder.solve(q, (u + torch.from_numpy(rng.normal(size=u.shape)) * error[:, None])[:, None], error[:, None],
                         (0.9 * on)[:, None].double(), steps=6, start=torch.cat([camera, zero[1:5]])[None])
    return found["camera"], found["zero"]


def wrong(q: torch.Tensor, camera: torch.Tensor, rng: np.random.Generator, turned: float = TURNED, moved: float = MOVED,
          scaled: float = SCALED) -> torch.Tensor:
    """A camera that sees the arm turned about its middle, at another place and at another distance."""
    middle = body.marks(q).mean(0)
    axis = torch.from_numpy(rng.normal(size=3))
    turn = body.rotation(axis / axis.norm() * math.radians(turned) * rng.normal()) @ body.rotation(camera[1:4])
    at = body.to_camera(camera, middle) * float(np.exp(rng.normal() * scaled))
    at[:2] += torch.from_numpy(rng.normal(size=2)) * moved / 640 * at[2] / camera[0].exp()
    return torch.cat([camera[:1], finder.rotation_vector(turn), at - turn @ middle])
