"""Cameras and joint zero points: the table of the training episodes, and what a single picture would have told about them.

configs/arm_cameras.npz holds for every episode a camera and the errors of the joints' zero points, found by wmgen.arm.label from
several of its pictures. At inference both come from the first picture alone (wmgen.arm.look) and are less exact, so a model
that learns from rough videos has to see such errors in training: `disturbed` finds the camera again from points with an error.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from wmgen.arm import body, finder, rough
from wmgen.c3.pose import measured

TABLE = Path(__file__).resolve().parents[2] / "configs" / "arm_cameras.npz"
MIN_SHARE = 0.6  # of an episode's points have to agree with its camera


def load_table(path: Path = TABLE) -> dict[tuple[str, int], dict]:
    """(dataset, episode) -> {"camera": (7,), "zero": (6,)} of the episodes whose camera was found."""
    with np.load(path) as z:
        t = {k: z[k] for k in z.files}
    camera, zero = (torch.from_numpy(t[k]).double() for k in ("camera", "zero"))
    return {(str(t["names"][d]), int(e)): {"camera": camera[i], "zero": zero[i]}
            for i, (d, e, s) in enumerate(zip(t["dataset"], t["episode"], t["share"])) if s >= MIN_SHARE}


def disturbed(q: torch.Tensor, camera: torch.Tensor, zero: torch.Tensor, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """The camera and zero points that a single picture with the joint readings q (6,) would give. The nine points are off by
    some pixels, more outside of the picture; one clip in ten has a bad estimate."""
    pixels = float(np.exp(rng.normal(np.log(5), 0.6))) if rng.random() < 0.9 else float(rng.uniform(20, 60))
    u, depth = body.project(camera, body.marks(q + zero))
    beyond = (u.abs() - torch.tensor([0.5, body.ASPECT / 2])).clamp_min(0).sum(-1)
    error = (pixels + 80 * beyond) / 640
    on = (u[:, 0].abs() < 0.98) & (u[:, 1].abs() < 0.78) & (depth > 0.05)
    found = finder.solve(q, (u + torch.from_numpy(rng.normal(size=u.shape)) * error[:, None])[:, None], error[:, None],
                         (0.9 * on)[:, None].double(), steps=6, start=torch.cat([camera, zero[1:5]])[None])
    return found["camera"], found["zero"]


def guide(picture: np.ndarray, commands: torch.Tensor, camera: torch.Tensor, zero: torch.Tensor, size: tuple[int, int],
          device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Rough video (17, h, w, 3) uint8 and its hints (17, h / 8, w / 8, HINTS) for a clip: first picture, (16, 6) commands."""
    q = measured(torch.as_tensor(commands).double()) + zero
    video, marks = rough.rough_video(picture, q, camera, size, device=device)
    return video, rough.hints(q.to(device), camera.to(device), marks)
