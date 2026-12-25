"""Cameras and joint zero points: the table of the training robots, and what a single picture would have told about them.

configs/arm_cameras.json holds for every dataset one camera and the errors of its joints' zero points, found by wmgen.arm.fit
from the training videos. At inference both come from the first picture alone (wmgen.arm.finder) and are less exact, so a model
that learns from rough videos has to see such errors in training: `disturbed` finds the camera again from points with an error.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from wmgen.arm import body, finder, rough
from wmgen.c3.pose import measured

TABLE = Path(__file__).resolve().parents[2] / "configs" / "arm_cameras.json"


def load_table(path: Path = TABLE) -> dict[str, dict]:
    """dataset -> {"camera": (7,), "zero": (6,)} of the datasets whose camera was found."""
    table = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: {"camera": torch.tensor(v["camera"], dtype=torch.float64), "zero": torch.tensor(v["zero"], dtype=torch.float64)}
            for k, v in table.items() if v["use"]}


def disturbed(q: torch.Tensor, camera: torch.Tensor, zero: torch.Tensor, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """The camera and zero points that a single picture with the joint readings q (6,) would give. The nine points are off by
    some pixels, more outside of the picture; one clip in ten has a bad estimate."""
    pixels = float(np.exp(rng.normal(np.log(5), 0.6))) if rng.random() < 0.9 else float(rng.uniform(20, 60))
    u, depth = body.project(camera, body.marks(q + zero))
    beyond = (u.abs() - torch.tensor([0.5, body.ASPECT / 2])).clamp_min(0).sum(-1)
    error = (pixels + 80 * beyond) / 640
    on = (u[:, 0].abs() < 0.98) & (u[:, 1].abs() < 0.78) & (depth > 0.05)
    found = finder.solve(q, (u + torch.from_numpy(rng.normal(size=u.shape)) * error[:, None])[:, None], error[:, None],
                         (0.9 * on)[:, None].double(), steps=6, start=around(q, camera, zero, on))
    return found["camera"], found["zero"]


def around(q: torch.Tensor, camera: torch.Tensor, zero: torch.Tensor, on: torch.Tensor) -> torch.Tensor:
    """The start of `finder.solve` at a known camera."""
    trust = on.double().clamp_min(1e-9)
    middle = (body.marks(q) * trust[:, None]).sum(0) / trust.sum()
    start = torch.cat([camera, zero[1:5]])
    start[4:7] += body.rotation(camera[1:4]) @ middle
    return start[None]


def guide(picture: np.ndarray, commands: torch.Tensor, camera: torch.Tensor, zero: torch.Tensor, size: tuple[int, int],
          device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Rough video (17, h, w, 3) uint8 and its hints (17, h / 8, w / 8, HINTS) for a clip: first picture, (16, 6) commands."""
    q = measured(torch.as_tensor(commands).double()) + zero
    video, marks = rough.rough_video(picture, q, camera, size, device=device)
    return video, rough.hints(q.to(device), camera.to(device), marks)
