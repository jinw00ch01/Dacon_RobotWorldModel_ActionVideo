"""The arm that wmgen.arm.look finds first stands still where the commands belong to the second one (wmgen.c3.which).

The model often moves both arms then, although only the second one moves in the rough video. So the places of the latents that show the
first arm keep the still picture: at every step of the sampler their velocity is the one that leads straight from the noise to it. The model
sees that arm standing there at every noise level, and draws the rest to it. Places that the commanded arm reaches in its rough video
stay free in the latent frame in which it is there.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from wmgen.arm import body, rough
from wmgen.c3 import tower as tw
from wmgen.c3.clips import CLIP
from wmgen.c3.pose import measured

CELL = 16  # pixels of a place of the latents, in both directions
WIDER = 0.03  # metres around the arm's capsules that are held with it
SHARE = 0.5  # of a place has to show the arm
NEAR = 4  # pixels around the commanded arm that stay free
SAME = 0.3  # the two are one arm if the commanded one covers more of the other than this


def outline(camera: torch.Tensor, q: torch.Tensor, size: tuple[int, int], wider: float = WIDER) -> torch.Tensor:
    """(h, w) bool: where the arm bent like q (6,) stands in the picture."""
    camera = camera.double()
    a, b = (body.to_camera(camera, x)[None] for x in body.capsules(q.double()))
    return rough.surface(rough.View(camera, *size).rays().double(), a, b, body.RADIUS.double())[1].reshape(size) < wider


def places(scene: dict[str, torch.Tensor], camera: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """scene: the commanded arm's (wmgen.c3.guide.scene). camera, q: those of the other arm in the given image.
    -> (1, latent frames without the first, h / 16, w / 16): 1 where the still picture is kept."""
    size = tuple(scene["small"].shape[:2])
    other, marks = outline(camera, q, size), rough.render(scene, scene["q"], scene["camera"])[1]
    arm = (marks == rough.MOVED) | (marks == rough.PAINTED)
    if (other & arm[0]).sum() > SAME * other.sum():
        return torch.zeros(1, (len(marks) - 1) // tw.TEMPORAL, size[0] // CELL, size[1] // CELL)
    near = F.max_pool2d((arm[1:] | arm[:1])[None].float(), 2 * NEAR + 1, 1, NEAR)
    reached = F.max_pool3d(near, (tw.TEMPORAL, CELL, CELL))
    return (F.avg_pool2d(other[None, None].float(), CELL) >= SHARE).float() * (1 - reached)


def of(scene: dict[str, torch.Tensor], found: dict | None, commands: np.ndarray, joints=measured) -> torch.Tensor:
    """The places of the first arm of a clip in which the second one moves alone, otherwise none. scene: with the arm that moves; found: the
    record of wmgen.arm.look, into which the number of places is written; commands (16, 6); joints: with
    which the arms were looked for."""
    if not found or found.get("moves") != "second":
        h, w = scene["small"].shape[:2]
        return torch.zeros(1, (CLIP - 1) // tw.TEMPORAL, h // CELL, w // CELL)
    camera, zero = (torch.tensor(found[k], dtype=torch.float64) for k in ("camera", "zero"))
    held = places(scene, camera, joints(torch.from_numpy(np.asarray(commands)).double())[0] + zero)
    found["held"] = int(held.sum())
    return held


def straight(v: torch.Tensor, x: torch.Tensor, s: float, still: torch.Tensor, held: torch.Tensor) -> torch.Tensor:
    """The velocity v of the state x at noise level s, but at the held places the one that leads to the latents `still`."""
    return held * (x - still) / s + (1 - held) * v
