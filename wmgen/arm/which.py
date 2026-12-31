"""Which of two arms in a picture is bent like the joint readings? (docs/STATUS.md 64)

wmgen.arm.look sometimes lays its camera over the wrong one of two arms. So the solid model (wmgen.arm.solid) is bent like the readings and
brought onto both. It agrees with the picture well only if the arm there really is bent like that. If the first arm is not, and the second one
agrees clearly better, that one moves alone, and the first one is held still (wmgen.c3.hold). Otherwise the first one moves, as without this
rule: two arms that are bent alike cannot be told apart in this way. They may even be one robot, in the picture of a stereo camera.
"""
from __future__ import annotations

import numpy as np
import torch

from wmgen.arm import solid as sd

ALIKE = 0.5  # an arm that is bent like the readings agrees at least so well
CLEARLY = 0.2  # so much higher the agreement with the second arm has to be
AS_BIG = 0.3  # and so much of the first one's area it has to have: what is left of an arm that was wiped out is smaller


class Fit:
    """What wmgen.arm.look.Looker asks about two arms."""

    def __init__(self, solid: sd.Solid):
        self.solid = solid

    def __call__(self, picture: np.ndarray, q: torch.Tensor, answers: list[dict[str, torch.Tensor]]) -> list[tuple[float, float]]:
        """picture (H, W, 3) uint8 RGB, q (6,) joint readings in it, answers of the finder -> for each how well the solid model agrees with
        the picture after it was brought there, and the share of the picture that it takes up (`wmgen.arm.solid.agreement`)."""
        pictures, q0 = [picture] * len(answers), torch.stack([q + r["zero"] for r in answers]).float()
        return sd.agreement(self.solid, pictures, q0, sd.align(self.solid, pictures, q0, torch.stack([r["camera"] for r in answers]).float(), **sd.QUICK))


def second_moves(fits: list[tuple[float, float]]) -> bool:
    (first, area), (second, other) = fits
    return first < ALIKE and second - first > CLEARLY and other > AS_BIG * area
