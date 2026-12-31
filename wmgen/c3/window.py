"""Pieces of large pictures, for a training at the size of the second drawing (wmgen.c3.gen --again).

A clip of 480x640 has 1,500 tokens, almost four times those of 256x320, and most of them show a background that stands still. With
wmgen.c3.train --window a clip is only a piece of its large pictures, with the pixels of a whole small one, and mostly from where something
moves. The tokens keep the places that they have in the whole picture (wmgen.c3.tower, places), so the model sees a part of the video that
it will have to finish.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

TOKEN = 32  # pixels
SPOT = 8  # pixels over which grey levels are averaged first
MOVED = 20  # grey levels by which a spot may differ from the given picture without counting
TRIES = 3  # pieces drawn for every clip, of which the one stays that shows the most motion
ANYWHERE = 0.1  # share of the clips whose piece may lie anywhere


def movement(frames: torch.Tensor) -> torch.Tensor:
    """(T, H, W, 3) uint8 -> (H / 32, W / 32): how much the clip differs from its first frame at the place of every token, on average.
    A shadow counts less than the arm that throws it."""
    x = F.avg_pool2d(frames.permute(0, 3, 1, 2).float(), SPOT)
    apart = ((x[1:] - x[:1]).abs().amax(dim=1) - MOVED).clamp_min(0)
    return F.avg_pool2d(apart.mean(dim=0)[None], TOKEN // SPOT)[0]


def corners(frames: torch.Tensor, size: tuple[int, int], rng: torch.Generator) -> torch.Tensor:
    """(B, T, H, W, 3) uint8 -> (B, 2): the upper left token (row, column) of a piece of `size` pixels for every clip. A token is drawn,
    the likelier the more moves there, then one of the pieces that show it; of TRIES such pieces the one stays that shows the most.
    One clip in ten, and one without motion, gets a piece that shows any token."""
    out, piece = [], torch.tensor([s // TOKEN for s in size], device=frames.device)
    for clip in frames:
        much = movement(clip)
        chance = torch.rand(1 + 2 * TRIES, device=much.device, generator=rng)
        if chance[0] < ANYWHERE or not much.any():
            much = torch.ones_like(much)
        token = torch.multinomial(much.flatten(), TRIES, replacement=True, generator=rng)
        at = torch.stack([token // much.shape[1], token % much.shape[1]], dim=1)
        first, last = (at - piece + 1).clamp_min(0), torch.minimum(at, torch.tensor(much.shape, device=much.device) - piece)
        corner = first + (chance[1:].view(TRIES, 2) * (last - first + 1)).long()
        shown = torch.stack([much[top : top + piece[0], left : left + piece[1]].sum() for top, left in corner])
        out.append(corner[shown.argmax()])
    return torch.stack(out)


def cut(x: torch.Tensor, corner: torch.Tensor, size: tuple[int, int], places: int = TOKEN) -> torch.Tensor:
    """The piece of one clip x (T, H, W, C) that has `places` rows and columns for every token; corner (2,)."""
    (top, left), (h, w) = ((int(v) * places for v in corner), (s // TOKEN * places for s in size))
    return x[:, top : top + h, left : left + w]
