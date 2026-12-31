"""A long first step for the flow samplers of wmgen.cosmos_ac and wmgen.c3.gen (--jump).

From pure noise the model predicts the mean of all videos that fit the image and the commands. The usual small steps leave
that mean early, for one of these videos that the noise picks. A first step straight to noise level `jump` keeps the mean in
what the model is unsure about (where the arm will be), and the steps after it still draw the details from the noise. The
score compares with the one true video, and on average the middle of the possible ones is nearer to it than a random one.
It also saves the steps in between. After a jump far down the details stay blurred, so the level has to be tried out.

With action guidance g the first answer is not that mean but mean + g (mean - mean without commands): the motion drawn (1 + g)
times as large. A long step leaves the share 1 - jump of it in the state, so the first step can have a guidance of its own
(--first-guidance).

The mean of several finished samples is another way to the middle, one that keeps the guidance. It shows an arm several times,
half transparent, so it is taken back to noise level `jump` and the last steps draw one picture from it (repaint).

The first step from a video that is already there can be a long one, too (wmgen.c3.gen --rough-jump).
"""
from __future__ import annotations


def landing(scheduler, jump: float) -> int:
    """Index of the scheduler's first noise level at or below `jump` (0: no long step; below its last step: one step in all)."""
    return next(i for i, s in enumerate(scheduler.sigmas.tolist()) if s <= jump) if jump else 0


def repaint(scheduler, land: int, clean, noise):
    """The state at level `land` of a video that is already there. The caller starts with step `land`."""
    scheduler.set_begin_index(land)
    s = float(scheduler.sigmas[land])
    return (1 - s) * clean + s * noise


def step(scheduler, i: int, land: int, v, t, x):
    """What scheduler.step does, except that a step from before level `land` ends there. The caller leaves out the steps between the two."""
    if i >= land:
        return scheduler.step(v, t, x, return_dict=False)[0]
    scheduler.set_begin_index(land)
    return x + float(scheduler.sigmas[land] - scheduler.sigmas[i]) * v
