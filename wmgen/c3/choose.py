"""Which of several videos for the same picture and the same commands shows the commanded motion best? The judges are our own
or the video model itself. The networks that score the competition have no part in it (rule 7).

evidence  The video model that made the videos. A video is noised again and the model predicts the velocity once with the
          commands and once without them. The squared error without minus the one with, integrated over the noise level s with
          the weight (1 - s) / s, is log p(video | commands) - log p(video), and that is log p(commands | video) plus something
          that is the same for all videos of a clip: an inverse dynamics model that needed no training of its own.
idm       An inverse dynamics model of ours (wmscore.idm, trained on training clips) reads the finished videos. Error of the
          motion since the first frame, so that a wrong joint zero does not matter.
both      The sum of the two ranks; the evidence decides ties.

wmgen.c3.gen --samples 4 --choose evidence|idm|both
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from wmscore.cache_frames import IDM_H, IDM_W
from wmscore.data import letterbox, load_action_stats
from wmscore.idm import load_idm

HOW = ("evidence", "idm", "both")
LEVELS = (0.95, 0.9, 0.8, 0.65)  # where the commands tell the model something about the video (docs/STATUS.md 46)
SEED = 4242


@torch.no_grad()
def velocity_errors(model, lats: torch.Tensor, feats: torch.Tensor, levels: tuple[float, ...] = LEVELS) -> torch.Tensor:
    """(samples, clips, C, T, h, w) latents, (clips, 16, d) commands -> (samples, clips, levels, 2): squared error of the
    velocity, summed over the video, with the commands and without them. The noise is the same for all."""
    n, b, c, t, h, w = lats.shape
    both, out = torch.cat([feats, torch.zeros_like(feats)]), torch.zeros(n, b, len(levels), 2)
    noise = torch.randn(c, t - 1, h, w, generator=torch.Generator().manual_seed(SEED)).to(lats)
    for j, s in enumerate(levels):
        for k, lat in enumerate(lats):
            noised = torch.cat([lat[:, :, :1], (1 - s) * lat[:, :, 1:] + s * noise], dim=2)
            v = model.velocity(noised.repeat(2, 1, 1, 1, 1), torch.full((2 * b,), s, device=lat.device), both).float()
            error = (v - (noise - lat[:, :, 1:]).repeat(2, 1, 1, 1, 1)).pow(2).sum(dim=(1, 2, 3, 4))
            out[k, :, j] = error.view(2, b).T.cpu()
    return out


def evidence(errors: torch.Tensor, levels: tuple[float, ...] = LEVELS) -> torch.Tensor:
    """(..., levels, 2) of velocity_errors -> (...) nats for the commands: every level stands for its surroundings."""
    s = torch.tensor(levels)
    between = (s[1:] + s[:-1]) / 2
    width = torch.diff(torch.cat([2 * s[:1] - between[:1], between, 2 * s[-1:] - between[-1:]])).abs()
    return ((errors[..., 1] - errors[..., 0]) * width * (1 - s) / s).sum(dim=-1)


class MotionError:
    def __init__(self, path: Path, device):
        self.idm, self.device = load_idm(path, device), torch.device(device)
        self.std = torch.from_numpy(load_action_stats()[1]).float()

    @torch.no_grad()
    def __call__(self, videos: list[np.ndarray], commands: torch.Tensor) -> torch.Tensor:
        """16 uint8 frames per clip, (clips, 16, 6) relative commands in z units -> (clips,) mean absolute error."""
        small = np.stack([[letterbox(f, IDM_H, IDM_W) for f in video] for video in videos])
        x = torch.from_numpy(small).permute(0, 1, 4, 2, 3).float().div(255.0).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            read = self.idm(x).float().cpu()  # z units
        return (read - read[:, :1] - commands.cpu()).abs().mean(dim=(1, 2))


def ranks(values: torch.Tensor) -> torch.Tensor:
    """0 for the lowest of every column."""
    return values.argsort(dim=0).argsort(dim=0).float()


class Chooser:
    """Called with the latents of all samples it returns (samples, clips), the lowest is kept. `last` holds what each judge said."""

    def __init__(self, how: str, model=None, idm: MotionError | None = None, levels: tuple[float, ...] = LEVELS):
        self.how, self.model, self.idm, self.levels, self.last = how, model, idm, levels, {}

    def __call__(self, lats: torch.Tensor, feats: torch.Tensor, commands: torch.Tensor, frames) -> torch.Tensor:
        """frames: latents of one sample -> its finished videos."""
        self.last = {}
        if self.how != "idm":
            errors = velocity_errors(self.model, lats, feats, self.levels)
            self.last |= {"errors": errors, "evidence": evidence(errors, self.levels)}
        if self.how != "evidence":
            self.last["idm"] = torch.stack([self.idm(frames(lat), commands) for lat in lats])
        return combined(self.last, self.how)


def combined(said: dict[str, torch.Tensor], how: str) -> torch.Tensor:
    if how == "evidence":
        return -said["evidence"]
    if how == "idm":
        return said["idm"]
    by_evidence = ranks(-said["evidence"])
    return by_evidence + ranks(said["idm"]) + by_evidence / (10 * len(by_evidence))
