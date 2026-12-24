"""Action features for the generator: relative to the first action, step deltas, and absolute z-scores.

The clip's motion is in the relative and delta features, as in the released action-conditioned backbones, which take
relative motion. The absolute reading is only a weak hint because it says more about the robot than about the motion:
over the 116 training datasets, the mean pose of a dataset explains 20 to 57% of a joint's variance.
"""
from __future__ import annotations

import numpy as np
import torch

from wmscore.data import load_action_stats

FEATURES_PER_STEP = 18


def action_features(actions: np.ndarray | torch.Tensor, rel_joints: np.ndarray | None = None) -> torch.Tensor:
    """(..., 16, 6) raw joint targets -> (..., 16, 18) float32.

    rel_joints: optional (6,) bool. For those joints the absolute channel is built from the relative motion
    instead (the clip is taken to start at the training-mean pose), so a constant reading offset has no effect.
    """
    a = torch.as_tensor(actions, dtype=torch.float32)
    mean, std = (torch.from_numpy(x) for x in load_action_stats())
    rel = (a - a[..., :1, :]) / std
    delta = torch.diff(a, dim=-2, prepend=a[..., :1, :]) / std * 4.0  # per-step motion is small; rescale
    absolute = ((a - mean) / std).clamp(-4, 4) * 0.25
    if rel_joints is not None and np.any(rel_joints):
        mask = torch.as_tensor(np.asarray(rel_joints, bool))
        absolute = torch.where(mask, rel.clamp(-4, 4) * 0.25, absolute)
    return torch.cat([rel, delta, absolute], dim=-1)
