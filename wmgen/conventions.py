"""Robots that count shoulder lift, elbow and wrist roll as LeRobot does since its hardware redesign, and a rule that spots one
from 16 commands. Used only when videos are made: the training robots all count the older way (nine of them backwards,
wmgen.mirrored).

The older software reads lift 0 with a level upper arm and 90 upright; the newer one has its zeros in the middle of the range,
with lift running the other way (https://huggingface.co/docs/lerobot/en/backwardcomp):
    newer lift = 90 - lift,   newer elbow = elbow - 90,   newer wrist roll = -wrist roll,   the other joints unchanged.
That page leaves the wrist out. The older calibration turned the wrist motor round as it did the shoulder's, the newer one turns
none (docs/STATUS.md 40; submissions/sub5_newer was made before the wrist was added here, at commit 6eefd6b).
A model trained on the older way moves the shoulder of such a robot in the wrong direction.

looks_newer is a logistic regression on numbers of one window: how far the three angles that place the hand are beyond a few
fixed marks, their products, and whether they move together. It is fitted on the ordinary training robots against the same
windows counted the newer way; windows of the nine backwards robots, and ordinary ones turned like them, count as "not newer".
A window is taken as newer when that is the likelier of the two (log odds above 0 with equal weights), so no threshold was
tuned. The table in the rule file scores each uploader by a fit that has not seen them.

    from wmgen.conventions import looks_newer, to_older
    commands = to_older(commands) if looks_newer(commands) else commands     # before everything else

python -m wmgen.conventions build      writes configs/newer_rule.json (under a minute, needs open/data/train)
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from wmgen.mirrored import MIRRORED, sample_windows, turn_round

REPO = Path(__file__).resolve().parents[1]
RULE_PATH = REPO / "configs" / "newer_rule.json"
STEPS, JOINTS = 16, 6
THRESHOLDS = (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0)  # for the table only
MARKS = {"lift below": (-15, 0, 20, 45, 70), "lift above": (45, 90, 130), "elbow below": (-10, 5, 25, 50, 75),
         "elbow above": (60, 90, 130), "sum below": (-10, 30, 60, 100), "sum above": (60, 120),
         "difference below": (-60, -20), "difference above": (20, 60)}  # degrees


def _convert(commands, elbow: float):
    out = commands.clone() if hasattr(commands, "clone") else np.array(commands)
    out[..., 1] = 90 - out[..., 1]
    out[..., 2] = out[..., 2] + elbow
    out[..., 4] = -out[..., 4]
    return out


def to_older(commands):
    """(..., 6) readings of the newer software in degrees, numpy or torch -> as the training robots count."""
    return _convert(commands, 90)


def to_newer(commands):
    """(..., 6) readings of the older software in degrees -> as the newer one counts."""
    return _convert(commands, -90)


def _beyond_marks(x: np.ndarray, flex: np.ndarray) -> list[np.ndarray]:
    values = {"lift": x[..., 1], "elbow": x[..., 2], "sum": x[..., 1] + x[..., 2], "difference": x[..., 1] - x[..., 2]}
    out = [np.maximum(0, (values[n] - m) if side == "above" else (m - values[n])) / 30
           for name, marks in MARKS.items() for n, side in [name.split()] for m in marks]
    return out + [a * flex for a in out]


def features(commands) -> np.ndarray:
    """(..., steps, 6) readings -> (..., 75)."""
    x = np.asarray(commands, np.float64)
    lift, elbow, flex = (x[..., 1] - 60) / 60, (x[..., 2] - 60) / 60, (x[..., 3] - 60) / 40
    one = np.ones_like(lift)
    pose = [a * w for a in (one, lift, elbow, lift ** 2, lift * elbow, elbow ** 2) for w in (one, flex)]
    pose += [lift ** 3, lift ** 2 * elbow, lift * elbow ** 2, elbow ** 3, flex ** 2] + _beyond_marks(x, flex)
    d = [np.diff(x[..., j], axis=-1) for j in (1, 2, 3)]
    size = np.sqrt(sum((a ** 2).sum(-1) for a in d)) + 5.0
    pairs = [(d[i] * d[j]).sum(-1) for i, j in ((0, 1), (0, 2), (1, 2))]
    motion = [p / size ** 2 for p in pairs] + [p / size / 100 for p in pairs]
    return np.stack([p.mean(-1) for p in pose] + motion, axis=-1)


@lru_cache(maxsize=1)
def load_rule() -> dict:
    return json.loads(RULE_PATH.read_text(encoding="utf-8"))


def score(commands) -> np.ndarray:
    """Log odds that the robot counts the newer way."""
    return features(commands) @ np.asarray(load_rule()["coef"])


def looks_newer(commands) -> bool:
    """commands: (16, 6) readings of one window, in degrees."""
    if np.shape(commands) != (STEPS, JOINTS):
        raise ValueError(f"expected ({STEPS}, {JOINTS}) commands, got {np.shape(commands)}")
    return bool(score(commands) > 0)


def _fit(f: np.ndarray, y: np.ndarray, weight: np.ndarray, ridge: float = 0.1) -> np.ndarray:
    """Newton steps for P(y = 1) = sigmoid(f @ b); the first column is the constant and has no ridge."""
    b, r = np.zeros(f.shape[1]), np.full(f.shape[1], ridge)
    r[0] = 1e-6
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(f @ b, -40, 40)))
        step = np.linalg.solve((f * (weight * p * (1 - p))[:, None]).T @ f + np.diag(r), f.T @ (weight * (y - p)) - r * b)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def build() -> dict:
    from wmscore import data as wdata

    split = "holdout_v1"
    windows, codes, names = sample_windows(wdata.TRAIN_ROOT, split)
    mirrored, uploader = np.isin(names, sorted(MIRRORED)), np.array([n.split("/")[0] for n in names])
    backwards = mirrored[codes]
    usual = np.where(backwards[:, None, None], turn_round(windows), windows)
    kinds = {"ordinary": windows, "turned": turn_round(usual), "newer": to_newer(usual)}  # `windows` holds the nine as recorded
    f = np.concatenate([features(w) for w in kinds.values()])
    y = np.repeat([0.0, 0.0, 1.0], len(windows))
    each = 20 / np.bincount(codes)[codes]  # every dataset counts the same
    weight = np.concatenate([each, 0.1 * each, each])  # one robot in ten counts backwards
    scale = np.sqrt((f ** 2).mean(0))
    group = np.tile(uploader[codes], 3)
    left_out = np.zeros(len(f))
    for u in np.unique(uploader):
        test = group == u
        left_out[test] = f[test] / scale @ _fit((f / scale)[~test], y[~test], weight[~test])
    left_out = dict(zip(kinds, left_out.reshape(3, -1)))

    def share(hit: np.ndarray, which: np.ndarray) -> float:
        return float(np.mean([hit[codes == k].mean() for k in np.flatnonzero(which)]))

    table = [{"threshold": t, "newer_found": round(share(left_out["newer"] > t, mirrored | ~mirrored), 4),
              "ordinary_wrongly_flagged": round(share(left_out["ordinary"] > t, ~mirrored), 5),
              "backwards_wrongly_flagged": round(share(left_out["ordinary"] > t, mirrored), 5),
              "turned_wrongly_flagged": round(share(left_out["turned"] > t, ~mirrored), 5)} for t in THRESHOLDS]
    rule = {"coef": [float(f"{c:.6g}") for c in _fit(f / scale, y, weight) / scale], "split": split, "windows": len(windows),
            "uploader_left_out": table}
    RULE_PATH.write_text(json.dumps(rule, indent=1), encoding="utf-8")
    load_rule.cache_clear()
    return rule


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build"])
    ap.parse_args()
    print(json.dumps(build(), indent=1))


if __name__ == "__main__":
    main()
