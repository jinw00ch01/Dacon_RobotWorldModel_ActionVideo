"""Robots that count shoulder lift and elbow the other way round, and a rule that spots one from 16 commands.

Nine of the 116 training datasets read 180 - x where the other robots read x for these two joints. Found in the training
data alone, from the arm's shape (wmgen.c3.pose):
- when the gripper closes on something, the finger tips are near the table (median 4.5 cm over 100 ordinary datasets).
  For these nine the readings put them at 25 to 51 cm (one of them at 7 cm); with 180 - x they are at 1 to 4 cm;
- the folded resting pose reads lift 190, elbow 166 on ordinary robots and lift -10, elbow 1 on these;
- the tip position explains 23 to 74% of the arm's path in the pictures as recorded and 51 to 96% with 180 - x, better for
  each of the nine, and only then does pan turn the usual way.
Wrist flex reads as usual. Seven of them count wrist roll in their own way too (wmgen.wrist). No holdout robot is one of them.

Training uses the list (MIRRORED). For a window from an unknown robot looks_mirrored decides from its own 16 commands. It is a
logistic regression on 18 numbers that all change sign when the two joints are turned round: 14 for the pose, 4 for how the
wrist moves against shoulder and elbow. It is fitted on the 107 ordinary training robots against the same windows turned
round; the nine real ones only test it. The threshold is the smallest in THRESHOLDS that flags at most MAX_WRONG of the ordinary
windows. No eval data is used, and the number of eval windows it turns must not be used to change it.

    from wmgen.mirrored import MIRRORED, looks_mirrored, turn_round
    commands = turn_round(commands) if looks_mirrored(commands) else commands     # before offset_route and the features

python -m wmgen.mirrored build      writes configs/mirrored_rule.json (about half a minute, needs open/data/train)
python -m wmgen.mirrored envelope   writes configs/offset_envelope_turned.json: wmgen.offset_route's rule after the nine
                                    are turned round (they set its lower ends for lift and elbow)
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RULE_PATH = REPO / "configs" / "mirrored_rule.json"
ENVELOPE_PATH = REPO / "configs" / "offset_envelope_turned.json"
MIRRORED = frozenset({
    "paszea/so100_lego_2cam", "sihyun77/mond_1", "sihyun77/sihyun_3_17_2", "sihyun77/sihyun_3_17_5",
    "sihyun77/sihyun_main_2", "sihyun77/sihyun_main_3", "sihyun77/suho_3_17_1", "sihyun77/suho_3_17_3",
    "sihyun77/suho_main_2"})
TURNED = slice(1, 3)  # shoulder lift, elbow
STEPS, JOINTS = 16, 6
THRESHOLDS = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
MAX_WRONG = 0.001
MIRRORED_AT = 3.0  # the threshold that is used, chosen before any result (docs/STATUS.md 29)
WINDOWS_PER_DATASET = 200


def turn_round(commands):
    """(..., 6) readings in degrees, numpy or torch -> the same poses counted the other way round for lift and elbow."""
    out = commands.clone() if hasattr(commands, "clone") else np.array(commands)
    out[..., TURNED] = 180 - out[..., TURNED]
    return out


def features(commands) -> np.ndarray:
    """(..., steps, 6) readings -> (..., 18); every number changes its sign under turn_round."""
    x = np.asarray(commands, np.float64)
    lift, elbow, flex = (x[..., 1] - 90) / 60, (x[..., 2] - 90) / 60, (x[..., 3] - 60) / 40
    pose = [a * w for a in (lift, elbow) for w in (1.0, flex, flex ** 2)]
    pose += [a * w for a in (lift ** 3, lift ** 2 * elbow, lift * elbow ** 2, elbow ** 3) for w in (1.0, flex)]
    d_lift, d_elbow, d_flex = (np.diff(x[..., j], axis=-1) for j in (1, 2, 3))
    size = np.sqrt((d_lift ** 2 + d_elbow ** 2 + d_flex ** 2).sum(-1)) + 5.0
    against = [(d_flex * d).sum(-1) for d in (d_lift, d_elbow)]
    motion = [a / size ** 2 * 10 for a in against] + [a / size / 10 for a in against]
    return np.stack([p.mean(-1) for p in pose] + motion, axis=-1)


@lru_cache(maxsize=1)
def load_rule() -> dict:
    return json.loads(RULE_PATH.read_text(encoding="utf-8"))


def score(commands) -> np.ndarray:
    """Log odds that the robot counts the two joints the other way round; score(turn_round(x)) = -score(x)."""
    return features(commands) @ np.asarray(load_rule()["coef"])


def looks_mirrored(commands, threshold: float | None = None) -> bool:
    """commands: (16, 6) readings of one window, in degrees."""
    if np.shape(commands) != (STEPS, JOINTS):
        raise ValueError(f"expected ({STEPS}, {JOINTS}) commands, got {np.shape(commands)}")
    return bool(score(commands) > (load_rule()["threshold"] if threshold is None else threshold))


def _fit(f: np.ndarray, weight: np.ndarray, ridge: float = 1.0) -> np.ndarray:
    """Newton steps for P(ordinary) = sigmoid(-f @ b). Without an intercept the turned windows give the same terms, so the
    ordinary ones are enough."""
    b = np.zeros(f.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(np.clip(-f @ b, -40, 40)))  # probability of the wrong answer
        step = np.linalg.solve((f * (weight * p * (1 - p))[:, None]).T @ f + ridge * np.eye(len(b)),
                               -f.T @ (weight * p) - ridge * b)
        b += step
        if np.abs(step).max() < 1e-9:
            break
    return b


def sample_windows(train_root: Path, split: str, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Up to WINDOWS_PER_DATASET random windows of every training dataset -> (n, 16, 6), dataset codes, names."""
    from wmgen.c3.clips import train_episodes
    from wmscore import data as wdata

    eps = train_episodes(train_root, split)
    names, codes = np.unique(eps.key.to_numpy(str), return_inverse=True)
    rng = np.random.default_rng(seed)
    picks = []
    for k in range(len(names)):
        starts = [(i, s) for i in np.flatnonzero(codes == k) for s in range(int(eps.rows[i]) - STEPS)]
        picks += [starts[j] for j in rng.permutation(len(starts))[:WINDOWS_PER_DATASET]]
    used = sorted({i for i, _ in picks})
    with ThreadPoolExecutor(8) as pool:
        actions = dict(zip(used, pool.map(lambda i: wdata.read_actions(train_root / eps.parquet[i]), used)))
    return np.stack([actions[i][s:s + STEPS] for i, s in picks]), np.array([codes[i] for i, _ in picks]), names


def build() -> dict:
    from wmscore import data as wdata

    split = "holdout_v1"
    windows, codes, names = sample_windows(wdata.TRAIN_ROOT, split)
    mirrored, uploader = np.isin(names, sorted(MIRRORED)), np.array([n.split("/")[0] for n in names])
    assert mirrored.sum() == len(MIRRORED), "a listed dataset is not a training dataset"
    f = features(windows)
    scale = np.sqrt((f ** 2).mean(0))
    weight = 20 / np.bincount(codes)[codes]  # every dataset counts the same
    ordinary = ~mirrored[codes]
    left_out = np.zeros(len(f))
    for u in np.unique(uploader):  # each uploader is scored by a fit that has not seen any of their robots
        test = uploader[codes] == u
        left_out[test] = f[test] / scale @ _fit((f / scale)[ordinary & ~test], weight[ordinary & ~test])

    def share(hit: np.ndarray, which: np.ndarray) -> float:
        return float(np.mean([hit[codes == k].mean() for k in np.flatnonzero(which)]))

    table = [{"threshold": t, "mirrored_found": round(share(left_out > t, mirrored), 4),
              "ordinary_turned_round_found": round(share(left_out < -t, ~mirrored), 4),
              "ordinary_wrongly_flagged": round(share(left_out > t, ~mirrored), 5)} for t in THRESHOLDS]
    threshold = min((r["threshold"] for r in table if r["ordinary_wrongly_flagged"] <= MAX_WRONG), default=THRESHOLDS[-1])
    rule = {"coef": [float(f"{c:.6g}") for c in _fit((f / scale)[ordinary], weight[ordinary]) / scale],
            "threshold": threshold, "max_wrong": MAX_WRONG, "split": split, "windows": len(windows),
            "ordinary_datasets": int((~mirrored).sum()), "mirrored_datasets": sorted(MIRRORED), "uploader_left_out": table,
            "mirrored_found_by_dataset": {}}
    for k in np.flatnonzero(mirrored):
        rule["mirrored_found_by_dataset"][str(names[k])] = round(float((left_out[codes == k] > rule["threshold"]).mean()), 3)
    RULE_PATH.write_text(json.dumps(rule, indent=1), encoding="utf-8")
    load_rule.cache_clear()
    return rule


def build_envelope(wrist: bool = False) -> dict:
    """wmgen.offset_route.build with the nine datasets' means turned round first; wrist: and with the robots of wmgen.wrist
    corrected."""
    import pandas as pd

    from wmgen import offset_route as route
    from wmgen.wrist import FLIPPED, in_a_mirror, load_table, straightened
    from wmscore.data import load_action_stats, load_split

    split = load_split("holdout_v1")
    ds = pd.read_csv(route.DATASETS_CSV)
    ds["key"] = ds.user + "/" + ds.dataset
    ds = ds[ds.key.isin(split["train_datasets"])]
    assert len(ds) == len(split["train_datasets"]), "datasets.csv does not cover every training dataset"
    mean, std = load_action_stats()
    means = np.array([[float(x) for x in s.split()] for s in ds.act_mean])
    turned = ds.key.isin(MIRRORED).to_numpy()
    means[turned] = turn_round(means[turned])
    table = load_table() if wrist else {}
    flipped = FLIPPED if wrist else ()
    assert {*table, *flipped} <= set(ds.key), "a robot of wmgen.wrist is not a training dataset"
    for i, key in enumerate(ds.key):
        if key in table:
            means[i] = straightened(means[i], *table[key])
        if key in flipped:
            means[i] = in_a_mirror(means[i])
    z = (means - mean) / std
    env = {"lo": z.min(0).round(4).tolist(), "hi": z.max(0).round(4).tolist()}
    files = sorted((route.HOLDOUT / "actions").glob("*.npy"))
    clips = [np.load(p) for p in files]
    z_clip = np.stack([route.mean_z(turn_round(c) if looks_mirrored(c) else c) for c in clips])
    # A wider range of the wrist must not narrow the margin of the other joints, whose range has not changed (docs/STATUS.md 43)
    least = route.load_envelope(route.ENVELOPE_TURNED_PATH)["delta"] if wrist else 0.0
    for delta in (d for d in route.DELTAS if d >= least):
        routed = ((z_clip < np.array(env["lo"]) - delta) | (z_clip > np.array(env["hi"]) + delta)).any(1)
        if routed.mean() <= route.MAX_HOLDOUT_FRACTION:
            break
    env.update({"delta": delta, "n_train_datasets": len(ds), "turned_round": sorted(MIRRORED), **({"wrist_corrected": sorted(table), "mirror_images": list(flipped)} if wrist else {}),
                "holdout_routed": [p.stem for p, r in zip(files, routed) if r], "holdout_windows": len(files),
                "holdout_flagged": [p.stem for p, c in zip(files, clips) if looks_mirrored(c)],
                "max_holdout_fraction": route.MAX_HOLDOUT_FRACTION})
    (route.ENVELOPE_WRIST_PATH if wrist else ENVELOPE_PATH).write_text(json.dumps(env, indent=1), encoding="utf-8")
    return env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "envelope"])
    print(json.dumps(build() if ap.parse_args().cmd == "build" else build_envelope(), indent=1))


if __name__ == "__main__":
    main()
