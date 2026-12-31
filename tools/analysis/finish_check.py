"""docs/STATUS.md 66: is a candidate whose second drawing has other weights better than the one with the same first drawings?

Reads the scores that both gates (wmgen.v5_run) wrote for the 192 holdout windows, t20, both IDMs, and how far the arm moves in both
(idm_v2, read here on the CPU; two minutes, finished readings are kept in --reads). The lines are those of the registration.

python tools/analysis/finish_check.py C:/Dacon/WM_Shared/c3_gates/r1f [C:/Dacon/WM_Shared/c3_gates/r1n]     (WM_ACTION_STATS set)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wmgen.arm.match_check import mean_and_error  # noqa: E402

SHARED = Path("C:/Dacon/WM_Shared")
JUDGES = ("idm_v1", "idm_v2")


def scores(gate: Path, ids: list[str]) -> dict[str, pd.DataFrame]:
    tables = {m: pd.read_csv(gate / f"full_v5_{m}.csv").set_index("sample_id").loc[ids] for m in JUDGES}
    return {m: t.assign(T=0.3 * t["dino"] + 0.3 * t["r3d"] + 0.4 * t["action"]) for m, t in tables.items()}


def anchored(gate: Path) -> Path:
    """The gate's 192 videos with the anchor, of whatever kind it is (wmgen.v5_run.anchor_name)."""
    found = sorted((gate / "full").glob("anchor_t20*/videos"))
    if len(found) != 1:
        raise SystemExit(f"{gate}: {len(found)} kinds of anchored videos, not one")
    return found[0]


def moves(gate: Path, ids: list[str], want: np.ndarray, reads: Path) -> dict[str, float]:
    """The share of the commanded motion that idm_v2 reads in the gate's 192 videos, and how much it sees the arm move."""
    videos_at = anchored(gate)
    kept = reads / f"{gate.name}{videos_at.parent.name.removeprefix('anchor_t20')}_192_v2.npy"
    if not kept.exists():
        import torch

        from wmgen.video_io import read_mp4
        from wmscore.cache_frames import IDM_H, IDM_W
        from wmscore.data import letterbox
        from wmscore.idm import load_idm

        torch.set_num_threads(4)
        net, got = load_idm(SHARED / "idm" / "idm_v2.pt", "cpu"), []
        with torch.no_grad():
            for k in range(0, len(ids), 8):
                videos = [read_mp4(videos_at / f"{i}.mp4")[:16] for i in ids[k : k + 8]]
                x = np.stack([[letterbox(p, IDM_H, IDM_W) for p in v] for v in videos])
                got.append(net(torch.from_numpy(x).permute(0, 1, 4, 2, 3).float().div(255.0)).float().numpy())
        reads.mkdir(parents=True, exist_ok=True)
        np.save(kept, np.concatenate(got))
    read = np.load(kept)
    way, asked = read - read[:, :1], want - want[:, :1]
    return {"share": float((way * asked).sum() / (asked**2).sum()), "moved": float(np.abs(way).mean())}


def check(old: dict[str, pd.DataFrame], new: dict[str, pd.DataFrame], went: tuple[dict, dict], episode: pd.Series, sub: np.ndarray) -> dict:
    """old, new: `scores` of the same windows; went: `moves` of both; episode: which windows belong together; sub: which windows are
    those of holdout_v1_sub64."""
    d = sum(new[m]["T"] - old[m]["T"] for m in JUDGES) / len(JUDGES)
    mean, error, episodes = mean_and_error(d, episode)
    worse = max(float(new[m]["action"].mean() - old[m]["action"].mean()) for m in JUDGES)
    ruined = int((d > 0.1).sum() - (d < -0.1).sum())
    lines = {
        "T lower by more than 0.003": mean < -0.003,
        "and by more than 2 s.e. of episodes": mean < -2 * error,
        "lower on the 128 windows outside sub64": float(d[~sub].mean()) < 0,
        "no IDM's action error 0.005 worse": worse <= 0.005,
        "share of the commands >= 0.95x": went[1]["share"] >= 0.95 * went[0]["share"],
        "movement >= 0.95x": went[1]["moved"] >= 0.95 * went[0]["moved"],
        "at most 4 more windows 0.1 worse than better": ruined <= 4,
    }
    both = (old, new)
    return {
        "windows": len(d), "episodes": episodes,
        "T": [round(float(sum(t[m]["T"].mean() for m in JUDGES) / len(JUDGES)), 4) for t in both],
        "new - old": round(float(mean), 4), "se": round(float(error), 4),
        "outside sub64": round(float(d[~sub].mean()), 4), "in sub64": round(float(d[sub].mean()), 4),
        "lower in": int((d < 0).sum()), "net ruined": ruined,
        **{f"{part} {m}": [round(float(t[m][part].mean()), 4) for t in both] for m in JUDGES for part in ("dino", "r3d", "action", "T")},
        **{k: [round(x[k], 4) for x in went] for k in ("share", "moved")},
        **{k: bool(v) for k, v in lines.items()}, "PASS": bool(all(lines.values())),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("new", type=Path)
    ap.add_argument("old", type=Path, nargs="?", default=SHARED / "c3_gates" / "r1n")
    ap.add_argument("--holdout", type=Path, default=SHARED / "holdout_v1")
    ap.add_argument("--reads", type=Path, default=SHARED / "c3" / "size" / "reads")
    args = ap.parse_args()
    from wmscore.data import load_action_stats

    windows = pd.read_csv(args.holdout / "windows.csv").set_index("sample_id").sort_index()
    ids, robot = list(windows.index), windows["user"] + "/" + windows["dataset"]
    sub = windows.index.isin(pd.read_csv(args.holdout.with_name("holdout_v1_sub64") / "windows.csv")["sample_id"])
    if (len(ids), int(sub.sum())) != (192, 64):
        raise SystemExit(f"{len(ids)} windows, {int(sub.sum())} of them in sub64: not the gate's")
    mean, std = load_action_stats()
    want = np.stack([(np.load(args.holdout / "actions" / f"{i}.npy") - mean) / std for i in ids])[:, :16]
    old, new = scores(args.old, ids), scores(args.new, ids)
    went = tuple(moves(g, ids, want, args.reads) for g in (args.old, args.new))
    out = check(old, new, went, robot + " " + windows["episode_index"].astype(str), sub)
    d = sum(new[m]["T"] - old[m]["T"] for m in JUDGES) / len(JUDGES)
    print(json.dumps({"old, new": [str(args.old), str(args.new)], **out}, indent=1))
    print("  " + ", ".join(f"{k.split('/')[1]} {v:+.4f}" for k, v in d.groupby(robot).mean().items()), flush=True)


if __name__ == "__main__":
    main()
