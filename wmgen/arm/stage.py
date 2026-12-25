"""One job for each of the two tests of rough videos (docs/STATUS.md 48), both against submission 5's videos of the same windows.

look: the 64 windows of holdout_v1_sub64. Do rough videos follow the commands well enough to be given to the video model?
gate: the 192 windows. The 128 that `look` has not shown decide whether rough videos by themselves are a candidate. If so,
      wmgen.v5_run follows with its own gate and, on PASS, the eval videos and the submission kit CSV.
A clip whose camera is not trusted keeps the video of wmgen.arm.gen's fallback. Resumable: finished steps are skipped.

python -m wmgen.arm.stage look --finder C:/Dacon/WM_Shared/arm/finder/finder.pt --out C:/Dacon/WM_Shared/arm/look
python -m wmgen.arm.stage gate --finder C:/Dacon/WM_Shared/arm/finder/finder.pt --out C:/Dacon/WM_Shared/arm_gates/r0 \
    --submission C:/Dacon/WM_Shared/submissions/arm_r0
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from wmgen.arm.gen import FALLBACKS
from wmgen.c2_gate import per_window
from wmgen.c2_run import IDMS, run
from wmgen.c3.stage import movement
from wmgen.v4_gate import baseline_full
from wmgen.v5_gate import anchor_choice
from wmgen.v5_run import FULL, SH, SUB64, claim, gen_anchor, n_mp4

GENERATOR, FLAGS = "wmgen.arm.gen", ["--abs-mode", "keep"]
MIN_GAIN = 0.015  # of T, the mean over both IDMs
MIN_MOVEMENT = 0.9  # of the reference's
KEPT = FULL / "pred" / "v2long_s16000_g3_anchor_t20" / "videos"
ROUTED = SH / "holdout_v1_route5" / "pred" / "auto_anchor_t20" / "videos"  # submission 5 makes these windows in another way


def reference() -> Path:
    """Submission 5's videos of the 192 windows, in one folder."""
    out = FALLBACKS[FULL.name]
    if n_mp4(out) < n_mp4(KEPT):
        out.mkdir(parents=True, exist_ok=True)
        for p in [*KEPT.glob("*.mp4"), *ROUTED.glob("*.mp4")]:
            shutil.copyfile(p, out / p.name)
    return out


def score(videos: Path, windows: Path, dst: Path) -> None:
    """Both IDMs, with the readings that `movement` needs. wmgen.v5_run finds the files and does not score again."""
    for name, idm in IDMS.items():
        out = dst.with_name(f"{dst.name}_{name}.json")
        if not out.with_suffix(".csv").exists():  # written last
            run("wmscore.score", "--pred", str(videos), "--holdout", str(windows), "--idm", str(idm), "--out", str(out), "--save-pred")


def differences(found: dict[str, pd.DataFrame], known: dict[str, pd.DataFrame], moved: pd.Series, usual: pd.Series, ids: list[str]) -> dict:
    """Rough videos minus the reference over these windows: mean and standard error. T is the mean over both IDMs."""
    d = {m: found[m].loc[ids] - known[m].loc[ids, found[m].columns] for m in IDMS}
    values = {"T": sum(x["T"] for x in d.values()) / len(d), "visual": d["idm_v2"]["visual"], **{f"action_{m}": x["action"] for m, x in d.items()}}
    return {"windows": len(ids), **{k: {"mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x)))} for k, x in values.items()},
            "movement": float(moved[ids].mean() / usual[ids].mean())}


def surely_lower(x: dict) -> bool:
    return x["mean"] + 2 * x["se"] < 0


def measure(finder: Path, windows: Path, out: Path, ids: list[str]) -> dict:
    """Makes and scores the rough videos of these windows; -> differences for the ids, with the better anchor setting."""
    score(reference(), FULL, FALLBACKS[FULL.name].parent / "reference")
    raw, anchored = gen_anchor(GENERATOR, finder, windows, out / "full", FLAGS)
    score(anchored, windows, out / "full_v5")
    score(raw, windows, out / "full_v5raw")
    choice = anchor_choice(out)
    name = f"full_v5{choice['suffix']}"
    columns = ["dino", "r3d", "action", "visual", "T"]
    found = {m: per_window(out / f"{name}_{m}.csv")[columns] for m in IDMS}
    moved = movement(out / f"{name}_idm_v2.idm_pred.npz")
    usual = movement(FALLBACKS[FULL.name].parent / "reference_idm_v2.idm_pred.npz")
    without = json.loads((out / "full" / "raw" / "gen_stats.json").read_text(encoding="utf-8"))["not_trusted"]
    return {"anchor": choice["anchor"], "without_camera": [i for i in without if i in ids],
            **differences(found, {m: baseline_full(m) for m in IDMS}, moved, usual, ids)}


def windows_of(root: Path) -> list[str]:
    return sorted(pd.read_csv(root / "windows.csv")["sample_id"])


def look(args: argparse.Namespace) -> dict:
    claim(args.out, {"finder": str(args.finder), "flags": FLAGS})
    d = measure(args.finder, SUB64, args.out, windows_of(SUB64))
    follows = d["T"]["mean"] <= -MIN_GAIN and surely_lower(d["action_idm_v2"])
    return {**d, "as_input": follows, "as_candidate": follows and surely_lower(d["T"])}


def gate(args: argparse.Namespace) -> dict:
    settings = {"soup": str(args.finder), "gen_flags": " ".join(FLAGS), "generator": GENERATOR, "true_angles": True}  # those of wmgen.v5_run
    claim(args.submission, settings, write=False)
    claim(args.out, settings)
    seen = set(windows_of(SUB64))
    d = measure(args.finder, FULL, args.out, [i for i in windows_of(FULL) if i not in seen])
    return {**d, "PASS": bool(d["T"]["mean"] <= -MIN_GAIN and surely_lower(d["T"]) and d["visual"]["mean"] <= 0 and d["movement"] >= MIN_MOVEMENT)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    for name in ("look", "gate"):
        p = sub.add_parser(name)
        p.add_argument("--finder", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        if name == "gate":
            p.add_argument("--submission", type=Path, required=True)
    args = ap.parse_args()
    assert args.finder.exists(), args.finder
    result = look(args) if args.what == "look" else gate(args)
    (args.out / f"{args.what}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1), flush=True)
    if args.what == "gate" and result["PASS"]:
        run("wmgen.v5_run", "--generator", GENERATOR, "--soup", str(args.finder), "--gen-flags", " ".join(FLAGS), "--out", str(args.out),
            "--submission", str(args.submission), "--true-angles")


if __name__ == "__main__":
    main()
