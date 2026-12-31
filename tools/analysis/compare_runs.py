"""Paired comparison of Cosmos3 training runs that saw the same clips with the same noise (wmgen.c3.train, equal --seed and
--batch): mean training error per run over a range of clips, and the difference to the first run with its standard error.

python tools/analysis/compare_runs.py C:/Dacon/WM_Shared/c3/runs/lr_a C:/Dacon/WM_Shared/c3/runs/lr_b --first 800 --last 1600

With --near the errors near the arm that moves in the rough video, of the clips that were shown one.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def load(run: Path, name: str = "clip_errors.csv") -> pd.DataFrame:
    t = pd.read_csv(run / name, names=["clip", "sigma", "error"])
    return t.drop_duplicates("clip", keep="last").set_index("clip").sort_index()


def compare(runs: list[Path], first: int, last: int, name: str = "clip_errors.csv") -> list[dict]:
    tables = [load(r, name) for r in runs]
    clips = tables[0].index
    for t in tables[1:]:
        clips = clips.intersection(t.index)
    clips = clips[(clips >= first) & (clips < last)]
    if len(clips) < 2:
        raise SystemExit("the runs share no clips in this range")
    base = tables[0].loc[clips]
    out = []
    for run, t in zip(runs, tables):
        t = t.loc[clips]
        if not np.allclose(t.sigma, base.sigma, atol=1e-3):
            raise SystemExit(f"{run}: other noise levels than {runs[0]}, the clips cannot be paired")
        d = t.error - base.error
        out.append({"run": run.name, "clips": len(clips), "error": round(float(t.error.mean()), 5),
                    "minus_first": round(float(d.mean()), 5), "se": round(float(d.std(ddof=1) / len(d) ** 0.5), 5)})
    return out


def last_validation(run: Path) -> dict | None:
    rows = [json.loads(line) for line in (run / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if "val" in r]
    if not rows:
        return None
    val = rows[-1]["val"]
    act = [v for k, v in val.items() if re.fullmatch(r"act_[\d.]+", k)]  # the noise levels, not act_skill or act_motion_*
    return {"clip": rows[-1]["clip"], "act_mean": round(float(np.mean(act)), 4), **val}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=10**9)
    ap.add_argument("--near", action="store_true")
    args = ap.parse_args()
    for run, row in zip(args.runs, compare(args.runs, args.first, args.last, "near_errors.csv" if args.near else "clip_errors.csv")):
        print(json.dumps(row | {"val": last_validation(run)}))


if __name__ == "__main__":
    main()
