"""Do rough videos get better if both arms of a picture move where nobody knows which one is commanded? (docs/STATUS.md 48 (노))

Windows of the holdout robots that no other test has shown (tools/data_index/make_arm_windows.py). wmgen.arm.gen makes their rough videos
with the judge of wmgen.arm.match, which says when a second arm moves too. The clips in which one does get a video without it as well;
all others look the same both ways. Both kinds are scored against the true videos like those of a gate (wmgen.arm.stage).
The rule is accepted if T, the mean over both IDMs, is lower over the robots beside which another arm is to be seen, for SURE, and
not higher than by MORE over the others. Finished steps are skipped.

python -m wmgen.arm.match_check --finder C:/Dacon/WM_Shared/arm/finder2/finder.pt --judge j1 --out C:/Dacon/WM_Shared/arm/match/both \
    --device cpu      # beside a training that has the GPU

--model names a model that takes rough videos as an input (wmgen.c3.train). It has never been shown one in which two arms move. After the
rule has been accepted this model makes the clips in which they do both ways too, and it uses the rule only if its T is not higher.
With --rough-only it does so without the numbers of the commands, as its gate will (wmgen.c3.stage).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

from wmgen.arm.match import JUDGES
from wmgen.arm.stage import GENERATOR, score, tables
from wmgen.c2_run import IDMS, run
from wmgen.c3.stage import FLAGS
from wmgen.v5_run import gen_anchor
from wmscore.data import REPO

WINDOWS, PREFIX = REPO / "configs" / "splits" / "holdout_v1_arm_windows.csv", "arm"
BESIDE = "bensprenger/"  # the uploader whose four robots have another arm beside them
SURE = 0.95  # one-sided; the development windows promise a mean of 2 to 2.5 standard errors
MORE = 0.003  # of T
# Rows of WINDOWS about which something was known when the rule was registered: those of four episodes that had been tried while it was
# made, and ten whose first picture had been in the check of the judge itself. The value without them is written down too.
KNOWN = (3, 14, 19, 63, 85, 86, 87, 88, 100, 126, 143, 155, 162, 183, 184, 203, 204, 205, 206, 207, 208, 223, 229)


def only(windows: Path, names: list[str], out: Path) -> Path:
    """The folder of windows with these clips alone."""
    for sub, end in (("images", "png"), ("actions", "npy"), ("gt_videos", "mp4")):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for n in names:
            shutil.copyfile(windows / sub / f"{n}.{end}", out / sub / f"{n}.{end}")
    table = pd.read_csv(windows / "windows.csv")
    table[table["sample_id"].isin(names)].to_csv(out / "windows.csv", index=False)
    return out


def mean_and_error(x: pd.Series, episodes: pd.Series) -> tuple[float, float, int]:
    """The mean, its standard error if windows of one episode are alike, and the number of episodes."""
    sums = (x - x.mean()).groupby(episodes).sum()
    n = len(sums)
    return float(x.mean()), float(np.sqrt((sums**2).sum() * n / (n - 1)) / len(x)), n


def read(windows: pd.DataFrame, gains: dict[str, pd.Series]) -> dict:
    """The registered conditions. windows: user, dataset and episode_index by sample_id; gains: for each IDM the difference of T, both
    arms minus the first alone, of the clips in which two move."""
    robot = windows["user"] + "/" + windows["dataset"]
    by = {m: g.reindex(windows.index).fillna(0.0) for m, g in gains.items()}  # the videos of the other clips are the same
    changed = pd.Series(windows.index.isin(next(iter(gains.values())).index), windows.index)
    d, two = sum(by.values()) / len(by), robot.str.startswith(BESIDE)
    fresh = ~pd.Series(windows.index.isin([f"{PREFIX}_{i:06d}" for i in KNOWN]), windows.index)

    def over(on: pd.Series) -> dict:
        mean, se, episodes = mean_and_error(d[on], robot[on] + " " + windows["episode_index"][on].astype(str))
        return {"windows": int(on.sum()), "episodes": episodes, "mean": mean, "se": se, "upper": mean + float(student.ppf(SURE, episodes - 1)) * se,
                **{m: float(x[on].mean()) for m, x in by.items()}}

    out = {"windows": len(windows), "two arms move in": int(changed.sum()), "T, robots with another arm": over(two),
           "T, others": float(d[~two].mean()), "without what was known": {"T, robots with another arm": over(two & fresh), "T, others": float(d[~two & fresh].mean())},
           "robots": {k: {"windows": len(g), "two arms move in": int(changed[g.index].sum()), "T": round(float(g.mean()), 5)} for k, g in d.groupby(robot)}}
    checks = {"better": out["T, robots with another arm"]["upper"] < 0, "others": out["T, others"] <= MORE}
    return {**out, "checks": checks, "accepted": all(checks.values())}


def with_model(adapter: Path, judge: str, windows: Path, out: Path, rough_only: bool = False) -> dict:
    """The videos that this model makes of the clips in which two arms move, with the first arm alone and with both."""
    t, flags = {}, [*FLAGS, "--guidance", "0", *(["--rough-only"] if rough_only else [])]
    for way, more in (("first", []), ("both", ["--judge", judge])):
        _, videos = gen_anchor("wmgen.c3.gen", adapter, windows, out / way, [*flags, *more])
        score(videos, windows, out / way / "scores")
        t[way] = {m: x["T"] for m, x in tables(out / way / "scores").items()}
    d = {m: t["both"][m] - t["first"][m] for m in IDMS}
    both = sum(d.values()) / len(d)
    return {"adapter": str(adapter), "judge": judge, "rough_only": rough_only, "windows": len(both),
            "T": {way: {m: float(x.mean()) for m, x in by.items()} for way, by in t.items()},
            "both - first": {"mean": float(both.mean()), "se": float(both.sem()), **{m: float(x.mean()) for m, x in d.items()}}, "uses it": bool(both.mean() <= 0)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finder", type=Path, required=True)
    ap.add_argument("--judge", choices=JUDGES, required=True)
    ap.add_argument("--windows", type=Path, default=WINDOWS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model", type=Path, default=None, help="adapter of a model with rough videos as an input, once the rule is accepted")
    ap.add_argument("--rough-only", action="store_true", help="give this model the actions as numbers only where the camera is not known")
    args = ap.parse_args()
    if args.rough_only and not args.model:
        raise SystemExit("--rough-only is for --model")
    if args.model:
        if not json.loads((args.out / "check.json").read_text(encoding="utf-8"))["accepted"]:
            raise SystemExit("the rule was not accepted")
        out = args.out / f"{args.model.parent.name}_{args.model.stem}"
        result = with_model(args.model, args.judge, args.out / "changed", out, args.rough_only)
        (out / "check.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        return print(json.dumps(result, indent=1), flush=True)
    clips, both, first = (args.out / n for n in ("clips", "both", "first"))
    where = ("--device", args.device)
    if args.device == "cpu":
        os.environ.setdefault("OMP_NUM_THREADS", "3")  # for the programs that it starts: a training beside it needs the other cores
    if not (clips / "windows.csv").exists():  # written last
        run("wmscore.build_holdout", "--windows", str(args.windows), "--prefix", PREFIX, "--out", str(clips))

    def make(root: Path, out: Path, *more: str) -> None:
        if not (out / "gen_stats.json").exists():  # written last
            run(GENERATOR, "--adapter", str(args.finder), "--eval-root", str(root), "--out", str(out / "videos"), "--fallback", "none", *more, *where,
                *(["--workers", "1"] if args.device == "cpu" else []))

    make(clips, both, "--judge", args.judge)
    found = json.loads((both / "cameras.json").read_text(encoding="utf-8"))
    changed = [n for n, r in found.items() if r["second"]]
    some = only(clips, changed, args.out / "changed")
    first.mkdir(exist_ok=True)
    (first / "known.json").write_text(json.dumps({n: {**found[n], "second": None} for n in changed}, indent=0), encoding="utf-8")
    make(some, first, "--cameras", str(first / "known.json"))
    for folder in (first, both):
        score(folder / "videos", some, folder / "scores", *where)
    a, b = tables(first / "scores"), tables(both / "scores")
    windows = pd.read_csv(clips / "windows.csv").set_index("sample_id")
    result = read(windows, {m: b[m]["T"] - a[m]["T"] for m in IDMS})
    pd.concat({(way, m): t for way, scores in (("first", a), ("both", b)) for m, t in scores.items()}, axis=1).to_csv(args.out / "scores.csv")
    (args.out / "check.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
