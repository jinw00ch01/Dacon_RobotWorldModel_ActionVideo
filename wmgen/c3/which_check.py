"""Does it help to ask the model which of two arms the commands move, and to hold the other one still? (docs/STATUS.md 56)

Windows of the holdout robots that nobody has looked at (tools/data_index/make_which_windows.py), whose cameras are known from whole
episodes (wmgen.arm.fit). wmgen.c3.gen looks for the arms in their first pictures with --judge and --ask-model, and makes no videos yet.
The videos of the clips in which another arm than the first one moves are then made twice, `on` with this rule and `off` as without it,
and scored like those of a gate. In all other clips both videos would be the same. Finished steps are skipped.

python -m wmgen.c3.which_check --adapter C:/Dacon/WM_Shared/c3/runs/r1/adapter_0064000.pt --guidance 1 --out C:/Dacon/WM_Shared/arm/match/which/new192
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from scipy.stats import t as student

from wmgen.arm import fit, look
from wmgen.arm.match_check import BESIDE, mean_and_error, only
from wmgen.arm.stage import score, tables
from wmgen.c2_run import run
from wmgen.c3 import which
from wmgen.c3.pose import measured
from wmgen.c3.stage import FLAGS, GENERATOR
from wmgen.v5_run import gen_anchor
from wmscore.data import REPO

WINDOWS, PREFIX = REPO / "configs" / "splits" / "holdout_v1_which_windows.csv", "which"
NEAR = 60.0  # pixels of a 640 px wide picture: an arm lies where another one does if the median of its points is nearer than that
MIN_RIGHT, TIMES = 5, 2  # clips in which the second arm rightly moves alone: so many, and twice as many as wrongly
SURE = 0.95  # one-sided


def where(found: dict, commands: Path, known: dict) -> list[float]:
    """How far the first and the second arm of a record lie from the commanded one, over the clip."""
    q = measured(look.commands_of(commands))
    answers = [{k: torch.tensor(r[k], dtype=torch.float64) for k in ("camera", "zero")} for r in (found, found["second"])]
    places = [look.errors(q, r, known)["place"] for r in answers]
    return [float("inf") if p is None else p for p in places]  # None: the commanded arm is not in the picture


def read(asked: pd.DataFrame, gains: dict[str, pd.Series]) -> dict:
    """The registered conditions. asked: robot, episode, first and second (`where`), evidence and moves of the clips in which the model was
    asked; gains: for each IDM the difference of T, on minus off, of those in which another arm than the first one moves."""
    a, b = asked["first"] < NEAR, asked["second"] < NEAR
    right = pd.Series("neither or both", asked.index).mask(a & ~b, "the first").mask(b & ~a, "the second")
    counts = {m: {k: int(((asked["moves"] == m) & (right == k)).sum()) for k in ("the first", "the second", "neither or both")} for m in ("first", "both", "second")}
    alone = counts["second"]
    out = {"asked": len(asked), "moves, and which one was right": counts,
           "answers that change with the noise": sorted(n for n, e in asked["evidence"].items() if which.says(e[: len(e) // 2]) != which.says(e[len(e) // 2 :])),
           "finds the arm": alone["the second"] >= max(MIN_RIGHT, TIMES * alone["the first"])}
    names = next(iter(gains.values())).index
    if len(names) > 1:
        d, robot = sum(gains.values()) / len(gains), asked["robot"][names]
        mean, se, episodes = mean_and_error(d, robot + " " + asked["episode"][names].astype(str))
        upper = mean + float(student.ppf(SURE, max(episodes - 1, 1))) * se
        out |= {"on - off, T": {"windows": len(names), "episodes": episodes, "mean": mean, "se": se, "upper": upper, **{m: float(x.mean()) for m, x in gains.items()}},
                "by robot": {r: {"windows": len(x), "mean": float(x.mean())} for r, x in d.groupby(robot)},
                "changed beside no other arm": int((~robot.str.startswith(BESIDE)).sum()),
                "better": upper < 0 and all(x.mean() < 0 for x in gains.values())}
    return {**out, "accepted": bool(out["finds the arm"] and out.get("better", False))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--guidance", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--windows", type=Path, default=WINDOWS)
    ap.add_argument("--judge", default="j1")
    ap.add_argument("--flags", default="", help="more flags for wmgen.c3.gen, such as those of a reader")
    args = ap.parse_args()
    clips, looked = args.out / "clips", args.out / "asked"
    if not (clips / "windows.csv").exists():  # written last
        run("wmscore.build_holdout", "--windows", str(args.windows), "--prefix", PREFIX, "--out", str(clips))
    if not (looked / "gen_stats.json").exists():  # written last
        run(GENERATOR, "--adapter", str(args.adapter), "--eval-root", str(clips), "--out", str(looked / "videos"), "--guidance", "0", *FLAGS,
            "--judge", args.judge, "--ask-model", "--only-look")
    found = json.loads((looked / "cameras.json").read_text(encoding="utf-8"))
    windows, fits = pd.read_csv(clips / "windows.csv").set_index("sample_id"), json.loads(fit.TABLE.read_text(encoding="utf-8"))
    robot, rows = windows["user"] + "/" + windows["dataset"], {}
    for n, r in found.items():
        if "moves" in r:
            first, second = where(r, clips / "actions" / f"{n}.npy", fits[robot[n]])
            rows[n] = {"robot": robot[n], "episode": windows["episode_index"][n], "first": first, "second": second, "judge": r["scores"][1] - r["scores"][0],
                       "evidence": r["evidence"], "moves": r["moves"], "held": r.get("held", 0)}
    asked = pd.DataFrame.from_dict(rows, orient="index")
    asked.to_csv(args.out / "asked.csv")
    changed = sorted(n for n, r in rows.items() if r["moves"] != "first")
    some, t = only(clips, changed, args.out / "changed"), {}
    for way in ("off", "on") if changed else ():
        (args.out / way).mkdir(exist_ok=True)
        file = args.out / way / "known.json"
        file.write_text(json.dumps({n: found[n] if way == "on" else {**found[n], "moves": "first"} for n in changed}, indent=0), encoding="utf-8")
        _, videos = gen_anchor(GENERATOR, args.adapter, some, args.out / way, [*FLAGS, "--guidance", str(args.guidance), "--cameras", str(file), *args.flags.split()])
        score(videos, some, args.out / way / "scores")
        t[way] = tables(args.out / way / "scores")
    if t:
        pd.concat({(way, m): x for way, scores in t.items() for m, x in scores.items()}, axis=1).to_csv(args.out / "scores.csv")
    gains = {m: t["on"][m]["T"] - t["off"][m]["T"] for m in t["on"]} if t else {"none": pd.Series(dtype=float)}
    result = {"windows": len(found), "guidance": args.guidance, "flags": args.flags, **read(asked, gains)}
    (args.out / "check.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
