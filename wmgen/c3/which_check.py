"""Does it help to ask the model (docs/STATUS.md 56) or the solid model of the arm (64) which of two arms the commands move, and to hold the
other one still?

Windows of the holdout robots that nobody has looked at (tools/data_index/make_which_windows.py), whose cameras are known from whole
episodes (wmgen.arm.fit). wmgen.c3.gen looks for the arms in their first pictures with --judge and --ask-model, or with --which-arm, and
makes no videos yet.
The videos of the clips in which another arm than the first one moves are then made twice, `on` with this rule and `off` as without it,
and scored like those of a gate. In all other clips both videos would be the same. Finished steps are skipped.

python -m wmgen.c3.which_check --adapter C:/Dacon/WM_Shared/c3/runs/r1/adapter_0064000.pt --guidance 1 --out C:/Dacon/WM_Shared/arm/match/which/new192
python -m wmgen.c3.which_check --adapter C:/Dacon/WM_Shared/c3/runs/s1/adapter_0016000.pt --guidance 2 --out C:/Dacon/WM_Shared/arm/which/s1 \
    --which-arm C:/Dacon/WM_Shared/c3/runs/s1/solid.npz --windows configs/splits/holdout_v1_bent_windows.csv
--joints beside --which-arm: with the joints of this network (wmgen.arm.shown), which other models use, the right arms have to be found too.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from scipy.stats import t as student

from wmgen.arm import fit, look, shown
from wmgen.arm.match_check import BESIDE, mean_and_error, only
from wmgen.arm.stage import score, tables
from wmgen.arm.which import ALIKE, CLEARLY
from wmgen.c2_run import run
from wmgen.c3 import guide, which
from wmgen.c3.pose import measured
from wmgen.c3.stage import FLAGS, GENERATOR
from wmgen.v5_run import gen_anchor
from wmscore.data import REPO

WINDOWS, PREFIX = REPO / "configs" / "splits" / "holdout_v1_which_windows.csv", "which"
NEAR = 60.0  # pixels of a 640 px wide picture: an arm lies where another one does if the median of its points is nearer than that
MIN_RIGHT, TIMES = 5, 2  # clips in which the second arm rightly moves alone: so many, and twice as many as wrongly
BENT_RIGHT, BENT_TIMES = 8, 9  # the same for --which-arm
CLOSE = 0.02  # and where the agreement of the solid model is so near to a line that rounding might decide, a gain does not count
SURE = 0.95  # one-sided


def where(found: dict, commands: Path, known: dict, joints=measured) -> list[float]:
    """How far the first and the second arm of a record lie from the commanded one, over the clip. joints: those that the record was found
    with. The known cameras (wmgen.arm.fit) belong to `measured`."""
    commands = look.commands_of(commands)
    q, own = measured(commands), joints(commands)
    answers = [{k: torch.tensor(r[k], dtype=torch.float64) for k in ("camera", "zero")} for r in (found, found["second"])]
    places = [look.errors(q, r, known, own=own)["place"] for r in answers]
    return [float("inf") if p is None else p for p in places]  # None: the commanded arm is not in the picture


def table(found: dict, clips: Path, by_model: bool, joints=measured) -> pd.DataFrame:
    """What was said about the arms of the clips in which there was something to ask, and where these arms are."""
    windows, fits = pd.read_csv(clips / "windows.csv").set_index("sample_id"), json.loads(fit.TABLE.read_text(encoding="utf-8"))
    robot, rows = windows["user"] + "/" + windows["dataset"], {}
    for n, r in found.items():
        if "moves" in r and r["second"]:
            first, second = where(r, clips / "actions" / f"{n}.npy", fits[robot[n]], joints)
            said = {"fit first": r["fits"][0][0], "fit second": r["fits"][1][0], "area second / first": r["fits"][1][1] / max(r["fits"][0][1], 1e-6)} if by_model else \
                {"judge": r["scores"][1] - r["scores"][0], "evidence": r["evidence"]}
            rows[n] = {"robot": robot[n], "episode": windows["episode_index"][n], "first": first, "second": second, **said, "moves": r["moves"], "held": r.get("held", 0)}
    return pd.DataFrame.from_dict(rows, orient="index")


def counted(asked: pd.DataFrame, least: int = MIN_RIGHT, times: int = TIMES) -> dict:
    """The first registered condition: does the arm that moves alone lie where the commanded one does?"""
    a, b = asked["first"] < NEAR, asked["second"] < NEAR
    right = pd.Series("neither or both", asked.index).mask(a & ~b, "the first").mask(b & ~a, "the second")
    counts = {m: {k: int(((asked["moves"] == m) & (right == k)).sum()) for k in ("the first", "the second", "neither or both")} for m in ("first", "both", "second")}
    alone = counts["second"]
    return {"asked": len(asked), "moves, and which one was right": counts, "finds the arm": alone["the second"] >= max(least, times * alone["the first"])}


def read(asked: pd.DataFrame, gains: dict[str, pd.Series], least: int = MIN_RIGHT, times: int = TIMES) -> dict:
    """The registered conditions. asked: robot, episode, first and second (`where`) and moves of the clips in which there was something to
    ask, with the evidence if the model was asked; gains: for each IDM the difference of T, on minus off, of those in which another arm than
    the first one moves."""
    out = counted(asked, least, times)
    if "evidence" in asked:
        out["answers that change with the noise"] = sorted(n for n, e in asked["evidence"].items() if which.says(e[: len(e) // 2]) != which.says(e[len(e) // 2 :]))
    names = next(iter(gains.values())).index
    if len(names) > 1:
        d, robot = sum(gains.values()) / len(gains), asked["robot"][names]
        mean, se, episodes = mean_and_error(d, robot + " " + asked["episode"][names].astype(str))
        highest = lambda mean, se: mean + float(student.ppf(SURE, max(episodes - 1, 1))) * se
        upper = highest(mean, se)
        out |= {"on - off, T": {"windows": len(names), "episodes": episodes, "mean": mean, "se": se, "upper": upper, **{m: float(x.mean()) for m, x in gains.items()}},
                "by robot": {r: {"windows": len(x), "mean": float(x.mean())} for r, x in d.groupby(robot)},
                "changed beside no other arm": int((~robot.str.startswith(BESIDE)).sum()),
                "better": upper < 0 and all(x.mean() < 0 for x in gains.values())}
        if "fit first" in asked:
            first, second = (asked[f"fit {arm}"][names] for arm in ("first", "second"))
            close = (second - first < CLEARLY + CLOSE) | (first > ALIKE - CLOSE)
            without = highest(*mean_and_error(d.mask(close & (d < 0), 0.0), robot + " " + asked["episode"][names].astype(str))[:2])
            out |= {"close to the line": sorted(close.index[close]), "upper without their gains": without, "better": out["better"] and without < 0}
    return {**out, "accepted": bool(out["finds the arm"] and out.get("better", False))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--guidance", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--windows", type=Path, default=WINDOWS)
    ap.add_argument("--judge", default="j1")
    ap.add_argument("--which-arm", type=Path, default=None, metavar="SOLID", help="the model of the arm says it, instead of --judge and the video model")
    ap.add_argument("--joints", type=Path, default=None, help="network of wmgen.arm.shown")
    ap.add_argument("--flags", default="", help="more flags for wmgen.c3.gen, such as those of a reader")
    args = ap.parse_args()
    clips, looked = args.out / "clips", args.out / "asked"
    if not (clips / "windows.csv").exists():  # written last
        run("wmscore.build_holdout", "--windows", str(args.windows), "--prefix", PREFIX, "--out", str(clips))
    if not (looked / "gen_stats.json").exists():  # written last
        run(GENERATOR, "--adapter", str(args.adapter), "--eval-root", str(clips), "--out", str(looked / "videos"), "--guidance", "0", *FLAGS,
            *(["--which-arm", str(args.which_arm)] if args.which_arm else ["--judge", args.judge, "--ask-model"]), "--only-look")
    found = json.loads((looked / "cameras.json").read_text(encoding="utf-8"))
    _, joints, *_ = guide.shapes_of(args.adapter.parent, "cpu", None, next(iter(found.values())).get("joints"))  # the model's own ones
    asked = table(found, clips, args.which_arm is not None, joints)
    asked.to_csv(args.out / "asked.csv")
    least, also = (BENT_RIGHT, BENT_TIMES) if args.which_arm else (MIN_RIGHT, TIMES), {}
    if args.joints:
        again = args.out / "asked_joints.json"
        if not again.exists():
            run("wmgen.arm.look", "--finder", str(args.adapter.parent / "finder.pt"), "--root", str(clips), "--out", str(again), "--which-arm", str(args.which_arm), "--joints", str(args.joints))
        others = table(json.loads(again.read_text(encoding="utf-8")), clips, True, shown.load(args.joints))
        others.to_csv(args.out / "asked_joints.csv")
        other_arm = lambda t: set(t.index[t["moves"] == "second"])
        also = {"with the joints of the network": {**counted(others, *least), "another arm moves than with the usual joints": sorted(other_arm(others) ^ other_arm(asked))}}
    changed = sorted(asked.index[asked["moves"] != "first"])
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
    result = {"windows": len(found), "guidance": args.guidance, "flags": args.flags, **read(asked, gains, *least), **also}
    result["accepted"] = result["accepted"] and all(r["finds the arm"] for r in also.values())
    (args.out / "check.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
