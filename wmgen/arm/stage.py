"""One job for each test of rough videos (docs/STATUS.md 48), against submission 5's videos of the same windows.

look: the 64 windows of holdout_v1_sub64. Do rough videos follow the commands well enough to be given to the video model?
repaint: the same windows, with video models drawing the rough videos of `look` again from several noise levels.
draw: the same windows, with the network --drawer (wmgen.arm.paint) drawing the arm of the rough videos, and video models drawing
      that again from several noise levels, all against the videos of the first gate in --against (further ones are only noted).
gate: the 192 windows. The 128 that `look` has not shown decide whether rough videos by themselves (or drawn by --drawer, or drawn
      again by --painter from noise level --level) are a candidate; with --against they also have to be better than that gate's videos,
      and if --judge is new against that gate, better in the windows in which it has chosen another arm.
      If so, wmgen.v5_run follows with its own gate and, on PASS, the eval videos and the submission kit CSV.
A clip whose camera is not trusted keeps the video of wmgen.arm.gen's fallback. Resumable: finished steps are skipped.

python -m wmgen.arm.stage look --finder C:/Dacon/WM_Shared/arm/finder/finder.pt --out C:/Dacon/WM_Shared/arm/look
python -m wmgen.arm.stage repaint --finder C:/Dacon/WM_Shared/arm/finder/finder.pt --out C:/Dacon/WM_Shared/arm/look
python -m wmgen.arm.stage gate --finder C:/Dacon/WM_Shared/arm/finder/finder.pt --out C:/Dacon/WM_Shared/arm_gates/r0 \
    --submission C:/Dacon/WM_Shared/submissions/arm_r0 [--level 0.75 --painter n1] [--drawer p1 --against C:/Dacon/WM_Shared/arm_gates/r0_n1]
python -m wmgen.arm.stage draw --finder C:/Dacon/WM_Shared/arm/finder2/finder.pt --drawer p1 --painters n1 \
    --against C:/Dacon/WM_Shared/arm_gates/r0_n1 C:/Dacon/WM_Shared/arm_gates/r0 --out C:/Dacon/WM_Shared/arm/paint1/look
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

from wmgen.arm.gen import DRAWERS, EARLIER, FALLBACKS, JUDGES, PAINTERS
from wmgen.c2_gate import bootstrap_ci, cluster_ci, per_window
from wmgen.c2_run import IDMS, run
from wmgen.c3.stage import movement
from wmgen.v4_gate import baseline_full
from wmgen.v5_gate import anchor_choice
from wmgen.v5_run import FULL, SH, SUB64, claim, gen_anchor, n_mp4
from wmscore.data import load_action_stats

GENERATOR, FLAGS = "wmgen.arm.gen", ["--abs-mode", "keep"]
MIN_GAIN = 0.015  # of T, the mean over both IDMs
MIN_FOLLOWED = 0.9  # of the reference's share of the commanded motion, see `motion`
LEVELS = (0.9, 0.75, 0.6)  # of the noise from which rough videos are drawn again
MIN_BETTER = 0.005  # of T, against the rough videos as they are, and for `draw` against the videos of --against
SURE = 2.5  # standard errors by which T has to be lower than with the videos of --against: the 128 windows have judged others before
FEWEST = 4  # windows in which a new judge has to have chosen another arm, or nothing can be said of it
COLUMNS = ["dino", "r3d", "action", "visual", "T"]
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


def motion(readings: Path) -> pd.DataFrame:
    """What an IDM read from each video (wmscore.score --save-pred), relative to the first frame in z units: `moved`, the mean size of
    it, and its products `along` with the commanded motion and `asked`, those of the commanded motion with itself. The sum of `along`
    over the sum of `asked` is the share of the commands that the videos follow. Trembling adds to `moved`, but not to the share."""
    read, (_, std) = np.load(readings), load_action_stats()
    rows = {}
    for i in read.files:
        commands = np.load(FULL / "actions" / f"{i}.npy")
        asked, seen = (commands - commands[:1]) / std, read[i] - read[i][:1]
        rows[i] = {"along": float((seen * asked).sum()), "asked": float((asked * asked).sum())}
    return pd.DataFrame(rows).T.assign(moved=movement(readings))


def differences(found: dict[str, pd.DataFrame], known: dict[str, pd.DataFrame], moved: pd.DataFrame, usual: pd.DataFrame, ids: list[str]) -> dict:
    """Rough videos minus the reference over these windows: mean, standard error, and 95% intervals from drawing windows and from
    drawing uploaders, whose windows are alike. T is the mean over both IDMs. movement, followed: how much moves, and the share of the
    commands that the videos follow, both as multiples of the reference's."""
    d = {m: found[m].loc[ids] - known[m].loc[ids, found[m].columns] for m in IDMS}
    values = {"T": sum(x["T"] for x in d.values()) / len(d), "visual": d["idm_v2"]["visual"], **{f"action_{m}": x["action"] for m, x in d.items()}}
    users = pd.read_csv(FULL / "windows.csv").set_index("sample_id")["user"].loc[ids].to_numpy(str)
    share = lambda m: float(m.along[ids].sum() / m.asked[ids].sum())
    return {"windows": len(ids), "uploaders": len(set(users)), "movement": float(moved.moved[ids].mean() / usual.moved[ids].mean()),
            "share": share(moved), "followed": share(moved) / share(usual),
            **{k: {"mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x))), "ci95": bootstrap_ci(x.to_numpy()),
                   "uploaders_ci95": cluster_ci(x.to_numpy(), users)} for k, x in values.items()}}


def surely_lower(x: dict) -> bool:
    return x["mean"] + 2 * x["se"] < 0


def surely_lower_few(gain: pd.Series) -> bool:
    """The same for a few windows, for which two standard errors are not enough: the 97.5% point of the t distribution."""
    n = len(gain)
    return n >= FEWEST and float(gain.mean() + student.ppf(0.975, n - 1) * gain.std(ddof=1) / np.sqrt(n)) < 0


def lower_everywhere(x: dict) -> bool:
    """Both 95% intervals lie below 0: it does not hang on a few windows or on one uploader."""
    return surely_lower(x) and x["ci95"][1] < 0 and x["uploaders_ci95"][1] < 0


def tables(scores: Path) -> dict[str, pd.DataFrame]:
    return {m: per_window(scores.with_name(f"{scores.name}_{m}.csv"))[COLUMNS] for m in IDMS}


def measure(finder: Path, windows: Path, out: Path, ids: list[str], flags: list[str] = FLAGS) -> dict:
    """Makes and scores the rough videos of these windows; -> differences for the ids, with the better anchor setting."""
    score(reference(), FULL, FALLBACKS[FULL.name].parent / "reference")
    raw, anchored = gen_anchor(GENERATOR, finder, windows, out / "full", flags)
    score(anchored, windows, out / "full_v5")
    score(raw, windows, out / "full_v5raw")
    choice = anchor_choice(out)
    name = f"full_v5{choice['suffix']}"
    found = tables(out / name)
    moved = motion(out / f"{name}_idm_v2.idm_pred.npz")
    usual = motion(FALLBACKS[FULL.name].parent / "reference_idm_v2.idm_pred.npz")
    without = json.loads((out / "full" / "raw" / "gen_stats.json").read_text(encoding="utf-8"))["not_trusted"]
    return {"anchor": choice["anchor"], "without_camera": [i for i in without if i in ids],
            **differences(found, {m: baseline_full(m) for m in IDMS}, moved, usual, ids)}


def of_gate(folder: Path) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """The scores and `motion` of a gate's 192 windows, with the anchor setting that it has chosen."""
    name = f"full_v5{anchor_choice(folder)['suffix']}"
    return tables(folder / name), motion(folder / f"{name}_idm_v2.idm_pred.npz")


def windows_of(root: Path) -> list[str]:
    return sorted(pd.read_csv(root / "windows.csv")["sample_id"])


def look(args: argparse.Namespace) -> dict:
    claim(args.out, {"finder": str(args.finder), "flags": FLAGS})
    d = measure(args.finder, SUB64, args.out, windows_of(SUB64))
    follows = d["T"]["mean"] <= -MIN_GAIN and surely_lower(d["action_idm_v2"])
    return {**d, "as_input": follows, "as_candidate": follows and surely_lower(d["T"])}


def repaint(args: argparse.Namespace) -> dict:
    """Each model and noise level against the rough videos of `look` as they are, all with anchor t20. The best is worth it only if T
    is lower by more than MIN_BETTER and the arm still follows the commands. as_candidate: the condition of `look` for these videos."""
    plain, ids, out, moves = tables(args.out / "full_v5"), windows_of(SUB64), {}, {}
    before = motion(args.out / "full_v5_idm_v2.idm_pred.npz")
    cameras = args.out / "full" / "raw" / "cameras.json"
    for way in (f"{painter} {s}" for painter in args.painters for s in LEVELS):
        painter, s = way.split()
        folder = args.out / f"{painter}_{s}"
        _, anchored = gen_anchor(GENERATOR, args.finder, SUB64, folder, [*FLAGS, "--repaint", s, "--painter", painter, "--cameras", str(cameras)])
        score(anchored, SUB64, folder / "scores")
        moves[way] = motion(folder / "scores_idm_v2.idm_pred.npz")
        out[way] = differences(tables(folder / "scores"), plain, moves[way], before, ids)
        print(json.dumps({way: out[way]}), flush=True)
    usual = motion(FALLBACKS[FULL.name].parent / "reference_idm_v2.idm_pred.npz")
    best = min(out, key=lambda way: out[way]["T"]["mean"])
    against = differences(tables(args.out / best.replace(" ", "_") / "scores"), {m: baseline_full(m) for m in IDMS}, moves[best], usual, ids)
    worth = out[best]["T"]["mean"] < -MIN_BETTER and against["followed"] >= MIN_FOLLOWED
    return {"ways": out, "best": best, "chosen": best if worth else None, "reference": against,
            "as_candidate": worth and against["T"]["mean"] <= -MIN_GAIN and surely_lower(against["T"])}


def draw(args: argparse.Namespace) -> dict:
    """The drawer's videos as they are, and drawn again by each model from each noise level, all with anchor t20. The best is worth a
    gate only if T is lower than with the first gate's videos by more than MIN_BETTER and the arm follows the commands as well."""
    claim(args.out, {"finder": str(args.finder), "drawer": args.drawer, "against": str(args.against[0])})
    ids, gates, notes = windows_of(SUB64), {str(folder): of_gate(folder) for folder in args.against}, {}
    cameras = args.against[0] / "full" / "raw" / "cameras.json"
    for way in ("alone", *(f"{painter} {s}" for painter in args.painters for s in LEVELS)):
        painter, _, s = way.partition(" ")
        folder = args.out / way.replace(" ", "_")
        flags = [*FLAGS, "--drawer", args.drawer, "--cameras", str(cameras), *(["--repaint", s, "--painter", painter] if s else [])]
        _, anchored = gen_anchor(GENERATOR, args.finder, SUB64, folder, flags)
        score(anchored, SUB64, folder / "scores")
        found, moved = tables(folder / "scores"), motion(folder / "scores_idm_v2.idm_pred.npz")
        for gate, (known, usual) in gates.items():
            notes.setdefault(gate, {})[way] = differences(found, known, moved, usual, ids)
        print(json.dumps({way: {gate: notes[gate][way] for gate in gates}}), flush=True)
    out = notes.pop(str(args.against[0]))
    best = min(out, key=lambda way: out[way]["T"]["mean"])
    worth = out[best]["T"]["mean"] < -MIN_BETTER and out[best]["followed"] >= MIN_FOLLOWED
    return {"against": str(args.against[0]), "ways": out, "best": best, "chosen": best if worth else None, "others": notes}


def gate(args: argparse.Namespace) -> dict:
    drawer, against = getattr(args, "drawer", None), getattr(args, "against", None)
    judge, like = getattr(args, "judge", None), getattr(args, "like", None)
    flags = [*FLAGS, *(["--judge", judge] if judge else []), *(["--like", like] if like else []), *(["--drawer", drawer] if drawer else []),
             *(["--repaint", str(args.level), "--painter", args.painter] if args.level else [])]
    settings = {"soup": str(args.finder), "gen_flags": " ".join(flags), "generator": GENERATOR, "true_angles": True}  # those of wmgen.v5_run
    claim(args.submission, settings, write=False)
    claim(args.out, settings)
    seen = set(windows_of(SUB64))
    ids = [i for i in windows_of(FULL) if i not in seen]
    d = measure(args.finder, FULL, args.out, ids, flags)
    passed = d["T"]["mean"] <= -MIN_GAIN and lower_everywhere(d["T"]) and d["visual"]["mean"] <= 0 and d["followed"] >= MIN_FOLLOWED
    if against:
        (found, moved), (known, usual) = of_gate(args.out), of_gate(against)
        d["against"] = {"gate": str(against), **differences(found, known, moved, usual, ids)}
        chosen = lambda folder: json.loads((folder / "full" / "raw" / "gen_stats.json").read_text(encoding="utf-8")).get("second")
        if judge and not drawer and chosen(against) is None:  # few windows change, and the others are the same files
            changed = [i for i in chosen(args.out) if i in ids]
            gain = sum(found[m].loc[changed, "T"] - known[m].loc[changed, "T"] for m in IDMS) / len(IDMS)
            d["other_arm"] = {"windows": changed, "T": gain.round(5).to_dict(), "sure": surely_lower_few(gain)}
            passed = passed and d["other_arm"]["sure"]
        else:
            passed = passed and d["against"]["T"]["mean"] + SURE * d["against"]["T"]["se"] < 0
    return {**d, "flags": flags, "PASS": bool(passed)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    for name in ("look", "repaint", "draw", "gate"):
        p = sub.add_parser(name)
        p.add_argument("--finder", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        if name == "gate":
            p.add_argument("--submission", type=Path, required=True)
            p.add_argument("--level", type=float, default=0.0, help="what `repaint` has chosen (0: the rough videos as they are)")
            p.add_argument("--painter", choices=PAINTERS, default="sub5")
            p.add_argument("--judge", choices=JUDGES, help="network that chooses between two arms")
            p.add_argument("--like", choices=EARLIER, help="gate whose videos are used again where the rough ones are the same")
        if name in ("repaint", "draw"):
            p.add_argument("--painters", choices=PAINTERS, nargs="+", default=list(PAINTERS))
        if name in ("draw", "gate"):
            p.add_argument("--drawer", choices=DRAWERS, required=name == "draw", help="network that draws the arm of the rough videos")
            p.add_argument("--against", type=Path, nargs="+" if name == "draw" else None, required=name == "draw", help="folder of an earlier gate")
    args = ap.parse_args()
    assert args.finder.exists(), args.finder
    result = {"look": look, "repaint": repaint, "draw": draw, "gate": gate}[args.what](args)
    (args.out / f"{args.what}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1), flush=True)
    if args.what == "gate" and result["PASS"]:
        run("wmgen.v5_run", "--generator", GENERATOR, "--soup", str(args.finder), "--gen-flags", " ".join(result["flags"]), "--out", str(args.out),
            "--submission", str(args.submission), "--true-angles")


if __name__ == "__main__":
    main()
