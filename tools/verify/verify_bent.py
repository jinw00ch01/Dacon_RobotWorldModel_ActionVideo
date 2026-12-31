"""Independent check of the rule that takes that one of two arms which is bent like the commands, by the solid model of the arm, and holds the other one
still (docs/STATUS.md 64). The conditions are written here from the text, not from wmgen.c3.which_check; the scores are our own
(tools/verify/score_arms.py). What it shares with the check of an earlier rule for two arms is in verify_which.py.

  python -m wm_ops job start --kind cpu --timeout 43200 --name verify-bent -- <py> tools/verify/verify_bent.py

1. Our own search on the CPU, two hours: both arms in the first picture of each of the 168 new windows, read here from the training data, and how well
   the model agrees with each of them, once from the usual joints and once from those of the network (STATUS 63). It is written down before the
   results are read, and goes on where it has stopped.
2. Waits for check.json and judges again.

The second arm moves if the model agrees clearly better with it, and does not agree with the first one: both are lines for the correlation.
The model is brought onto an arm with random numbers, and those of the GPU are others than ours. So we do it five times where the choice is close.
Our calculation passes the first condition if it holds for the answers of the generator and for our own ones, each time with both kinds of joints, and the
second one if it holds as it is, and once more with every improvement counted as none in a window in which one of the answers with the usual joints,
the generator's or any of ours, does not take the second arm with 0.02 to spare. The videos were made with these joints.
Writes C:/Dacon/WM_Shared/verify_scores/bent_look.json and bent.json, with the names of these windows; exits non-zero on any problem.
"""
import argparse, json, os, sys, time

import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from tools.verify import verify_rough as vr
from tools.verify import verify_stage as vs
from tools.verify import verify_which as wh
from tools.verify.verify_r1a import CANDIDATES

MADE = os.path.join(vr.ARM, "which", "r1n")
WINDOWS = os.path.join(vs.REPO, "configs", "splits", "holdout_v1_bent_windows.csv")
LISTED = "6571db50335d7d2f714ee6f835072b7615c79dd2e8b9d6f9fc1fed921dffc572"  # sha256 of the registered list, with LF
SOLID, JOINTS = os.path.join(vr.ARM, "solid", "solid_v4.npz"), os.path.join(vr.ARM, "shown", "joints_v2.pt")
FILES = {SOLID: CANDIDATES["S1"]["solid"], JOINTS: CANDIDATES["S1"]["joints"]}
SEEN, REPORT = (os.path.join(vs.SCORES, name + ".json") for name in ("bent_look", "bent"))
RULE = {**wh.RULE, "right": 8, "times": 9, "alike": 0.5, "clearly": 0.2, "as_big": 0.3, "close": 0.02}
GUIDANCE = 2  # that of R1n
SEEDS, WIDE = 5, 0.05  # so often is the model brought onto the arms if the choice is as close as WIDE; one more time moves a correlation by 0.01
KINDS = ("usual", "network")


def ways():
    """{kind of joints: what works them out, see verify_which.measured}"""
    from pathlib import Path

    from wmgen.arm import shown

    return {"usual": None, "network": shown.load(Path(JOINTS))}


def ahead(fit):
    """By how much both lines are passed: the smaller one of the two, below 0 if one is not. fit: ((correlation, area) of the first arm, of the second)"""
    return min(fit[1][0] - fit[0][0] - RULE["clearly"], RULE["alike"] - fit[0][0])


def second(fit, spare=0.0):
    """Does the second arm move?"""
    return ahead(fit) > spare and fit[1][1] > RULE["as_big"] * fit[0][1]


def answers(looker, solid, picture, q, before=None):
    """Both arms that are found in a picture, at once and without the first one, and what the model of the arm says of them, every time that it was
    brought there: never if too few points agree with one of them. before: what this has said already, some of the times may be missing"""
    import torch
    from wmgen.arm import look as looking, solid as sd

    if not before:
        first = looker.answer(picture, q)
        before = {"arms": [wh.keep(r) for r in (first, looker.answer(looking.wiped(picture, q, first), q))], "fits": []}
    arms, fits = [wh.answer(r) for r in before["arms"]], list(before["fits"])
    while missing(before["arms"], fits):
        q0, cameras = torch.stack([q + r["zero"] for r in arms]).float(), torch.stack([r["camera"] for r in arms]).float()
        fit = sd.agreement(solid, [picture] * 2, q0, sd.align(solid, [picture] * 2, q0, cameras, seed=len(fits), **sd.QUICK))
        fits.append([[round(float(x), 4) for x in one] for one in fit])
    return {**before, "fits": fits}


def missing(arms, fits):
    """Does the model have to be brought onto the arms once more?"""
    times = 0 if min(r["used"] for r in arms) < vr.RULE["sure_points"] else SEEDS if fits and abs(ahead(fits[0])) <= WIDE else 1
    return len(fits) < times


def tools():
    from pathlib import Path

    from wmgen.arm import solid as sd

    return vr.careful(vr.the_finder(), None), sd.load(Path(SOLID), "cpu")


def look(w):
    """{window: {"picture", "actions": what was seen, and for both KINDS what `answers` gives}}"""
    from tools.verify.score_arms import replace_write

    seen, use, by, t0 = vs.read_json(SEEN) if os.path.exists(SEEN) else {}, None, ways(), time.time()
    for n, i in enumerate(w.index):
        one = seen.get(i, {})
        if one and not any(missing(**one[kind]) for kind in KINDS):
            continue
        use = use or tools()
        picture, a = wh.recorded(w.loc[i])
        seen[i] = {"picture": wh.digest(picture), "actions": wh.digest(a), **{kind: answers(*use, picture, wh.measured(a, by[kind])[0], one.get(kind)) for kind in KINDS}}
        replace_write(SEEN, lambda path: wh.write(path, seen))
        if n % 16 == 0:
            print(f"{n + 1} of {len(w)} pictures, {time.time() - t0:.0f} s", flush=True)
    return {i: seen[i] for i in w.index}


def check_found(found, kind):
    """-> problems: the model of the arm was asked where enough points agree with both arms, and what moves follows from what it says"""
    def fine(c):
        if not c["second"]:
            return c["fits"] == [] and c["moves"] == "first"
        if len(c["fits"]) != 2 or min(c["used"], c["second"]["used"]) < vr.RULE["sure_points"]:
            return False
        nudged = [((a - d, b + e), (c_ + d, f - e)) for (a, b), (c_, f) in [c["fits"]] for d in (-5e-4, 5e-4) for e in (-5e-4, 5e-4)]  # they are rounded
        return c["moves"] in {"second" if second(fit) else "first" for fit in nudged}

    wrong = [i for i, c in found.items() if not fine(c)]
    return [f"{kind} joints: what moves does not follow from the rule in {len(wrong)} windows, e.g. {wrong[:3]}"] if wrong else []


def compared(w, seen, found, kind, by, actions):
    """{window: "same", "rounding" or "other"}: the answers that the generator has kept against ours. "rounding" if ours are not all the same, or only a
    network that rounds its numbers as it does on the GPU finds what the generator has found."""
    said, use = {}, None

    def agree(ours, c, q):
        asked = min(r["used"] for r in ours["arms"]) >= vr.RULE["sure_points"]
        far = [vr.off(q, *(wh.answer(r)[k] for k in ("camera", "zero")), k_, q)[0] > 5 for r, k_ in zip(ours["arms"], (c, c["second"]))
               if k_ and k_["used"] >= vr.RULE["sure_points"]]
        return asked == bool(c["second"]) and not any(far) and (not asked or (c["moves"] == "second") in {second(fit) for fit in ours["fits"]})

    for i in w.index:
        q, ours = wh.measured(actions[i], by)[:1], seen[i][kind]
        if agree(ours, found[i], q):
            said[i] = "rounding" if len({second(fit) for fit in ours["fits"]}) > 1 else "same"
            continue
        use = use or tools()
        use[0].rounds = True
        said[i] = "rounding" if agree(answers(*use, wh.recorded(w.loc[i])[0], q[0]), found[i], q) else "other"
    return said


def table(w, answered, actions, known, by):
    """The windows in which there was something to ask: where both arms are, which one moves, and how far the lines are passed.
    answered: {window: (both answers, what the model of the arm says of them, which one moves)}"""
    rows = {i: {"robot": w.robot[i], "episode": int(w.episode_index[i]), **dict(zip(wh.ARMS, wh.places(actions[i], arms, known[w.robot[i]], by))),
                "moves": moves, "ahead": ahead(fit)} for i, (arms, fit, moves) in answered.items()}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["robot", "episode", *wh.ARMS, "moves", "ahead"])


def judge(asked, gain, episode, unsure):
    """All that is registered, by our calculation. asked: {whose answers: `table`}; gain, episode: see verify_which.better; unsure: windows in which one of
    the answers with the usual joints does not take the second arm with CLOSE to spare"""
    out = {**{f"arm, {who}": wh.finds(t, RULE) for who, t in asked.items()}, "T": wh.better(gain, episode), "T_without_unsure": wh.better(gain, episode, unsure)}
    return {**out, "accepted": all(x["PASS"] for x in out.values())}


def rule(found):
    """What gen_stats.json says of videos that were made with the rule. found: their cameras"""
    return {"solid_sha256": FILES[SOLID], **{k: RULE[k] for k in ("alike", "clearly", "as_big")}, "hold": wh.ASKED["hold"],
            "two": sorted(i for i, c in found.items() if c["second"]), "second": sorted(i for i, c in found.items() if c["moves"] == "second")}


def check_made(made, found, lead):
    """-> problems of how the arms were looked for and the videos made. found: by the usual joints; lead: check.json"""
    trained = vs.trained_with(wh.MODEL)
    bad = vs.check_settings(made, wh.MODEL, {**wh.SETTINGS, "which_arm": rule(found), "guidance": 0}, os.path.join(made, "clips"), trained, "asked")
    if (lead["guidance"], lead["flags"]) != (GUIDANCE, ""):
        bad.append(f"the videos were made with guidance {lead['guidance']} and the flags '{lead['flags']}', registered {GUIDANCE} and none")
    for way in ("on", "off") if rule(found)["second"] else ():
        folder = os.path.join(made, way)
        bad += vs.check_settings(folder, wh.MODEL, {**wh.SETTINGS, "guidance": GUIDANCE}, os.path.join(made, "changed"), trained)
        if vs.read_json(folder, "raw", "cameras.json") != vs.read_json(folder, "known.json"):  # the number of held places is found again
            bad.append(f"{folder}: the cameras or the held places are not those that were found")
    if not vr.same_bytes(os.path.join(os.path.dirname(wh.MODEL), "finder.pt"), vr.the_finder()):
        bad.append("the arms were not looked for with the accepted network")
    return bad


def against(mine, lead):
    """-> problems: our numbers against those of check.json. What it counts are the answers of the generator."""
    bad = []
    for kind, theirs in zip(KINDS, (lead, lead["with the joints of the network"])):
        if (ours := mine[f"arm, generator, {kind}"])["moves_and_right"] != theirs["moves, and which one was right"] or ours["PASS"] != theirs["finds the arm"]:
            bad.append(f"the first condition, {kind} joints: ours {ours}, the lead's {theirs['moves, and which one was right']}, {theirs['finds the arm']}")
    if "on - off, T" in lead:
        bad += vr.differs("the second condition", {k: v for k, v in mine["T"].items() if k != "PASS"}, lead["on - off, T"])
    if lead["accepted"] and not mine["accepted"]:
        bad.append(f"the lead accepts the rule, we do not: {[k for k, v in mine.items() if k != 'accepted' and not v['PASS']]}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--made", default=MADE)
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "3")  # the GPU job may need the other cores
    report = {"made": args.made, "state": "", "rule": RULE, "problems": [f"{f} is not the registered one" for f, s in FILES.items() if vr.sha256(f) != s]}
    bad, w, known = report["problems"], wh.windows(WINDOWS), vr.fits()

    def save(state):
        report["state"] = state
        wh.write(REPORT, report)
        print(state, "| problems:", bad, flush=True)

    bad += vr.check_finder(vr.the_finder())
    save("looking at the first pictures")
    seen = look(w)
    save("waiting for the videos")
    vs.give_back()
    vs.wait(lambda: os.path.exists(os.path.join(args.made, "check.json")))
    time.sleep(5)
    lead, by = vs.read_json(args.made, "check.json"), ways()
    found = {"usual": vs.read_json(args.made, "asked", "cameras.json"), "network": vs.read_json(args.made, "asked_joints.json")}
    bad += wh.check_inputs(args.made, w, seen, found["usual"], (WINDOWS, LISTED)) + check_made(args.made, found["usual"], lead)
    actions, asked, fits, report["ours"] = {i: np.load(os.path.join(args.made, "clips", "actions", i + ".npy")) for i in w.index}, {}, {}, {}
    for kind in KINDS:
        bad += check_found(found[kind], kind)
        said = compared(w, seen, found[kind], kind, by[kind], actions)
        theirs = {i: ((c, c["second"]), c["fits"], c["moves"]) for i, c in found[kind].items() if c["second"]}
        ours = {i: (one[kind]["arms"], fit := one[kind]["fits"][0], "second" if second(fit) else "first") for i, one in seen.items() if one[kind]["fits"]}
        for who, answered in (("generator", theirs), ("ours", ours)):
            asked[f"{who}, {kind}"] = table(w, answered, actions, known, by[kind])
        fits[kind] = {i: [f for x in ([theirs[i][1]] if i in theirs else [None], seen[i][kind]["fits"] or [None]) for f in x] for i in w.index}
        apart = pd.Series({i: abs(ahead(theirs[i][1]) - ahead(ours[i][1])) for i in theirs if i in ours and said[i] != "other"}, dtype=float)
        report["ours"][kind] = {"asked": len(ours), "the generator asked": len(theirs), **{word: [i for i in w.index if said[i] == word] for word in ("rounding", "other")},
                                "how far the lines are passed, from the generator's": {"median": float(apart.median()), "largest": float(apart.max()), "above CLOSE": int((apart > RULE["close"]).sum())}}
        if len(other := report["ours"][kind]["other"]) > 0.1 * len(w):
            bad.append(f"{kind} joints: {len(other)} of {len(w)} pictures have another answer here, e.g. {other[:3]}")
    save("files checked, scoring the videos")
    made = asked["generator, usual"]  # by these answers the videos were made
    changed = sorted(made.index[made.moves == "second"])
    unsure = [i for i in changed if not all(f and second(f, RULE["close"]) for f in fits["usual"][i])]
    scores = vs.score("bent", os.path.join(args.made, "changed"), {way: os.path.join(args.made, way, "anchor_t20", "videos") for way in ("on", "off")}) if changed else {}
    gain = {m: scores["on", m]["T"] - scores["off", m]["T"] if changed else pd.Series(dtype=float) for m in vs.IDMS}
    episode = made.robot + " " + made.episode.astype(str)
    report["unsure"], report["verdict"] = unsure, judge(asked, gain, episode, unsure)
    each = pd.DataFrame(gain)
    report["for_information"] = {"T_by_robot": {r: [round(float(x.mean()), 4), len(x)] for r, x in each.mean(axis=1).groupby(made.robot.reindex(each.index))},
                                 "T off": {m: float(scores["off", m]["T"].mean()) for m in vs.IDMS if changed}}
    pd.concat({**asked, "on - off": each}, axis=1).to_csv(os.path.join(vs.SCORES, "bent_windows.csv"))
    bad += against(report["verdict"], lead)
    save("done")
    print(json.dumps(report, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
