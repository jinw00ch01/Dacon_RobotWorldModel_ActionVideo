"""Independent check of the rule that asks the video model which of two arms the commands move, and holds the other one still (docs/STATUS.md
56). The conditions are written here from the text, not from wmgen.c3.which_check; the scores are our own (tools/verify/score_arms.py).

  python -m wm_ops job start --kind cpu --timeout 43200 --name verify-which -- <py> tools/verify/verify_which.py

1. Our own search on the CPU, half an hour: both arms in the first picture of each of the 192 new windows, read here from the training data,
   and which one the judge prefers. It is written down before the results are read, and goes on where it has stopped.
2. Waits for check.json and judges again. The evidence of the video model cannot be computed here, it is taken from the files.

A window is split if one of our eleven answers says that the model does not have to be asked. Ten of them see cameras moved by next to
nothing (verify_rough.two_answers), so these are also the windows in which rounding decides. The second condition has to hold as it is, and
once more with every improvement in such a window counted as none and every loss as it is.
Writes C:/Dacon/WM_Shared/verify_scores/which_look.json and which.json, with the names of these windows; exits non-zero on any problem.
verify_stage.py --ask checks the videos of a candidate that uses the rule (`may_ask`, `check_asked`).
The rule that asks the model of the arm instead (docs/STATUS.md 64) is checked by verify_bent.py, with the help of this file.
"""
import argparse, contextlib, filecmp, hashlib, io, json, os, shlex, sys, time

import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from tools.verify import verify_rough as vr
from tools.verify import verify_stage as vs

MADE = os.path.join(vr.ARM, "match", "which", "new192")
WINDOWS = os.path.join(vs.REPO, "configs", "splits", "holdout_v1_which_windows.csv")
LISTED = "14d779ef5b75312aaaa5294f88b7a1917ba2d2214c73c9150a1b99352725e72a"  # sha256 of the registered list, with LF
MODEL = os.path.join(vs.SH, "c3", "runs", "r1", "adapter_0064000.pt")
SWEEP = os.path.join(vs.SH, "c3_gates", "r1n_guidance")  # has chosen the guidance (STATUS 53)
STEERED = [vs.pushed(os.path.join(vs.SH, "c3", "reader", "reader_v2.pt"), w) for w in (1, 3)]  # so may the videos be made too, if that test is passed
SEEN, REPORT = (os.path.join(vs.SCORES, name + ".json") for name in ("which_look", "which"))
ASKED = {"levels": [0.95, 0.9], "seeds": 8, "lines": [-200.0, -50.0], "hold": {"wider": 0.03, "share": 0.5, "near": 4, "same": 0.3}}
SETTINGS = {"steps": 30, "seed": 0, "size": [256, 320], "shift": 5.0, "adapter_clips": 64000, "abs_mode": "auto", "rough_only": False}
RULE = {"near": 60.0, "right": 5, "times": 2, "sure": 0.95}
ARMS = ("first", "second")


def windows(listed=None):
    """The registered windows by their names in the check"""
    w = pd.read_csv(listed or WINDOWS)
    return w.set_index(np.array([f"which_{i:06d}" for i in range(len(w))])).assign(robot=lambda t: t.user + "/" + t.dataset)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def recorded(w):
    """The first picture (480, 640, 3) and the commands (16, 6) of a window, from the training data"""
    import cv2
    from wmscore.data import decode_frames, read_actions

    picture = decode_frames(w.video, [int(w.start_frame)])[0]
    if picture.shape[:2] != (480, 640):
        picture = cv2.resize(picture, (640, 480), interpolation=cv2.INTER_AREA)
    return picture, read_actions(w.parquet)[int(w.start_frame) : int(w.start_frame) + 16]


def measured(a, by=None):
    """Commands (16, 6) of a holdout robot -> its joints as the arm's geometry needs them, (T, 6). None of these robots counts the newer way.
    by: what works them out instead of wmgen.c3.pose.measured"""
    import torch
    from wmgen.c3.pose import measured as joints
    from wmgen.mirrored import looks_mirrored, turn_round

    return (by or joints)(torch.from_numpy((turn_round(a) if looks_mirrored(a, vs.MIRRORED_AT) else a).astype(float)))


def keep(r):
    """An answer of the search as it is written down; `answer` makes one of it again"""
    return {"camera": r["camera"].tolist(), "zero": r["zero"].tolist(), "used": int(r["used"].sum())}


def look(w):
    """{window: {"picture", "actions": what was seen, "arms": both answers, "better": by how much the judge prefers the second, eleven times}}"""
    from tools.verify.score_arms import replace_write

    seen = vs.read_json(SEEN) if os.path.exists(SEEN) else {}
    looker, t0 = None, time.time()
    for n, i in enumerate(w.index):
        if i in seen:
            continue
        looker = looker or vr.careful(vr.the_finder(), vr.JUDGE)
        picture, a = recorded(w.loc[i])
        *arms, better = vr.two_answers(looker, picture, measured(a)[0])
        seen[i] = {"picture": digest(picture), "actions": digest(a), "better": [round(float(x), 3) for x in better], "arms": [keep(r) for r in arms]}
        replace_write(SEEN, lambda path: write(path, seen))
        if n % 16 == 0:
            print(f"{n + 1} of {len(w)} pictures, {time.time() - t0:.0f} s", flush=True)
    return {i: seen[i] for i in w.index}


def write(path, what):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(what, f, indent=1)


def answer(kept):
    """An answer of `look` as the search gives it"""
    import torch

    return {**{k: torch.tensor(kept[k], dtype=torch.float64) for k in ("camera", "zero")}, "used": torch.ones(kept["used"])}


def asks(one):
    """(11,) bool: does the model have to be asked, by each of our answers for a picture?"""
    return (np.array(one["better"]) > 0) & (min(r["used"] for r in one["arms"]) >= vr.RULE["sure_points"])


def says(evidence):
    mean = sum(evidence) / len(evidence)
    return "second" if mean > ASKED["lines"][1] else "first" if mean < ASKED["lines"][0] else "both"


def places(a, arms, known, by=None):
    """How many pixels of 640 the two answers lie beside the commanded arm, as the robot's own camera sees it; nan if that one does not.
    by: what has worked out the joints from which they were found (`measured`)"""
    import torch

    q, usual = measured(a, by)[:16], measured(a)[:16]
    return [vr.off(q, *(torch.tensor(r[k], dtype=torch.float64) for k in ("camera", "zero")), known, usual)[0] for r in arms]


def finds(asked, rule=RULE):
    """The first condition. asked: moves, first and second (`places`) of the windows in which the model was asked"""
    a, b = asked["first"] < rule["near"], asked["second"] < rule["near"]  # nan is not near
    count = lambda moves, on: int(((asked["moves"] == moves) & on).sum())
    table = {m: {"the first": count(m, a & ~b), "the second": count(m, b & ~a), "neither or both": count(m, a == b)} for m in ("first", "both", "second")}
    right, wrong = table["second"]["the second"], table["second"]["the first"]
    return {"moves_and_right": table, "PASS": right >= max(rule["right"], rule["times"] * wrong)}


def better(gain, episode, split=()):
    """The second condition. gain: {idm: T with the rule minus T without it} of the windows whose videos the rule changes; episode: of these
    windows, with the robot. split: windows in which an improvement counts as none"""
    from scipy.stats import t as student

    each = pd.DataFrame(gain)
    counted = lambda x: x.mask(x.index.isin(split) & (x < 0).to_numpy(), 0.0)
    d, means = counted(each.mean(axis=1)), {m: float(counted(each[m]).mean()) for m in each}
    total = (d - d.mean()).groupby(episode.reindex(d.index)).sum()  # windows of one episode are alike
    n, mean = len(total), float(d.mean())
    if n < 2:
        return {"windows": len(d), "episodes": n, "mean": mean, "PASS": False}
    se = float(np.sqrt(n / (n - 1) * (total**2).sum()) / len(d))
    upper = mean + float(student.ppf(RULE["sure"], n - 1)) * se
    return {"windows": len(d), "episodes": n, "mean": mean, "se": se, "upper": upper, **means, "PASS": upper < 0 and all(m < 0 for m in means.values())}


def judge(asked, gain, episode, split):
    """All that is registered: the third condition is that the first two hold here, the second one also without the improvements in split windows"""
    out = {"arm": finds(asked), "T": better(gain, episode), "T_without_split": better(gain, episode, split)}
    return {**out, "accepted": all(x["PASS"] for x in out.values())}


def check_inputs(made, w, seen, found, listed=None):
    """-> problems: the windows are the registered ones, their pictures and commands those that we have read, and the videos were made from them.
    listed: (the list of windows, its sha256)"""
    from PIL import Image

    path, sha256 = listed or (WINDOWS, LISTED)
    with open(path, "rb") as f:
        bad = [] if hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest() == sha256 else ["the list of windows is not the registered one"]
    have = pd.read_csv(os.path.join(made, "clips", "windows.csv")).set_index("sample_id")
    if not have.equals(w[have.columns].rename_axis("sample_id")) or sorted(found) != list(w.index):
        bad.append("the windows are not those of the registered list")
    other = [i for i in w.index if digest(np.asarray(Image.open(os.path.join(made, "clips", "images", i + ".png")).convert("RGB"))) != seen[i]["picture"]
             or digest(np.load(os.path.join(made, "clips", "actions", i + ".npy"))) != seen[i]["actions"]]
    bad += [f"{len(other)} windows have another picture or other commands than the training data, e.g. {other[:3]}"] if other else []
    changed = [i for i in w.index if found[i].get("moves", "first") != "first"]
    for part in ("images", "actions", "gt_videos"):
        a, b = (os.path.join(made, f, part) for f in ("changed", "clips"))
        files = sorted(os.listdir(a))
        if [os.path.splitext(f)[0] for f in files] != changed or filecmp.cmpfiles(a, b, files, shallow=False)[0] != files:
            bad.append(f"{a} does not hold the files of the windows in which not only the first arm moves")
    for way in ("on", "off") if changed else ():
        if vs.read_json(made, way, "known.json") != {i: found[i] if way == "on" else {**found[i], "moves": "first"} for i in changed}:
            bad.append(f"the videos `{way}` were not made with the cameras that were found")
    return bad


def check_found(found):
    """-> problems: the model was asked exactly where the judge prefers the second arm and enough points agree with both, and what moves follows from
    the evidence"""
    asked = {i: bool(c["second"]) for i, c in found.items()}
    use = lambda c: c["scores"][1] >= c["scores"][0] and min(c["used"], c["second"]["used"]) >= vr.RULE["sure_points"]
    wrong = [i for i, c in found.items() if asked[i] != ("moves" in c) or asked[i] and not use(c)]
    bad = [f"the model was asked in {len(wrong)} windows against the rule, or not asked, e.g. {wrong[:3]}"] if wrong else []
    wrong = [i for i, c in found.items() if "moves" in c and (len(c["evidence"]) != ASKED["seeds"] or says(c["evidence"]) != c["moves"])]
    return bad + ([f"another arm moves in {len(wrong)} windows than the evidence says, e.g. {wrong[:3]}"] if wrong else [])


def compared(w, seen, found, actions):
    """What our own search says of the windows: (split, those in which rounding decides, those with another answer). Where it says something else than
    the generator we look again with a network that rounds as the GPU does; that explains a window, but does not make it less split.
    actions: {window: (16, 6)}"""
    said, looker = {}, None

    def look_at(i, q, rounds):
        nonlocal looker
        if not rounds:
            return (*map(answer, seen[i]["arms"]), seen[i]["better"])
        looker = looker or vr.careful(vr.the_finder(), vr.JUDGE)
        return vr.rounded_answers(looker, recorded(w.loc[i])[0], q[0])

    for i in w.index:
        q = measured(actions[i])[:1]
        said[i] = vr.agreement(lambda rounds: look_at(i, q, rounds), q, found[i])
    split = [i for i in w.index if found[i]["second"] and not asks(seen[i]).all()]
    return split, *([i for i in w.index if said[i] == word] for word in ("rounding", "other"))


def rule():
    """What gen_stats.json says of videos that were made with the rule"""
    return {"judge": vr.JUDGE, "judge_sha256": vr.sha256(vr.JUDGE), "asked": ASKED}


def named(found):
    """And which clips it has to name, by their cameras"""
    return {"second": sorted(i for i, c in found.items() if c["second"]), "moves": {m: sorted(i for i, c in found.items() if c.get("moves") == m) for m in ("first", "second", "both")}}


def may_ask(model, want):
    """-> problems, unless the rule was accepted here, with the judge that is there now, for this model and with these settings"""
    r = vs.read_json(REPORT) if os.path.exists(REPORT) else {}
    if r.get("state") != "done" or "settings" not in r or not r["verdict"]["accepted"]:
        return ["the model may say which arm moves, but our own check of that has not accepted it"]
    bad = [f"the check of which arm moves has problems of its own: {r['problems']}"] if r["problems"] else []
    if r["judge_sha256"] != vr.sha256(vr.JUDGE) or not vs.same_file(model, MODEL):
        bad.append(f"which arm moves was checked with another judge, or for another model than {model}")
    other = {k: want.get(k) for k in {**r["settings"], **vs.pushed("", 0)} if want.get(k) != r["settings"].get(k)}
    return bad + ([f"which arm moves was checked with {r['settings']}, but the candidate has {other}"] if other else [])


def check_asked(folder, root, notes=None, made="raw"):
    """-> problems of a candidate's videos that were made with the rule: does it say of every clip what its cameras and the evidence say, and are they
    asked about where our own search would ask? That one sees the clips with two arms and every 8th of the others (verify_rough.two_arms), and
    writes into notes what it has found. Which arm moves in the eval clips is neither shown nor counted (STATUS 56); since nobody can look for the
    reason there, more of them may differ."""
    found, g, hide = vs.read_json(folder, made, "cameras.json"), vs.read_json(folder, made, "gen_stats.json"), vs.same_file(root, vs.EVAL)
    with contextlib.redirect_stdout(io.StringIO()) if hide else contextlib.nullcontext():
        bad = check_found(found) + vr.two_arms(folder, root, vr.JUDGE, made, notes=None if hide else notes, may_differ=0.25 if hide else 0.1)[0]
    bad += [f"{k} is {g.get(k)}, expected {v}" for k, v in named(found).items() if g.get(k) != v]
    return [f"{folder}: " + ("the rule for two arms was not used as registered" if hide else "; ".join(bad))] if bad else []


def flags_of(line):
    """{option: its values, as they are written} of a command line"""
    out = {}
    for x in shlex.split(line, posix=False):
        if x.startswith("--"):
            out[x] = values = []
        else:
            values.append(x)
    return out


def check_made(made, found, lead):
    """-> (problems of how the arms were looked for and the videos made, what had to be chosen before). lead: check.json"""
    trained = vs.trained_with(MODEL)
    bad = vs.check_settings(made, MODEL, {**SETTINGS, **rule(), **named(found), "guidance": 0}, os.path.join(made, "clips"), trained, "asked")
    chosen, given = vs.read_json(SWEEP, "choice.json")["guidance"], flags_of(lead["flags"])
    if lead["guidance"] != chosen:
        bad.append(f"the videos were made with guidance {lead['guidance']}, chosen was {chosen}")
    steer = vs.pushed(given.pop("--reader")[0], given.pop("--reader-weight")[0]) if "--reader" in given else {}
    if given or steer and steer not in STEERED:
        bad.append(f"the videos were made with the flags '{lead['flags']}', which nobody has registered")
    settings = {**steer, "guidance": chosen, "size": SETTINGS["size"]}
    for way in ("on", "off"):
        folder = os.path.join(made, way)
        bad += vs.check_settings(folder, MODEL, {**SETTINGS, **settings}, os.path.join(made, "changed"), trained)
        if vs.read_json(folder, "raw", "cameras.json") != vs.read_json(folder, "known.json"):  # the number of held places is found again
            bad.append(f"{folder}: the cameras or the held places are not those that were found")
    if not vr.same_bytes(os.path.join(os.path.dirname(MODEL), "finder.pt"), vr.the_finder()):
        bad.append("the arms were not looked for with the accepted network")
    return bad, settings


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--made", default=MADE)
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "3")  # the GPU job may need the other cores
    report = {"made": args.made, "state": "looking at the first pictures", "judge_sha256": vr.sha256(vr.JUDGE), "rule": RULE, "problems": []}
    bad, w, known = report["problems"], windows(), vr.fits()

    def save(state):
        report["state"] = state
        write(REPORT, report)
        print(state, "| problems:", bad, flush=True)

    bad += vr.check_finder(vr.the_finder()) + vr.check_judge(vr.JUDGE)
    save("looking at the first pictures")
    seen = look(w)
    ours = {i: asks(one) for i, one in seen.items()}
    save("waiting for the videos")
    vs.give_back()
    vs.wait(lambda: os.path.exists(os.path.join(args.made, "check.json")))
    time.sleep(5)
    lead, found = vs.read_json(args.made, "check.json"), vs.read_json(args.made, "asked", "cameras.json")
    more, report["settings"] = check_made(args.made, found, lead)
    bad += check_inputs(args.made, w, seen, found) + check_found(found) + more
    actions = {i: np.load(os.path.join(args.made, "clips", "actions", i + ".npy")) for i in w.index}
    split, rounding, other = compared(w, seen, found, actions)
    report["ours"] = {"asked": sum(bool(x[0]) for x in ours.values()), "split": split, "rounding_decides": rounding, "another_answer": other}
    if len(other) > max(1, 0.1 * len(w)):
        bad.append(f"{len(other)} of {len(w)} pictures have another answer here, e.g. {other[:3]}")
    rows = {i: {"robot": w.robot[i], "episode": int(w.episode_index[i]), "moves": c["moves"], "evidence": round(float(np.mean(c["evidence"])), 1), "held": c.get("held", 0),
                **dict(zip(ARMS, places(actions[i], (c, c["second"]), known[w.robot[i]]))), "split": i in split} for i, c in found.items() if "moves" in c}
    asked = pd.DataFrame.from_dict(rows, orient="index")
    save("files checked, scoring the videos")
    changed = sorted(asked.index[asked.moves != "first"])
    scores = vs.score("which", os.path.join(args.made, "changed"), {way: os.path.join(args.made, way, "anchor_t20", "videos") for way in ("on", "off")})
    gain = {m: scores["on", m]["T"] - scores["off", m]["T"] for m in vs.IDMS}
    report["verdict"] = judge(asked, gain, asked.robot + " " + asked.episode.astype(str), split)
    steering = os.path.join(vs.SCORES, "c3_gates_r1n_steer.json")  # by verify_steer.py; the model thread has decided by its own numbers
    report["for_information"] = {"arm, without split windows": finds(asked[~asked.split]),
                                 "reader_weight that our own steering test has chosen": vs.read_json(steering)["weight"] if os.path.exists(steering) else "not there",
                                 "half of the noise samples says something else": sorted(i for i in asked.index if says(found[i]["evidence"][:4]) != says(found[i]["evidence"][4:])),
                                 "T_by_robot": {r: [round(float(x.mean()), 4), len(x)] for r, x in pd.DataFrame(gain).mean(axis=1).groupby(asked.robot[changed])}}
    asked.join(pd.DataFrame(gain).rename(columns="{} on - off".format)).to_csv(os.path.join(vs.SCORES, "which_windows.csv"))
    mine, counts = report["verdict"], lead["moves, and which one was right"]
    if mine["arm"]["moves_and_right"] != counts:
        bad.append(f"the first condition: ours {mine['arm']['moves_and_right']}, the lead's {counts}")
    bad += vr.differs("the second condition", {k: v for k, v in mine["T"].items() if k != "PASS"}, lead.get("on - off, T", {}))
    bad += vr.differs("the verdict", {"finds the arm": mine["arm"]["PASS"], "better": mine["T"]["PASS"]}, lead)
    save("done")
    print(json.dumps(report, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
