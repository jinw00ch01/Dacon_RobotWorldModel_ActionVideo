"""Independent check of rough videos, the arm of the first picture moved by its geometry (docs/STATUS.md 48). The rules are written
here from the text, not from wmgen.arm.stage; the scores are our own (tools/verify/score_arms.py).

  python tools/verify/verify_rough.py look       the 64 windows that decide whether the video model gets rough videos
  python tools/verify/verify_rough.py look2      the same with cameras that cannot stand below the desk; it decides nothing, but
  python tools/verify/verify_rough.py repaint    from its cameras two video models draw the windows again, from three noise levels
  python tools/verify/verify_rough.py finder     is the second training of the network that finds the arm taken? The gate needs the answer
  python tools/verify/verify_rough.py draw       a small network draws the arm of the rough videos: is one of its four ways worth a gate, and
                                                 does the video model get its videos instead of the rough ones?
  python tools/verify/verify_rough.py both       may both arms move where nobody knows which one is commanded?
  python -m wm_ops job start --kind cpu --timeout 216000 --name verify-r0 -- <py> tools/verify/verify_rough.py gate [--judge j1] [--drawer p1] [--level 0.75 --painter n1]
      Waits for the gate of the candidate and, if it passed, for its CSV. The eval videos are never scored. A candidate that a network has
      drawn, or in which another network has let two arms move, also needs --gate and --submission, is compared with the candidate before
      it, and has a report of its own.

Each also measures what the registered numbers leave out: standard errors and 95% ranges when whole robots or uploaders are drawn,
because windows of one scene share the error of its camera, and how far the cameras found in one picture are from those fitted to
the robots' whole videos, next to the errors that the training of the video model simulates (wmgen.arm.cameras.disturbed).
Writes C:/Dacon/WM_Shared/verify_scores/rough_<what>.json (rough_gate_p1_n1_0.9.json for a gate with --drawer p1 --painter n1 --level 0.9);
exits non-zero on any problem.
"""
import argparse, filecmp, glob, hashlib, json, os, re, sys, time

import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from tools.verify import verify_stage as vs
from tools.verify.verify_stage import arms_of, better_anchor

ARM = os.path.join(vs.SH, "arm")
FINDER, SECOND, LOOK, AGAIN = os.path.join(ARM, "finder", "finder.pt"), os.path.join(ARM, "finder2", "finder.pt"), os.path.join(ARM, "look"), os.path.join(ARM, "look2")
GATE, SUBMISSION = os.path.join(vs.SH, "arm_gates", "r0"), os.path.join(vs.SH, "submissions", "arm_r0")
KEPT = os.path.join(vs.FULL, "pred", "v2long_s16000_g3_anchor_t20", "videos")  # submission 5's videos of the 192 windows,
ROUTED = os.path.join(vs.SH, "holdout_v1_route5", "pred", "auto_anchor_t20", "videos")  # and of the five that it makes in another way
SAME64 = os.path.join(vs.SUB64, "pred", "16k_g3_anchor_t20", "videos")
FALLBACK = {vs.FULL: os.path.join(ARM, "reference", "videos"), vs.SUB64: SAME64, vs.NEW64: SAME64,  # videos of clips without a camera
            vs.D1: os.path.join(vs.SH, "d1_shift", "pred", "16k_keep_anchor_t20", "videos"),
            vs.EVAL: os.path.join(vs.SH, "submissions", "sub5_newer", "anchor_t20", "videos")}
LEARNED = {FINDER: {"steps": "8000", "batch": "32", "lr": "0.0002", "seed": "0"},  # the finder's registered trainings
           SECOND: {"steps": "4000", "batch": "32", "lr": "0.0001", "seed": "0", "cut": "0.5"}}
TWO_ARMS = ("frk2/so100large", "bensprenger/right_arm_p_brick_in_box_with_y_noise_v0")  # a second arm on the desk misled the first
NAME, DRAWS = "rough", 20000  # of our files in verify_scores; random draws for the 95% ranges
RUINED = 0.1  # by which T of a window has to change to be counted as ruined, or as saved (STATUS 61)
CODING = 1.0  # by which a network's video may differ from what it draws here, the mean of 0..255: coding (0.3) and half precision (0.6 to 0.9)
RULE = {"gain": 0.015, "followed": 0.9, "sure_points": 5, "levels": (0.9, 0.75, 0.6), "better": 0.005, "like": 1.5,
        "sure": 2.5, "unseen_robots": 0.7,  # of a network that draws: standard errors against the candidate before it; see judge_input
        "others": 0.003}  # of two arms that move: see judge_both
PAINTERS = {  # who draws rough videos again: the model, its options, and what its own gen_stats.json has to say at noise level s
    "sub5": (os.path.join(vs.SH, "cosmos_ac", "runs", "v2_long", "adapter_016000.pt"),  # as sub5_newer was made
             ["--guidance", "3", "--steps", "30", "--seed", "0", "--abs-mode", "auto", "--convert-newer"], "repaint",
             lambda s: {**vs.SETTINGS, "adapter_step": 16000, "convert_newer": True, "null": "zero", "auto_guidance": 0.0, "navg": 1, "best_of": 1,
                        "jump": s, "first_guidance": None}),
    "n1": (os.path.join(vs.SH, "c3", "runs", "n1w", "adapter_0016000.pt"),
           ["--guidance", "0", "--steps", "30", "--seed", "0", "--abs-mode", "auto"], "rough",
           lambda s: {"steps": 30, "guidance": 0.0, "seed": 0, "size": [256, 320], "shift": 5.0, "adapter_clips": 16000, "rough_level": s, "rough_hold": 0.0})}
WAYS = [f"{painter} {s}" for painter in PAINTERS for s in RULE["levels"]]
FURTHER = "n1 0.9"  # a second candidate next to the rough videos as they are, which `repaint` did not choose (STATUS 48 (어))
R0N, FIRST = os.path.join(vs.SH, "arm_gates", "r0_n1"), "gate_" + FURTHER.replace(" ", "_")  # its gate, and the name of our report on it
R0N_SETS = {**{root: os.path.join(R0N, part) for root, part in ((vs.FULL, "full"), (vs.NEW64, "newer"), (vs.D1, "shift"), (vs.SUB64, "rel"))},
            vs.EVAL: os.path.join(vs.SH, "submissions", "arm_r0_n1")}  # where its videos of the clips of a folder are
RIVALS = {"R0n": (R0N, f"{NAME}_{FIRST}"), **{n: (os.path.join(vs.SH, "c3_gates", n.lower()), f"c3_gates_{n.lower()}") for n in ("R1", "R1n", "R1s", "R1a", "S1", "R1F")}}
# their gates, and our names of the scores; not all of them come to their gate
JUDGE = os.path.join(ARM, "match", "judge.pt")  # says which of two arms is bent like the readings (STATUS 48 (퍼)), and its registered training
JUDGED = {"steps": "6000", "batch": "40", "lr": "0.0003", "cut": "0.7", "most": "300", "seed": "0"}
JUDGES = {"j1": JUDGE}
BOTH = os.path.join(ARM, "match", "both")  # where it was tried to move both arms if it prefers the second (STATUS 48 (노)), on these windows,
TRIED = os.path.join(vs.REPO, "configs", "splits", "holdout_v1_arm_windows.csv")  # and those about which something was known before
KNOWN = (3, 14, 19, 63, 85, 86, 87, 88, 100, 126, 143, 155, 162, 183, 184, 203, 204, 205, 206, 207, 208, 223, 229)
DRAWERS = {"p1": os.path.join(ARM, "paint1", "paint.pt")}  # networks that draw the arm of the rough videos (STATUS 48 (커)),
DRAWN = {"p1": {"first": 0, "clips": 48000, "batch": 3, "frames": 6, "lr": 3e-4, "warmup": 200, "ema": 0.999, "seed": 0, "size": [256, 320],  # and
                "widths": [32, 64, 128, 256, 384], "features": 0.1, "share": 0.002, "reach": 4, "recolour": 0.5,  # their registered
                "errors": {"turned": 2.0, "moved": 15.0, "spread": 0.7, "scaled": 0.03, "zero": 1.0}}}  # trainings, on the first clips of
PLAN = os.path.join(vs.SH, "c3", "runs", "r1", "plan.npz")  # this order
FOUND = {**dict.fromkeys((vs.FULL, vs.SUB64, vs.NEW64), os.path.join(vs.REPO, "configs", "arm_val_cameras.json")),  # what the finder saw in the same
         vs.EVAL: os.path.join(SUBMISSION, "raw", "cameras.json")}  # pictures before


def parts(way):
    """'p1 n1 0.9' -> ('p1', 'n1', 0.9): who draws the arm of the rough videos, and who draws the videos again from which noise level.
    None are the rough videos as they are. For who says when two arms move see `judge_in`."""
    words = [w for w in (way or "").split() if w not in JUDGES]
    drawer = words.pop(0) if words and words[0] in DRAWERS else None
    painter, level = words or (None, 0)
    return drawer, painter, float(level)


def judge_in(way):
    """'j1 n1 0.9' -> 'j1': the network that says when two arms move"""
    return next((w for w in (way or "").split() if w in JUDGES), None)


def fits():
    return vs.read_json(vs.REPO, "configs", "arm_fits.json")


def windows():
    """sample_id -> robot, uploader and episode of the 192 windows; the 64 of SUB64 are among them."""
    w = pd.read_csv(os.path.join(vs.FULL, "windows.csv")).set_index("sample_id")
    return w.assign(robot=w.user + "/" + w.dataset, episode=w.parquet)[["robot", "user", "episode"]]


def clips(root):
    return sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(root, "images")) if f.endswith(".png"))


def spread(x, who):
    """Mean of x over windows, its standard error if windows or whole robots or uploaders (or episodes, if `who` has them) were drawn, and the
    95% ranges."""
    rng, v, out = np.random.default_rng(2026), x.to_numpy(float), {"mean": float(x.mean())}
    for name, by in (("windows", None), *([("episodes", "episode")] if "episode" in who else []), ("robots", "robot"), ("uploaders", "user")):
        groups = [v[i : i + 1] for i in range(len(v))] if by is None else [v[(who[by].reindex(x.index) == g).to_numpy()] for g in sorted(set(who[by].reindex(x.index)))]
        total, size, k = np.array([g.sum() for g in groups]), np.array([len(g) for g in groups]), len(groups)
        se = np.sqrt(k / max(k - 1, 1) * ((total - size * v.mean()) ** 2).sum()) / len(v)
        drawn = rng.integers(0, k, (DRAWS, k))
        out[name] = {"se": float(se), "range": np.percentile(total[drawn].sum(1) / size[drawn].sum(1), [2.5, 97.5]).tolist()}
    return out


def readings(*names):
    """{clip: what idm_v2 has read in its video, (16, 6) in z units} from files of score_arms.py; the last file with a clip counts."""
    out = {}
    for n in names:
        with np.load(os.path.join(vs.SCORES, n + "_idm_v2_cpu.pred.npz")) as z:
            out.update({i: z[i] for i in z.files})
    return out


def commanded(ids):
    """The commanded motion since the first frame, (windows, 16, 6) in z units."""
    std = np.array(vs.read_json(vs.REPO, "open", "data", "train", "so100_action_statistics.json")["std"])
    a = np.stack([np.load(os.path.join(vs.FULL, "actions", i + ".npy"))[:16] for i in ids]) / std
    return a - a[:, :1]


def motion(read, ids, told=None):
    """The mean size of the motion since the first frame, which share of the commanded motion it holds, and the size of the rest (rms),
    which nobody has commanded. told: the commanded motion, if these are not windows of FULL"""
    x, told = np.stack([read[i] - read[i][:1] for i in ids]), commanded(ids) if told is None else told
    share = float((x * told).sum() / (told**2).sum())
    return {"movement": float(np.abs(x).mean()), "share": share, "rest": float(np.sqrt(((x - share * told) ** 2).mean()))}


def compare(found, base, read, usual, ids, who, told=None):
    """found, base: {idm: table}; read, usual: their readings. T is the mean over both IDMs, as registered. ruined: windows whose T is higher by
    more than RUINED, less those in which it is lower by as much. told: see `motion`"""
    d = {m: found[m].loc[ids] - base[m].loc[ids] for m in vs.IDMS}
    values = {"T": sum(x["T"] for x in d.values()) / len(d), "visual": d["idm_v2"]["visual"],
              **{f"action_{m}": x["action"] for m, x in d.items()}}
    ours, theirs = motion(read, ids, told), motion(usual, ids, told)
    out = {"n": len(ids), **{k: spread(x, who) for k, x in values.items()}, "movement": ours["movement"] / theirs["movement"],
           "ruined": int((values["T"] > RUINED).sum()) - int((values["T"] < -RUINED).sum()),
           "followed": ours["share"] / theirs["share"], "motion": [ours, theirs]}
    robot = values["T"].groupby(who.robot.reindex(ids))
    out["T_by_robot"] = {k: [round(float(v), 4), int(robot.size()[k])] for k, v in robot.mean().sort_values().items()}
    return out


def surely_lower(x, unit="windows", by=2):
    """Lower by more than so many standard errors"""
    return x["mean"] + by * x[unit]["se"] < 0


def judge_look(d):
    follows = d["T"]["mean"] <= -RULE["gain"] and surely_lower(d["action_idm_v2"])
    return {"as_input": follows, "as_candidate": follows and surely_lower(d["T"])}


def judge_unseen(d):
    """The condition on the 128 windows that `look` has not shown."""
    everywhere = surely_lower(d["T"]) and all(d["T"][by]["range"][1] < 0 for by in ("windows", "uploaders"))
    return d["n"] == 128 and d["T"]["mean"] <= -RULE["gain"] and everywhere and d["visual"]["mean"] <= 0 and d["followed"] >= RULE["followed"]


def judge_both(gain, w):
    """docs/STATUS.md 48 (노). gain: {idm: T with both arms minus T with the first alone} of the windows in which two arms move; in the others
    the videos are the same. w: robot and episode of all windows, by sample_id."""
    from scipy.stats import t as student

    each = pd.DataFrame(gain).reindex(w.index).fillna(0.0)
    d, beside, known = each.mean(axis=1), w.robot.str.startswith("bensprenger/"), w.index.isin([f"arm_{i:06d}" for i in KNOWN])

    def over(on):
        total = (d[on] - d[on].mean()).groupby([w.robot[on], w.episode[on]]).sum()  # windows of one episode are alike
        n, mean = len(total), float(d[on].mean())
        se = float(np.sqrt(n / (n - 1) * (total**2).sum()) / on.sum())
        return {"windows": int(on.sum()), "episodes": n, "mean": mean, "se": se, "upper": mean + float(student.ppf(0.95, n - 1)) * se,
                **{m: float(x[on].mean()) for m, x in each.items()}}

    moved = pd.Series(w.index.isin(next(iter(gain.values())).index), w.index)
    out = {"two_arms_move_in": int(moved.sum()), "beside_another_arm": over(beside), "others": over(~beside),
           "without_what_was_known": {"beside_another_arm": over(beside & ~known), "others": over(~beside & ~known)},
           "by_robot": {k: {"mean": round(float(x.mean()), 5), "two_arms_move_in": int(moved[x.index].sum()), "windows": len(x)} for k, x in d.groupby(w.robot)}}
    ok = [out["beside_another_arm"]["upper"] < 0, out["others"]["mean"] <= RULE["others"]]
    return {**out, "conditions": ok, "accepted": all(ok)}


def may_move_both():
    """-> problems, unless this was accepted, as measured here, with the network that is there now. Only for a candidate that consists of
    rough videos: models that take them as an input do not use it (docs/VERIFY_C3_GATE.md 9)."""
    path = os.path.join(vs.SCORES, f"{NAME}_both.json")
    r = vs.read_json(path) if os.path.exists(path) else {"state": "not there"}
    right = r["state"] == "done" and r["verdict"]["accepted"] and r["sha256"] == sha256(JUDGE)
    return [] if right else ["two arms may move, but what was measured says no"]


def judge_ways(better, against):
    """better: {way to draw again: T against the rough videos as they are}. against: the best of them minus submission 5's videos."""
    best = min(better, key=better.get)
    worth = better[best] < -RULE["better"] and against["followed"] >= RULE["followed"]
    return {"best": best, "chosen": best if worth else None, "as_candidate": worth and against["T"]["mean"] <= -RULE["gain"] and surely_lower(against["T"])}


def may_run(way, first, again, plain=None):
    """-> problems: the gate is run once, on what the 64 windows have chosen. way: None for the rough videos as they are. first, again:
    results of `look` and `repaint`, or None. FURTHER has a gate too, but only if the rough videos as they are have passed G1 and G2 of
    theirs; plain: its verdict, or None"""
    if way == FURTHER and plain:
        return [f"the gate is run for {way}, but the rough videos as they are have not passed {g}" for g in ("G1", "G2") if not plain[g]["pass"]]
    if again is None and first["as_input"]:
        return ["the gate is run before the rough videos were drawn again"]
    chosen = again["chosen"] if again else None
    bad = [] if chosen == way else [f"the gate is run for {way}, `repaint` has chosen {chosen}"]
    if not (again if chosen else first)["as_candidate"]:
        bad.append("the gate is run though the 64 windows did not allow it")
    return bad


def judge_two(d):
    """d: the videos drawn again against the rough ones as they are, on the 128 windows. If both candidates pass, the rough ones go to the board
    only if their T is lower by more than two standard errors."""
    return "drawn again" if d["T"]["mean"] <= 2 * d["T"]["windows"]["se"] else "as they are"


def judge_drawn(ours):
    """ours: {way: videos of a network that draws the arm, against those of the candidate before it, on the 64 windows}"""
    best = min(ours, key=lambda way: ours[way]["T"]["mean"])
    worth = ours[best]["T"]["mean"] < -RULE["better"] and ours[best]["followed"] >= RULE["followed"]
    return {"best": best, "chosen": best if worth else None}


def judge_input(d, log):
    """docs/STATUS.md 48 (커): does the video model R1 get the drawn videos instead of the rough ones? d: the drawn ones as they are against the
    rough ones on the 64 windows. log: rows of the network's training, whose last check says by how much it lessens the error of the
    features, for robots that it has never seen (holdout) and for others (known)."""
    last = [row["check"] for row in log if "check" in row][-1]
    less = {group: 1 - x["drawn features"] / x["rough features"] for group, x in last.items()}
    better = d["T"]["mean"] < -RULE["gain"] and surely_lower(d["T"]) and d["followed"] >= 1
    alike = less["holdout"] >= RULE["unseen_robots"] * less["known"]
    return {"better": better, "less_error": less, "also_for_unseen_robots": alike, "R1_gets_them": better and alike}


def may_run_drawn(way, drawn):
    """-> problems: the gate is run on what `draw` has chosen from the 64 windows. drawn: its result, or None"""
    if drawn is None:
        return ["the gate is run before the 64 windows were drawn"]
    chosen = drawn["chosen"] and " ".join([parts(way)[0], *drawn["chosen"].replace("alone", "").split()])
    return [] if chosen == way else [f"the gate is run for {way}, `draw` has chosen {chosen}"]


def commands(root, clip, way="?"):
    """The clip's commands in the way of counting that the geometry needs (docs/STATUS.md 29, 31 and 40), and the way they are written in.
    way: take them for this one (newer, turned or None)."""
    from wmgen.mirrored import looks_mirrored, turn_round

    a = np.load(os.path.join(root, "actions", clip + ".npy"))  # changed in the file's own precision, as the generator does: the last
    if way == "?":  # digit of a joint can decide which pixels GrabCut takes for the arm (12% of them in an eval clip)
        way = "newer" if vs.written_newer(root, clip) else "turned" if looks_mirrored(a, vs.MIRRORED_AT) else None
    if way == "newer":
        a[:, 1], a[:, 2], a[:, 4] = 90 - a[:, 1], a[:, 2] + 90, -a[:, 4]
    return (turn_round(a) if way == "turned" else a).astype(float), way


def height(camera):
    """Meters of a camera (7,) above the robot's foot"""
    from scipy.spatial.transform import Rotation

    return -float(Rotation.from_rotvec(camera[1:4]).inv().apply(camera[4:7])[2])


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def same_bytes(a, b):
    with open(a, "rb") as f, open(b, "rb") as g:
        return f.read() == g.read()


def check_painter(folder, root, way, lost):
    """-> problems of the videos that a model has drawn from rough ones: its own record, and that they are the ones that count. lost: clips
    that the model did not get."""
    drawer, painter, s = parts(way)
    model, _, source, want = PAINTERS[painter]
    made = os.path.join("raw", "repainted")
    trained, bad = vs.trained_with(model) if painter == "n1" else None, []
    if set(clips(root)) - set(lost):  # otherwise the model had nothing to draw, and keeps no record
        # in D1 the shifts confuse the rule for newer robots, and this set only has to be complete
        bad += vs.check_settings(folder, model, {**want(s), "abs_mode": "auto"}, None if root == vs.D1 else root, trained, made, lost)
        if not vs.same_file(str(vs.read_json(folder, made, "gen_stats.json").get(source)), os.path.join(folder, "raw", "better" if drawer else "rough")):
            bad.append(f"{folder}: the videos were not drawn from its {'better' if drawer else 'rough'} ones")
    if other := [i for i in clips(root) if not same_bytes(*(os.path.join(folder, "raw", *f, "videos", i + ".mp4") for f in ((), ("repainted",))))]:
        bad.append(f"{folder}: {len(other)} videos are not those that the model has drawn, e.g. {other[:3]}")
    return bad


def in_pieces(net, size=2):
    """The same network with its layers for single frames taking a few frames at a time, which needs less memory."""
    import torch

    def pieces(layer):
        at_once = layer.forward
        layer.forward = lambda x, *more: torch.cat([at_once(x[i : i + size], *(t[i : i + size] for t in more)) for i in range(0, len(x), size)])

    for layer in [net.start, net.end, *net.down, *net.up, *net.join, *(block for level in (*net.into, *net.out) for block in level)]:
        pieces(layer)
    return net


def check_drawn(folder, root, way, lost, every=8):
    """-> problems of the videos that a network has drawn from rough ones: every eighth is drawn again here."""
    from pathlib import Path

    import torch
    from PIL import Image
    from tools.verify.feature_scores import read_video
    from wmgen.arm import paint

    drawer, painter, _ = parts(way)
    net, cameras, wrong = in_pieces(paint.load(Path(DRAWERS[drawer]), "cpu")), vs.read_json(folder, "raw", "cameras.json"), []
    for i in [i for i in clips(root) if i not in lost][::every]:
        picture = np.asarray(Image.open(os.path.join(root, "images", i + ".png")).convert("RGB"))
        camera, zero = (torch.tensor(cameras[i][k], dtype=torch.float64) for k in ("camera", "zero"))
        ours = paint.draw(net, picture, torch.from_numpy(commands(root, i)[0]), camera, zero).astype(int)
        have, rough = (np.stack(read_video(os.path.join(folder, "raw", f, i + ".mp4"))).astype(int) for f in ("better" if painter else "videos", "rough"))
        apart, drawn = np.abs(have - ours).mean(), np.abs(have - rough).mean()
        wrong += [i] if apart > CODING + 0.1 * drawn else []
    return [f"{folder}: {len(wrong)} videos are not what the network draws, e.g. {wrong[:3]}"] if wrong else []


def check_set(folder, finder, root, way=None, draw=True, cameras_from=None, raw="raw"):
    """-> problems of one set of videos: what gen_stats.json says, the clips without a camera, and that the rough videos are what the
    recorded cameras and the clip's own commands give (drawn again here). way: see `parts`. cameras_from: the file with the cameras, if the
    finder was not to look again. raw: the folder in it with that file. Without a fallback every clip has a rough video."""
    import torch
    from PIL import Image
    from tools.verify.feature_scores import read_video
    from wmgen.arm import rough
    from wmgen.c3.pose import measured

    g, cameras = (vs.read_json(folder, raw, f) for f in ("gen_stats.json", "cameras.json"))
    (drawer, painter, level), judge, fallback = parts(way), judge_in(way), FALLBACK.get(root)
    ids, made = clips(root), os.path.join(folder, raw, "rough" if drawer or painter else "videos")
    if root == vs.D1:  # the shifts that this set puts on the commands confuse the rule for how they are written; its videos follow its answers
        told, ways = {i: w for w in ("newer", "turned") for i in g[w]}, {}
        read = {i: commands(root, i, told.get(i)) for i in ids}
        print(f"{folder}: {sum(commands(root, i)[1] != told.get(i) for i in ids)} of {len(ids)} clips are read in another way than they are written")
    else:
        read = {i: commands(root, i) for i in ids}
        ways = {w: [i for i in ids if read[i][1] == w] for w in ("newer", "turned")}
    lost = [i for i in ids if cameras[i]["used"] < RULE["sure_points"]]
    more, second = two_arms(folder, root, JUDGES[judge], raw) if judge else ([], None)
    before, kept = R0N_SETS[root] if judge and painter else None, []
    if before:  # the clips in which no other arm moves have the very videos of the candidate before
        kept = [i for i in ids if i not in lost and all(map(os.path.exists, two := [os.path.join(f, "raw", "rough", i + ".mp4") for f in (before, folder)])) and same_bytes(*two)]
    want = {"n": len(ids), **ways, "not_trusted": lost, "sure_points": RULE["sure_points"], "finished": lost if fallback else [],
            **({"flags": PAINTERS[painter][1]} if painter else {}), "repaint": level or None, "drawer_sha256": sha256(DRAWERS[drawer]) if drawer else None,
            "judge_sha256": sha256(JUDGES[judge]) if judge else None, "second": second, "kept": kept if before else None}
    files = {"adapter": finder, "fallback": fallback, "cameras": cameras_from, "drawer": DRAWERS.get(drawer), "model": PAINTERS[painter][0] if painter else None,
             "judge": JUDGES.get(judge), "like": os.path.join(before, "raw") if before else None}
    bad = more + [f"{folder}: {k} is {g.get(k)}, expected {v}" for k, v in want.items() if g.get(k) != v]
    bad += [f"{folder}: {k} is {g.get(k)}, expected {v}" for k, v in files.items() if not (vs.same_file(str(g.get(k)), v) if v and g.get(k) else v == g.get(k))]
    arms = {i: [c for c in (cameras[i], cameras[i].get("second")) if c] for i in ids}
    if folder != os.path.join(LOOK, "full") and (low := [i for i in ids if i not in lost and min(height(c["camera"]) for c in arms[i]) < 0]):
        bad.append(f"{folder}: {len(low)} cameras look through the desk from below, e.g. {low[:3]}")  # as some in `look`, before STATUS 48 (파)
    bad += check_painter(folder, root, way, lost + kept) if painter else []
    for videos in filter(os.path.isdir, arms_of(folder).values()):
        if other := [i for i in kept if not same_bytes(*(os.path.join(f, os.path.relpath(videos, folder), i + ".mp4") for f in (before, folder)))]:
            bad.append(f"{videos}: {len(other)} clips have the rough video of before, but another one that counts, e.g. {other[:3]}")
        if other := [i for i in lost if not same_bytes(os.path.join(videos, i + ".mp4"), os.path.join(fallback, i + ".mp4"))]:  # it gets no second anchor
            bad.append(f"{videos}: {len(other)} clips without a camera do not have the fallback's video, e.g. {other[:3]}")
    bad += check_drawn(folder, root, way, lost) if drawer and draw else []
    wrong = []
    for i in [i for i in ids if i not in lost or not fallback] if draw else []:
        picture, q, drawn = np.asarray(Image.open(os.path.join(root, "images", i + ".png")).convert("RGB")), measured(torch.from_numpy(read[i][0]))[:16], []
        for camera, zero in ((torch.tensor(c[k], dtype=torch.float64) for k in ("camera", "zero")) for c in arms[i]):
            drawn.append(rough.rough_video(picture, q + zero, camera, picture.shape[:2], source=1))
        have = np.stack(read_video(os.path.join(made, i + ".mp4"))).astype(int)
        far = float((np.abs(have - together(*drawn).astype(int)).max(-1) > 24).mean())
        wrong += [i] if far > 2e-4 else []  # the coding of the file moves no pixel that far, two degrees of a joint move 0.1% to 5% of them
    if wrong:
        bad.append(f"{folder}: {len(wrong)} rough videos are not what their cameras and commands give, e.g. {wrong[:3]}")
    return bad


def careful(finder, judge):
    """The generator's Looker on the CPU. Its network takes the six views of a picture two at a time, for the memory."""
    import torch
    from wmgen.arm import look as looking

    looker = looking.Looker(finder, device="cpu", judge=judge)
    looker.rounds, net = False, looker.net

    def two_at_a_time(x, told):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=looker.rounds):
            return tuple(torch.cat(t).float() for t in zip(*(net(a, b) for a, b in zip(x.split(2), told.split(2)))))

    looker.net = two_at_a_time
    return looker


def two_answers(looker, picture, q, again=10):
    """What is found in a picture at once and without that arm, and by how much the judge prefers the second (1 + again,): of the answers as
    they are, and of the same with cameras moved by next to nothing. Where two parts of the arm meet, rounding decides which one the judge
    sees, and on some pictures its choice hangs on that (docs/VERIFY_C3_GATE.md 9)."""
    import torch
    from wmgen.arm import look as looking

    first = looker.answer(picture, q)
    second = looker.answer(looking.wiped(picture, q, first), q)
    noise = torch.Generator().manual_seed(0)
    near = lambda r: {**r, "camera": r["camera"] + NEAR * torch.randn(7, generator=noise, dtype=torch.float64)}
    pairs = [(first, second)] + [(near(first), near(second)) for _ in range(again)]
    return first, second, np.array([b - a for a, b in (looker.judge(picture, q, pair) for pair in pairs)])  # one by one, for the memory


def rounded_answers(looker, picture, q):
    """The same from a network that rounds its numbers as it does on the GPU. Where few points agree with an answer, that alone can lead the
    search for the second arm to another place (docs/VERIFY_C3_GATE.md 12)."""
    looker.rounds = True
    try:
        return two_answers(looker, picture, q, again=0)
    finally:
        looker.rounds = False


def agreement(look, q, c):
    """c, what the generator has kept of its answers for a picture, against ours: "same" if one of ours says the same of the second arm, and the
    cameras that it trusts lie within 5 pixels of ours; "rounding" if ours are not all the same, or only those of a network that rounds agree;
    else "other". look: rounds? -> two_answers; q: the clip's first readings, (1, 6)"""
    for rounds in (False, True):
        *found, better = look(rounds)
        use = (np.asarray(better) > 0) & (min(int(r["used"].sum()) for r in found) >= RULE["sure_points"])
        far = [off(q, r["camera"], r["zero"], k)[0] > 5 for r, k in zip(found, (c, c["second"])) if k and k["used"] >= RULE["sure_points"]]
        if bool(c["second"]) in use and not any(far):
            return "rounding" if rounds or len(set(use)) > 1 else "same"
    return "other"


NEAR = 2e-4  # moves the arm by about a tenth of a pixel of 640, as far as a run on the GPU sees it from where one on the CPU does
LOOKED = {}  # (rounded?, clip, its first readings) -> our answers: the sets of a gate show the same windows again


def two_arms(folder, root, judge, made="raw", every=8, notes=None, may_differ=0.1):
    """-> problems, the clips in which a second arm moves too (docs/STATUS.md 48 (노)): enough points agree with both answers, and the judge
    prefers the second. Looks again at these pictures, at those in which only the points can have prevented it, since nobody writes down how
    many agreed with an answer that is not used, and at every 8th of the others. A choice that hangs on rounding is not another answer (see
    `two_answers`, `rounded_answers`). A share of `may_differ` may have one, since we cannot round as the GPU of the generator does. notes: a
    dict for the counts and the names."""
    import torch
    from PIL import Image
    from wmgen.c3.pose import measured

    g, cameras = (vs.read_json(folder, made, f) for f in ("gen_stats.json", "cameras.json"))
    if any("scores" not in c for c in cameras.values()):
        return [f"{folder}: nobody was asked when two arms move"], []
    told, sure, network = {i: w for w in ("newer", "turned") for i in g.get(w, [])}, RULE["sure_points"], the_finder()
    more = {i: round(c["scores"][1] - c["scores"][0], 2) for i, c in sorted(cameras.items())}
    second = [i for i in more if cameras[i]["second"]]
    wrong = [i for i in second if more[i] < 0 or min(cameras[i]["used"], cameras[i]["second"]["used"]) < sure]
    bad = [f"{folder}: two arms move in {len(wrong)} clips against the rule, e.g. {wrong[:3]}"] if wrong else []
    points = [i for i in more if i not in second and more[i] > 0 and cameras[i]["used"] >= sure]
    mine, said, looker = second + points + [i for i in more if i not in second + points][::every], {}, None

    def look(i, q, rounds):
        nonlocal looker
        if (key := (rounds, i, *q[0].numpy().round(2))) not in LOOKED:
            looker = looker or careful(network, judge)  # not kept: the scores that come next need the memory
            picture = np.asarray(Image.open(os.path.join(root, "images", i + ".png")).convert("RGB"))
            LOOKED[key] = (rounded_answers if rounds else two_answers)(looker, picture, q[0])
        return LOOKED[key]

    for i in mine:
        q = measured(torch.from_numpy(commands(root, i, told.get(i))[0]))[:1]
        said[i] = agreement(lambda rounds: look(i, q, rounds), q, cameras[i])
    other, unsure = ([i for i in mine if said[i] == word] for word in ("other", "rounding"))
    print(f"{folder}: two arms move in {len(second)} of {len(more)} clips; looked again at {len(mine)} pictures, another answer in {other}, "
          f"the choice hangs on rounding in {len(unsure)}: {unsure}", flush=True)
    if notes is not None:
        notes.update(two_arms=len(second), looked_at=len(mine), another_answer=other, rounding_decides=unsure)
    return bad + ([f"{folder}: {len(other)} of {len(mine)} pictures have another answer here, e.g. {other[:3]}"] if len(other) > max(1, may_differ * len(mine)) else []), second


def together(first, *more):
    """Rough videos of one picture with their marks, in each of which another arm moves -> the video in which all do. An arm covers what is
    there, and the place that it has left shows the other arm if that one is there."""
    from wmgen.arm.rough import FILLED, MOVED, PAINTED

    video, marks = (x.numpy().copy() for x in first)
    for v, m in ((v.numpy(), m.numpy()) for v, m in more):
        here, there = (np.isin(x, (MOVED, PAINTED)) for x in (m, marks))
        use = here | (m == FILLED) & ~there
        video[use], marks[use] = v[use], m[use]
    return video


def check_finder(path):
    """-> problems: the network must have the registered training, on the robots of the training split alone."""
    import torch

    s, table, learned = torch.load(path, map_location="cpu", weights_only=False), fits(), LEARNED[path]
    bad = [f"the finder was trained with {k} {s['args'].get(k)}, registered {v}" for k, v in learned.items() if s["args"].get(k) != v]
    if path == SECOND:
        bad += check_finder(FINDER)
        if not vs.same_file(str(s["args"].get("start")), FINDER):
            bad.append(f"the second training of the finder began from {s['args'].get('start')}")
    holdout = set(windows().robot)
    want = sorted(k for k, v in table.items() if v["episodes"] and k not in holdout)
    if s["datasets"] != want:
        bad.append(f"the finder has seen {len(s['datasets'])} robots, registered {len(want)}; of the holdout: {sorted(holdout & set(s['datasets']))}")
    if s["step"] != int(learned["steps"]):
        bad.append(f"these are not the last weights of the finder, but those after {s['step']} steps")
    return bad


def learned_from(plan, count):
    """The first clips of a training's order whose camera is known and whose video does not stand still: (place, robot, episode) each."""
    with np.load(plan) as z:
        order = {k: z[k] for k in ("names", "dataset", "episode", "video")}
    with np.load(os.path.join(vs.REPO, "configs", "arm_cameras.npz")) as z:
        known = {(str(z["names"][d]), int(e)) for d, e, s in zip(*(z[k] for k in ("dataset", "episode", "share"))) if s >= 0.6}
    still, out = set(vs.read_json(vs.REPO, "configs", "frozen_videos.json")["videos"]), []
    robots, number = [str(n) for n in order["names"]], [int(re.search(r"episode_(\d+)", str(v))[1]) for v in order["video"]]
    for place, (d, e) in enumerate(zip(order["dataset"].tolist(), order["episode"].tolist())):
        if len(out) < count and (robots[d], number[e]) in known and str(order["video"][e]) not in still:
            out.append((place, robots[d], number[e]))
    return out


def check_drawer(drawer):
    """-> (problems, facts): a network that draws must have the registered training, on robots of the training split alone, and the four ways
    to choose from must be drawn with the weights that are there now."""
    import torch

    s, learned = torch.load(DRAWERS[drawer], map_location="cpu", weights_only=False), DRAWN[drawer]
    want = {**learned, "plan": sha256(PLAN)}
    bad = [f"{drawer} was trained with {k} {s['recipe'].get(k)}, registered {want.get(k)}" for k in sorted({*want, *s["recipe"]}) if s["recipe"].get(k) != want.get(k)]
    if s["step"] != learned["clips"] // learned["batch"]:
        bad.append(f"these are not the last weights of {drawer}, but those after {s['step']} steps")
    now, ways = sha256(DRAWERS[drawer]), glob.glob(os.path.join(os.path.dirname(DRAWERS[drawer]), "look", "*", "raw", "gen_stats.json"))
    if other := [f for f in ways if vs.read_json(f).get("drawer_sha256") != now]:
        bad.append(f"{len(other)} of the {len(ways)} ways to choose from were drawn with other weights of {drawer}")
    clips_, holdout = learned_from(PLAN, learned["clips"]), windows()
    robots = {robot for _, robot, _ in clips_}
    if other := sorted(r for r in robots if r in set(holdout.robot) or r.split("/")[0] in set(holdout.user)):
        bad.append(f"{drawer} has learned from robots of the holdout: {other}")
    return bad, {"clips": len(clips_), "last_place": clips_[-1][0], "robots": len(robots), "episodes": len({(r, e) for _, r, e in clips_})}


def seen_points(path):
    """How well a finder sees the frames of the holdout robots that its training sets aside. The error of a frame is the median over the
    points in it, in pixels of a 640 px wide picture. For each robot the median of these errors and the share of frames that are far off,
    then how often the told arm of two is found (lying above, below). Frames from the episodes of the 128 windows do not count: these
    have to stay unseen until the gate."""
    from pathlib import Path

    import torch
    from wmgen.arm import body, finder, learn

    s, table, shown = torch.load(path, map_location="cpu", weights_only=False), fits(), set(clips(vs.SUB64))
    net = finder.Finder(s["backbone"], pretrained=False)
    net.load_state_dict({k: v.float() if v.dtype.is_floating_point else v for k, v in s["net"].items()})
    net.eval()
    w = pd.read_csv(os.path.join(vs.FULL, "windows.csv"))
    w = w[~w.sample_id.isin(shown)]
    keys = sorted(k for k, v in table.items() if v["episodes"] and v["split"] == "holdout")
    frames = learn.Frames([Path(ARM) / "holdout"], table, keys, most=100)
    out = {"step": s["step"], "median": {}, "far": {}}
    for n, key in enumerate(keys):
        with np.load(os.path.join(ARM, "holdout", key.replace("/", "__") + ".npz")) as z:
            on = np.flatnonzero(np.isin(z["episode"], table[key]["episodes"]))
            on = on[np.linspace(0, len(on) - 1, 100).round().astype(int)] if len(on) > 100 else on  # as learn.Frames chooses
            free = ~np.isin(z["episode"][on], w[w.user + "/" + w.dataset == key].episode_index)
        frames.by[n], error = frames.by[n][free], []
        for i in frames.by[n]:
            x = torch.nn.functional.pad(torch.from_numpy(frames.read(i)[0]).permute(2, 0, 1)[None].float() / 255, (0, 0, 8, 8), mode="replicate")
            true, depth = body.project(frames.camera[i], body.marks(frames.true[i][None]))
            with torch.no_grad():
                found = finder.modes(net(x, finder.state(frames.q[i][None], torch.ones(1, dtype=torch.bool)))[0][0], 1)[0][:, 0]  # (9, 2)
            seen = (true[0, :, 0].abs() < 0.5) & (true[0, :, 1].abs() < 0.375) & (depth[0] > 0.05)
            error.append(torch.where(seen, (found - true[0]).norm(dim=-1) * 640, torch.nan).numpy())
        middle = np.array([np.nanmedian(e) for e in error if not np.isnan(e).all()])
        out["median"][key], out["far"][key] = round(float(np.median(middle)), 1), round(float((middle > 100).mean()), 3)
    told = learn.picked(net, frames, torch.device("cpu"))
    return {**out, "told": [told["above"], told["below"]]}


def judge_finder(first, second):
    """docs/STATUS.md 48 (너): is the second training taken?"""
    rest = [k for k in first["median"] if k not in TWO_ARMS]
    ratio = float(np.exp(np.mean([np.log(second["median"][k] / first["median"][k]) for k in rest])))
    out = {"far": all(second["far"][k] < first["far"][k] / 2 for k in TWO_ARMS), "near": all(second["median"][k] < 40 for k in TWO_ARMS),
           "others": ratio, "told": [float(np.mean(x["told"])) for x in (first, second)]}
    return {**out, "taken": out["far"] and out["near"] and ratio <= 1.1 and out["told"][1] > out["told"][0]}


def check_judge(path):
    """-> problems: the network that chooses between two arms must have the registered training."""
    import torch

    s = torch.load(path, map_location="cpu", weights_only=False)
    bad = [f"the judge was trained with {k} {s['args'].get(k)}, registered {v}" for k, v in JUDGED.items() if s["args"].get(k) != v]
    for k, v in (("fits", os.path.join(vs.REPO, "configs", "arm_fits.json")), ("windows", os.path.join(vs.FULL, "windows.csv"))):
        with open(s["args"][k], "rb") as f, open(v, "rb") as g:  # another copy of the repository has the same table
            if f.read().replace(b"\r\n", b"\n") != g.read().replace(b"\r\n", b"\n"):
                bad.append(f"the judge was trained with another file of {k}: {s['args'][k]}")
    if s["step"] != int(JUDGED["steps"]):
        bad.append(f"these are not the last weights of the judge, but those after {s['step']} steps")
    return bad


def the_finder():
    """The network that the gate has to use, by our own measurement (`finder`)."""
    if not os.path.exists(SECOND):
        return FINDER
    return SECOND if vs.read_json(vs.SCORES, f"{NAME}_finder.json")["verdict"]["taken"] else FINDER


def check_reference():
    """-> problems: the fallback of the 192 windows must be submission 5's videos."""
    routed = {f for f in os.listdir(ROUTED) if f.endswith(".mp4")}
    other = [f for f in sorted(os.listdir(KEPT)) if f.endswith(".mp4") and not same_bytes(os.path.join(FALLBACK[vs.FULL], f), os.path.join(ROUTED if f in routed else KEPT, f))]
    return [f"{len(other)} reference videos are not submission 5's, e.g. {other[:3]}"] if other else []


def off(q, camera, zero, known, before=None):
    """Pixels of a 640 px wide picture between the arm's points seen by a camera and by the known one over the frames q (T, 6):
    where they are, and how they go from the first frame on. Medians over the points that the known camera sees.
    before: the joints with which the known one was found, if they were worked out in another way"""
    import torch
    from wmgen.arm import body

    k = {n: torch.tensor(known[n], dtype=torch.float64) for n in ("camera", "zero")}
    a, depth = body.project(k["camera"], body.marks((q if before is None else before) + k["zero"]))
    b, _ = body.project(camera, body.marks(q + zero))
    seen = (a[..., 0].abs() < 0.5) & (a[..., 1].abs() < 0.375) & (depth > 0.05)
    middle = lambda e, on: float(e.norm(dim=-1)[on].median()) * 640 if on.any() else float("nan")
    return middle(a - b, seen), middle((a[1:] - a[:1]) - (b[1:] - b[:1]), seen[1:] & seen[:1])


def check_cameras(folder, root, made="raw", solid=None, joints=None, beside=None):
    """-> problems, clips without a camera: what a model with rough videos as an input has found in the pictures. No trusted camera may
    stand below the desk, and each has to be the one that the finder has found in the same picture before.
    solid: sha256 of the model of the arm that was brought onto every arm with a camera (STATUS 62). joints: that of the network which says where
    the joints are (STATUS 63), joints.pt in the folder `beside`. The finder starts from these joints; the cameras of before were found without it"""
    from pathlib import Path

    import torch
    from wmgen.arm import shown
    from wmgen.c3.pose import measured

    cameras = vs.read_json(folder, made, "cameras.json")
    before = vs.read_json(FOUND[root]) if os.path.exists(FOUND.get(root, "")) else {}
    lost = sorted(i for i, c in cameras.items() if c["used"] < RULE["sure_points"])
    low = [i for i, c in cameras.items() if i not in lost and height(c["camera"]) < 0]
    bad = [f"{folder}: {len(low)} cameras look through the desk from below, e.g. {low[:3]}"] if low else []
    if other := [i for i, c in cameras.items() if c.get("joints") != joints or i not in lost and c.get("shapes", {}).get("model") != solid]:
        bad.append(f"{folder}: {len(other)} pictures were looked at with other joints than {joints} or another model of the arm than {solid}, e.g. {other[:3]}")
    known, now = [i for i in cameras if i in before], measured
    if joints:
        now = shown.load(Path(beside, "joints.pt"))
        bad += [] if sha256(os.path.join(beside, "joints.pt")) == joints else [f"joints.pt in {beside} is not {joints}"]
    flips, far = [i for i in known if (before[i]["used"] < RULE["sure_points"]) != (i in lost)], []
    for i in [i for i in known if i not in lost and i not in flips]:
        (c, z), told = (torch.tensor(cameras[i][k], dtype=torch.float64) for k in ("camera", "zero")), torch.from_numpy(commands(root, i)[0])
        if off(now(told)[:1], c, z, before[i], measured(told)[:1])[0] > 5:
            far.append(i)
    # Two runs on the GPU differ by more than 5 of 640 pixels in 1 of 51 windows, the finder that starts from the network's joints from the usual
    # one in 2 of 63. Had it started from the wrong joints, it would be more than half of them (docs/VERIFY_C3_GATE.md 15)
    if len(flips + far) > (0.1 if joints else 0.05) * len(known):
        bad.append(f"{folder}: {len(flips)} pictures have a camera in one run alone and {len(far)} another one than before, e.g. {(flips + far)[:3]}")
    return bad, lost


def validation(run, clips):
    """The mean errors of a training's last validation at this clip, over its noise levels: {"act": with the actions, "noact": without, "rough":
    with the rough video alone, "bare": with the numbers alone}, or None."""
    with open(os.path.join(run, "log.jsonl"), encoding="utf-8") as f:
        val = {r["clip"]: r["val"] for r in map(json.loads, f) if "val" in r}.get(clips)
    of = lambda kind: [v for k, v in val.items() if k.startswith(kind + "_") and k[len(kind) + 1 :].replace(".", "").isdigit()]
    return None if val is None else {kind: float(np.mean(of(kind))) for kind in ("act", "noact", "rough", "bare") if of(kind)}


def numbers_left_out(adapter, clips):
    """docs/STATUS.md 48 (바): where a camera is known such a model gets the rough video without the actions as numbers if this has the lower
    mean error in the validation at the end of its training. None: there was no validation at this clip."""
    val = validation(os.path.dirname(adapter), clips)
    return None if val is None else val["rough"] < val["act"]


def camera_errors(cameras, root, draws=4):
    """Of the cameras found in one picture, against those fitted to the robots' whole videos, and of simulated ones."""
    import torch
    from wmgen.arm.cameras import disturbed
    from wmgen.c3.pose import measured

    who, table, rows = windows(), fits(), []
    for i in clips(root):
        known, q = table[who.robot[i]], measured(torch.from_numpy(commands(root, i)[0]))[:16]
        c, z = (torch.tensor(cameras[i][k], dtype=torch.float64) for k in ("camera", "zero"))
        rows.append((i, who.robot[i], "trusted" if cameras[i]["used"] >= RULE["sure_points"] else "not trusted", *off(q, c, z, known)))
        true = [torch.tensor(known[k], dtype=torch.float64) for k in ("camera", "zero")]
        for n in range(draws):
            c, z = disturbed(q[0], *true, np.random.default_rng([7, n, int(i[-6:])]))
            rows.append((i, who.robot[i], "simulated", *off(q, c, z, known)))
    return pd.DataFrame(rows, columns=["clip", "robot", "kind", "place", "motion"])


def error_summary(e):
    out = {}
    for kind, x in e.groupby("kind"):
        out[kind] = {"n": len(x), **{c: {f"{p}%": round(float(np.nanpercentile(x[c], p)), 1) for p in (25, 50, 75, 90)} for c in ("place", "motion")}}
    out["motion_by_robot"] = e[e.kind == "trusted"].groupby("robot").motion.median().round(1).to_dict()
    out["simulated_over_found"] = {f"{c} {p}": round(out["simulated"][c][p] / max(out["trusted"][c][p], 0.1), 2) for c in ("place", "motion") for p in ("50%", "90%")}
    out["simulated_like_found"] = all(1 / RULE["like"] <= r <= RULE["like"] for r in out["simulated_over_found"].values())
    return out


def reference():
    """{idm: table} and readings of submission 5's videos of the 192 windows, by our own scores. The older ones of the 187 windows
    that it does not make in another way have no readings, so these were scored once more."""
    vs.score("rough_reference", vs.FULL, {"kept": KEPT})  # does nothing if they are there
    return vs.baselines()["full"], readings("rough_reference_kept", "route5_auto")


def rival(folder, name):
    """The scores and the readings of an earlier candidate's 192 windows, with the better anchor. name: of its scores"""
    scores = vs.score(f"{name}_full", vs.FULL, arms_of(os.path.join(folder, "full")))  # does nothing if its gate was checked
    anchor, _ = better_anchor(scores)
    return {m: scores[anchor, m] for m in vs.IDMS}, readings(f"{name}_full_{anchor}")


def beside(found, name):
    """For the hand-over of a model that takes rough videos as an input: its 192 windows, and the 128 of them that have not chosen its guidance,
    against those of submission 5 and of the RIVALS whose gates have judged. Part of its rule only if one of them has to be beaten
    (verify_stage.beats). found: {idm: table}; name: of its readings."""
    who, read, shown, every = windows(), readings(name), set(clips(vs.SUB64)), clips(vs.FULL)
    return {other: {n: compare(found, base, read, usual, ids, who) for n, ids in (("192", every), ("128", [i for i in every if i not in shown]))}
            for other, (base, usual) in (("submission 5", reference()), *((k, rival(*v)) for k, v in RIVALS.items()
                                         if os.path.exists(os.path.join(v[0], "verdict.json")) and not name.startswith(v[1] + "_full")))}


def differs(name, ours, lead, at=vs.SAME_SCORE):
    apart = lambda a, b: a != b if any(isinstance(x, (bool, str, type(None))) for x in (a, b)) else not abs(a - b) <= at
    return [f"{name}: {k} is {lead.get(k)}, ours {v}" for k, v in ours.items() if apart(lead.get(k), v)]


def numbers(d):
    """The means of `compare` under the names of the lead's files."""
    return {k: d[k]["mean"] for k in ("T", "visual", "action_idm_v2", "action_idm_v1")}


def motions(d):
    return {k: d[k] for k in ("movement", "followed")}


def means(lead):
    return {k: v["mean"] for k, v in lead.items() if isinstance(v, dict) and "mean" in v}


def look(report, args):
    made, name = {"look": LOOK, "look2": AGAIN}[args.what], f"{NAME}_{args.what}"
    vs.wait(lambda: os.path.exists(os.path.join(made, "look.json")))
    time.sleep(5)
    lead, folder, who = vs.read_json(made, "look.json"), os.path.join(made, "full"), windows()
    bad = report["problems"]
    bad += check_finder(FINDER) + check_reference() + check_set(folder, FINDER, vs.SUB64)
    cameras = vs.read_json(folder, "raw", "cameras.json")
    errors = camera_errors(cameras, vs.SUB64)
    errors.to_csv(os.path.join(vs.SCORES, f"{name}_cameras.csv"), index=False)
    report["cameras"] = {"without": [i for i in cameras if cameras[i]["used"] < RULE["sure_points"]], **error_summary(errors)}
    args.save("cameras checked")
    base, usual = reference()
    scores = vs.score(name, vs.SUB64, arms_of(folder))
    anchor, report["raw_minus_t20_T"] = better_anchor(scores)
    ids = clips(vs.SUB64)
    d = report["ours"] = compare({m: scores[anchor, m] for m in vs.IDMS}, base, readings(f"{name}_{anchor}"), usual, ids, who)
    report["verdict"] = {"anchor": "none" if anchor == "raw" else "t20", **judge_look(d)}
    bad += differs(args.what, report["verdict"], lead) + differs(args.what, numbers(d), means(lead))
    bad += differs(args.what, {k: v for k, v in motions(d).items() if k in lead}, lead, 0.01)  # `look` ran before `followed` was registered


def repaint(report, args):
    vs.wait(lambda: os.path.exists(os.path.join(AGAIN, "repaint.json")))
    time.sleep(5)
    lead, who, bad = vs.read_json(AGAIN, "repaint.json"), windows(), report["problems"]
    arm, ids = {way: way.replace(" ", "_") for way in WAYS}, clips(vs.SUB64)
    for way in WAYS:
        bad += check_set(os.path.join(AGAIN, arm[way]), FINDER, vs.SUB64, way, draw=False, cameras_from=os.path.join(AGAIN, "full", "raw", "cameras.json"))
    plain = vs.score(f"{NAME}_look2", vs.SUB64, arms_of(os.path.join(AGAIN, "full")))  # does nothing if `look2` was checked
    plain, before = {m: plain["t20", m] for m in vs.IDMS}, readings(f"{NAME}_look2_t20")
    scores = vs.score(f"{NAME}_repaint", vs.SUB64, {arm[way]: arms_of(os.path.join(AGAIN, arm[way]))["t20"] for way in WAYS})
    table, read = ({way: f(arm[way]) for way in WAYS} for f in (lambda a: {m: scores[a, m] for m in vs.IDMS}, lambda a: readings(f"{NAME}_repaint_{a}")))
    ours = report["ours"] = {way: compare(table[way], plain, read[way], before, ids, who) for way in WAYS}
    better = {way: d["T"]["mean"] for way, d in ours.items()}
    base, usual = reference()
    best = min(better, key=better.get)
    against = report["best_minus_submission_5"] = compare(table[best], base, read[best], usual, ids, who)
    report["verdict"] = judge_ways(better, against)
    bad += differs("repaint", report["verdict"], lead)
    if report["verdict"]["best"] == lead["best"]:
        bad += differs("best way", numbers(against), means(lead["reference"])) + differs("best way", motions(against), lead["reference"], 0.01)
    for way, d in ours.items():
        bad += differs(way, numbers(d), means(lead["ways"].get(way, {})))


def draw(report, args, drawer="p1"):
    folder, cameras = os.path.join(os.path.dirname(DRAWERS[drawer]), "look"), os.path.join(R0N, "full", "raw", "cameras.json")
    vs.wait(lambda: os.path.exists(os.path.join(folder, "draw.json")))
    time.sleep(5)
    lead, who, ids, bad = vs.read_json(folder, "draw.json"), windows(), clips(vs.SUB64), report["problems"]
    more, report["learned_from"] = check_drawer(drawer)
    bad += more
    names = {drawer: "alone", **{f"{drawer} n1 {s}": f"n1 {s}" for s in RULE["levels"]}}  # ours and the lead's
    arm = {way: name.replace(" ", "_") for way, name in names.items()}
    for n, way in enumerate(names):  # the rough videos under all four are the same, and so is what the network makes of them
        bad += check_set(os.path.join(folder, arm[way]), the_finder(), vs.SUB64, way, draw=not n, cameras_from=cameras)
    args.save("videos checked")
    scores = vs.score(f"{NAME}_draw", vs.SUB64, {a: arms_of(os.path.join(folder, a))["t20"] for a in arm.values()})
    table, read = ({way: f(a) for way, a in arm.items()} for f in (lambda a: {m: scores[a, m] for m in vs.IDMS}, lambda a: readings(f"{NAME}_draw_{a}")))
    told = {R0N: lead["ways"], **{next((g for g in (R0N, GATE) if vs.same_file(g, k)), k): v for k, v in lead["others"].items()}}
    if not vs.same_file(lead["against"], R0N):
        bad.append(f"the ways were compared with {lead['against']}")
    for key, folder, what in (("minus_r0_n1", R0N, FIRST), ("minus_r0", GATE, "gate")):
        base, usual = rival(folder, f"{NAME}_{what}")
        report[key] = {way: compare(table[way], base, read[way], usual, ids, who) for way in names}
        for way, d in report[key].items():
            theirs = told.get(folder, {}).get(names[way], {})
            bad += differs(f"{key} {way}", numbers(d), means(theirs)) + differs(f"{key} {way}", motions(d), theirs, 0.01)
    report["verdict"] = judge_drawn(report["minus_r0_n1"])
    bad += differs("draw", {k: names.get(v) for k, v in report["verdict"].items()}, lead)
    with open(os.path.join(os.path.dirname(DRAWERS[drawer]), "log.jsonl"), encoding="utf-8") as f:
        report["verdict"]["R1"] = judge_input(report["minus_r0"][drawer], list(map(json.loads, f)))


def finder(report, args):
    """Only after the training has ended: on Windows it cannot replace its file while somebody reads it."""
    report["problems"] += check_finder(SECOND)
    report["ours"] = {name: seen_points(path) for name, path in (("first", FINDER), ("second", SECOND))}
    report["verdict"] = judge_finder(*report["ours"].values())


def both(report, args):
    """docs/STATUS.md 48 (노): the rule for two arms on the windows that nothing else has shown"""
    shown = os.path.join(BOTH, "changed")
    vs.wait(lambda: os.path.exists(os.path.join(BOTH, "check.json")))
    time.sleep(5)
    lead, bad = vs.read_json(BOTH, "check.json"), report["problems"]
    report["sha256"] = sha256(JUDGE)
    bad += check_judge(JUDGE) + check_tried() + check_set(BOTH, the_finder(), os.path.join(BOTH, "clips"), "j1", raw="both")
    bad += check_set(BOTH, the_finder(), shown, cameras_from=os.path.join(BOTH, "first", "known.json"), raw="first")
    args.save("videos checked")
    scores = vs.score(f"{NAME}_both", shown, {way: os.path.join(BOTH, way, "videos") for way in ("first", "both")})
    gain = {m: scores["both", m]["T"] - scores["first", m]["T"] for m in vs.IDMS}
    w = pd.read_csv(TRIED).assign(robot=lambda t: t.user + "/" + t.dataset, episode=lambda t: t.episode_index)
    report["verdict"] = judge_both(gain, w.set_index(np.array([f"arm_{i:06d}" for i in range(len(w))])))
    values = lambda x: {"beside_another_arm": x["T, robots with another arm"], "others": {"mean": x["T, others"]}}
    theirs = flat({"two_arms_move_in": lead["two arms move in"], **values(lead), "without_what_was_known": values(lead["without what was known"]), "accepted": lead["accepted"]})
    bad += differs(args.what, {k: v for k, v in flat(report["verdict"]).items() if k in theirs}, theirs, 0.0005)  # the same videos, both on the CPU


def flat(d, name=""):
    """{"a": {"b": 1}} -> {"a, b": 1}"""
    return {k: v for key, x in d.items() for k, v in (flat(x, f"{name}{key}, ") if isinstance(x, dict) else {name + key: x}).items()}


def check_tried():
    """-> problems: the clips have to be those of the registered list, and the changed ones have to be the same files with the cameras of their
    first arm."""
    have, want = pd.read_csv(os.path.join(BOTH, "clips", "windows.csv")), pd.read_csv(TRIED)
    want.insert(0, "sample_id", [f"arm_{i:06d}" for i in range(len(want))])
    bad = [] if have.equals(want) else ["the windows are not those of the registered list"]
    found, known = vs.read_json(BOTH, "both", "cameras.json"), vs.read_json(BOTH, "first", "known.json")
    second = [i for i in sorted(found) if found[i]["second"]]
    if sorted(found) != list(want.sample_id) or known != {i: {**found[i], "second": None} for i in second}:
        bad.append("the first arm alone was not moved with the cameras that were found, in the clips in which two arms move")
    for part in ("images", "actions", "gt_videos"):
        a, b = (os.path.join(BOTH, f, part) for f in ("changed", "clips"))
        files = sorted(os.listdir(a))
        if [os.path.splitext(f)[0] for f in files] != second or filecmp.cmpfiles(a, b, files, shallow=False)[0] != files:
            bad.append(f"{a} does not hold the files of the clips in which two arms move")
    return bad


def gate(report, args):
    done = lambda: glob.glob(os.path.join(args.gate, "verdict.json")) or (os.path.exists(os.path.join(args.gate, "gate.json")) and not vs.read_json(args.gate, "gate.json")["PASS"])
    args.save("waiting for the gate")
    vs.wait(done)
    time.sleep(5)
    lead, who, bad, way = vs.read_json(args.gate, "gate.json"), windows(), report["problems"], report["way"]
    name, plain, (drawer, painter, level), judge = f"{NAME}_{report['what']}", os.path.join(GATE, "verdict.json"), parts(way), judge_in(way)
    flags = "--abs-mode keep" + (f" --judge {judge} --like r0_n1" if judge else "") + (f" --drawer {drawer}" if drawer else "") + (f" --repaint {level} --painter {painter}" if painter else "")
    want = {"generator": "wmgen.arm.gen", "gen_flags": flags, "true_angles": True}
    run = vs.read_json(args.gate, "run_args.json")
    bad += [f"the gate ran with {k} {run.get(k)}, registered {v}" for k, v in want.items() if run.get(k) != v]
    there = lambda *path: vs.read_json(*path) if os.path.exists(os.path.join(*path)) else None
    if drawer:
        bad += may_run_drawn(way, there(os.path.dirname(DRAWERS[drawer]), "look", "draw.json"))
        more, report["learned_from"] = check_drawer(drawer)
        bad += more
    elif judge:
        bad += may_move_both()
    else:
        bad += may_run(way, there(LOOK, "look.json"), there(AGAIN, "repaint.json"), there(plain))
    network = the_finder()
    report["finder"] = network
    bad += check_finder(network) + check_reference() + check_set(os.path.join(args.gate, "full"), network, vs.FULL, way)
    base, usual = reference()
    earlier = lambda part, arms: {a: (f"{NAME}_{FIRST}_{part}", arms_of(os.path.join(R0N, part))[a]) for a in arms} if judge else None
    sets = {"full": vs.score(f"{name}_full", vs.FULL, arms_of(os.path.join(args.gate, "full")), like=earlier("full", ("t20", "raw")))}
    anchor, _ = better_anchor(sets["full"])
    shown = set(clips(vs.SUB64))
    ids = [i for i in clips(vs.FULL) if i not in shown]
    found, read = {m: sets["full"][anchor, m] for m in vs.IDMS}, readings(f"{name}_full_{anchor}")
    d = report["ours"] = compare(found, base, read, usual, ids, who)
    # the finder was trained again because it failed on these two robots, so the others say more about robots that nobody has seen
    report["without_two_arms"] = compare(found, base, read, usual, [i for i in ids if who.robot[i] not in TWO_ARMS], who)
    report["verdict"] = {"anchor": "none" if anchor == "raw" else "t20", "PASS": judge_unseen(d)}
    bad += differs("128 windows", numbers(d), means(lead)) + differs("128 windows", motions(d), lead, 0.01)
    if drawer:  # these windows have judged others before, so it has to be surely better than the candidate before it
        before, theirs = rival(R0N, f"{NAME}_{FIRST}"), lead.get("against", {})
        d = report["minus_r0_n1"] = compare(found, before[0], read, before[1], ids, who)
        report["verdict"]["PASS"] = report["verdict"]["PASS"] and surely_lower(d["T"], by=RULE["sure"])
        bad += differs("against R0n", numbers(d), means(theirs)) + differs("against R0n", motions(d), theirs, 0.01)
        bad += [] if vs.same_file(theirs.get("gate", ""), R0N) else [f"the gate has compared the videos with {theirs.get('gate')}"]
    elif judge:  # in a few windows two arms move; the others have the very videos of the candidate before
        before, theirs, own = rival(R0N, f"{NAME}_{FIRST}"), lead.get("against", {}), arms_of(os.path.join(args.gate, "full"))[anchor]
        d = report["minus_r0_n1"] = compare(found, before[0], read, before[1], ids, who)
        changed = [i for i in ids if not same_bytes(os.path.join(own, i + ".mp4"), os.path.join(arms_of(os.path.join(R0N, "full"))[anchor], i + ".mp4"))]
        each = pd.DataFrame({m: (found[m]["T"] - before[0][m]["T"]).loc[changed] for m in vs.IDMS})
        gain, told = each.mean(axis=1), {"windows": [], "worse": None, "T": {}, **lead.get("two_arms", {})}
        few = report["two_arms"] = {"windows": changed, "sum": float(gain.sum()), "sum_by_idm": each.sum().to_dict(), "T": gain.round(4).to_dict(),
                                    "by_robot": who.robot.loc[changed].value_counts().to_dict()}
        report["verdict"]["PASS"] = report["verdict"]["PASS"] and few["sum"] <= 0
        bad += differs("against R0n", numbers(d), means(theirs)) + differs("against R0n", motions(d), theirs, 0.01)
        if not set(changed) <= set(told["windows"]) or told["worse"] != (few["sum"] > 0):
            bad.append(f"two arms move in {len(told['windows'])} windows of the gate, worse: {told['worse']}; ours {len(changed)}, {few['sum'] > 0}")
        elif changed:
            bad += differs("windows in which two arms move", {"mean": few["sum"] / len(changed)}, {"mean": sum(told["T"].values()) / len(changed)}, 0.01)
    elif way:
        before = rival(GATE, f"{NAME}_gate")
        d = report["minus_rough_as_they_are"] = compare(found, before[0], read, before[1], ids, who)
        report["verdict"]["if_both_pass"] = judge_two(d)
    bad += differs("128 windows", {k: report["verdict"][k] for k in ("anchor", "PASS")}, lead)
    if not lead["PASS"]:
        return
    args.save("the 128 windows are checked, now the rest of the gate")
    for part in ("newer", "shift", "rel"):
        inputs, targets, _ = vs.POSE_PARTS[part]
        folder = os.path.join(args.gate, part)
        bad += check_set(folder, network, inputs, way)
        sets[part] = vs.score(f"{name}_{part}", targets, {anchor: arms_of(folder)[anchor]}, like=earlier(part, (anchor,)))
    ours, verdict = vs.judge(sets, vs.baselines(), net_blowups=True, pose=True), vs.read_json(args.gate, "verdict.json")
    report["gate"] = ours
    theirs = {"anchor": verdict["anchor_choice"]["anchor"], **{g: verdict[g]["pass"] for g in ("G1", "G2")}, "PASS": verdict["PASS"]}
    bad += differs("gate", {k: ours[k] for k in theirs}, theirs)
    if not verdict["PASS"]:
        return
    args.save("gate checked, waiting for the submission CSV")
    csv = vs.wait(lambda: glob.glob(os.path.join(args.submission, "submission*.csv")))[0]
    size = -1
    while os.path.getsize(csv) != size:  # still being written
        size = os.path.getsize(csv)
        time.sleep(30)
    more, report["eval"] = vs.check_eval(args.submission, ours["anchor"], lambda folder: check_set(folder, network, vs.EVAL, way))
    bad += more
    videos = arms_of(args.submission)["raw" if ours["anchor"] == "none" else "t20"]
    lost, every = vs.read_json(args.submission, "raw", "gen_stats.json")["not_trusted"], clips(vs.EVAL)
    same = [i for i in every if same_bytes(os.path.join(videos, i + ".mp4"), os.path.join(FALLBACK[vs.EVAL], i + ".mp4"))]
    report["eval"].update(without_camera=lost, same_files_as_sub5_newer=same, changed=len(every) - len(same))
    if judge:  # the board compares it with the candidate before
        old = arms_of(R0N_SETS[vs.EVAL])["raw" if ours["anchor"] == "none" else "t20"]
        other = [i for i in every if not same_bytes(os.path.join(videos, i + ".mp4"), os.path.join(old, i + ".mp4"))]
        report["eval"].update(changed_from_r0_n1=len(other), width=2 * 0.13 * float(np.sqrt(len(other))) / 216,
                              rows_of_other_clips=rows_apart(csv, glob.glob(os.path.join(R0N_SETS[vs.EVAL], "submission*.csv"))[0], other))
        if report["eval"]["rows_of_other_clips"]:
            bad.append(f"the CSV has other rows than R0n's for {len(report['eval']['rows_of_other_clips'])} clips with the same video")
    still = report["eval"]["static"]  # an arm that is told to stay: both submissions have the first picture 16 times
    if set(lost) - set(same) or set(same) - set(lost) - set(still):
        bad.append(f"{len(lost)} clips have no camera and {len(still)} stand still, but {len(same)} have the very video of sub5_newer")


def rows_apart(csv, before, other):
    """Clips that have the same video as in an earlier submission, that is all but `other`, and yet another row in its CSV file"""
    a, b = (pd.read_csv(p).set_index(["sample_id", "feature_component"]).feature_json for p in (csv, before))
    return sorted({i for i, _ in a.index[(a != b.reindex(a.index)).to_numpy()]} - set(other))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["look", "look2", "repaint", "finder", "both", "draw", "gate"])
    ap.add_argument("--judge", choices=JUDGES, help="gate: the network that says when two arms move")
    ap.add_argument("--drawer", choices=DRAWERS, help="gate: the network that draws the arm of the rough videos")
    ap.add_argument("--level", type=float, default=0.0, help="gate: what `repaint` or `draw` has chosen (0: the videos as they are)")
    ap.add_argument("--painter", choices=PAINTERS, default="sub5", help="gate: and who draws from that level")
    ap.add_argument("--sure-points", type=int, default=RULE["sure_points"], help="if docs/STATUS.md has another number, set after `look`")
    ap.add_argument("--gate", default=GATE)
    ap.add_argument("--submission", default=SUBMISSION)
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "3")  # a training may need the other cores
    RULE["sure_points"] = args.sure_points
    way = " ".join([w for w in (args.judge, args.drawer) if w] + ([args.painter, str(args.level)] if args.level else [])) or None
    what = "_".join([args.what, *(way or "").split()])
    report = {"what": what, "way": way, "rule": RULE, "state": "waiting", "problems": []}

    def save(state):
        report["state"] = state
        with open(os.path.join(vs.SCORES, f"{NAME}_{what}.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
        print(state, "| problems:", report["problems"], flush=True)

    args.save = save
    {"look": look, "look2": look, "repaint": repaint, "finder": finder, "both": both, "draw": draw, "gate": gate}[args.what](report, args)
    save("done")
    print(json.dumps({k: v for k, v in report.items() if k not in ("state", "problems")}, indent=1))
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
