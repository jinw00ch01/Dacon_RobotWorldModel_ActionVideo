"""Independent check of a weight candidate before anyone uploads it (rule: docs/STATUS.md 23, 25, 26, 31 and 46). Meant as a runner
CPU job, since the gates end at night.

1. Scores the gate's holdout videos on the CPU with our own code path (tools/verify/score_arms.py, 6 seconds for each) while the gate
   still makes others, waits for its verdict.json and applies the pre-registered rule again, written here from the text.
2. Checks that the gate used the registered limits, that every set was generated with the registered settings, and that
   the averaged model is the mean of the run's last checkpoints.
3. If the gate passed, waits for the submission CSV and checks the eval videos, the generation settings and the CSV's
   format. The eval videos are never scored.

  python -m wm_ops job start --kind cpu --timeout 216000 --name verify-v5u-24k -- <py> tools/verify/verify_stage.py \
      --gate C:/Dacon/WM_Shared/v5_gates_24k --submission C:/Dacon/WM_Shared/submissions/sub8 --run v5u --step 24000
Another backbone (STATUS 26), judged by one checkpoint: --adapter <file> instead of --run and --step, --net-blowups, the
registered settings that differ from v5's, such as --expect "size=[256, 320]" adapter_clips=64000, --trained fix_wrist=true for
what its training was registered with, and --sweep <folder> to repeat the choice of the guidance. For a model that takes rough
videos as an input (STATUS 48) also the cameras are checked, the network that found them and whether the model had to get the
actions as numbers too, and its windows are compared with those of submission 5 and of the candidates R0n and R1 for the hand-over.
--beat R1: a candidate that has to be better than this one too (STATUS 51); the gate does not know this rule and makes the CSV anyway.
--beat-outside: and also on the windows outside of holdout_v1_sub64, for a candidate that was thought of because of its scores there (STATUS 53).
--steer <reader> <weight>: a motion reader has pushed the sampler in all videos but those that chose the guidance (STATUS 53, verify_steer.py).
--ask: in the same videos the model itself was asked which of two arms moves, and the other one was held still (STATUS 56, verify_which.py).
--again <level>: each of these videos was drawn like those that chose the guidance, into first/ beside raw/, and then once more from this
noise level on, larger and without guidance (STATUS 60).
--again-adapter <file>: other weights have drawn the second time (STATUS 66), with --again-trained for what their training was registered with. With
--beat such a candidate has limits of its own, see `finishes`. --first-from <gate> <submission>: its first drawings are those of this earlier candidate.
--solid <file>: this model of the arm draws the rough videos for weights that have learned with capsules (STATUS 62). Weights that have learned with
such a model have it beside them, and with --trained its sha256 (STATUS 63).
Writes C:/Dacon/WM_Shared/verify_scores/<gate folder, "/" as "_">.json after each part; exits non-zero on any problem.
"""
import argparse, filecmp, glob, hashlib, json, os, shlex, subprocess, sys, time

import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
SH = r"C:\Dacon\WM_Shared"
SCORES = os.path.join(SH, "verify_scores")
FULL, SUB64 = os.path.join(SH, "holdout_v1"), os.path.join(SH, "holdout_v1_sub64")
EVAL = os.path.join(REPO, "open", "data", "eval")
EARLIER = os.path.join(SH, "submissions", "sub7")  # accepted by the board: reference for the anchor and the CSV format
BASE = os.path.join(SH, "submissions", "sub5")
BEST = os.path.join(SH, "submissions", "c3_r1", "anchor_t20", "videos")  # what the board compares a candidate with
IDMS = ("idm_v2", "idm_v1")
TRUE64 = os.path.join(SUB64, "gt_videos")
D1 = os.path.join(SH, "holdout_v1_sub64_d1")  # SUB64 with shifted commands
PARTS = {"full": (FULL, FULL, "auto"), "shift": (D1, SUB64, "keep"), "rel": (SUB64, SUB64, "rel")}  # gate folder: inputs, scoring targets, --abs-mode
NEW64 = os.path.join(SH, "holdout_v1_sub64_newer")  # SUB64 with commands as newer LeRobot software writes them (STATUS 40)
POSE_PARTS = {**PARTS, "newer": (NEW64, SUB64, "auto")}  # one more set for a model that reads gripper poses (STATUS 31)
MIRRORED_AT = 3.0  # STATUS 29: threshold for a robot that counts lift and elbow backwards
RULE = {"ANCHOR_MARGIN": 0.003, "G1_MAX_DT": 0.005, "G1_MAX_VISUAL": 0.005, "G1_MAX_BLOWUPS": 4, "DINO_BLOWUP": 0.15,
        "G2_MAX_DT": 0.005, "G3_MAX_DT": 0.02}  # copied from the text, not from wmgen.v5_gate
BEAT = {"gain": 0.005, "followed": 0.95, "ruined": 4}  # STATUS 51 (라), 53 and 61: what a candidate has to do better than an earlier one, see `beats`
FINISH = {"gain": 0.003, "errors": 2, "action": 0.005, "followed": 0.95, "movement": 0.95, "ruined": 4}  # STATUS 66: if only the second drawing is another, see `finishes`
SAME_SCORE = 0.003  # means over 64 windows from the GPU and from our code on the CPU have differed by up to 0.001
SETTINGS = {"steps": 30, "guidance": 3.0, "seed": 0, "size": [240, 320]}
AGAIN = {"size": [480, 640], "guidance": 0.0, "rough_hold": 0.0, "judge": None, "asked": None}  # STATUS 60: what the second drawing does otherwise
UNUSED = dict.fromkeys(("reader", "reader_weight", "choose", "repaint", "jump", "rough_jump", "rough", "guided_above", "again", "against", "guided_without", "temperature"))  # ways of making videos that have to be registered
NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def wait(find, poll=60):
    while not (found := find()):
        time.sleep(poll)
    return found


def table(path):
    d = pd.read_csv(path).set_index("sample_id")[["dino", "r3d", "action"]]
    d["visual"] = 0.3 * d.dino + 0.3 * d.r3d
    d["T"] = d.visual + 0.4 * d.action
    return d


def free_shards():
    """How many scoring processes of about 2.3 GB run at once: one, since the video model of a GPU job takes 13.5 of the PC's 32 GB and may
    begin at any time (three of them once left it 0.1 GB). WM_SHARDS: more of them, for a PC that is free."""
    return int(os.environ.get("WM_SHARDS", 1))


def give_back():
    """The memory that this process does not need while it waits for others: drawing videos leaves it 1.5 GB."""
    import ctypes

    if os.name == "nt":
        ctypes.windll.psapi.EmptyWorkingSet(ctypes.c_void_p(-1))


def score(prefix, holdout, arms, threads=3, like=None):
    """-> {(arm, idm): per-window table}, computed by parallel score_arms processes. Arms with scores newer than their videos keep
    them, also those of a run with another number of processes. like: {arm: (prefix, folder) of an earlier candidate}, whose scores count for
    the clips that have the same file there."""
    from tools.verify.score_arms import finished

    final = lambda a, m: os.path.join(SCORES, f"{prefix}_{a}_{m}_cpu.csv")
    todo = {a: d for a, d in arms.items() if not finished([final(a, m) for m in IDMS], d)}
    shards = free_shards()
    cmd = [sys.executable, os.path.join(HERE, "score_arms.py"), "--holdout", holdout, "--prefix", prefix, "--threads", str(threads)]
    cmd += [f"--arm={a}={d}" for a, d in todo.items()] + [f"--like={a}={p}_{a}={d}" for a, (p, d) in (like or {}).items() if a in todo]
    procs = [subprocess.Popen([*cmd, "--shard", f"{k}/{shards}"], creationflags=NO_WINDOW) for k in range(shards if todo else 0)]
    give_back()
    if any([p.wait() for p in procs]):
        raise SystemExit(f"scoring {prefix} failed")
    return {(a, m): table(final(a, m)) for a in arms for m in IDMS}


def arms_of(folder):
    return {"t20": os.path.join(folder, "anchor_t20", "videos"), "raw": os.path.join(folder, "raw", "videos")}


def better_anchor(full):
    """-> which videos count, and how much T changes without the anchor: raw only if T is lower by more than the margin with both IDMs"""
    gain = {m: float(full["raw", m]["T"].mean() - full["t20", m]["T"].mean()) for m in IDMS}
    return ("raw" if all(g < -RULE["ANCHOR_MARGIN"] for g in gain.values()) else "t20"), gain


def score_part(gate, tag, part, full=None):
    """Our scores of one set of a gate. full: those of its 192 windows, which decide what videos count in the other sets."""
    arms = arms_of(os.path.join(gate, part))
    return score(f"{tag}_{part}", POSE_PARTS[part][1], {a: arms[a] for a in ((better_anchor(full)[0],) if full else arms)})


def score_ahead(folder, tag, parts, end, poll=60):
    """Scores each set of a gate, or each guidance of a sweep if there are no parts, as soon as it is made and until the file `end` is there:
    together they take longer than the eval videos do. It judges nothing. `score` finds these results again, and does those anew whose
    videos were made anew."""
    todo, full = list(parts) or [f"g{g}" for g in range(5)], None
    while todo and not os.path.exists(end):
        now = next((s for s in todo if os.path.exists(os.path.join(folder, s, "anchor_t20", "anchor.json"))), None)  # written last
        if now is None:
            time.sleep(poll)
            continue
        if now in parts:
            found = score_part(folder, tag, now, full)
            full = found if now == "full" else full
        else:
            score(swept(folder), SUB64, {now: arms_of(os.path.join(folder, now))["t20"], **({"true": TRUE64} if now == "g0" else {})})
        todo.remove(now)


def baselines():
    """{part: {idm: table}}: submission 5's model on the clean windows (its five routed windows included), and 16k on the
    offset windows and with every joint relative."""
    out = {p: {} for p in PARTS}
    for m in IDMS:
        out["full"][m] = table(os.path.join(SCORES, f"full192_v2long_s16000_g3_anchor_t20_{m}_cpu.csv"))
        routed = table(os.path.join(SCORES, f"route5_auto_{m}_cpu.csv"))
        out["full"][m].loc[routed.index] = routed
        for p in ("shift", "rel"):
            out[p][m] = table(os.path.join(SCORES, f"d1_{p}_16k_{m}_cpu.csv"))
    return out


def judge(sets, bases, net_blowups=False, pose=False, judged_only=False):
    """The registered rule. sets: {part: {("t20" | "raw", idm): table}}, bases: {part: {idm: table}}; a missing part fails.
    pose: the model reads gripper poses (STATUS 31). Its G2 are the windows written the newer way, against its own videos of
    the same windows as recorded. The shifted and the relative windows must be there, but how good they are does not count.
    judged_only (STATUS 65): and so they were not made at all."""
    arm, gain = better_anchor(sets["full"])
    out = {"anchor": "none" if arm == "raw" else "t20", "raw_minus_t20_T": gain}
    own = {m: sets["full"][arm, m] for m in IDMS}
    d = {p: {m: s[arm, m] - (own[m].reindex(s[arm, m].index) if p == "newer" else bases[p][m]) for m in IDMS} for p, s in sets.items()}
    for p in d:
        out[p] = {m: {"n": int(x["T"].notna().sum()), **{c: float(x[c].mean(skipna=False)) for c in x}} for m, x in d[p].items()}
    dino, limit = d["full"]["idm_v2"]["dino"], RULE["DINO_BLOWUP"]
    out["ruined_windows"] = int((dino > limit).sum()) - (int((dino < -limit).sum()) if net_blowups else 0)
    if "shift" in d:  # not part of the rule: how much more than 16k the model loses when the joints are shifted (E of D1)
        extra = {m: d["shift"][m]["T"] - d["full"][m]["T"].reindex(d["shift"][m].index) for m in IDMS}
        out["extra_loss_under_offset"] = {m: float(x.mean(skipna=False)) for m, x in extra.items()}
    f = out["full"]
    out["G1"] = (f["idm_v2"]["n"] == 192 and all(f[m]["T"] <= RULE["G1_MAX_DT"] for m in IDMS)
                 and f["idm_v2"]["visual"] <= RULE["G1_MAX_VISUAL"] and out["ruined_windows"] <= RULE["G1_MAX_BLOWUPS"])
    complete = lambda p: p in d and out[p]["idm_v2"]["n"] == 64
    judged = {"G2": "newer"} if pose else {"G2": "shift", "G3": "rel"}
    for g, p in judged.items():
        out[g] = complete(p) and out[p]["idm_v2"]["T"] <= RULE[g + "_MAX_DT"]
    out["PASS"] = all(out[g] for g in ("G1", *judged)) and (judged_only or complete("shift") and complete("rel"))
    return out


def beats(d, outside=None, ruined=False):
    """STATUS 51 (라). d: verify_rough.compare of the 192 windows with those of an earlier candidate. T, the mean of both IDMs, has to be lower
    by more than the gain, and at least so many times its share of the commanded motion has to be there, by idm_v2.
    outside (STATUS 53): the same of the 128 windows that are not in SUB64. There T only has to be lower.
    ruined (STATUS 61): do the windows count too that are worse by 0.1 in T, less those that are better by as much?"""
    good = d["n"] == 192 and d["T"]["mean"] < -BEAT["gain"] and d["followed"] >= BEAT["followed"] and (not ruined or d["ruined"] <= BEAT["ruined"])
    return good and (outside is None or (outside["n"] == 128 and outside["T"]["mean"] < 0))


def finishes(d, outside):
    """STATUS 66, 1 to 3: {line: does it hold?} for a candidate whose second drawing alone is made by other weights than the earlier one's. d, outside: see
    `beats`. T has to be lower by more than the gain and by more than two standard errors, those of whole episodes, and no IDM may see an action error
    that is worse by more than its limit."""
    from tools.verify.verify_rough import surely_lower

    return {"T": d["n"] == 192 and d["T"]["mean"] < -FINISH["gain"] and surely_lower(d["T"], "episodes", FINISH["errors"]),
            "T_outside": outside["n"] == 128 and outside["T"]["mean"] < 0, "action": all(d[f"action_{m}"]["mean"] <= FINISH["action"] for m in IDMS),
            "followed": d["followed"] >= FINISH["followed"], "movement": d["movement"] >= FINISH["movement"], "ruined": d["ruined"] <= FINISH["ruined"]}


def named(folder):
    return os.path.relpath(folder, SH).replace(os.sep, "_")


def swept(folder):
    """The prefix of our scores of a guidance sweep: two candidates may share one."""
    return named(folder).removesuffix("_guidance") + "_sweep"


def on_sub64(prefix, guidance):
    """T of every window of a guidance sweep, the mean of both IDMs"""
    return sum(table(os.path.join(SCORES, f"{prefix}_g{guidance}_{m}_cpu.csv"))["T"] for m in IDMS) / len(IDMS)


def first_look(t, before):
    """STATUS 53, 1: does the chosen guidance beat the earlier candidate on SUB64 by more than the gain? The lead stops the gate by its own numbers."""
    d = t - before
    return {"n": int(d.notna().sum()), "T": float(d.mean(skipna=False)), "se": float(d.std() / len(d) ** 0.5), "PASS": bool(d.mean(skipna=False) < -BEAT["gain"])}


def movement(readings):
    """How far the joints that an IDM read from the videos (score_arms.py) are from their place in frame 0, on average."""
    with np.load(readings) as z:
        return float(np.mean([np.abs(z[i] - z[i][0]).mean() for i in z.files]))


def choose_guidance(t, moved, true):
    """STATUS 46. {guidance: mean T}, {guidance: movement} and the movement of the true videos, all by idm_v2 after the t20 anchor.
    Of the guidances within 0.004 of the lowest T, the one whose movement is nearest to the true one; of two as near, the smaller."""
    return min((abs(moved[g] - true), g) for g in t if t[g] <= min(t.values()) + 0.004)[1]


def check_sweep(root, prefix, model, want, trained):
    """-> (problems, facts). The guidance is chosen again from our own scores: among 0 to 3, and among 0 to 4 if 3 wins."""
    bad, t, moved = [], {}, {}

    def add(guidances, **more):
        folders = {f"g{g}": os.path.join(root, f"g{g}") for g in guidances}
        for g, folder in zip(guidances, folders.values()):
            bad.extend(check_settings(folder, model, {**want, "guidance": g, "abs_mode": "auto"}, SUB64, trained))
        scores = score(prefix, SUB64, {**{n: arms_of(f)["t20"] for n, f in folders.items()}, **more})
        read = lambda arm: movement(os.path.join(SCORES, f"{prefix}_{arm}_idm_v2_cpu.pred.npz"))
        for g in guidances:
            t[g], moved[g] = float(scores[f"g{g}", "idm_v2"]["T"].mean()), read(f"g{g}")
        return {name: read(name) for name in more}

    true = add(range(4), true=TRUE64)["true"]
    if choose_guidance(t, moved, true) == 3:
        if os.path.isdir(os.path.join(root, "g4")):
            add([4])
        else:
            bad.append("guidance 3 won among 0 to 3, but 4 was not tried")
    facts = {"T": t, "moved": moved, "true": true, "margin": 0.004, "guidance": choose_guidance(t, moved, true)}
    lead = read_json(root, "choice.json")
    bad += [f"guidance sweep: {k} is {lead.get(k)}, ours {facts[k]}" for k in ("margin", "guidance") if lead.get(k) != facts[k]]
    if set(lead["T"]) != {str(g) for g in t}:
        bad.append(f"guidance sweep: the gate compared {sorted(lead['T'])}, ours {sorted(t)}")
    pairs = {"true movement": (lead["true"], true), **{f"{k} of guidance {g}": (lead[k][str(g)], facts[k][g])
                                                       for k in ("T", "moved") for g in t if str(g) in lead[k]}}
    bad += [f"guidance sweep: {k} is {a:.4f}, ours {b:.4f}" for k, (a, b) in pairs.items() if abs(a - b) > SAME_SCORE]
    return bad, facts


def check_soup(soup, sources):
    """-> problems. The averaged adapter must equal the mean of its sources, tensor by tensor."""
    import torch

    def tensors(p):
        s = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        return {(part, k): v for part, d in s.items() if isinstance(d, dict) for k, v in d.items() if torch.is_tensor(v)}

    total, ours = {}, tensors(soup)
    for p in sources:
        for k, v in tensors(p).items():
            total[k] = total.get(k, 0) + v.double()
    if not total or set(ours) != set(total):
        return [f"the averaged model holds {len(ours)} tensors, its checkpoints {len(total)}, or their names differ"]
    err = max(float((ours[k].double() - t / len(sources)).abs().max()) for k, t in total.items())
    return [f"the averaged model differs from the mean of its checkpoints by up to {err:.2g}"] if err > 1e-5 else []


def trained_with(adapter):
    """The settings that a one-file adapter was trained with, and its optimizer step and place in the order of the clips."""
    import torch

    saved = torch.load(adapter, map_location="cpu", weights_only=False, mmap=True)
    return {**saved["args"], **{k: saved.get(k) for k in ("step", "seen")}}


def settings(pairs):
    """KEY=JSON options -> {key: value}"""
    return {k: json.loads(v) for k, v in (x.split("=", 1) for x in pairs)}


def read_json(*path):
    with open(os.path.join(*path), encoding="utf-8") as f:
        return json.load(f)


def same_file(a, b):
    return os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b))


def not_as_registered(name, trained, want):
    return [f"{name} trained with {k} {(trained or {}).get(k)}, registered {v}" for k, v in want.items() if (trained or {}).get(k) != v]


def written_newer(root, clip):
    """STATUS 31: which clips come from a robot that counts its joints as newer LeRobot software does. The list is written
    down here, so a generator whose rule judges otherwise is found."""
    return same_file(root, NEW64) or (same_file(root, EVAL) and int(clip[-6:]) >= 154)


def expected_notes(root, mode, trained, converts, last=None, without=()):
    """How the commands of every clip have to be read (docs/STATUS.md 6, 29, 31, 40 and 41, written here from the text), in the words
    of gen_stats.json. trained: the settings of the model's training. converts: does the pipeline rewrite commands that are
    written the newer way? last: only the last clips, all that a resumed run records. without: clips that the model did not get."""
    from wmgen.mirrored import looks_mirrored, turn_round

    stats = read_json(REPO, "open", "data", "train", "so100_action_statistics.json")
    fixed, can_hide = trained.get("fix_mirrored"), trained.get("pose_dropout", 0) > 0
    ranges = "_wrist" if trained.get("fix_wrist") else "_turned" if fixed else ""  # of the joint readings that the model has learned from
    env = read_json(REPO, "configs", f"offset_envelope{ranges}.json")
    low, high = np.array(env["lo"]) - env["delta"], np.array(env["hi"]) + env["delta"]
    routed, newer, turned, hidden = {}, [], [], []
    names = [os.path.splitext(f)[0] for f in sorted(os.listdir(os.path.join(root, "actions")))]
    for clip in [n for n in names if n not in without][-last if last else None:]:
        a = np.load(os.path.join(root, "actions", clip + ".npy")).astype(float)
        if mode != "keep" and converts and written_newer(root, clip):
            a[:, 1], a[:, 2], a[:, 4] = 90 - a[:, 1], a[:, 2] + 90, -a[:, 4]
            newer.append(clip)
        elif mode != "keep" and fixed and looks_mirrored(a, MIRRORED_AT):
            a = turn_round(a)
            turned.append(clip)
        z = ((a - stats["mean"]) / stats["std"]).mean(0)
        relative = {"keep": z != z, "rel": z == z, "auto": (z < low) | (z > high)}[mode]
        if mode == "auto" and relative.any():
            routed[clip] = np.flatnonzero(relative).tolist()
        if can_hide and (mode == "keep" or relative[1:5].any()):  # lift, elbow, wrist flex, wrist roll
            hidden.append(clip)
    pose = trained.get("action_input", "joints") != "joints"
    return {"newer": newer, "routed": routed,
            **({"turned": turned, "pose_hidden": hidden, "mirrored_at": MIRRORED_AT} if pose else {})}


def pushed(reader, weight):
    """What gen_stats.json has to say about videos that a motion reader has steered (STATUS 53: all but the strength as it comes)"""
    return {"reader": os.path.normpath(reader), "reader_weight": float(weight), "reader_limit": 0.5, "reader_range": [0.2, 0.99], "samples": 1}


def check_settings(folder, model, want, root=None, trained=None, made="raw", without=()):
    """-> problems: what gen_stats.json says about the videos in folder against the registered settings, and against the
    reading of the commands in root. trained, without: see expected_notes; trained is None for v5, whose generator converts only
    when told to. made: the folder in it with that file."""
    g = {"newer": [], **read_json(folder, made, "gen_stats.json")}
    if root:
        converts = trained is not None or bool(want.get("convert_newer"))
        want = {**want, **expected_notes(root, want["abs_mode"], trained or {}, converts, g["n"], without)}
    bad = []
    if (trained or {}).get("rough"):  # its generator finds the cameras itself
        from tools.verify.verify_rough import check_cameras, numbers_left_out

        own = {"solid_sha256": trained.get("solid"), "joints_sha256": trained.get("joints")}  # the generator takes these files from the model's folder
        bad, lost = check_cameras(folder, root, made, want.get("solid_sha256", own["solid_sha256"]), own["joints_sha256"], os.path.dirname(model))
        last = sorted(os.listdir(os.path.join(root, "actions")))[-g["n"]:]  # a run that was taken up again counts its own clips, cameras.json holds all
        want = {**UNUSED, **own, "rough_only": numbers_left_out(model, g["adapter_clips"]), "judge": None, "asked": None, "which_arm": None, **want,
                "without_camera": [i for i in lost if i + ".npy" in last]}
    bad += [f"{folder}: {k} is {g.get(k)}, expected {v}" for k, v in want.items() if g.get(k) != v]
    if not same_file(g["adapter"], model):
        bad.append(f"{folder}: videos come from {g['adapter']}, not {model}")
    return bad


def check_again(folder, model, want, root, trained, level, finisher=None):
    """-> problems of videos that were drawn twice (STATUS 60), beyond those of the first drawing: the second one has to begin at the registered
    noise level with the first videos of the same folder, and to take over which arm stands where and which one moves. want: of the first.
    finisher: (file, settings of its training) of the weights that drew the second time, if these are others (STATUS 66). If they know the joints
    from another network, they have to look for the arm themselves; check_settings compares what they found with the cameras of before."""
    first = os.path.join(folder, "first", "videos")
    g, a, b = read_json(folder, "raw", "gen_stats.json"), *(read_json(folder, d, "cameras.json") for d in ("first", "raw"))
    take_over = True
    if finisher:
        take_over = (trained.get("joints") or None) == (finisher[1].get("joints") or None)
        model, trained = finisher
        want = {**{k: v for k, v in want.items() if not (trained.get("solid") and k.startswith("solid"))}, "adapter_clips": trained["seen"]}
    bad = check_settings(folder, model, {**want, **AGAIN, "again": level, "rough_level": level, "rough": g.get("rough")}, root, trained)
    if not same_file(g.get("rough") or "", first):
        bad.append(f"{folder}: the second drawing began with {g.get('rough')}, not with the first one")
    known = lambda c: {k: v for k, v in c.items() if k != "held"}  # held: so many places of the picture stand still, more of them in a larger one
    if take_over and (other := sorted(i for i in {*a, *b} if i not in a or i not in b or known(a[i]) != known(b[i]))):
        bad.append(f"{folder}: {len(other)} clips have another camera in the second drawing" + ("" if same_file(root, EVAL) else f", e.g. {other[:3]}"))
    time_of = lambda d, name: os.path.getmtime(os.path.join(folder, d, "videos", name))
    names = [sorted(f for f in os.listdir(os.path.join(folder, d, "videos")) if f.endswith(".mp4")) for d in ("first", "raw")]
    if names[0] != names[1]:
        bad.append(f"{folder}: {len(names[0])} first videos, but {len(names[1])} second ones, or of other clips")
    elif late := [f for f in names[0] if time_of("first", f) > time_of("raw", f)]:
        bad.append(f"{folder}: {len(late)} first videos are younger than what was drawn from them, e.g. {late[:3]}")
    return bad


def check_copied(folder, source):
    """-> problems of first drawings that were taken over from an earlier candidate (STATUS 66): the videos and what was written down about them have
    to be its files, byte for byte."""
    here, there = (os.path.join(d, "first") for d in (folder, source))
    files = {os.path.relpath(os.path.join(d, f), top) for top in (here, there) for d, _, names in os.walk(top) for f in names}
    same, *other = filecmp.cmpfiles(here, there, sorted(files), shallow=False)
    return [] if files and len(same) == len(files) else [f"{sum(map(len, other))} of {len(files)} files in {here} are not those of {there}"]


def options(flags):
    """{option: its values} of a command line. Numbers and paths may be written in more than one way."""
    out, name = {}, ""
    for x in shlex.split(flags, posix=False):
        if x.startswith("--"):
            name = x
            out[name] = []
        else:
            try:
                x = float(x)
            except ValueError:
                x = os.path.normcase(os.path.normpath(x.strip("\"'")))
            out.setdefault(name, []).append(x)
    return out


def check_run(gate, model, want, again=None, judged_only=False, finisher=None, first_from=None):
    """-> problems of a gate for a model that takes rough videos as an input: the generator must have run with the registered options alone,
    and with the network that finds the cameras which was accepted. The sets themselves do not say which one it was. With the option --judge
    alone two arms could move, which was decided against before the first video of such a model (docs/VERIFY_C3_GATE.md 9); with --ask-model
    too the model says which one does (12). again: the noise level of a second drawing (13). judged_only: see `judge`. finisher: the weights of the
    second drawing, if these are others; first_from: whose first drawings were taken over (18)"""
    from tools.verify.verify_rough import same_bytes, the_finder

    run, made = read_json(gate, "run_args.json"), read_json(gate, "full", "raw", "gen_stats.json")
    flags = f"--guidance {want['guidance']} --steps {want['steps']} --seed 0 --abs-mode auto" + " --rough-only" * bool(made["rough_only"])
    if want.get("reader"):
        flags += f" --reader {want['reader']} --reader-weight {want['reader_weight']}"
    if want.get("asked"):
        flags += " --judge j1 --ask-model"
    if want.get("solid"):
        flags += f" --solid {want['solid']}"
    if again:
        flags += f" --again {again}"
    if finisher:
        flags += f" --again-adapter {finisher}"
    registered = {"generator": "wmgen.c3.gen", "true_angles": True, "judged_only": judged_only or None}
    bad = [f"the gate ran with {k} {run.get(k)}, registered {v}" for k, v in registered.items() if run.get(k) != v]
    taken, asked = run.get("first_from") or [], first_from or []
    if len(taken) != len(asked) or not all(map(same_file, taken, asked)):
        bad.append(f"the gate took its first drawings from {taken}, registered {asked}")
    if options(run.get("gen_flags", "")) != options(flags):
        bad.append(f"the gate ran with gen_flags {run.get('gen_flags')}, registered {flags}")
    finder, beside = the_finder(), [os.path.join(os.path.dirname(m), "finder.pt") for m in (model, finisher) if m]
    return bad + [f"{f} is not the accepted network {finder}" for f in beside if not same_bytes(f, finder)]


def check_eval(sub, anchor, how_made):
    """-> (problems, facts) of the eval build. how_made: folder -> problems with how its videos were generated."""
    from tools.verify.qa_sheet import check, cv2, read_video

    bad, facts = [], {}
    videos = os.path.join(sub, "raw" if anchor == "none" else "anchor_t20", "videos")
    ids = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(EVAL, "images")))
    have = sorted(os.path.splitext(f)[0] for f in os.listdir(videos) if f.endswith(".mp4"))
    if have != ids:
        bad.append(f"{len(have)} videos for {len(ids)} eval images")
    image = lambda i: cv2.imread(os.path.join(EVAL, "images", i + ".png"))
    qa = {i: check(read_video(os.path.join(videos, i + ".mp4")), image(i)) for i in have}
    still = [i for i, r in qa.items() if r["static_video"]]
    facts["static"] = still
    facts["static_but_moving_in_submission_5"] = [
        i for i in still if not check(read_video(os.path.join(BASE, "anchor_t20", "videos", i + ".mp4")), None)["static_video"]]
    facts["lowest_frame0_psnr"] = min(r["frame0_psnr"] for r in qa.values())
    if wrong := [i for i, r in qa.items() if r["n_frames"] != 16 or r["frame0_psnr"] < 52]:  # 52.02 in every submission so far
        bad.append(f"{len(wrong)} videos without 16 frames or not starting from the input image, e.g. {wrong[:3]}")

    bad += how_made(sub)
    if anchor == "t20":
        a, b = (read_json(s, "anchor_t20", "anchor.json")["params"] for s in (sub, EARLIER))
        if a != b:
            bad.append(f"anchor settings {a}, expected {b}")

    csvs = glob.glob(os.path.join(sub, "submission*.csv"))
    if len(csvs) != 1:
        return bad + [f"{len(csvs)} CSV files in {sub}"], facts
    d, ref = pd.read_csv(csvs[0]), pd.read_csv(glob.glob(os.path.join(EARLIER, "submission*.csv"))[0])
    with open(csvs[0], "rb") as f:
        raw = f.read()
    facts.update(csv=csvs[0], bytes=len(raw), rows=len(d), sha256=hashlib.sha256(raw).hexdigest())
    keys = ["sample_id", "feature_component"]
    if list(d.columns) != list(ref.columns) or not d[keys].equals(ref[keys]):
        bad.append("CSV rows or columns differ from the accepted submission 7")
    else:
        a, b = ([np.array(json.loads(x), float) for x in t["feature_json"]] for t in (d, ref))
        if any(x.shape != y.shape or not np.isfinite(x).all() for x, y in zip(a, b)):
            bad.append("CSV holds features of another size, or non-finite ones")
        facts["rows_equal_to_submission_7"] = sum(np.array_equal(x, y) for x, y in zip(a, b))
    if os.path.getmtime(csvs[0]) < max(os.path.getmtime(os.path.join(videos, i + ".mp4")) for i in have):
        bad.append("the CSV is older than its videos")
    return bad, facts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--run", help="training run under cosmos_ac/runs whose checkpoints are averaged")
    ap.add_argument("--step", type=int, help="its last averaged checkpoint")
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--adapter", help="instead of --run and --step: the one checkpoint that is judged")
    ap.add_argument("--sweep", help="folder of the sub64 videos (g0 to g3 or g4) that chose the guidance")
    ap.add_argument("--net-blowups", action="store_true", help="registered for this candidate, as in wmgen.v5_gate")
    ap.add_argument("--expect", nargs="*", default=[], metavar="KEY=JSON", help=f"registered settings other than {SETTINGS}")
    ap.add_argument("--trained", nargs="*", default=[], metavar="KEY=JSON", help="with --adapter: registered settings of its training")
    ap.add_argument("--beat", help="an earlier candidate (verify_rough.RIVALS) that this one has to beat, see `beats`")
    ap.add_argument("--steer", nargs=2, metavar=("READER", "WEIGHT"), help="with --sweep: a motion reader pushes the sampler, but not in the sweep")
    ap.add_argument("--ask", action="store_true", help="with --sweep: the model was asked which of two arms moves, but not in the sweep")
    ap.add_argument("--again", type=float, metavar="LEVEL", help="drawn once more, larger, from this noise level on, but not in a sweep")
    ap.add_argument("--again-adapter", metavar="FILE", help="with --again: other weights draw the second time")
    ap.add_argument("--again-trained", nargs="*", default=[], metavar="KEY=JSON", help="registered settings of their training")
    ap.add_argument("--first-from", nargs=2, metavar=("GATE", "SUBMISSION"), help="with --again: the first drawings are those of this earlier candidate")
    ap.add_argument("--solid", metavar="FILE", help="this model of the arm draws the rough videos instead of capsules, but not in a sweep")
    ap.add_argument("--judged-only", action="store_true", help="the gate of a model that reads poses has not made the two sets that it does not judge")
    ap.add_argument("--beat-outside", action="store_true", help="with --beat and --sweep: T has to be lower on the 128 windows outside of SUB64 too")
    ap.add_argument("--beat-ruined", action="store_true", help=f"with --beat: at most {BEAT['ruined']} more windows may be ruined than saved")
    args = ap.parse_args()
    if (args.steer or args.ask) and not args.sweep:
        ap.error("--steer and --ask need --sweep")
    if args.steer and args.again:
        ap.error("nobody has registered videos that were steered and drawn twice")
    if (args.again_adapter or args.first_from) and not args.again:
        ap.error("--again-adapter and --first-from need --again")
    os.environ.setdefault("OMP_NUM_THREADS", "3")  # a training may need the other cores
    sys.path.insert(0, REPO)
    if args.beat:  # fail now, not at night, if nobody knows it
        from tools.verify.verify_rough import RIVALS

        rival = RIVALS[args.beat][1]
        if args.beat_outside:
            before = on_sub64(rival + "_sweep", read_json(SCORES, rival + ".json")["guidance"]["guidance"])
    tag = named(args.gate)
    want, steer, solid = {**SETTINGS, **settings(args.expect)}, pushed(*args.steer) if args.steer else {}, {}
    if args.solid:
        from tools.verify.verify_rough import sha256

        solid = {"solid": os.path.normpath(args.solid), "solid_sha256": sha256(args.solid)}
    if args.adapter:
        model, sources = args.adapter, []
    else:
        ac = os.path.join(SH, "cosmos_ac")
        steps = want["adapter_step"] = [args.step - args.every * i for i in reversed(range(args.n))]
        sources = [os.path.join(ac, "runs", args.run, f"adapter_{s:06d}.pt") for s in steps]
        model = os.path.join(ac, "soups", f"soup_mean_{args.run}_{steps[0]}-{steps[-1]}.pt")
    report = {"gate": args.gate, "state": "waiting for the gate", "problems": []}

    def save(state):
        report["state"] = state
        with open(os.path.join(SCORES, tag + ".json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
        print(state, "| problems:", report["problems"], flush=True)

    bases = baselines()  # fail now, not at night, if one is missing
    trained = trained_with(model) if args.adapter else None
    finisher = (args.again_adapter, trained_with(args.again_adapter)) if args.again_adapter else None
    pose = trained is not None and trained.get("action_input", "joints") != "joints"
    if args.judged_only and not pose:
        ap.error("--judged-only is for a model that reads poses, every set counts for the others")
    parts = {p: x for p, x in (POSE_PARTS if pose else PARTS).items() if not args.judged_only or p in ("full", "newer")}

    def made_right(folder, inputs, abs_mode, notes=None, source=None):
        how, first = {**want, "abs_mode": abs_mode}, "first" if args.again else "raw"
        bad = check_settings(folder, model, how, inputs, trained, first)
        bad += verify_which.check_asked(folder, inputs, notes, first) if args.ask else []
        bad += check_again(folder, model, how, inputs, trained, args.again, finisher) if args.again else []
        return bad + (check_copied(folder, source) if source else [])

    save("scoring what the gate has made")
    if args.sweep:
        chosen = os.path.join(args.sweep, "choice.json")
        score_ahead(args.sweep, tag, (), chosen)  # one that was made for another candidate is scored already
        wait(lambda: os.path.exists(chosen))
        time.sleep(5)
        bad, report["guidance"] = check_sweep(args.sweep, swept(args.sweep), model, want, trained)
        report["problems"] += bad
        want.update(steer, guidance=report["guidance"]["guidance"])
        if args.ask:
            from tools.verify import verify_which

            report["problems"] += verify_which.may_ask(model, want)
            want.update(verify_which.rule())
            report["asked"] = {}
        if args.beat_outside:
            report["first"] = first_look(on_sub64(swept(args.sweep), want["guidance"]), before)
        save("guidance checked, scoring what the gate has made")
    want.update(solid)
    verdict = os.path.join(args.gate, "verdict.json")
    score_ahead(args.gate, tag, parts, verdict)
    save("waiting for the gate")
    wait(lambda: os.path.exists(verdict))
    time.sleep(5)
    lead = read_json(verdict)
    judged = read_json(args.gate, "run_args.json")["soup"]
    if not same_file(judged, model):
        report["problems"].append(f"the gate judged {judged}, expected {model}")
    if sources:
        report["problems"] += check_soup(model, sources)
    report["problems"] += not_as_registered("the model was", trained, settings(args.trained))
    if finisher:
        report["problems"] += not_as_registered("the weights of the second drawing were", finisher[1], settings(args.again_trained))
    if args.first_from:
        earlier = read_json(SCORES, named(args.first_from[0]) + ".json")
        if earlier["state"] != "done" or earlier["problems"]:
            report["problems"].append(f"our check of {args.first_from[0]}, whose first drawings these are, says {earlier['state']}, problems {earlier['problems']}")
    rule = {**RULE, "net_blowups": args.net_blowups, "judged_only": args.judged_only or None}
    report["problems"] += [f"the gate used {k} {lead['thresholds'].get(k)}, registered {v}" for k, v in rule.items()
                           if lead["thresholds"].get(k) != v]
    if bool(lead["thresholds"].get("true_angles")) != pose:
        report["problems"].append(f"the gate used the rule for {'joint' if pose else 'pose'} inputs")
    sets = {}
    for part, (inputs, _, abs_mode) in parts.items():
        folder = os.path.join(args.gate, part)
        if not os.path.isdir(folder):  # a gate started from older code
            report["problems"].append(f"the gate has no {part} set")
            continue
        report["problems"] += made_right(folder, inputs, abs_mode, report["asked"].setdefault(part, {}) if args.ask else None,
                                         args.first_from and os.path.join(args.first_from[0], part))
        sets[part] = score_part(args.gate, tag, part, sets.get("full"))
    ours = report["ours"] = judge(sets, bases, args.net_blowups, pose, args.judged_only)
    arm = "raw" if ours["anchor"] == "none" else "t20"
    if (trained or {}).get("rough"):
        report["problems"] += check_run(args.gate, model, want, args.again, args.judged_only, args.again_adapter, args.first_from)
    if (trained or {}).get("rough") or args.beat:
        from tools.verify.verify_rough import beside

        report["beside"] = beside({m: sets["full"][arm, m] for m in IDMS}, f"{tag}_full_{arm}")
    gates = [g for g in ("G1", "G2", "G3") if g in ours]
    report["lead"] = {"anchor": lead["anchor_choice"]["anchor"], **{g: lead.get(g, {}).get("pass") for g in gates}, "PASS": lead["PASS"],
                      **{f"{g}_dT": {m: lead[g][m]["dT"] for m in IDMS if m in lead[g]} for g in gates if g in lead}}
    for k in ("anchor", *gates, "PASS"):
        if ours[k] != report["lead"][k]:
            report["problems"].append(f"{k}: ours {ours[k]}, lead {report['lead'][k]}")
    if not lead["PASS"]:
        save("done: the gate failed, no submission")
        return 1 if report["problems"] else 0
    if args.beat:
        d, outside = (report["beside"][args.beat][n] for n in ("192", "128"))
        lines = finishes(d, outside) if finisher else {}
        good = all(lines.values()) if finisher else beats(d, outside if args.beat_outside else None, args.beat_ruined)
        report["beats"] = {"candidate": args.beat, "limits": FINISH if finisher else BEAT, "T": d["T"]["mean"], "followed": d["followed"], "T_outside": outside["T"]["mean"],
                           "outside_counts": args.beat_outside or bool(finisher), "ruined": d["ruined"], "ruined_counts": args.beat_ruined or bool(finisher),
                           **({"lines": lines} if finisher else {}), "PASS": good}
        if not good:
            save(f"done: the gate passed, but the candidate does not beat {args.beat}, no submission")
            return 1 if report["problems"] else 0
    save("gate checked, waiting for the submission CSV")
    csv = wait(lambda: glob.glob(os.path.join(args.submission, "submission*.csv")))[0]
    size = -1
    while os.path.getsize(csv) != size:  # still being written
        size = os.path.getsize(csv)
        time.sleep(30)
    bad, report["eval"] = check_eval(args.submission, ours["anchor"], lambda folder: made_right(folder, EVAL, "auto", source=args.first_from and args.first_from[1]))
    report["problems"] += bad
    _, *other = filecmp.cmpfiles(arms_of(args.submission)[arm], BEST, os.listdir(BEST), shallow=False)
    report["eval"]["changed"] = sum(map(len, other))
    report["eval"]["sec_per_clip"] = sum(read_json(args.submission, d, "gen_stats.json")["sec_per_sample"] for d in (["first"] if args.again else []) + ["raw"])
    save("done")
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
