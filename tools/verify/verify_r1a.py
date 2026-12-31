"""Independent check of candidate R1a (docs/STATUS.md 61): the end of the training of R1 once more, from its weights after 48,000 clips, with the
clips of all provided robots. The settings and the limits are written here from the text, before the training began.

  python tools/verify/verify_r1a.py windows   are the 50 windows of robots that R1 has learned new to it, and as their list says?
  python tools/verify/verify_r1a.py start     does the training learn the registered clips, with the settings of R1? At any time once it runs
  python tools/verify/verify_r1a.py strange   are the same 50 windows in other colours strange to R1n? It decides nothing, but has to be known
  python tools/verify/verify_r1a.py look      1: does R1a draw these 100 windows as well as R1n?
  python -m wm_ops job start --kind cpu --timeout 86400 --name verify-c3-r1a -- <py> tools/verify/verify_r1a.py gate [--again 0.85]
      2 and 3: tools/verify/verify_stage.py with the options of R1a. --again: the noise level of R1n, if it was drawn twice (STATUS 60)

Some recordings are there twice, with the same commands and another camera (docs/DATA_ANALYSIS.md). Those of the episodes that have to stay
unseen are looked for by their commands, and have to stay unseen too.
Writes C:/Dacon/WM_Shared/verify_scores/c3_r1a_<what>.json, the gate c3_gates_r1a.json; exits non-zero on any problem.
"""
import argparse, json, os, sys

import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from tools.verify import verify_r3 as r3, verify_rough as vr, verify_stage as vs

R1, RUN = r3.R1, os.path.join(r3.C3, "runs", "r1a")
SEEN = os.path.join(r3.C3, "seen")
SETS = {"learned": "set50", "changed": "set50c"}  # the windows as they are, and in other colours and from another camera
CHANGES = "1d2853496139"  # the sha256 of the list of these changes begins like this
KNOWS, BEGIN, TOTAL, NEW, UNSEEN = 64000, 48000, 16000, 5287, 233  # clips that R1n has learned, where R1a goes on, how many, of the 12 robots; episodes left out
STEPS = TOTAL // 8
FRAMES = 17  # of a clip: the given picture and 16 more
SPLITS = os.path.join(vs.REPO, "configs", "splits")
JUDGES = {"holdout": "holdout_v1_val_windows.csv", "learned": "learned_v1_windows.csv"}
REGISTERED = {**r3.TRAINED, **r3.STILL, "samples": TOTAL, "first_sample": 0}
FREE = {"init_adapter", "out", "commit", "train_root", "mirror", "mirror_keep", "save_latents", "read_latents", "save_minutes", "milestone", "change_settings",
        "max_hours", "store", "slots", "keep", "reserve_gib", "workers", "val_every", "val_clips", "val_reader"}  # where files are, how fast it runs, how often it looks
MODELS = {"R1n": os.path.join(R1, f"adapter_{KNOWS:07d}.pt"), "R1a": os.path.join(RUN, f"adapter_{TOTAL:07d}.pt")}
DRAWN = {**vs.SETTINGS, "guidance": 2, "size": [256, 320], "shift": 5.0, "rough_only": False}  # once, also if the gate's videos are drawn twice
LIMITS = {"T": 0.005, "followed": 0.95, "ruined": 2, "strange": 0.005}


def index():
    """Every provided training episode: parquet, rows, robot (our own index, tools/data_index)."""
    e = pd.read_parquet(os.path.join(vs.SH, "data_index", "episodes.parquet"))
    return pd.DataFrame({"rows": e.rows.to_numpy(), "robot": (e.user + "/" + e.dataset).to_numpy(), "video": e.video.to_numpy()}, index=e.parquet.astype(str))


def commands(parquet):
    a = pd.read_parquet(os.path.join(vs.REPO, "open", "data", "train", parquet), columns=["action"])["action"]
    return np.stack(a.to_numpy()).astype(float)


def copies(episodes, among):
    """{episode: other episodes with the same commands}, where there are any"""
    known, out = {}, {}
    read = lambda p: known[p] if p in known else known.setdefault(p, commands(p))
    for p in sorted(episodes):
        same = [q for q in among.index[among.rows == among.rows[p]] if q != p and np.abs(read(q) - read(p)).mean() < 0.05]  # degrees
        if same:
            out[p] = same
    return out


def learned(plan, first, last):
    """The clips of an order as [(parquet, start)], and their episodes"""
    parquet = plan["parquet"].astype(str)[plan["episode"][first:last]]
    return list(zip(parquet.tolist(), plan["start"][first:last].tolist())), set(parquet.tolist())


def check_windows(table, plan, seen, episodes, robots, frozen, std, judged=()):
    """Problems of the windows of learned robots. robots: those that R1 has learned; judged: episodes that our motion judges have learned."""
    bad, (_, used) = [], learned(plan, 0, seen)
    if table.parquet.duplicated().any():
        bad.append("two windows come from one episode")
    twice = copies(set(table.parquet) & set(episodes.index), episodes)
    for r in table.itertuples():
        say = lambda what: bad.append(f"{r.parquet} from frame {r.start_frame}: {what}")
        if r.parquet not in episodes.index:
            say("there is no such episode")
            continue
        if r.parquet in used:
            say("R1 has learned from this episode")
        if used & set(twice.get(r.parquet, [])):
            say(f"R1 has learned a copy of this episode: {sorted(used & set(twice[r.parquet]))}")
        if f"{r.user}__{r.dataset}__{r.episode_index:06d}" in judged:
            say("our motion judges have learned from this episode")
        if f"{r.user}/{r.dataset}" != episodes.robot[r.parquet] or episodes.robot[r.parquet] not in robots:
            say("it is not of a robot that R1 has learned")
        if r.video != episodes.video[r.parquet] or r.video in frozen:
            say("its video is another one, or stands still")
        a = commands(r.parquet)[r.start_frame : r.start_frame + 16]
        if len(a) < 16 or r.start_frame % 4:
            say("it does not lie in its episode")
        elif abs((np.abs(a - a[0]) / std).mean(1).max() - r.max_motion_z) > 1e-3 or r.max_motion_z < 0.05:
            say("its commands move by another amount than the list says")
    return bad


def check_order(new, old, seen, total, fresh, out, episodes, held):
    """-> (problems, what the order would teach). The model has learned the first `seen` clips of the order `old`; `total` clips follow, `fresh` of
    them of the robots that the split had kept (`held`), the others the next ones of the old order. out: episodes that stay unseen."""
    clips, used = learned(new, 0, None)
    robot, bad = new["names"].astype(str)[new["dataset"]], []
    if len(clips) != total or len(new["start"]) != total or len(robot) != total:
        bad.append(f"the order has {len(clips)} clips, registered {total}")
    lost = used - set(episodes.index)
    if lost:
        return bad + [f"there are no such episodes: {sorted(lost)[:3]}"], {}
    if any(episodes.robot[p] != r for (p, _), r in zip(clips, robot)):
        bad.append("clips are not of the robot that the order says")
    if any(s < 0 or s + FRAMES > episodes.rows[p] for p, s in clips):
        bad.append("clips do not lie in their episodes")
    if used & out:
        bad.append(f"{sum(p in out for p, _ in clips)} clips come from {len(used & out)} episodes that have to stay unseen: {sorted(used & out)[:3]}")
    before, _ = learned(old, 0, seen)
    if set(before) & set(clips):
        bad.append(f"{len(set(before) & set(clips))} clips were already learned")
    is_new = np.isin(robot, sorted(held))
    follow = [c for c in learned(old, seen, None)[0] if c[0] not in out][: int((~is_new).sum())]
    if [c for c, n in zip(clips, is_new) if not n] != follow:
        bad.append("the clips of the robots that R1 knows are not the next ones of its order")
    count = pd.Series(robot).value_counts()
    per_robot = {k: int(count.get(k, 0)) for k in sorted(held)}
    if is_new.sum() != fresh or min(per_robot.values()) == 0:
        bad.append(f"{int(is_new.sum())} clips are of the {len(held)} new robots, registered {fresh}: {per_robot}")
    each = [int(is_new[k : k + total // 4].sum()) for k in range(0, total, max(total // 4, 1))]
    return bad, {"clips": len(clips), "of new robots": int(is_new.sum()), "of new robots in each quarter": each, "new robots": per_robot,
                 "clips of a robot that R1 knows, median": float(count[~count.index.isin(held)].median())}


def windows(report, args):
    tables, split = {k: pd.read_csv(os.path.join(SPLITS, f)) for k, f in JUDGES.items()}, vs.read_json(SPLITS, "holdout_v1.json")
    std = np.array(vs.read_json(vs.REPO, "open", "data", "train", "so100_action_statistics.json")["std"])
    frozen, cache = set(vs.read_json(vs.REPO, "configs", "frozen_videos.json")["videos"]), vs.read_json(vs.SH, "idm_cache", "manifest.json")
    report.update(windows=len(tables["learned"]), robots=int(tables["learned"].groupby(["user", "dataset"]).ngroups))
    report["problems"] += check_windows(tables["learned"], dict(np.load(os.path.join(R1, "plan.npz"))), KNOWS, index(), set(split["train_datasets"]),
                                        frozen, std, {*cache["train"], *cache["valtrain"]})


def log_of(run):
    with open(os.path.join(run, "log.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.endswith("\n")]  # the last line may be half written


def rate(step, clip):
    """The learning rate over its highest value: up in the first steps, and down to a tenth along a straight line over all clips"""
    return min(1, step / REGISTERED["warmup"]) * (0.1 + 0.9 * (TOTAL - clip) / TOTAL)


def start(report, args):
    bad, now, before = report["problems"], vs.read_json(args.run, "config.json"), vs.read_json(R1, "config.json")
    bad += [f"the training runs with {k} {now.get(k)}, registered {v}" for k, v in REGISTERED.items() if now.get(k) != v]
    bad += [f"the training runs with {k} {v}, R1 had {before.get(k)}" for k, v in now.items() if k not in {*REGISTERED, *FREE} and v != before.get(k)]
    first = os.path.join(R1, f"adapter_{BEGIN:07d}.pt")
    if not vs.same_file(now.get("init_adapter") or "", first) or vs.trained_with(first)["seen"] != BEGIN:
        bad.append(f"the training began with {now.get('init_adapter')}, registered {first}")
    if not vr.same_bytes(os.path.join(args.run, "finder.pt"), os.path.join(R1, "finder.pt")):
        bad.append("finder.pt is not that of R1")
    log = log_of(args.run)
    report["began_at"], report["learned"] = [r["from_clip"] for r in log if "from_clip" in r], max([r.get("clip", 0) for r in log], default=0)
    if report["began_at"][:1] != [0] or report["began_at"] != sorted(report["began_at"]):
        bad.append(f"the training began at the clips {report['began_at']}, not at the first one of its order")
    if off := [(r["clip"], r["lr_scale"]) for r in log if "lr_scale" in r and abs(r["lr_scale"] - rate(r["step"], r["clip"])) > 0.002]:
        bad.append(f"the learning rate is another one at {len(off)} places, e.g. {off[0][1]} times its highest value after {off[0][0]} clips")
    episodes, judges = index(), {p for f in JUDGES.values() for p in pd.read_csv(os.path.join(SPLITS, f)).parquet}
    out = judges | {q for same in copies(judges, episodes).values() for q in same}
    if len(out) != UNSEEN:
        bad.append(f"{len(out)} episodes have to stay unseen by our count, registered {UNSEEN}")
    order, old = (dict(np.load(os.path.join(run, "plan.npz"))) for run in (args.run, R1))
    more, report["order"] = check_order(order, old, BEGIN, TOTAL, NEW, out, episodes, set(vs.read_json(SPLITS, "holdout_v1.json")["val_datasets"]))
    bad += more


def of_set(label):
    """-> (the folder of a set, its list of windows)"""
    root = os.path.join(SEEN, SETS[label])
    return root, pd.read_csv(os.path.join(root, "windows.csv"))


def made_by(model, label):
    """The folder of a model's videos of a set, as the model thread names it"""
    return os.path.join(SEEN, f"{SETS[label]}_{os.path.splitext(os.path.basename(model))[0]}_g{DRAWN['guidance']}")


def told():
    """The commanded motion of the 100 windows since their first frames, and whose they are. The two sets have the same names for their windows, so
    here the name of the set stands before them."""
    std, moves, who = np.array(vs.read_json(vs.REPO, "open", "data", "train", "so100_action_statistics.json")["std"]), {}, {}
    for label in SETS:
        root, table = of_set(label)
        for r in table.itertuples():
            a = np.load(os.path.join(root, "actions", r.sample_id + ".npy"))[:16] / std
            moves[f"{label} {r.sample_id}"] = a - a[:1]
            who[f"{label} {r.sample_id}"] = {"robot": f"{r.user}/{r.dataset}", "user": r.user, "episode": r.parquet}
    return moves, pd.DataFrame.from_dict(who, orient="index")


def drawn(report, name, run=None):
    """-> ({idm: table}, readings): our scores of a model's videos of the 100 windows, after the t20 anchor. Their settings are checked."""
    model = os.path.join(run, os.path.basename(MODELS[name])) if run else MODELS[name]
    trained, tables, read = vs.trained_with(model), {m: [] for m in vs.IDMS}, {}
    if name == "R1a":
        report["problems"] += [f"R1a was trained with {k} {trained.get(k)}, registered {v}" for k, v in {**REGISTERED, "step": STEPS, "seen": TOTAL}.items() if trained.get(k) != v]
    for label, folder in SETS.items():
        made, tag = made_by(model, label), f"c3_seen_{folder}_{name.lower()}"
        want = {**DRAWN, "adapter_clips": trained["seen"], "abs_mode": "auto"}
        report["problems"] += vs.check_settings(made, model, want, of_set(label)[0], trained)
        for (_, m), t in vs.score(tag, of_set(label)[0], {"t20": vs.arms_of(made)["t20"]}).items():
            tables[m].append(t.rename(index=lambda i: f"{label} {i}"))
            lead = os.path.join(made, f"scores_{m}.csv")
            if os.path.exists(lead) and abs(gap := float(vs.table(lead)["T"].mean() - t["T"].mean())) > vs.SAME_SCORE:
                report["problems"].append(f"{made}: T by {m} is {gap:+.4f} from ours")
        read.update({f"{label} {i}": v for i, v in vr.readings(f"{tag}_t20").items()})
    return {m: pd.concat(t) for m, t in tables.items()}, read


def look(report, args):
    """Condition 1. T is the mean of both IDMs, the difference that of R1a less R1n. Standard errors are written down, but do not count."""
    if not vr.sha256(os.path.join(of_set("changed")[0], "windows.csv")).startswith(CHANGES):
        report["problems"].append("the changed windows are not the registered ones")
    (a, read_a), (n, read_n), (moves, who) = drawn(report, "R1a", args.run), drawn(report, "R1n"), told()
    if len(who) != 100 or who.episode.nunique() != 50:
        report["problems"].append(f"{len(who)} windows of {who.episode.nunique()} episodes, registered 100 of 50")
    for part, ids in (("all", list(who.index)), *((k, [i for i in who.index if i.startswith(k + " ")]) for k in SETS)):
        report[part] = vr.compare(a, n, read_a, read_n, ids, who, np.stack([moves[i] for i in ids]))
    d, changed = report["all"], report["changed"]
    lines = {"T of all": d["T"]["mean"] < LIMITS["T"], "T of the changed ones": changed["T"]["mean"] < LIMITS["T"],
             "followed": d["followed"] >= LIMITS["followed"], "ruined": d["ruined"] <= LIMITS["ruined"]}
    report["verdict"] = {**lines, "PASS": all(lines.values())}


def strange(report, args):
    """R1n's videos of the windows as they are, changed just as the true ones were, are what it would draw of the changed windows if their looks
    did not matter to it. What it has drawn has to be worse than that."""
    from pathlib import Path

    from tools.verify.feature_scores import read_video
    from wmgen.c3.vary import Change
    from wmgen.video_io import write_mp4

    n, _ = drawn(report, "R1n")
    (plain, _), (root, table) = of_set("learned"), of_set("changed")
    videos, folder, other = vs.arms_of(made_by(MODELS["R1n"], "learned"))["t20"], Path(args.keep) / "videos", []
    video = lambda *path: np.stack(read_video(os.path.join(*path)))
    value = lambda x: tuple(json.loads(x)) if isinstance(x, str) else x
    for r in table.itertuples():
        change, name = Change(**{k: value(getattr(r, k)) for k in Change.__dataclass_fields__}), r.sample_id + ".mp4"
        if np.abs(change.frames(video(plain, "gt_videos", name)).astype(int) - video(root, "gt_videos", name)).mean() > 1:  # of 255; 0.45 at most
            other.append(r.sample_id)
        if not (folder / name).exists():
            write_mp4(change.frames(video(videos, name)), folder / name)
    if other:
        report["problems"].append(f"the true videos of {len(other)} changed windows are not changed as their list says, e.g. {other[:3]}")
    known = vs.score("c3_seen_set50c_r1n_changed", root, {"t20": str(folder)})
    mean = lambda tables, label="": sum(t["T"][t.index.str.startswith(label)] for t in tables) / len(vs.IDMS)
    plainly, here, there = mean(n.values(), "learned "), mean(n.values(), "changed "), mean(known.values())
    d = here - there.rename(index=lambda i: "changed " + i)
    report["T"] = {"as they are": float(plainly.mean()), "changed": float(here.mean()), "changed, if their looks did not matter": float(there.mean())}
    report["verdict"] = {"windows": int(d.notna().sum()), "worse by": float(d.mean(skipna=False)), "se": float(d.std() / len(d) ** 0.5),
                         "strange": bool(d.mean(skipna=False) > LIMITS["strange"])}


def gate(args):
    trained = {**REGISTERED, "step": STEPS, "seen": TOTAL}
    sys.argv = ["verify_stage.py", "--gate", args.gate, "--submission", args.submission, "--adapter", os.path.join(args.run, os.path.basename(MODELS["R1a"])),
                "--net-blowups", "--beat", "R1n", "--beat-ruined", *(["--again", args.again] if args.again else []),
                "--expect", *(f"{k}={json.dumps(v)}" for k, v in {**DRAWN, "adapter_clips": TOTAL}.items() if vs.SETTINGS.get(k) != v),
                "--trained", *(f"{k}={json.dumps(v)}" for k, v in trained.items())]
    return vs.main()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["windows", "start", "strange", "look", "gate"])
    ap.add_argument("--again", metavar="LEVEL")
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--gate", default=os.path.join(vs.SH, "c3_gates", "r1a"))
    ap.add_argument("--submission", default=os.path.join(vs.SH, "submissions", "c3_r1a"))
    ap.add_argument("--keep", default=os.path.join(vs.SH, "verify_qa", "r1n_changed"), help="with strange: where the changed videos go")
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "3")  # a training may need the other cores
    if args.what == "gate":
        return gate(args)
    report = {"what": args.what, "problems": []}
    {"windows": windows, "start": start, "strange": strange, "look": look}[args.what](report, args)
    with open(os.path.join(vs.SCORES, f"c3_r1a_{args.what}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
