"""Independent check of candidate R3 (docs/STATUS.md 51): R1 trained on, with a loss for the motion that a frozen network, the reader, sees in
its videos. The settings and the limits are written here from the text, before the first video of R3 was made.

  python tools/verify/verify_r3.py reader     which reader may the training use, if any? The errors of both are measured again
  python tools/verify/verify_r3.py start      has the training begun where R1 ended, with the registered settings?
  python tools/verify/verify_r3.py look       after 72,000 clips: do the videos say that the motion loss does harm?
  python tools/verify/verify_r3.py later      after 96,000 clips: is a second look needed?
  python -m wm_ops job start --kind cpu --timeout 864000 --name verify-c3-r3 -- <py> tools/verify/verify_r3.py gate
      tools/verify/verify_stage.py with the options of R3. Start it when the last adapter is there.

If a candidate of STATUS 53 (R1n, or R1s with a reader that pushes the sampler) has beaten R1 by our own check, R3 has to beat that one, and gets the
commands as numbers too. --rival R1: it has not, because the model thread's numbers say otherwise. --steer: the strength of R1s's reader, if R3 has
passed the test of steering as well (verify_steer.py).
--no-motion: for a training without the motion loss, if `reader` or `look` has said so. --run, --gate, --submission: other folders than r3.
Writes C:/Dacon/WM_Shared/verify_scores/c3_r3_<what>.json, the gate c3_gates_r3.json; exits non-zero on any problem.
"""
import argparse, glob, json, os, sys

import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from tools.verify import verify_rough as vr, verify_stage as vs

C3 = os.path.join(vs.SH, "c3")
RUN, R1 = (os.path.join(C3, "runs", name) for name in ("r3", "r1"))
READERS = {name: os.path.join(C3, "reader", f"reader_{name}.pt") for name in ("v1", "v2")}
LATENTS, READ64 = os.path.join(C3, "latents_256x320"), os.path.join(C3, "latents_sub64_256x320.pt")
PROBES = {"r3_72k": 72000, "r1_48k": 48000}  # folders of wmgen.c3.probe, and the clips of their models
LEARNED = {"minutes": "0", "pool": "16000", "seed": "0", "fix_mirrored": "True", "fix_wrist": "True", "skip_frozen": "True", "batch": "64",  # of a reader, all
           "lr": "0.001", "weight_decay": "0.05", "width": "128", "dim": "256", "blocks": "2", "layers": "2", "clean": "0.2", "move": "2", "ema": "0.999"}  # else as it comes
OWN_WAY = {"v1": {"steps": "10000", "shift": "3.0", "clips": "None"},  # (나)
           "v2": {"steps": "20000", "shift": "1.0", "clips": "[0, 62000]", "loss": "even"}}  # (사), because the first one hardly reads the gripper
FRESH = (62000, 64000)  # clips that the second reader has not learned from, but the first one has: there it has to have the lower error
END = 128000
TRAINED = {"size": [256, 320], "batch": 4, "accum": 2, "seed": 0, "rank": 64, "lr": 1e-4, "small_lr": 5e-5, "action_lr": 3e-4, "rough_lr": 1e-4,  # (가), (마)
           "warmup": 50, "samples": END, "final_clips": 16000, "shift": 5.0, "grid_prob": 0.5, "ema": 0.999, "action_dropout": 0.1, "pose_dropout": 0.0,
           "joint_prob": 0.0, "joint_weight": 0.1, "action_input": "pose:bridge_orig_lerobot:scaled:-90", "view": "ego_view", "fix_mirrored": True,
           "fix_wrist": True, "skip_frozen": True, "rough": True, "rough_dropout": 0.1, "rough_only": 0.5, "rough_start": 0.1, "arm_weight": 1.0,
           "vary": 0.0, "noise_below": 1.0, "window": None, "drawer": None, "solid": None, "joints": None}
MOTION = {"motion_loss": 0.1, "motion_noise": [0.1, 0.7]}  # and the reader that `reader` has chosen
STILL = {"motion_loss": 0.0, "motion_noise": [0.1, 0.7], "motion_reader": None}
# what need not be as in the training of R1: the registered changes, where files are, how often it saves
OWN = {"samples", "motion_loss", "motion_reader", "out", "commit", "train_root", "milestone", "change_settings", "init_adapter", "first_sample", "save_minutes"}
LIMITS = {"reader": 0.85, "T": 0.005, "visual": 0.003}  # (나): the reader's error over that of "nothing moves"; (다): how much worse the videos may be


def trained(args):
    """The settings that the training has to have. The reader is the one that our own measurement has chosen."""
    said = {} if args.no_motion else vs.read_json(vs.SCORES, "c3_r3_reader.json")["verdict"]
    return {**TRAINED, **(STILL if args.no_motion else {**MOTION, "motion_reader": READERS.get(said["reader"])})}


def log_of(run):
    with open(os.path.join(run, "log.jsonl"), encoding="utf-8") as f:
        return f.read()


def relative(commands):
    """(clips, 16, 6) commands -> the motion since the first frame, in z units, without this frame"""
    std = np.array(vs.read_json(vs.REPO, "open", "data", "train", "so100_action_statistics.json")["std"])
    z = np.asarray(commands, float) / std
    return (z - z[:, :1])[:, 1:]


def fresh_clips():
    """The saved latents and the commanded motion of the clips at the positions FRESH, without videos that stand still."""
    import torch
    from wmgen.c3.clips import frozen_clips
    from wmgen.c3.pose import Corrections

    plan, seen, latents, commands = dict(np.load(os.path.join(R1, "plan.npz"))), [], [], []
    still = frozen_clips(plan)
    for path in sorted(glob.glob(os.path.join(LATENTS, "clips_*.pt"))):
        first, last = (int(x) for x in os.path.basename(path)[6:-3].split("_"))
        if last < FRESH[0] or first >= FRESH[1]:
            continue
        shard = torch.load(path, map_location="cpu", weights_only=True)
        clips = shard["clip"].tolist()
        rows = [i for i, c in enumerate(clips) if FRESH[0] <= c < FRESH[1] and not still[c] and c not in seen]
        seen += [clips[i] for i in rows]
        latents.append(shard["latents"][rows])
        commands.append(shard["actions"][rows].float())
    told = Corrections(plan["names"], True, True)(torch.cat(commands), plan["dataset"][seen])  # as the reader has learned them
    return torch.cat(latents), relative(told.numpy())


def reads(net, x0, want, seeds):
    """The error of the motion that a reader sees behind noise of the level 0.3: the mean, that of every joint over the error of "nothing moves", and
    how much of the commanded motion it sees. x0: latents; want: the motion"""
    import torch

    seen = []
    with torch.no_grad():
        for seed in seeds:
            noise = torch.Generator().manual_seed(100 + seed)
            for x in x0.split(16):
                x = x.float()
                xt = 0.7 * x + 0.3 * torch.randn(x.shape, generator=noise)
                xt[:, :, 0] = x[:, :, 0]  # the given picture
                seen.append(net(xt, torch.full((len(x),), 0.3))[0][:, 1:].double().numpy())
    seen, want = np.concatenate(seen), np.concatenate([want] * len(seeds))
    off, still = np.abs(seen - want), np.abs(want)
    return {"0.3": float(off.mean()), "still": float(still.mean()), "error_by_joint": (off.mean((0, 1)) / still.mean((0, 1))).round(3).tolist(),
            "seen_by_joint": ((seen * want).sum((0, 1)) / (want**2).sum((0, 1))).round(3).tolist(), "clips": len(x0)}


def reader(report, args):
    """(나) and (사). Reader v2 is used if it passes both conditions, else v1 if this passes the first, else there is no motion loss."""
    import torch
    from wmgen.c3 import reader as rd

    bad, windows, there = report["problems"], pd.read_csv(os.path.join(vs.SUB64, "windows.csv")), torch.load(READ64, map_location="cpu", weights_only=False)
    told = np.stack([np.load(os.path.join(vs.SUB64, "actions", i + ".npy"))[:16] for i in windows.sample_id])
    apart = np.abs(told - there["actions"].numpy()).max((1, 2)) > 1e-3
    if there["names"] != (windows.user + "/" + windows.dataset).tolist() or apart.sum() > 1:  # hold_000132 ends with its episode: a frame earlier
        bad.append(f"the readers were judged on other windows, or on other commands in {int(apart.sum())}")
    fresh, good = fresh_clips(), {}
    for name, path in READERS.items():
        if not os.path.exists(path):
            continue
        saved = torch.load(path, map_location="cpu", weights_only=False)
        had, last = saved["args"], saved["log"][-1]
        wanted = {**LEARNED, **OWN_WAY[name]}
        bad += [f"reader {name} was trained with {k} {had.get(k)}, registered {v}" for k, v in wanted.items() if had.get(k) != v]
        for k, right in (("plan", os.path.join(R1, "plan.npz")), ("val_latents", READ64)):
            if not vs.same_file(had.get(k, ""), right):
                bad.append(f"reader {name} was trained with {k} {had.get(k)}, registered {right}")
        if had["latents"].count("Path(") != 1 or "latents_256x320" not in had["latents"]:  # the clips that R1 has learned
            bad.append(f"reader {name} has learned from {had['latents']}")
        if not last.get("final") or str(last["step"]) != wanted["steps"]:
            bad.append(f"the last line of reader {name} is {last}")
        net = rd.Reader(**saved["config"])
        net.load_state_dict(saved["ema"])
        net.eval()
        one = report[name] = {"sha256": vr.sha256(path), "lead": {k: last["val"][k] for k in ("0.3", "still")},
                              "sub64": reads(net, there["latents"], relative(there["actions"]), range(4)), "fresh": reads(net, *fresh, [0])}
        bad += [f"reader {name}: the error at {k} is {v}, ours {one['sub64'][k]:.4f}" for k, v in one["lead"].items() if abs(one["sub64"][k] - v) > 0.01]
        good[name] = one["lead"]["0.3"] <= LIMITS["reader"] * one["lead"]["still"]  # by the reader's own last line, as registered
        if good[name] != (one["sub64"]["0.3"] <= LIMITS["reader"] * one["sub64"]["still"]):
            bad.append(f"reader {name}: by our own errors the answer to the first condition is another one")
    if good.get("v2"):
        good["v2"] = report["v2"]["fresh"]["0.3"] < report["v1"]["fresh"]["0.3"]
    report["verdict"] = {"reader": next((name for name in ("v2", "v1") if good.get(name)), None)}


def start(report, args):
    bad, now, before = report["problems"], vs.read_json(args.run, "config.json"), vs.trained_with(os.path.join(R1, "adapter_0064000.pt"))
    bad += [f"the training runs with {k} {now.get(k)}, registered {v}" for k, v in trained(args).items() if now.get(k) != v]
    bad += [f"the training runs with {k} {v}, R1 had {before.get(k)}" for k, v in now.items() if k not in OWN and v != before.get(k)]
    for name in ("plan.npz", "finder.pt"):
        if not vr.same_bytes(os.path.join(args.run, name), os.path.join(R1, name)):
            bad.append(f"{name} is not that of R1")
    old, new = log_of(R1), log_of(args.run)
    if not new.startswith(old):
        bad.append("the log does not go on from that of R1")
    began = [r["from_clip"] for r in map(json.loads, new[len(old) :].splitlines()) if "from_clip" in r]
    report["began_at"] = began
    if not began or began[0] != 64000 or began != sorted(began):
        bad.append(f"the training began at the clips {began}, not at the end of R1")
    if not args.no_motion:
        said = vs.read_json(vs.SCORES, "c3_r3_reader.json")
        name = said["verdict"]["reader"]
        if name is None or said[name]["sha256"] != vr.sha256(READERS[name]):
            bad.append("the reader is not the one that was measured and accepted")


def look(report, args):
    bad, ids, scores = report["problems"], vr.clips(vs.SUB64), {}
    for name, clips in PROBES.items():
        folder, model = os.path.join(C3, "probe", name), os.path.join(args.run if name[:2] == "r3" else R1, f"adapter_{clips:07d}.pt")
        want = {**vs.SETTINGS, "guidance": 0, "size": [256, 320], "shift": 5.0, "adapter_clips": clips, "abs_mode": "auto", "rough_only": False}
        made_by = vs.trained_with(model)
        bad += vs.check_settings(os.path.join(folder, "g0"), model, want, vs.SUB64, made_by)
        if name[:2] == "r3":
            wanted = {**trained(args), "seen": clips, "step": 6000 + (clips - 64000) // 8}
            bad += [f"{model} was trained with {k} {made_by.get(k)}, registered {v}" for k, v in wanted.items() if made_by.get(k) != v]
        scores[name] = {m: t for (_, m), t in vs.score(f"c3_probe_{name}", vs.SUB64, {"g0": vs.arms_of(os.path.join(folder, "g0"))["t20"]}).items()}
        lead = pd.read_csv(os.path.join(folder, "summary.csv"), index_col=0)
        for m, t in scores[name].items():
            ours, theirs = float(t["T"].mean()), float(lead.loc[f"g0 t20 {m}", "T"])
            report.setdefault("T", {})[f"{name} {m}"] = {"ours": ours, "lead": theirs}
            if abs(ours - theirs) > vs.SAME_SCORE:
                bad.append(f"{name}: T by {m} is {theirs}, ours {ours:.4f}")
    who, read = vr.windows(), lambda name: vr.readings(name + "_g0")
    d = report["against_r1_48k"] = vr.compare(scores["r3_72k"], scores["r1_48k"], read("c3_probe_r3_72k"), read("c3_probe_r1_48k"), ids, who)
    harm = d["T"]["mean"] > LIMITS["T"] or d["visual"]["mean"] > LIMITS["visual"]
    report["verdict"] = {"motion loss": not harm}
    end = {m: vs.table(os.path.join(vs.SCORES, f"c3_gates_r1_sweep_g0_{m}_cpu.csv")) for m in vs.IDMS}  # it had learned with falling rates, and got no numbers here
    report["against_the_end_of_r1"] = vr.compare(scores["r3_72k"], end, read("c3_probe_r3_72k"), read("c3_gates_r1_sweep"), ids, who)


def later(report, args):
    now, then = vr.validation(args.run, 96000), vr.validation(R1, 48000)
    report.update(now=now, r1_at_48000=then, verdict={"second look": now["act"] > then["act"]})


def beaten(name):
    """Has this candidate beaten R1 by our own check?"""
    path = os.path.join(vs.SCORES, vr.RIVALS[name][1] + ".json")
    return os.path.exists(path) and vs.read_json(path).get("beats", {}).get("PASS", False)


def gate(args):
    wanted, better = {**trained(args), "step": 14000, "seen": END}, [name for name in ("R1s", "R1n") if beaten(name)]  # only one of them is judged
    rival = args.rival or [*better, "R1"][0]
    if args.steer and rival != "R1s":
        raise SystemExit("R3 is steered only if R1s has beaten R1")
    steer = ["--steer", READERS[vs.read_json(vs.SCORES, "c3_r3_reader.json")["verdict"]["reader"]], args.steer] if args.steer else []
    sys.argv = ["verify_stage.py", "--gate", args.gate, "--submission", args.submission, "--adapter", os.path.join(args.run, f"adapter_{END:07d}.pt"),
                "--sweep", args.gate + "_guidance", "--net-blowups", "--beat", rival, *steer, "--expect", "size=[256, 320]", "shift=5.0", f"adapter_clips={END}",
                *["rough_only=false"] * (rival != "R1"), "--trained", *(f"{k}={json.dumps(v)}" for k, v in wanted.items())]
    return vs.main()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["reader", "start", "look", "later", "gate"])
    ap.add_argument("--no-motion", action="store_true")
    ap.add_argument("--rival", choices=["R1"])
    ap.add_argument("--steer", metavar="WEIGHT")
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--gate", default=os.path.join(vs.SH, "c3_gates", "r3"))
    ap.add_argument("--submission", default=os.path.join(vs.SH, "submissions", "c3_r3"))
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "3")  # a training may need the other cores
    if args.what == "gate":
        return gate(args)
    report = {"what": args.what, "run": args.run, "limits": LIMITS, "problems": []}
    {"reader": reader, "start": start, "look": look, "later": later}[args.what](report, args)
    with open(os.path.join(vs.SCORES, f"c3_r3_{args.what}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
