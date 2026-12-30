"""Independent check of candidate R3 (docs/STATUS.md 51): R1 trained on, with a loss for the motion that a frozen network, the reader, sees in
its videos. The settings and the limits are written here from the text, before the first video of R3 was made.

  python tools/verify/verify_r3.py reader     may the training use the reader? Its errors on the 64 windows are measured again
  python tools/verify/verify_r3.py start      has the training begun where R1 ended, with the registered settings?
  python tools/verify/verify_r3.py look       after 72,000 clips: do the videos say that the motion loss does harm?
  python tools/verify/verify_r3.py later      after 96,000 clips: is a second look needed?
  python -m wm_ops job start --kind cpu --timeout 864000 --name verify-c3-r3 -- <py> tools/verify/verify_r3.py gate
      tools/verify/verify_stage.py with the options of R3. Start it when the last adapter is there.

--no-motion: for a training without the motion loss, if `reader` or `look` has said so. --run, --gate, --submission: other folders than r3.
Writes C:/Dacon/WM_Shared/verify_scores/c3_r3_<what>.json, the gate c3_gates_r3.json; exits non-zero on any problem.
"""
import argparse, json, os, sys

import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from tools.verify import verify_rough as vr, verify_stage as vs

C3 = os.path.join(vs.SH, "c3")
RUN, R1 = (os.path.join(C3, "runs", name) for name in ("r3", "r1"))
READER, READ64 = os.path.join(C3, "reader", "reader_v1.pt"), os.path.join(C3, "latents_sub64_256x320.pt")
PROBES = {"r3_72k": 72000, "r1_48k": 48000}  # folders of wmgen.c3.probe, and the clips of their models
LEARNED = {"steps": "10000", "minutes": "0", "pool": "16000", "seed": "0", "fix_mirrored": "True", "fix_wrist": "True", "skip_frozen": "True",  # (나): the reader's
           "clips": "None", "batch": "64", "lr": "0.001", "weight_decay": "0.05", "width": "128", "dim": "256", "blocks": "2", "layers": "2",  # training, all
           "shift": "3.0", "clean": "0.2", "move": "2", "ema": "0.999"}  # else as it comes
END = 128000
TRAINED = {"size": [256, 320], "batch": 4, "accum": 2, "seed": 0, "rank": 64, "lr": 1e-4, "small_lr": 5e-5, "action_lr": 3e-4, "rough_lr": 1e-4,  # (가), (마)
           "warmup": 50, "samples": END, "final_clips": 16000, "shift": 5.0, "grid_prob": 0.5, "ema": 0.999, "action_dropout": 0.1, "pose_dropout": 0.0,
           "joint_prob": 0.0, "joint_weight": 0.1, "action_input": "pose:bridge_orig_lerobot:scaled:-90", "view": "ego_view", "fix_mirrored": True,
           "fix_wrist": True, "skip_frozen": True, "rough": True, "rough_dropout": 0.1, "rough_only": 0.5, "rough_start": 0.1, "drawer": None}
MOTION = {"motion_loss": 0.1, "motion_noise": [0.1, 0.7], "motion_reader": READER}
STILL = {"motion_loss": 0.0, "motion_noise": [0.1, 0.7], "motion_reader": None}
# what need not be as in the training of R1: the registered changes, where files are, how often it saves
OWN = {"samples", "motion_loss", "motion_reader", "out", "commit", "train_root", "milestone", "change_settings", "init_adapter", "first_sample", "save_minutes"}
LIMITS = {"reader": 0.85, "T": 0.005, "visual": 0.003}  # (나): the reader's error over that of "nothing moves"; (다): how much worse the videos may be


def trained(args):
    return {**TRAINED, **(STILL if args.no_motion else MOTION)}


def log_of(run):
    with open(os.path.join(run, "log.jsonl"), encoding="utf-8") as f:
        return f.read()


def reader(report, args):
    import torch
    from wmgen.c3 import reader as rd

    bad, saved = report["problems"], torch.load(READER, map_location="cpu", weights_only=False)
    bad += [f"the reader was trained with {k} {saved['args'].get(k)}, registered {v}" for k, v in LEARNED.items() if saved["args"].get(k) != v]
    for k, path in (("plan", os.path.join(R1, "plan.npz")), ("val_latents", READ64)):
        if not vs.same_file(saved["args"].get(k, ""), path):
            bad.append(f"the reader was trained with {k} {saved['args'].get(k)}, registered {path}")
    if saved["args"]["latents"].count("Path(") != 1 or "latents_256x320" not in saved["args"]["latents"]:  # the clips that R1 has learned
        bad.append(f"the reader has learned from {saved['args']['latents']}")
    last = saved["log"][-1]
    if not last.get("final") or last["step"] != 10000:
        bad.append(f"the reader's last line is {last}")
    windows, there = pd.read_csv(os.path.join(vs.SUB64, "windows.csv")), torch.load(READ64, map_location="cpu", weights_only=False)
    std = np.array(vs.read_json(vs.REPO, "open", "data", "train", "so100_action_statistics.json")["std"])
    told = np.stack([np.load(os.path.join(vs.SUB64, "actions", i + ".npy"))[:16] for i in windows.sample_id])
    apart = np.abs(told - there["actions"].numpy()).max((1, 2)) > 1e-3
    if there["names"] != (windows.user + "/" + windows.dataset).tolist() or apart.sum() > 1:  # hold_000132 ends with its episode: a frame earlier
        bad.append(f"the reader was judged on other windows, or on other commands in {int(apart.sum())}")
    net = rd.Reader(**saved["config"])
    net.load_state_dict(saved["ema"])
    net.eval()
    x0, want = there["latents"].float(), there["actions"].numpy().astype(float) / std
    want, errors = (want - want[:, :1])[:, 1:], []
    with torch.no_grad():
        for seed in range(4):
            noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(100 + seed))
            xt = 0.7 * x0 + 0.3 * noise
            xt[:, :, 0] = x0[:, :, 0]  # the given picture
            read = torch.cat([net(x, torch.full((len(x),), 0.3))[0] for x in xt.split(8)]).double().numpy()
            errors.append(float(np.abs(read[:, 1:] - want).mean()))
    ours, theirs = {"0.3": float(np.mean(errors)), "still": float(np.abs(want).mean())}, {k: last["val"][k] for k in ("0.3", "still")}
    report.update(ours={**ours, "by_noise": errors, "share": ours["0.3"] / ours["still"]}, lead={**theirs, "share": theirs["0.3"] / theirs["still"]})
    report["verdict"] = {"motion loss": theirs["0.3"] <= LIMITS["reader"] * theirs["still"]}  # by the reader's own last line, as registered
    bad += [f"the reader's error at {k} is {theirs[k]}, ours {v:.4f}" for k, v in ours.items() if abs(theirs[k] - v) > 0.01]
    if (ours["0.3"] <= LIMITS["reader"] * ours["still"]) != report["verdict"]["motion loss"]:
        bad.append("by our own errors the answer is another one")
    report["sha256"] = vr.sha256(READER)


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
        if not said["verdict"]["motion loss"] or said["sha256"] != vr.sha256(READER):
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


def gate(args):
    wanted = {**trained(args), "step": 14000, "seen": END}
    sys.argv = ["verify_stage.py", "--gate", args.gate, "--submission", args.submission, "--adapter", os.path.join(args.run, f"adapter_{END:07d}.pt"),
                "--sweep", args.gate + "_guidance", "--net-blowups", "--beat", "R1", "--expect", "size=[256, 320]", "shift=5.0", f"adapter_clips={END}",
                "--trained", *(f"{k}={json.dumps(v)}" for k, v in wanted.items())]
    return vs.main()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["reader", "start", "look", "later", "gate"])
    ap.add_argument("--no-motion", action="store_true")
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
