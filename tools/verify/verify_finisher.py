"""Independent check of candidate R1F (docs/STATUS.md 66): other weights, F, draw R1n's videos the second time. F has learned nothing but this step,
from pieces of the large pictures and with rough videos that show a solid model of the arm. It began with R1's last weights. The settings are written
here from the text, before the training began.

  python tools/verify/verify_finisher.py start   does F learn the registered clips with the registered settings, and none of the robots that the split
      has kept? At any time once it runs. When its last weights are there, they are looked at too
  python -m wm_ops job start --kind cpu --timeout 86400 --name verify-c3-r1f -- <py> tools/verify/verify_finisher.py gate
      tools/verify/verify_stage.py with the options of R1F: its first drawings have to be R1n's, byte for byte. Start it when F's last weights are there

Writes C:/Dacon/WM_Shared/verify_scores/c3_f_start.json, the gate c3_gates_r1f.json; exits non-zero on any problem.
"""
import argparse, json, os, sys

import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from tools.verify import verify_r1a as va, verify_rough as vr, verify_stage as vs

BEGIN, END, STEPS, LEVEL = 48000, 58000, 1250, 0.85  # the clips of R1's order that F learns, in how many steps, up to which noise level
OWN = va.CANDIDATES["S1"]  # the same model of the arm and network for its joints
TRAINED = {**va.REGISTERED, **OWN, "size": [480, 640], "window": [256, 320], "noise_below": LEVEL, "first_sample": BEGIN, "samples": END,
           "final_clips": END - BEGIN, "rough_only": 0.0, "action_dropout": 0.0}
IN_THE_END = {**TRAINED, "step": STEPS, "seen": END}
LAST = f"adapter_{END:07d}.pt"


def rate(step, clip):
    """The learning rate over its highest value: up in the first steps, and down to a tenth along a straight line over the clips of F"""
    return min(1, step / TRAINED["warmup"]) * (0.1 + 0.9 * (END - clip) / (END - BEGIN))


def check_clips(clips, episodes, held, judged):
    """-> (problems, facts) of the clips [(parquet, start)] that F learns. held: the robots that the split has kept; judged: {episode of a window of our
    judges: its windows}. Recordings that are there twice, from another camera, are counted: R1 has learned them too."""
    used = {p for p, _ in clips}
    bad = [f"there are no such episodes: {sorted(lost)[:3]}"] if (lost := used - set(episodes.index)) else []
    if of_held := [p for p in used - lost if episodes.robot[p] in held]:
        bad.append(f"{len(of_held)} episodes are of robots that the split has kept, e.g. {sorted(of_held)[:3]}")
    if used & set(judged):
        bad.append(f"windows that judge come from {len(used & set(judged))} of its episodes, e.g. {sorted(used & set(judged))[:3]}")
    twice = {p: set(same) & used for p, same in va.copies(set(judged) & set(episodes.index), episodes).items()}
    return bad, {"clips": len(clips), "episodes": len(used), "robots": episodes.robot[sorted(used - lost)].nunique(),
                 "from another camera": {"clips": sum(p in set().union(*twice.values()) for p, _ in clips),
                                         "windows": sorted(w for p, same in twice.items() if same for w in judged[p])}}


def check_errors(run, done):
    """-> (problems, facts) of what the training wrote down about every clip: its place in the order, the noise level, the error. done: has it ended?"""
    with open(os.path.join(run, "clip_errors.csv"), encoding="utf-8") as f:
        rows = np.array([line.split(",") for line in f if line.endswith("\n")], float)  # the last line may be half written
    clips, level, error = rows.T
    bad = [f"{n} clips lie outside of those that F may learn"] if (n := int(((clips < BEGIN) | (clips >= END)).sum())) else []
    if (n := int((level > LEVEL + 1e-4).sum())):  # it is written with four digits
        bad.append(f"{n} clips were learned above the noise level {LEVEL}, up to {level.max()}")
    if done and (n := END - BEGIN - len(set(clips))):
        bad.append(f"the training has ended, but {n} clips are missing")
    quarter = lambda k: round(float(error[(clips - BEGIN) // ((END - BEGIN) / 4) == k].mean()), 4)
    return bad, {"clips": len(set(clips)), "highest noise level": float(level.max()), **({"error in the first and the last quarter": [quarter(0), quarter(3)]} if done else {})}


def check_weights(path, before):
    """-> (problems, facts) of the averaged weights at the end, against those that the training began with"""
    import torch

    now, then = (torch.load(p, map_location="cpu", weights_only=False, mmap=True)["ema"] for p in (path, before))
    if {k: v.shape for k, v in now.items()} != {k: v.shape for k, v in then.items()}:
        return [f"{path} holds other tensors than {before}"], {}
    size = {k: (float((now[k].double() - v.double()).norm()), float(v.double().norm())) for k, v in then.items()}
    bad = [f"{len(odd)} tensors in {path} hold numbers that are not finite"] if (odd := [k for k, (d, _) in size.items() if not np.isfinite(d)]) else []
    if still := [k for k, (d, _) in size.items() if d == 0]:
        bad.append(f"{len(still)} of {len(size)} tensors have not changed, e.g. {still[:3]}")
    d, n = np.sqrt((np.array(list(size.values())) ** 2).sum(0))
    return bad, {"tensors": len(size), "changed by": round(float(d / n), 4)}


def start(run):
    report = {"what": "start", "problems": []}
    now, plan = va.check_training(report, run, TRAINED, va.MODELS["R1n"], va.KNOWS, BEGIN, rate), os.path.join(run, "plan.npz")
    if not vr.same_bytes(plan, os.path.join(va.R1, "plan.npz")):
        report["problems"].append("the order of the clips is not that of R1")
    split, judged = vs.read_json(va.SPLITS, "holdout_v1.json"), {}
    for name, f in va.JUDGES.items():
        for i, p in enumerate(pd.read_csv(os.path.join(va.SPLITS, f)).parquet):
            judged.setdefault(p, []).append(f"{name} {i}")
    last = os.path.join(run, LAST)
    done = os.path.exists(last)
    parts = {"shapes": va.check_shapes(run, now.get("shapes") or [os.path.join(run, "shapes")], OWN, BEGIN, END),
             "order": check_clips(va.learned(dict(np.load(plan)), BEGIN, END)[0], va.index(), set(split["val_datasets"]), judged), "errors": check_errors(run, done)}
    if done:
        report["problems"] += vs.not_as_registered("the last weights were", vs.trained_with(last), IN_THE_END)
        parts["weights"] = check_weights(last, va.MODELS["R1n"])
    for k, (bad, facts) in parts.items():
        report["problems"] += bad
        report[k] = facts
    return report


def gate(args):
    drawn = {**va.DRAWN, "adapter_clips": va.KNOWS}
    sys.argv = ["verify_stage.py", "--gate", args.gate, "--submission", args.submission, "--adapter", va.MODELS["R1n"], "--net-blowups", "--beat", "R1n", "--judged-only",
                "--again", str(LEVEL), "--again-adapter", os.path.join(args.run, LAST), "--first-from", *args.first_from,
                "--expect", *(f"{k}={json.dumps(v)}" for k, v in drawn.items() if vs.SETTINGS.get(k) != v),
                "--again-trained", *(f"{k}={json.dumps(v)}" for k, v in IN_THE_END.items())]
    return vs.main()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["start", "gate"])
    ap.add_argument("--run", default=os.path.join(va.RUNS, "f"))
    ap.add_argument("--gate", default=os.path.join(vs.SH, "c3_gates", "r1f"))
    ap.add_argument("--submission", default=os.path.join(vs.SH, "submissions", "c3_r1f"))
    ap.add_argument("--first-from", nargs=2, metavar=("GATE", "SUBMISSION"), default=[os.path.join(vs.SH, "c3_gates", "r1n"), os.path.join(vs.SH, "submissions", "c3_r1n")])
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "3")  # a training may need the other cores
    if args.what == "gate":
        return gate(args)
    report = start(args.run)
    with open(os.path.join(vs.SCORES, "c3_f_start.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
