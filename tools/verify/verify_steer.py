"""Independent check of a steering test (docs/STATUS.md 53): a frozen motion reader pushes every step of the sampler towards the commanded
motion. Are the videos of the 64 windows of holdout_v1_sub64 better than those that the same model made with the same guidance and seed?

  python tools/verify/verify_steer.py --gate C:/Dacon/WM_Shared/c3_gates/r1n --made 1=<folder> 3=<folder>
  python tools/verify/verify_steer.py --gate C:/Dacon/WM_Shared/c3_gates/r3 --weights 3 --made 3=<folder>

--gate: the candidate without steering, whose guidance sweep verify_stage.py has checked. --made: where the videos of each strength are.
--weights: the registered strengths, for R3 the one of R1s.
The reader is the one that `verify_r3.py reader` has chosen. Writes C:/Dacon/WM_Shared/verify_scores/<gate folder>_steer.json; `weight` in it is the
strength that a candidate is made with, null for none. Exits non-zero on any problem.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from tools.verify import verify_r3 as r3
from tools.verify import verify_rough as vr
from tools.verify import verify_stage as vs

RULE = {"gain": 0.005, "errors": 1, "worse_action": 0.005, "moves": 0.9}  # those of STATUS 46 (라)


def good(d):
    """d: verify_rough.compare of the steered videos with the others. T, the mean of both IDMs, has to be lower by more than the gain and than its
    standard error, the action error of neither IDM higher by more than its limit, and nearly as much has to move."""
    return (d["n"] == 64 and d["T"]["mean"] < -RULE["gain"] and vr.surely_lower(d["T"], by=RULE["errors"])
            and all(d[f"action_{m}"]["mean"] <= RULE["worse_action"] for m in vs.IDMS) and d["movement"] >= RULE["moves"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--weights", nargs="+", default=["1", "3"])
    ap.add_argument("--made", nargs="+", required=True, metavar="WEIGHT=FOLDER")
    args = ap.parse_args()
    folders = dict(x.split("=", 1) for x in args.made)
    if set(folders) != set(args.weights):
        raise SystemExit(f"registered are the strengths {args.weights}")
    os.environ.setdefault("OMP_NUM_THREADS", "3")  # a training may need the other cores
    before, reader = vs.read_json(vs.SCORES, vs.named(args.gate) + ".json"), vs.read_json(vs.SCORES, "c3_r3_reader.json")
    guidance, path = before["guidance"]["guidance"], r3.READERS[reader["verdict"]["reader"]]
    report = {"gate": args.gate, "made": folders, "guidance": guidance, "reader": path, "rule": RULE, "problems": []}
    bad = report["problems"]
    if vr.sha256(path) != reader[reader["verdict"]["reader"]]["sha256"]:
        bad.append(f"{path} is not the reader that was measured")
    plain = vs.read_json(args.gate + "_guidance", f"g{guidance}", "raw", "gen_stats.json")  # as verify_stage.py has found it right
    model, base = plain["adapter"], vs.swept(args.gate + "_guidance")
    want = {k: plain[k] for k in ("steps", "guidance", "seed", "size", "shift", "adapter_clips", "abs_mode", "rough_only")}
    trained = vs.trained_with(model)
    ids, who = vr.clips(vs.SUB64), vr.windows()
    usual = {m: vs.table(os.path.join(vs.SCORES, f"{base}_g{guidance}_{m}_cpu.csv")) for m in vs.IDMS}
    for w, folder in folders.items():
        arm, name = f"w{w}", vs.named(args.gate) + "_steer"
        made = "raw" if os.path.isdir(os.path.join(folder, "raw")) else "."
        bad += vs.check_settings(folder, model, {**want, **vs.pushed(path, w)}, vs.SUB64, trained, made)
        found = {m: t for (_, m), t in vs.score(name, vs.SUB64, {arm: vs.arms_of(folder)["t20"]}).items()}
        d = vr.compare(found, usual, vr.readings(f"{name}_{arm}"), vr.readings(f"{base}_g{guidance}"), ids, who)
        report[arm] = {**d, "PASS": good(d)}
    report["weight"] = min((w for w in folders if report[f"w{w}"]["PASS"]), key=lambda w: report[f"w{w}"]["T"]["mean"], default=None)
    with open(os.path.join(vs.SCORES, vs.named(args.gate) + "_steer.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
