"""Independent check of one v5 stage before anyone uploads it (rule: docs/STATUS.md 23 and 25). Meant as a runner CPU job,
since the gates end at night.

1. Waits for the gate's verdict.json, then scores the same holdout videos on the CPU with our own code path
   (tools/verify/score_arms.py, about 40 minutes) and applies the pre-registered rule again, written here from the text.
2. Checks that the averaged model is the mean of the run's last checkpoints.
3. If the gate passed, waits for the submission CSV and checks the eval videos, the generation settings and the CSV's
   format. The eval videos are never scored.

  python -m wm_ops job start --kind cpu --timeout 216000 --name verify-v5u-24k -- <py> tools/verify/verify_stage.py \
      --gate C:/Dacon/WM_Shared/v5_gates_24k --submission C:/Dacon/WM_Shared/submissions/sub8 --run v5u --step 24000
Writes C:/Dacon/WM_Shared/verify_scores/<gate folder>.json after each part; exits non-zero if there is any problem.
"""
import argparse, glob, hashlib, json, os, subprocess, sys, time

import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
SH = r"C:\Dacon\WM_Shared"
SCORES = os.path.join(SH, "verify_scores")
FULL, SUB64 = os.path.join(SH, "holdout_v1"), os.path.join(SH, "holdout_v1_sub64")
EVAL = os.path.join(REPO, "open", "data", "eval")
EARLIER = os.path.join(SH, "submissions", "sub7")  # same pipeline, accepted by the board: reference for routing and CSV format
BASE = os.path.join(SH, "submissions", "sub5")  # what the candidate has to beat
IDMS = ("idm_v2", "idm_v1")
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
    """1 to 3 scoring processes of about 2.7 GB each, leaving 4 GB: a GPU job usually shares the PC."""
    import psutil

    return max(1, min(3, int((psutil.virtual_memory().available / 2**30 - 4) // 2.7)))


def score(prefix, holdout, arms, threads=3):
    """-> {(arm, idm): per-window table}, computed by parallel score_arms processes."""
    shards = free_shards()
    cmd = [sys.executable, os.path.join(HERE, "score_arms.py"), "--holdout", holdout, "--prefix", prefix, "--threads", str(threads)]
    cmd += [f"--arm={a}={d}" for a, d in arms.items()]
    procs = [subprocess.Popen([*cmd, "--shard", f"{k}/{shards}"], creationflags=NO_WINDOW) for k in range(shards)]
    if any([p.wait() for p in procs]):
        raise SystemExit(f"scoring {prefix} failed")
    return {(a, m): table(os.path.join(SCORES, f"{prefix}_{a}_{m}_cpu.csv")) for a in arms for m in IDMS}


def baselines():
    """Submission 5's model on the clean windows (its five routed windows included) and 16k on the offset windows."""
    clean, offset = {}, {}
    for m in IDMS:
        clean[m] = table(os.path.join(SCORES, f"full192_v2long_s16000_g3_anchor_t20_{m}_cpu.csv"))
        routed = table(os.path.join(SCORES, f"route5_auto_{m}_cpu.csv"))
        clean[m].loc[routed.index] = routed
        offset[m] = table(os.path.join(SCORES, f"d1_shift_16k_{m}_cpu.csv"))
    return clean, offset


def judge(clean, offset, base_clean, base_offset):
    """The rule of STATUS 23. clean, offset: {("t20" | "raw", idm): table}; base_*: {idm: table}."""
    gain = {m: float(clean["raw", m]["T"].mean() - clean["t20", m]["T"].mean()) for m in IDMS}
    arm = "raw" if all(g < -0.003 for g in gain.values()) else "t20"
    out = {"anchor": "none" if arm == "raw" else "t20", "raw_minus_t20_T": gain}
    d1 = {m: clean[arm, m] - base_clean[m] for m in IDMS}
    d2 = {m: offset[arm, m] - base_offset[m] for m in IDMS}
    for name, d in (("clean", d1), ("offset", d2)):
        out[name] = {m: {"n": int(d[m]["T"].notna().sum()), **{c: float(d[m][c].mean(skipna=False)) for c in d[m]}} for m in IDMS}
    out["ruined_windows"] = int((d1["idm_v2"]["dino"] > 0.15).sum())
    # not part of the rule: how much more than 16k the model loses when the joints are shifted (E of diagnostic D1)
    out["extra_loss_under_offset"] = {m: float((d2[m]["T"] - d1[m]["T"].reindex(d2[m].index)).mean(skipna=False)) for m in IDMS}
    c, o = out["clean"], out["offset"]
    out["G1"] = (c["idm_v2"]["n"] == 192 and c["idm_v2"]["T"] <= 0.005 and c["idm_v1"]["T"] <= 0.005
                 and c["idm_v2"]["visual"] <= 0.005 and out["ruined_windows"] <= 4)
    out["G2"] = o["idm_v2"]["n"] == 64 and o["idm_v2"]["T"] <= 0.005
    out["PASS"] = out["G1"] and out["G2"]
    return out


def check_soup(soup, sources):
    """-> problems. The averaged adapter must equal the mean of its sources, tensor by tensor."""
    import torch

    load = lambda p: torch.load(p, map_location="cpu", weights_only=False, mmap=True)
    total = {}
    for p in sources:
        s = load(p)
        for part in ("lora", "embedder"):
            for k, v in s[part].items():
                total[part, k] = total.get((part, k), 0) + v.double()
    s = load(soup)
    if {(p, k) for p in ("lora", "embedder") for k in s[p]} != set(total):
        return ["the averaged model and its checkpoints hold different tensors"]
    err = max(float((s[p][k].double() - t / len(sources)).abs().max()) for (p, k), t in total.items())
    return [f"the averaged model differs from the mean of its checkpoints by up to {err:.2g}"] if err > 1e-5 else []


def check_eval(sub, anchor, soup, steps):
    """-> (problems, facts) of the eval build."""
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

    g, old = (json.load(open(os.path.join(s, "raw", "gen_stats.json"))) for s in (sub, EARLIER))
    want = {"adapter_step": steps, "steps": 30, "guidance": 3.0, "seed": 0, "abs_mode": "auto", "routed": old["routed"]}
    bad += [f"generation setting {k} is {g.get(k)}, expected {v}" for k, v in want.items() if g.get(k) != v]
    if os.path.basename(g["adapter"]) != os.path.basename(soup):
        bad.append(f"videos come from {g['adapter']}, not {soup}")
    if anchor == "t20":
        a, b = (json.load(open(os.path.join(s, "anchor_t20", "anchor.json")))["params"] for s in (sub, EARLIER))
        if a != b:
            bad.append(f"anchor settings {a}, expected {b}")

    csvs = glob.glob(os.path.join(sub, "submission*.csv"))
    if len(csvs) != 1:
        return bad + [f"{len(csvs)} CSV files in {sub}"], facts
    d, ref = pd.read_csv(csvs[0]), pd.read_csv(glob.glob(os.path.join(EARLIER, "submission*.csv"))[0])
    raw = open(csvs[0], "rb").read()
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
    ap.add_argument("--run", required=True, help="training run name under cosmos_ac/runs")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--n", type=int, default=4)
    args = ap.parse_args()
    sys.path.insert(0, REPO)
    tag = os.path.basename(os.path.normpath(args.gate))
    steps = [args.step - args.every * i for i in reversed(range(args.n))]
    ac = os.path.join(SH, "cosmos_ac")
    soup = os.path.join(ac, "soups", f"soup_mean_{args.run}_{steps[0]}-{steps[-1]}.pt")
    report = {"gate": args.gate, "state": "waiting for the gate", "problems": []}

    def save(state):
        report["state"] = state
        with open(os.path.join(SCORES, tag + ".json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
        print(state, "| problems:", report["problems"], flush=True)

    base_clean, base_offset = baselines()  # fail now, not at night, if one is missing
    save("waiting for the gate")
    verdict = os.path.join(args.gate, "verdict.json")
    wait(lambda: os.path.exists(verdict))
    time.sleep(5)
    lead = json.load(open(verdict))
    used = json.load(open(os.path.join(args.gate, "run_args.json")))["soup"]
    if os.path.basename(used) != os.path.basename(soup):
        report["problems"].append(f"the gate judged {used}, expected {soup}")
    report["problems"] += check_soup(soup, [os.path.join(ac, "runs", args.run, f"adapter_{s:06d}.pt") for s in steps])

    dirs = lambda part: {"t20": os.path.join(args.gate, part, "anchor_t20", "videos"), "raw": os.path.join(args.gate, part, "raw", "videos")}
    ours = judge(score(tag + "_full", FULL, dirs("full")), score(tag + "_shift", SUB64, dirs("shift")), base_clean, base_offset)
    report["ours"] = ours
    report["lead"] = {"anchor": lead["anchor_choice"]["anchor"], "G1": lead["G1"]["pass"], "G2": lead["G2"]["pass"], "PASS": lead["PASS"],
                      **{f"{g}_dT": {m: lead[g][m]["dT"] for m in IDMS if m in lead[g]} for g in ("G1", "G2")}}
    for k in ("anchor", "G1", "G2", "PASS"):
        if ours[k] != report["lead"][k]:
            report["problems"].append(f"{k}: ours {ours[k]}, lead {report['lead'][k]}")
    if not lead["PASS"]:
        save("done: the gate failed, no submission")
        return 1 if report["problems"] else 0
    save("gate checked, waiting for the submission CSV")
    csv = wait(lambda: glob.glob(os.path.join(args.submission, "submission*.csv")))[0]
    size = -1
    while os.path.getsize(csv) != size:  # still being written
        size = os.path.getsize(csv)
        time.sleep(30)
    bad, report["eval"] = check_eval(args.submission, ours["anchor"], soup, steps)
    report["problems"] += bad
    save("done")
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
