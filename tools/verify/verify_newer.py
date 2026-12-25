"""Independent check of the candidate of docs/STATUS.md 31: submission 5 with one more step in front, which rewrites the commands
of robots that count lift and elbow as newer LeRobot software does. Written from the text, not from wmgen.newer_gate.

  python tools/verify/verify_newer.py test   (about 10 minutes on the CPU)
      W is submission 5's pipeline on 64 holdout windows with their commands written the newer way, R are its known videos of
      the untouched commands. Scores both with our own code path, applies the registered limits, compares with the gate.
  python tools/verify/verify_newer.py build
      Compares the finished submission with submission 5: only the clips of such robots may differ. Checks the settings, the
      first frames and the CSV. The eval videos are never scored.
Writes C:/Dacon/WM_Shared/verify_scores/newer_<test or build>.json; exits non-zero on any problem.
"""
import argparse, glob, hashlib, json, os, sys

import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from tools.verify import verify_stage as vs

GATE = os.path.join(vs.SH, "newer_gates")
SUBMISSION = os.path.join(vs.SH, "submissions", "sub5_newer")
WRITTEN = os.path.join(vs.SH, "holdout_v1_sub64_newdegrees")  # W's commands. Finished before STATUS 40: the wrist is left as it is
NUMBERS = ["dino", "r3d", "action", "action_written", "visual", "T", "T_written"]


def commands(root, clip):
    return np.load(os.path.join(root, "actions", clip + ".npy")).astype(float)


def as_newer(a):
    """The same motion as newer LeRobot software writes it, with the wrist left out as this gate did (docs/STATUS.md 40)."""
    a = a.copy()
    a[:, 1], a[:, 2] = 90 - a[:, 1], a[:, 2] - 90
    return a


def arm(name, idm):
    """Our scores of one arm, plus those against the commands as a robot of the newer kind writes them."""
    stem = os.path.join(vs.SCORES, f"{name}_{idm}_cpu")
    d, st = vs.table(stem + ".csv"), vs.read_json(vs.REPO, "open", "data", "train", "so100_action_statistics.json")
    with np.load(stem + ".pred.npz") as read:  # joints read from the videos, normalised
        d["action_written"] = [np.abs(read[i] - (as_newer(commands(vs.SUB64, i)) - st["mean"]) / st["std"]).mean() for i in d.index]
    d["T_written"] = d.visual + 0.4 * d.action_written
    return d


def intervals(x, user, n=20000):
    """95% ranges of the mean: windows drawn at random, and whole uploaders drawn at random."""
    rng, groups = np.random.default_rng(2026), [x[user == u] for u in np.unique(user)]
    by_window = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    k = rng.integers(0, len(groups), (n, len(groups)))
    by_user = np.array([g.sum() for g in groups])[k].sum(1) / np.array([len(g) for g in groups])[k].sum(1)
    return {"windows": np.percentile(by_window, [2.5, 97.5]).tolist(), "uploaders": np.percentile(by_user, [2.5, 97.5]).tolist()}


def judge(r, w, user, found, wrong):
    """r, w: {idm: table}. found: rewritten windows that the rule recognizes, wrong: untouched holdout windows that it takes for such."""
    d = {m: r[m][NUMBERS] - w[m][NUMBERS] for m in vs.IDMS}
    main, ends = d["idm_v2"], intervals(d["idm_v2"]["T"].to_numpy(), user)
    ruined = int((main.dino > 0.15).sum())
    held = {"recognized at least 60": found >= 60, "none wrongly": wrong == 0, "T idm_v2 <= -0.012": main["T"].mean() <= -0.012,
            "T idm_v1 <= -0.006": d["idm_v1"]["T"].mean() <= -0.006, "both upper ends < 0": max(e[1] for e in ends.values()) < 0,
            "picture part < 0": main.visual.mean() < 0, "T_written <= 0": max(x.T_written.mean() for x in d.values()) <= 0,
            "at most 2 windows with DINO worse by 0.15": ruined <= 2}
    return {"PASS": bool(all(held.values())), "held": {k: bool(h) for k, h in held.items()}, "recognized": found, "wrongly_recognized": wrong,
            "windows_with_dino_worse": ruined, "T_interval": ends, "difference": {m: x.mean().to_dict() for m, x in d.items()}}


def test(gate):
    """-> (problems, report)"""
    from wmgen.conventions import looks_newer

    vs.score("newer", vs.SUB64, {"w": os.path.join(gate, "w", "anchor_t20", "videos"), "r": os.path.join(gate, "r", "videos")})
    r, w = ({m: arm(f"newer_{x}", m) for m in vs.IDMS} for x in "rw")
    ids = r["idm_v2"].index
    known = {m: t.loc[ids] for m, t in vs.baselines()["full"].items()}  # our scores of submission 5 on these windows, from October
    bad = [f"R is not submission 5: {m} {c}" for m in vs.IDMS for c in ("dino", "r3d", "action") if (r[m][c] - known[m][c]).abs().max() > 2e-5]
    clips = lambda root: sorted(f[:-4] for f in os.listdir(os.path.join(root, "actions")))
    found, wrong = (sum(looks_newer(commands(root, i)) for i in clips(root)) for root in (WRITTEN, vs.FULL))
    user = pd.read_csv(os.path.join(vs.SUB64, "windows.csv")).set_index("sample_id").loc[ids, "user"].to_numpy()
    ours, lead = judge(r, w, user, int(found), int(wrong)), vs.read_json(gate, "verdict.json")

    for k in ("PASS", "recognized", "wrongly_recognized", "windows_with_dino_worse"):
        if ours[k] != lead[k]:
            bad.append(f"{k}: ours {ours[k]}, the gate's {lead[k]}")
    if list(ours["held"].values()) != list(lead["held"].values()):
        bad.append(f"limits held: ours {ours['held']}, the gate's {lead['held']}")
    off = max(abs(ours["difference"][m][c] - lead["difference"][m]["picture" if c == "visual" else c]) for m in vs.IDMS for c in NUMBERS)
    if off > 1e-3:
        bad.append(f"a mean differs from the gate's by {off:.4f}")
    if (again := vs.read_json(gate, "again.json")) and min(again.values()) < 99:
        bad.append(f"rewritten commands do not give the known videos: {again}")
    base = vs.read_json(vs.BASE, "raw", "gen_stats.json")
    bad += vs.check_settings(os.path.join(gate, "w"), base["adapter"], {**vs.SETTINGS, "adapter_step": base["adapter_step"], "abs_mode": "auto"}, WRITTEN)
    return bad, {"ours": ours, "largest_difference_from_the_gate": off, "videos_made_again": again}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def other_files(new, old, ids, newer, still):
    """-> (problems, clips whose file differs). newer: the clips that are rewritten. still: those of them whose commands do not
    move, so that the anchored video can be the input picture either way."""
    changed = {i for i in ids if sha(os.path.join(new, i + ".mp4")) != sha(os.path.join(old, i + ".mp4"))}
    bad = [f"{new}: {len(x)} clips {what}, e.g. {sorted(x)[:3]}" for x, what in (
        (changed - newer, "differ from submission 5 without a reason"), (newer - still - changed, "are submission 5's although the commands are rewritten")) if x]
    return bad, changed


def build(sub):
    """-> (problems, report)"""
    base = vs.read_json(vs.BASE, "raw", "gen_stats.json")
    want = {**vs.SETTINGS, "adapter_step": base["adapter_step"], "convert_newer": True}
    bad, facts = vs.check_eval(sub, "t20", lambda folder: vs.check_settings(folder, base["adapter"], {**want, "abs_mode": "auto"}, vs.EVAL))
    ids = sorted(f[:-4] for f in os.listdir(os.path.join(vs.EVAL, "images")))
    newer = {i for i in ids if vs.written_newer(vs.EVAL, i)}
    still = {i for i in newer if np.ptp(commands(vs.EVAL, i), axis=0).max() < 0.05}
    for part in ("raw", "anchor_t20"):
        problems, changed = other_files(*(os.path.join(s, part, "videos") for s in (sub, vs.BASE)), ids, newer, still)
        bad += problems
        facts[f"changed_{part}"] = len(changed)
    new, old = (pd.read_csv(glob.glob(os.path.join(s, "submission*.csv"))[0]) for s in (sub, vs.BASE))
    same = (new.feature_json == old.feature_json) & (new.sample_id == old.sample_id)
    wrong = same == new.sample_id.isin(changed)  # rows of a changed video must differ, all others must be equal
    if wrong.any():
        bad.append(f"CSV rows of {new.sample_id[wrong].nunique()} clips do not fit their videos, e.g. {new.sample_id[wrong].iloc[0]}")
    facts["rows_equal_to_submission_5"] = int(same.sum())
    return bad, facts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("test", "build"))
    ap.add_argument("--gate", default=GATE)
    ap.add_argument("--submission", default=SUBMISSION)
    args = ap.parse_args()
    bad, report = test(args.gate) if args.part == "test" else build(args.submission)
    report = {"problems": bad, **report}
    with open(os.path.join(vs.SCORES, f"newer_{args.part}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
