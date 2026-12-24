"""Independent check of diagnostic D1 (docs/STATUS.md 16-17) and of best-of-3 (22): inputs, per-clip scores, reading.

Inputs: the offset set differs from its source only in the actions, each window's shift is constant in time and equals
(mean pose of another training dataset - its own dataset's), rebuilt here from the parquet files, and that other dataset
is one of the farthest quarter. Scores: our CPU values (tools/verify/score_arms.py, feature_scores.py) against the
lead's. Reading: S, C and E as defined in STATUS 16, with intervals computed here.

  python tools/verify/check_d1.py          (needs verify_scores/d1_<arm>_<idm>_cpu.csv from score_arms.py)
Exits non-zero if an input check fails or the reading differs from the lead's verdict.json.
"""
import glob, hashlib, json, os, sys

import numpy as np, pandas as pd

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
TRAIN = os.path.join(REPO, "open", "data", "train")
SH = r"C:\Dacon\WM_Shared"
SRC, SIM = os.path.join(SH, "holdout_v1_sub64"), os.path.join(SH, "holdout_v1_sub64_d1")
LEAD, OURS = os.path.join(SH, "d1_shift"), os.path.join(SH, "verify_scores")
IDMS = ("idm_v2", "idm_v1")
CLEAN = {"16k": "sub64_v2long_s16000_g3_anchor_t20", "22k": "sub64_v2long2_s22000_g3_anchor_t20",
         "v4": "full192_v4soup_auto_anchor_t20"}  # our earlier CPU scores of the clean videos
ROUTED = ["hold_000033", "hold_000045"]  # clean v4 videos made with sub5's routing: left out of clean comparisons
E_MIN = 0.010  # STATUS 16
N_BOOT = 20000


def sha(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()


def mean_pose(key):
    files = glob.glob(os.path.join(TRAIN, *key.split("/"), "data", "*", "*.parquet"))
    a = np.concatenate([np.stack(pd.read_parquet(f, columns=["action"])["action"].to_numpy()) for f in files])
    return a.astype(np.float64).mean(0)


def check_inputs(windows):
    """-> list of problems."""
    bad = []
    split = json.load(open(os.path.join(REPO, "configs", "splits", "holdout_v1.json"), encoding="utf-8"))
    train = split["train_datasets"]
    std = np.array(json.load(open(os.path.join(TRAIN, "so100_action_statistics.json"), encoding="utf-8"))["std"])
    detail = {w["sample_id"]: w for w in json.load(open(os.path.join(REPO, "configs", "d1_shifts_detail.json"), encoding="utf-8"))["windows"]}
    idx = pd.read_csv(os.path.join(SH, "data_index", "datasets.csv"))
    pose = {f"{r.user}/{r.dataset}": np.array([float(x) for x in r.act_mean.split()]) for r in idx.itertuples()}
    exact = {k: mean_pose(k) for k in {d[c] for d in detail.values() for c in ("own", "other")}}
    err = max(float(np.abs(exact[k] - pose[k]).max()) for k in exact)
    print(f"mean poses of {len(exact)} datasets rebuilt from the parquet files: largest difference from the index {err:.4f} raw units")
    ranks, used = [], []
    for w in windows.itertuples():
        i, own = w.sample_id, f"{w.user}/{w.dataset}"
        for f in (f"gt_videos/{i}.mp4", f"images/{i}.png"):
            if sha(os.path.join(SRC, f)) != sha(os.path.join(SIM, f)):
                bad.append(f"{f} differs between the two sets")
        d = np.load(os.path.join(SIM, "actions", i + ".npy")).astype(np.float64) - np.load(os.path.join(SRC, "actions", i + ".npy"))
        if np.abs(d - d[0]).max() > 1e-2:
            bad.append(f"{i}: the shift changes over time")
        other = detail[i]["other"]
        if detail[i]["own"] != own or own in train or other not in train:
            bad.append(f"{i}: own or other dataset is on the wrong side of the split")
        if np.abs(d[0] - (exact[other] - exact[own])).max() > 0.05:
            bad.append(f"{i}: shift is not mean({other}) - mean({own})")
        dist = {k: np.linalg.norm((pose[k] - pose[own]) / std) for k in train}
        ranks.append(np.mean([v <= dist[other] for v in dist.values()]))
        used.append(np.abs(d[0]) / std)
    if min(ranks) < 0.75:
        bad.append(f"a shift comes from outside the farthest quarter (rank {min(ranks):.2f})")
    print(f"{len(windows)} windows, mean |shift| per joint {np.round(np.mean(used, 0), 2).tolist()} sigma, problems: {len(bad)}")
    return bad


def table(path):
    d = pd.read_csv(path).set_index("sample_id")[["dino", "r3d", "action"]]
    d["visual"] = 0.3 * d.dino + 0.3 * d.r3d
    d["T"] = d.visual + 0.4 * d.action
    return d


def interval(x, users, seed=1):
    """mean, 95% interval over windows, 95% interval over whole uploaders."""
    rng, v, u = np.random.default_rng(seed), x.to_numpy(), users.loc[x.index].to_numpy()
    by_clip = v[rng.integers(0, len(v), (N_BOOT, len(v)))].mean(1)
    groups = [v[u == g] for g in np.unique(u)]
    by_user = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(N_BOOT)]
    return v.mean(), np.percentile(by_clip, [2.5, 97.5]), np.percentile(by_user, [2.5, 97.5])


def show(label, x, users):
    m, c, u = interval(x, users)
    print(f"  {label:26s} {m:+.4f}  windows [{c[0]:+.4f}, {c[1]:+.4f}]  uploaders [{u[0]:+.4f}, {u[1]:+.4f}]")
    return m, u


def main():
    windows = pd.read_csv(os.path.join(SRC, "windows.csv")).sort_values("sample_id")
    users = windows.set_index("sample_id")["user"]
    print("== inputs")
    bad = check_inputs(windows)
    print("\n".join(bad[:20]))

    ours, lead = {}, {}
    for idm in IDMS:
        for m in CLEAN:
            ours["shift", m, idm] = table(os.path.join(OURS, f"d1_shift_{m}_{idm}_cpu.csv"))
            ours["clean", m, idm] = table(os.path.join(OURS, f"{CLEAN[m]}_{idm}_cpu.csv")).loc[users.index]
            for k in ("shift", "clean"):
                lead[k, m, idm] = table(os.path.join(LEAD, f"{k}_{m}_{idm}.csv"))
        ours["rel", "16k", idm] = table(os.path.join(OURS, f"d1_rel_16k_{idm}_cpu.csv"))
        lead["rel", "16k", idm] = table(os.path.join(LEAD, f"rel_16k_{idm}.csv"))
        ours["bo3", "16k", idm] = table(os.path.join(OURS, f"d1_clean_16k_bo3_{idm}_cpu.csv"))
        lead["bo3", "16k", idm] = table(os.path.join(SH, "inf_sweep", "16k", f"g3bo3_t20_{idm}.csv"))
    print("\n== our mean T (lead's), and the largest per-window difference by term")
    for k in ours:
        d = (ours[k] - lead[k].loc[ours[k].index])
        print(f"  {'/'.join(k):18s} n={len(d)} T {ours[k]['T'].mean():.4f} ({lead[k]['T'].mean():.4f})   "
              + "  ".join(f"{c} mean {d[c].mean():+.4f} max {d[c].abs().max():.4f}" for c in ("dino", "r3d", "action")))

    verdict = json.load(open(os.path.join(LEAD, "verdict.json"), encoding="utf-8"))
    keep = users.index.difference(ROUTED)
    for m in ("22k", "v4"):
        res = {}
        for idm in IDMS:
            print(f"\n== {m} - 16k, {idm} (negative: {m} better)")
            s = ours["shift", m, idm] - ours["shift", "16k", idm]
            c = (ours["clean", m, idm] - ours["clean", "16k", idm]).loc[keep]
            e = (s.loc[keep] - c)
            S, _ = show("S, shifted inputs", s["T"], users)
            show("C, clean", c["T"], users)
            res[idm] = (*show("E = S - C", e["T"], users), S)
            show("E, visual part only", e["visual"], users)
            print(f"  lead's E {verdict['vs_16k'][m][idm]['E']['mean']:+.4f}, S {verdict['vs_16k'][m][idm]['S']['mean']:+.4f}")
        erodes = res["idm_v2"][0] >= E_MIN and res["idm_v2"][1][0] > 0 and res["idm_v1"][0] > 0
        reading = "no" if not erodes else "flips" if res["idm_v2"][2] > 0 else "erodes"
        print(f"\n{m}: our reading '{reading}', lead's '{verdict['reading'][m]}'")
        if reading != verdict["reading"][m]:
            bad.append(f"{m}: reading differs")

    for name, a, b in (("16k relative-only, shifted inputs, vs keep", "rel", "shift"), ("16k best-of-3 vs one sample, clean", "bo3", "clean")):
        for idm in IDMS:
            print(f"\n== {name}, {idm}")
            d = ours[a, "16k", idm] - ours[b, "16k", idm]
            for c in ("T", "dino", "r3d", "action"):
                show(c, d[c], users)
    print("\nproblems:", len(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
