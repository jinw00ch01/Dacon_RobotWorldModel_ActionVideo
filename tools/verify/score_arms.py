"""Independent CPU scores of several prediction folders at once (our code path, tools/verify/feature_scores.py).

Features of a true video are computed once and kept in parts/true, and every arm is scored under both IDMs, so an arm costs
about half of a separate feature_scores run. --shard k/n scores every n-th clip, so n processes started together share the work;
the one that finishes last merges the parts. The IDM's (16, 6) z predictions are saved, so the action term can be
recomputed later against other targets without decoding the videos again.

  for k in 0 1 2 3; do python tools/verify/score_arms.py --holdout C:/Dacon/WM_Shared/holdout_v1_sub64 --prefix d1 \
      --arm shift_16k=C:/Dacon/WM_Shared/d1_shift/pred/16k_keep_anchor_t20/videos --shard $k/4 --threads 3 & done; wait
Writes <prefix>_<arm>_<idm>_cpu.csv (sample_id, dino, dino_flat, r3d, action) and <prefix>_<arm>_<idm>_cpu.pred.npz.
Finished parts are skipped, so an interrupted run can be repeated, unless a video is newer than the part. With --like a clip whose
video is the same file in an earlier folder keeps the scores that it has there. Holdout data only: eval folders are refused.
"""
import argparse, hashlib, json, os, sys, time

import numpy as np, pandas as pd, torch, torch.nn.functional as F

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, REPO)
IDMS = {"idm_v1": r"C:\Dacon\WM_Shared\idm\idm_v1.pt", "idm_v2": r"C:\Dacon\WM_Shared\idm\idm_v2.pt"}


def refuse_eval(path):
    parts = {p.lower() for p in os.path.normpath(os.path.abspath(path)).split(os.sep)}
    if parts & {"eval", "submissions"}:
        raise SystemExit(f"refusing an eval path, holdout data only: {path}")


def patiently(act, seconds=20):
    """Windows refuses to replace a file that another process reads, and to open one that is being replaced. Processes that
    finish together do both to the merged files, so try again for a while."""
    end = time.time() + seconds
    while True:
        try:
            return act()
        except PermissionError:
            if time.time() > end:
                raise
            time.sleep(0.05)


def replace_write(path, write):
    """Write to a temporary name first, so a reader or a second merger never sees half a file."""
    root, ext = os.path.splitext(path)
    tmp = f"{root}.tmp{os.getpid()}{ext}"
    write(tmp)
    patiently(lambda: os.replace(tmp, path))


def finished(paths, videos):
    """True if every result file exists and is newer than every video in the folder."""
    newest = max((e.stat().st_mtime for e in os.scandir(videos) if e.name.endswith(".mp4")), default=0)
    return all(os.path.exists(p) and os.path.getmtime(p) >= newest for p in paths)


def true_features(scorer, video, folder):
    """(16, 384) of DINO and (512,) of R3D for a true video. The file that keeps them is named after the video's contents."""
    from tools.verify.feature_scores import read_video

    with open(video, "rb") as f:
        path = os.path.join(folder, hashlib.sha1(f.read()).hexdigest() + ".npz")
    if not os.path.exists(path):
        d, v = scorer.feats(read_video(video))
        replace_write(path, lambda t: np.savez(t, dino=d.numpy(), r3d=v.numpy()))
    with np.load(path) as z:
        return torch.from_numpy(z["dino"]), torch.from_numpy(z["r3d"])


def scored_before(stem, videos, ids, out_dir):
    """{idm: (table, predictions)} of an earlier folder of videos of the same clips. stem: <prefix>_<arm> of its results."""
    out = {}
    for m in IDMS:
        path = os.path.join(out_dir, f"{stem}_{m}_cpu")
        if not finished([path + ".csv", path + ".pred.npz"], videos):
            raise SystemExit(f"the scores {path} are missing or older than {videos}")
        with np.load(path + ".pred.npz") as z:
            out[m] = pd.read_csv(path + ".csv").set_index("sample_id"), {k: z[k] for k in z.files}
        if list(out[m][0].index) != ids:
            raise SystemExit(f"{path} is of other clips")
    return out


def same_file(a, b):
    with open(a, "rb") as f, open(b, "rb") as g:
        return f.read() == g.read()


def merge(parts, final):
    """parts and final are path stems; -> True once every part is there and the final csv and npz are written."""
    if not all(os.path.exists(p + ".csv") and os.path.exists(p + ".pred.npz") for p in parts):
        return False
    df = pd.concat([pd.read_csv(p + ".csv") for p in parts]).sort_values("sample_id")
    preds = {}
    for p in parts:
        with np.load(p + ".pred.npz") as z:
            preds.update({k: z[k] for k in z.files})
    replace_write(final + ".pred.npz", lambda t: np.savez(t, **preds))
    replace_write(final + ".csv", lambda t: df.to_csv(t, index=False))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", required=True, help="eval-shaped holdout dir with gt_videos/ and actions/ (the scoring targets)")
    ap.add_argument("--arm", action="append", required=True, help="name=<dir of mp4>")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--like", action="append", default=[], help="name=<prefix>_<arm> of earlier results=<its dir of mp4>")
    ap.add_argument("--out-dir", default=r"C:\Dacon\WM_Shared\verify_scores")
    ap.add_argument("--shard", default="0/1", help="k/n: score clips k, k+n, k+2n, ...")
    ap.add_argument("--threads", type=int, default=max(1, os.cpu_count() - 4))
    args = ap.parse_args()
    arms = dict(a.split("=", 1) for a in args.arm)
    like = {a: (stem, folder) for a, stem, folder in (x.split("=", 2) for x in args.like)}
    for p in (args.holdout, *arms.values(), *(folder for _, folder in like.values())):
        refuse_eval(p)
    k, n = (int(x) for x in args.shard.split("/"))
    torch.set_num_threads(args.threads)
    part_dir = os.path.join(args.out_dir, "parts")
    true_dir = os.path.join(part_dir, "true")
    os.makedirs(true_dir, exist_ok=True)
    part = lambda arm, idm, s: os.path.join(part_dir, f"{args.prefix}_{arm}_{idm}_cpu.{s}of{n}")
    final = lambda arm, idm: os.path.join(args.out_dir, f"{args.prefix}_{arm}_{idm}_cpu")
    todo = [a for a, d in arms.items() if not finished([part(a, m, k) + ".csv" for m in IDMS], d)]
    all_ids = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(args.holdout, "gt_videos")) if f.endswith(".mp4"))
    for arm in arms:
        missing = [i for i in all_ids if not os.path.exists(os.path.join(arms[arm], i + ".mp4"))]
        if missing:
            raise SystemExit(f"{arm}: {len(missing)} of {len(all_ids)} clips missing in {arms[arm]}, e.g. {missing[:3]}")
    if todo:
        from tools.verify.feature_scores import Scorer, read_video
        from wmscore.idm import load_idm

        ids = all_ids[k::n]
        sc = Scorer("cpu")
        idms = {m: load_idm(p, "cpu") for m, p in IDMS.items()}
        st = json.load(open(os.path.join(REPO, "open", "data", "train", "so100_action_statistics.json"), encoding="utf-8"))
        mu, sd = np.array(st["mean"]), np.array(st["std"])
        ref = {i: true_features(sc, os.path.join(args.holdout, "gt_videos", i + ".mp4"), true_dir) for i in ids}
        target = {i: (np.load(os.path.join(args.holdout, "actions", i + ".npy")) - mu) / sd for i in ids}
        for arm in todo:
            t0, rows, preds, kept = time.time(), {m: [] for m in idms}, {m: {} for m in idms}, 0
            before = scored_before(*like[arm], all_ids, args.out_dir) if arm in like else {}
            for i in ids:
                video = os.path.join(arms[arm], i + ".mp4")
                if before and same_file(video, os.path.join(like[arm][1], i + ".mp4")):
                    for m, (table, seen) in before.items():
                        rows[m].append({"sample_id": i, **table.loc[i, ["dino", "dino_flat", "r3d", "action"]].astype(float).to_dict()})
                        preds[m][i] = seen[i]
                    kept += 1
                    continue
                frames = read_video(video)
                if len(frames) != 16:
                    raise SystemExit(f"{arm} {i}: {len(frames)} frames, expected 16")
                (d, v), (dr, vr) = sc.feats(frames), ref[i]
                vis = {"dino": (1 - F.cosine_similarity(d, dr, dim=1)).mean().item(),
                       "dino_flat": (1 - F.cosine_similarity(d.flatten(), dr.flatten(), dim=0)).item(),
                       "r3d": (1 - F.cosine_similarity(v, vr, dim=0)).item()}
                for m, net in idms.items():
                    sc.idm = net
                    preds[m][i] = sc.actions(frames)
                    rows[m].append({"sample_id": i, **{c: round(x, 6) for c, x in vis.items()},
                                    "action": round(float(np.abs(preds[m][i] - target[i]).mean()), 6)})
            for m in idms:
                replace_write(part(arm, m, k) + ".pred.npz", lambda t: np.savez(t, **preds[m]))
                replace_write(part(arm, m, k) + ".csv", lambda t: pd.DataFrame(rows[m]).to_csv(t, index=False))
            print(f"[{k}/{n}] {arm}: {len(ids)} clips in {time.time() - t0:.0f}s" + (f", {kept} of them the same files as before" if before else ""), flush=True)
    for arm in arms:
        for m in IDMS:
            if merge([part(arm, m, s) for s in range(n)], final(arm, m)):
                d = patiently(lambda: pd.read_csv(final(arm, m) + ".csv"))
                assert list(d.sample_id) == all_ids, f"{arm} {m}: merged clips differ from the reference set"
                x = d[["dino", "r3d", "action"]].mean()
                print(f"{arm} {m}: n={len(d)} dino={x.dino:.4f} r3d={x.r3d:.4f} action={x.action:.4f} "
                      f"score={0.3 * x.dino + 0.3 * x.r3d + 0.4 * x.action:.4f}", flush=True)


if __name__ == "__main__":
    main()
