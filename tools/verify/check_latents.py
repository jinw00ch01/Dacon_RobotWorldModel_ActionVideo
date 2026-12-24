"""Integrity and leakage check of the training latent caches (CPU, about a minute).

For every shard: its dataset is a training dataset of the split (never a holdout one), no (episode, start) window occurs
twice within or across the cache dirs, windows fit inside their episode, latents are finite, and the cached actions equal
the parquet rows [start, start + 16) of a few sampled windows per shard. --encode K also encodes K windows again on the
CPU from frames decoded here (about 30 s each) and compares them with the cache, with the nearest other window of the
same episode as the yardstick: a latent stored one stride off would match that one better. Exits non-zero on any failure.

  python tools/verify/check_latents.py C:/Dacon/WM_Shared/latents_240x320 C:/Dacon/WM_Shared/latents_240x320_extra
"""
import argparse, glob, json, os, sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np, pandas as pd, torch

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
TRAIN = os.path.join(REPO, "open", "data", "train")
CLIP = 17


def check(name, paths, eps, train, holdout, n_sample, n_latent):
    """-> (clips, list of problems) for one dataset's shards over all cache dirs."""
    key, bad, seen, total = name[:-3].replace("__", "/", 1), [], set(), 0
    if key in holdout or key not in train:
        bad.append(f"{key}: not a training dataset of the split")
    rows = eps[eps.key == key].set_index("episode_index")
    rng = np.random.default_rng(0)
    for p in paths:
        s = torch.load(p, mmap=True, weights_only=True)
        n = len(s["start"])
        total += n
        if not (len(s["latents"]) == len(s["actions"]) == len(s["episode"]) == n):
            bad.append(f"{p}: field lengths differ")
        w = list(zip(s["episode"].tolist(), s["start"].tolist()))
        dup = len(w) - len(set(w)) + len(set(w) & seen)
        seen |= set(w)
        if dup:
            bad.append(f"{p}: {dup} repeated windows")
        over = sum(e not in rows.index or st < 0 or st + CLIP > rows.loc[e, "rows"] for e, st in set(w))
        if over:
            bad.append(f"{p}: {over} windows outside their episode")
        if not torch.isfinite(s["actions"]).all():
            bad.append(f"{p}: non-finite actions")
        pick = np.sort(rng.choice(n, min(n_latent, n), replace=False))
        lat = torch.stack([s["latents"][int(i)] for i in pick]).float()
        if not torch.isfinite(lat).all() or float(lat.std()) < 0.1 or bool((lat.flatten(1).std(1) < 0.05).any()):
            bad.append(f"{p}: non-finite or empty latents")
        for i in rng.choice(n, min(n_sample, n), replace=False):
            e, st = w[int(i)]
            a = np.stack(pd.read_parquet(os.path.join(TRAIN, rows.loc[e, "parquet"]), columns=["action"])["action"].to_numpy())
            if not np.allclose(a[st:st + CLIP - 1].astype(np.float32), s["actions"][int(i)].numpy()):
                bad.append(f"{p}: actions of window ({e}, {st}) differ from the parquet")
    return total, bad


def encode_again(paths, eps, k):
    """-> list of problems; prints the error of each window against its own cached latent and its neighbour's."""
    import av, cv2
    from diffusers import AutoencoderKLWan

    sys.path.insert(0, REPO)
    from wmgen.cosmos_ac import VAE_REPO

    vae = AutoencoderKLWan.from_pretrained(VAE_REPO, subfolder="vae", torch_dtype=torch.float32)
    mean, std = (torch.tensor(x).view(-1, 1, 1, 1) for x in (vae.config.latents_mean, vae.config.latents_std))
    rng, bad = np.random.default_rng(0), []
    for p in rng.choice(paths, k, replace=False):
        s = torch.load(p, mmap=True, weights_only=True)
        i = int(rng.integers(len(s["start"])))
        e, st = int(s["episode"][i]), int(s["start"][i])
        key = os.path.basename(p)[:-3].replace("__", "/", 1)
        video = eps[(eps.key == key) & (eps.episode_index == e)].iloc[0]["video"]
        frames = []
        with av.open(os.path.join(TRAIN, video)) as c:
            for n, f in enumerate(c.decode(video=0)):
                if n >= st:
                    frames.append(cv2.resize(f.to_ndarray(format="rgb24"), (320, 240), interpolation=cv2.INTER_AREA))
                if len(frames) == CLIP:
                    break
        x = torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
        with torch.no_grad():
            z = (vae.encode(x).latent_dist.mode()[0] - mean) / std
        near = [(abs(int(t) - st), j) for j, (f, t) in enumerate(zip(s["episode"].tolist(), s["start"].tolist())) if f == e and j != i]
        gap, j = min(near) if near else (None, None)
        own = float((s["latents"][i].float() - z).abs().mean())
        other = float((s["latents"][j].float() - z).abs().mean()) if near else float("nan")
        print(f"  {key} episode {e} start {st}: mean |error| {own:.4f}, against the window {gap} frames away {other:.4f}", flush=True)
        if own > 0.05 or own > 0.5 * other:
            bad.append(f"{p}: latent of window ({e}, {st}) does not match its video")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--split", default=os.path.join(REPO, "configs", "splits", "holdout_v1.json"))
    ap.add_argument("--index", default=r"C:\Dacon\WM_Shared\data_index\episodes.parquet")
    ap.add_argument("--actions-per-shard", type=int, default=3)
    ap.add_argument("--latents-per-shard", type=int, default=16)
    ap.add_argument("--encode", type=int, default=0, help="windows to encode again on the CPU")
    args = ap.parse_args()
    split = json.load(open(args.split, encoding="utf-8"))
    train = set(split["train_datasets"])
    holdout = set(split.get("val_datasets", split.get("holdout_datasets", [])))
    assert holdout and not (train & holdout), "split file has no holdout list, or it overlaps the training list"
    eps = pd.read_parquet(args.index)
    eps["key"] = eps.user + "/" + eps.dataset
    shards = {}
    for d in args.dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.pt"))):
            shards.setdefault(os.path.basename(p), []).append(p)
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda kv: check(kv[0], kv[1], eps, train, holdout, args.actions_per_shard, args.latents_per_shard), shards.items()))
    bad = [b for _, bs in res for b in bs]
    if args.encode:
        bad += encode_again(sorted(p for ps in shards.values() for p in ps), eps, args.encode)
    missing = sorted(train - {n[:-3].replace("__", "/", 1) for n in shards})
    print(f"{sum(map(len, shards.values()))} shards, {len(shards)} datasets, {sum(n for n, _ in res)} clips; "
          f"training datasets without a shard: {len(missing)}; problems: {len(bad)}")
    print("\n".join(bad[:40]))
    return 1 if bad or missing else 0


if __name__ == "__main__":
    sys.exit(main())
