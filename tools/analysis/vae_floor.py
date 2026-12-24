"""How much DINO / R3D distance the VAE round trip costs at the generation size (GPU, holdout ground truth only).

Each GT clip (17 frames: the input image and the 16 targets) is encoded and decoded at H x W exactly as the generator's
latents are, upsampled to 640x480 like gen_cosmos_ac output, frame 0 set back to the input image, then optionally
background-anchored (t20), and scored against the untouched clip. Together with tools/analysis/res_floor.py this splits
the generated videos' DINO gap into resolution, VAE and generation parts. With --idm the actions that our own IDMs read
from the round trip are compared with the commanded ones too ("original": read from the untouched clip), which tells how
much of the motion a generation size can carry.

python tools/analysis/vae_floor.py --holdout C:/Dacon/WM_Shared/holdout_v1_sub64 --sizes 240x320 320x432
python tools/analysis/vae_floor.py --holdout C:/Dacon/WM_Shared/holdout_v1_sub64 --vae cosmos3 --sizes 256x320 288x384 480x640 \
    --idm C:/Dacon/WM_Shared/idm/idm_v2.pt C:/Dacon/WM_Shared/idm/idm_v1.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wmgen import cosmos_ac as ca  # noqa: E402
from wmgen.anchor import AnchorParams, anchor  # noqa: E402
from wmgen.video_io import read_mp4  # noqa: E402
from wmscore.data import load_action_stats  # noqa: E402
from wmscore.features import FeatureModels, cosine_distance, framewise_cosine_distance, to_eval_frames  # noqa: E402
from wmscore.idm import load_idm  # noqa: E402
from wmscore.score import idm_actions  # noqa: E402


def wan21(device):
    """Encode + decode of Cosmos-Predict2.5 (8x) as wmgen.gen_cosmos_ac does it."""
    vae, mean, inv_std = ca.load_vae(device)

    def run(clip: np.ndarray, h: int, w: int) -> torch.Tensor:
        x = ca.to_model_frames(clip, h, w).to(device)  # T,3,h,w in [-1,1]
        lat = ca.encode_frames(vae, mean, inv_std, x.permute(1, 0, 2, 3)[None])
        return ca.decode_latents(vae, mean, inv_std, lat)[0]
    return run


def cosmos3(device):
    """Encode + decode of Cosmos3 (Wan2.2, 16x) as wmgen.c3.gen does it."""
    from wmgen.c3 import clips, weights

    vae = weights.Vae(weights.find_snapshot(), device)
    return lambda clip, h, w: vae.decode(vae.encode(torch.from_numpy(clips.resize_clip(clip, h, w))[None]))[0]


@torch.no_grad()
def round_trip(codec, clip: np.ndarray, h: int, w: int) -> np.ndarray:
    """(17, 480, 640, 3) uint8 -> the same after VAE encode/decode at h x w, upsampled back (bicubic)."""
    rec = codec(clip, h, w)  # 3,T,h,w
    rec = F.interpolate(rec.permute(1, 0, 2, 3), size=clip.shape[1:3], mode="bicubic", align_corners=False)
    return ((rec.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=Path, required=True)
    ap.add_argument("--sizes", nargs="+", default=["240x320", "320x432"])
    ap.add_argument("--vae", choices=["wan21", "cosmos3"], default="wan21")
    ap.add_argument("--idm", type=Path, nargs="*", default=[])
    args = ap.parse_args()
    device = torch.device("cuda")
    codec = {"wan21": wan21, "cosmos3": cosmos3}[args.vae](device)
    models = FeatureModels(device)
    idms = {p.stem: load_idm(p, device) for p in args.idm}
    mean, std = load_action_stats()
    from PIL import Image

    ids = sorted(p.stem for p in (args.holdout / "gt_videos").glob("*.mp4"))
    res = {name: {"dino": [], "r3d": []} | {k: [] for k in idms} for name in
           ("original", *(f"{s}{a}" for s in args.sizes for a in ("", "_anchor_t20")))}
    for i in ids:
        gt = read_mp4(args.holdout / "gt_videos" / f"{i}.mp4")
        image = np.asarray(Image.open(args.holdout / "images" / f"{i}.png").convert("RGB"))
        f_gt = to_eval_frames(gt)
        d_gt, r_gt = models.dino_features(f_gt), models.r3d_features(f_gt)
        clip = np.concatenate([image[None], gt[1:], gt[-1:]])  # 17 frames as the cache builds them (input + targets)
        want = (np.load(args.holdout / "actions" / f"{i}.npy") - mean) / std
        read = lambda video: {k: float(np.abs(idm_actions(m, video, device) - want).mean()) for k, m in idms.items()}
        for k, v in ({"dino": 0.0, "r3d": 0.0} | read(gt)).items():
            res["original"][k].append(v)
        for s in args.sizes:
            h, w = (int(x) for x in s.split("x"))
            rec = round_trip(codec, clip, h, w)[:16]
            rec[0] = image
            for name, video in ((s, rec), (f"{s}_anchor_t20", anchor(rec, image, AnchorParams(threshold=20.0)))):
                f = to_eval_frames(video)
                res[name]["dino"].append(framewise_cosine_distance(models.dino_features(f), d_gt))
                res[name]["r3d"].append(cosine_distance(models.r3d_features(f), r_gt))
                for k, v in read(video).items():
                    res[name][k].append(v)
    out = {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in res.items()}
    print(json.dumps({"n": len(ids), "vae_floor": out}, indent=1))


if __name__ == "__main__":
    main()
