"""Generate 16-frame videos with an adapted Cosmos action-cond model (holdout or eval layout).

python -m wmgen.gen_cosmos_ac --adapter C:/Dacon/WM_Shared/cosmos_ac/runs/v1/adapter_last.pt \
    --eval-root C:/Dacon/WM_Shared/holdout_v1 --out C:/Dacon/WM_Shared/holdout_v1/pred/cosmos_ac_v1/videos
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from wmgen import cosmos_ac as ca
from wmgen.actions import FEATURES_PER_STEP, action_features
from wmgen.conventions import looks_newer, to_older
from wmgen.offset_route import ENVELOPES, load_envelope, routed_joints
from wmgen.video_io import NUM_FRAMES, read_mp4, write_mp4
from wmscore.data import load_action_stats

GEN_FRAMES = 17


def load_adapted(adapter: Path, device):
    from peft import LoraConfig
    from peft.utils import set_peft_model_state_dict

    state = torch.load(adapter, map_location="cpu", weights_only=False)
    transformer = ca.load_transformer(device)
    rank = int(state["args"]["rank"])
    from wmgen.train_cosmos_ac import lora_targets

    a = state["args"]
    transformer.add_adapter(LoraConfig(r=rank, lora_alpha=rank, target_modules=lora_targets(bool(a.get("lora_adaln")))))
    set_peft_model_state_dict(transformer, state["lora"])
    transformer.to(device, torch.bfloat16).eval()
    embedder = ca.ActionEmbedder(d_in=ca.STEPS_PER_LATENT * FEATURES_PER_STEP, frame_tokens=bool(a.get("frame_tokens")))
    embedder.load_state_dict(state["embedder"])
    return transformer, embedder.to(device, torch.bfloat16).eval(), state


def base_embedding(device):
    """The released embedder's output for a zero Bridge action: the base model's 'stand still' conditioning."""
    bridge = ca.load_bridge_embedder().to(device, torch.bfloat16).eval()
    with torch.no_grad():
        return bridge(torch.zeros(1, NUM_FRAMES, 7, device=device, dtype=torch.bfloat16))


@torch.no_grad()
def generate(transformer, embedder, vae, mean, inv_std, text, scheduler, image: np.ndarray, actions: np.ndarray,
             height: int, width: int, steps: int, guidance: float, seed: int, device,
             rel_joints: np.ndarray | None = None, null: str = "zero", auto_guidance: float = 0.0, base=None,
             jump: float = 0.0, first_guidance: float | None = None, begin: np.ndarray | None = None) -> np.ndarray:
    feats = action_features(actions, rel_joints)[None].to(device, torch.bfloat16)
    act_D, act_3D = embedder(feats)
    if null == "hold":  # null = hold the first commanded pose for all 16 steps
        hold = action_features(np.repeat(np.asarray(actions)[:1], len(actions), axis=0), rel_joints)[None]
        null_feats = hold.to(device, torch.bfloat16)
    else:
        null_feats = torch.zeros_like(feats)
    null_D, null_3D = embedder(null_feats)
    first = ca.to_model_frames(image[None], height, width).to(device)
    video = first[:, :, None].expand(-1, -1, GEN_FRAMES, -1, -1)
    cond_latent = ca.encode_frames(vae, mean, inv_std, video)
    if begin is not None:
        begin = ca.to_model_frames(np.concatenate([begin, begin[-1:]]), height, width).to(device)
        begin = ca.encode_frames(vae, mean, inv_std, begin.transpose(0, 1)[None])
    lat = ca.sample(transformer, scheduler, cond_latent, text, act_D, act_3D, steps=steps,
                    generator=torch.Generator().manual_seed(seed), guidance=guidance, null_D=null_D, null_3D=null_3D,
                    action_tok=embedder.tokens(feats), null_tok=embedder.tokens(null_feats),
                    auto_guidance=auto_guidance, base_D=None if base is None else base[0],
                    base_3D=None if base is None else base[1], jump=jump, first_guidance=first_guidance, begin=begin)
    frames = ca.decode_latents(vae, mean, inv_std, lat)[0, :, :NUM_FRAMES]
    frames = F.interpolate(frames.permute(1, 0, 2, 3), size=image.shape[:2], mode="bicubic", align_corners=False)
    frames = ((frames.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    frames[0] = image  # frame 0 is the input image itself
    return frames


def read_commands(actions: np.ndarray, mode: str, convert_newer: bool, env: dict | None = None) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """(16, 6) commands of a clip -> commands, joints to read relative to their start, rewritten from the newer way of
    counting? keep judges nothing, as in wmgen.c3.gen."""
    newer = convert_newer and mode != "keep" and looks_newer(actions)
    if newer:
        actions = to_older(actions)
    if mode == "rel":
        return actions, np.ones(actions.shape[-1], bool), newer
    return actions, None if env is None else routed_joints(actions, env), newer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--eval-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=0.0)
    ap.add_argument("--jump", type=float, default=0.0, help="noise level that the first step reaches (0: the sampler's own steps)")
    ap.add_argument("--first-guidance", type=float, default=None, help="guidance of that long first step (default: as the others)")
    ap.add_argument("--repaint", type=Path, default=None,
                    help="folder with a video per image, e.g. the mean of several samples: repaint it from noise level --jump")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--abs-mode", choices=["keep", "auto", "liftlo", "rel"], default="keep",
                    help="keep: absolute channel as trained; auto: relative for joints outside the training "
                         "calibration envelope (wmgen.offset_route, sub5 rule); liftlo: auto plus shoulder_lift below "
                         "the envelope (submission 6 rule); rel: relative for every joint")
    ap.add_argument("--convert-newer", action="store_true",
                    help="first rewrite the commands of robots that count lift and elbow as LeRobot does since its hardware "
                         "redesign (wmgen.conventions), except with keep; submissions up to 7 did not")
    ap.add_argument("--null", choices=["zero", "hold"], default="zero",
                    help="action-guidance null: zero features (as trained with action dropout) or the first pose held")
    ap.add_argument("--auto-guidance", type=float, default=0.0,
                    help="w * (v - v_base), v_base = released model with LoRA off and zero action (0 = off)")
    ap.add_argument("--navg", type=int, default=1, help="average this many samples (seeds seed + 997 j) in pixel space")
    ap.add_argument("--best-of", type=int, default=1,
                    help="draw this many samples and keep the one whose motion, read by --select-idm, best matches "
                         "the commanded relative actions (our own IDM, never the submission kit)")
    ap.add_argument("--select-idm", type=Path, default=Path(r"C:\Dacon\WM_Shared\idm\idm_v2.pt"))
    args = ap.parse_args()
    if args.navg > 1 and args.best_of > 1:
        raise SystemExit("--navg and --best-of are alternatives")
    if (args.repaint or args.first_guidance is not None) and not args.jump:
        raise SystemExit("--repaint and --first-guidance need --jump")

    device = torch.device("cuda")
    transformer, embedder, state = load_adapted(args.adapter, device)
    if state["args"].get("rel_only") and args.abs_mode != "rel":
        print(f"{args.adapter} was trained without absolute readings: --abs-mode rel", flush=True)
        args.abs_mode = "rel"
    vae, mean, inv_std = ca.load_vae(device)
    text = ca.load_text_embedding(device)
    scheduler = ca.make_scheduler()
    base = base_embedding(device) if args.auto_guidance > 0 else None
    select_idm = None
    if args.best_of > 1:
        from wmscore.idm import load_idm
        from wmscore.score import idm_actions

        select_idm = load_idm(args.select_idm, device)
        _, act_std = load_action_stats()
    selection = {}
    images = sorted((args.eval_root / "images").glob("*.png"))[: args.limit or None]
    args.out.mkdir(parents=True, exist_ok=True)
    env_path = {"auto": ENVELOPES["sub5"], "liftlo": ENVELOPES["s6"]}.get(args.abs_mode)
    env = load_envelope(env_path) if env_path else None
    times, routed, newer = [], {}, []
    for img_path in images:
        out = args.out / f"{img_path.stem}.mp4"
        if out.exists():
            continue
        image = np.asarray(Image.open(img_path).convert("RGB"))
        actions, rel_joints, rewritten = read_commands(np.load(args.eval_root / "actions" / f"{img_path.stem}.npy"), args.abs_mode,
                                                       args.convert_newer, env)
        newer += [img_path.stem] * rewritten
        if env is not None and rel_joints.any():
            routed[img_path.stem] = [int(j) for j in np.flatnonzero(rel_joints)]
        t0 = time.time()
        cands = [generate(transformer, embedder, vae, mean, inv_std, text, scheduler, image, actions,
                          args.height, args.width, args.steps, args.guidance, args.seed + 997 * j, device, rel_joints,
                          null=args.null, auto_guidance=args.auto_guidance, base=base, jump=args.jump,
                          first_guidance=args.first_guidance,
                          begin=read_mp4(args.repaint / f"{img_path.stem}.mp4") if args.repaint else None)
                 for j in range(max(args.navg, args.best_of))]
        if args.navg > 1:
            frames = np.mean(np.stack(cands).astype(np.float32), axis=0).round().astype(np.uint8)
        elif select_idm is not None:
            want = (actions - actions[:1]) / act_std
            errs = []
            for c in cands:
                pred = idm_actions(select_idm, c, device)
                errs.append(float(np.abs((pred - pred[:1]) - want).mean()))
            frames = cands[int(np.argmin(errs))]
            selection[img_path.stem] = [round(e, 4) for e in errs]
        else:
            frames = cands[0]
        times.append(time.time() - t0)
        write_mp4(frames, out)
    stats = {"adapter": str(args.adapter), "adapter_step": state["step"], "steps": args.steps,
             "guidance": args.guidance, "null": args.null, "auto_guidance": args.auto_guidance, "seed": args.seed,
             **({"jump": args.jump, "first_guidance": args.first_guidance} if args.jump else {}),
             **({"repaint": str(args.repaint)} if args.repaint else {}),
             "abs_mode": args.abs_mode, "envelope": str(env_path) if env_path else None, "routed": routed,
             "convert_newer": args.convert_newer, "newer": newer,
             "navg": args.navg, "best_of": args.best_of, "select_idm": str(args.select_idm) if args.best_of > 1 else None,
             "selection_rel_mae": selection, "size": [args.height, args.width], "n": len(times),
             "sec_per_sample": float(np.mean(times)) if times else None,
             "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
    if times:  # a resume that generated nothing keeps the earlier stats
        (args.out.parent / "gen_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
