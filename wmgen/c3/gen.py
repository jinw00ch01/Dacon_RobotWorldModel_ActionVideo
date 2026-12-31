"""Videos from a trained Cosmos3 adapter, written in the layout of wmgen.gen_cosmos_ac (holdout or eval folders).

python -m wmgen.c3.gen --adapter C:/Dacon/WM_Shared/c3/runs/n1w/adapter_0064000.pt --eval-root C:/Dacon/WM_Shared/holdout_v1 \
    --out C:/Dacon/WM_Shared/c3/holdout/n1_g3/videos --guidance 3 --abs-mode auto

--guidance g samples with v + g (v - v_null), where v_null sees zero action features (0: off), as in wmgen.gen_cosmos_ac.
--reader names a motion reader (wmgen.c3.reader). --reader-weight w steers the sampler with the gradient of its log
likelihood of the commanded motion, and --samples n makes n videos per image and keeps the one it reads best.
--choose names other judges for that choice (wmgen.c3.choose), --keep-all keeps every sample and what the judges said.
--jump s goes from pure noise to noise level s in one step (wmgen.long_step). --repaint s averages the --samples videos instead of
choosing one and draws the mean again from noise level s.
--rough names a folder with a rough video of every clip (wmgen.arm.rough: the arm of the given image carried along by the commands).
The sampler starts from it at noise level --rough-level, and down to --rough-hold it is put back wherever it differs from the image.
A model that was trained with rough videos as an input (wmgen.c3.guide) makes them itself. It finds the camera of every image with
the network --finder (default: finder.pt beside the adapter), or takes it from --cameras. With --judge both arms of a picture move
in the rough video where nobody knows which one the commands belong to (wmgen.arm.look). With --ask-model too the model itself says
which one it is (wmgen.c3.which). If that is the second one, it moves alone, and the first one is held still (wmgen.c3.hold).
--only-look stops there: it writes cameras.json and makes no videos.
--again L draws every video twice (docs/STATUS.md 60): first as the other flags say, into <folder>/first/videos if --out is
<folder>/raw/videos, then again from noise level L of that video at --again-size and without guidance. The first time decides the motion,
the second one the look. The second time takes the cameras and the answers of the first. --again-adapter: other weights for it, which look
for the cameras themselves if they count the joints in another way (wmgen.arm.shown). --again-guidance: guidance for it after all, away
from the video without the rough one, or with --again-against from what other weights would draw.
--temperature: the size of the noise that a video starts from, in place of 1. Below 1 the videos stay nearer to the middle of the possible
ones (see sample). --again-temperature: the same for the second drawing.
--again-jump s: the first step of the second drawing goes straight from noise level L to s, as --jump does it for the first drawing;
--rough-jump is this for a video drawn from --rough.
Without --adapter the untouched release makes the videos, with the actions as --action-input says (wmgen.c3.pose).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from wmgen import long_step
from wmgen.arm import solid as sd
from wmgen.arm import which as two_arms
from wmgen.arm.match import JUDGES
from wmgen.c2_run import run
from wmgen.c3 import choose as ch
from wmgen.c3 import reader as rd
from wmgen.c3 import clips as cl
from wmgen.c3 import guide
from wmgen.c3 import hold as holding
from wmgen.c3 import tower as tw
from wmgen.c3 import weights as wt
from wmgen.c3 import which
from wmgen.c3.pose import ActionInput, measured
from wmgen.c3.train import load_trainable
from wmgen.conventions import looks_newer, to_older
from wmgen.mirrored import MIRRORED_AT, looks_mirrored, turn_round
from wmgen.offset_route import ENVELOPES, load_envelope, routed_joints
from wmgen.video_io import NUM_FRAMES, read_mp4, write_mp4
from wmscore import data as wdata

LATENT_FRAMES = 1 + (cl.CLIP - 1) // tw.TEMPORAL


def range_of(trained: dict) -> str:
    """Which envelope of wmgen.offset_route holds the joint readings that a model was trained on."""
    if trained.get("fix_wrist") and not trained.get("fix_mirrored"):
        raise SystemExit("there is no envelope for --fix-wrist without --fix-mirrored")
    return "wrist" if trained.get("fix_wrist") else "turned" if trained.get("fix_mirrored") else "sub5"


def read_commands(actions: np.ndarray, mode: str, action_input: ActionInput, trained: dict,
                  env: dict | None = None) -> tuple[np.ndarray, np.ndarray | None, bool, str]:
    """(16, 6) commands of a clip -> commands, joints to read relative to their start, hide the release's ten numbers?, how the
    robot counts ("usual", "newer" or "backwards"). The order is that of docs/STATUS.md 29 and 31, for every use of a trained
    model:

    1. The commands of a robot with LeRobot's newer way of counting lift and elbow are rewritten to the older one that all
       training robots use; wmgen.conventions recognizes one by its commands.
    2. A model whose training robots all count the same way (--fix-mirrored) gets the commands of a robot that counts lift and
       elbow backwards turned; wmgen.mirrored recognizes one by its commands.
    3. auto: joints outside the range of the training robots (as the model has read them) are read relative to their start; rel:
       all joints.
    4. A model that has learned to do without the ten numbers (--pose-dropout) does not get them if a joint that they need is
       read relative.
    keep judges nothing: the commands stay as they are, and since the zero points may then be wrong, such a model does not get
    the ten numbers."""
    can_hide = trained.get("pose_dropout", 0) > 0
    if mode == "keep":
        return actions, None, can_hide, "usual"
    counts = "usual"
    if looks_newer(actions):
        actions, counts = to_older(actions), "newer"
    elif trained.get("fix_mirrored") and looks_mirrored(actions, MIRRORED_AT):
        actions, counts = turn_round(actions), "backwards"
    rel = np.ones(actions.shape[-1], bool) if mode == "rel" else routed_joints(actions, env)
    return actions, rel, can_hide and action_input.needs(rel), counts


@dataclass
class Steer:
    """Classifier guidance: the score of the video plus `weight` times the gradient of the reader's log likelihood of the
    commanded motion. In terms of the velocity of a straight path x_t = (1 - s) x_0 + s e that is v - weight s / (1 - s) grad.
    The push is at most `limit` times the size of the velocity and is given for noise levels between `low` and `high`."""

    reader: rd.Reader
    weight: float
    limit: float = 0.5
    low: float = 0.2
    high: float = 0.99

    def push(self, lat: torch.Tensor, sigma: torch.Tensor, want: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        s = float(sigma[0])
        if not self.weight or not self.low <= s <= self.high:
            return torch.zeros_like(v)
        grad, _ = rd.log_likelihood_grad(self.reader, lat, sigma, want)
        push = -self.weight * s / (1 - s) * grad[:, :, 1:]
        size = push.flatten(1).norm(dim=1) / v.flatten(1).norm(dim=1)
        return push * (self.limit / size.clamp(min=self.limit)).view(-1, 1, 1, 1, 1)


class Others:
    """Other learned weights for the same model, usually worse ones: guidance away from what they would draw makes more of what the model
    does better than they do (autoguidance, Karras et al. 2024)."""

    def __init__(self, model: tw.GenModel, adapter: Path):
        own, state = dict(model.named_parameters()), torch.load(adapter, map_location="cpu", weights_only=False)
        self.seen, new = state["seen"], {n: t for n, t in state["ema"].items() if n in own or not n.startswith("act_out.")}
        if set(own) != set(new):
            raise SystemExit(f"{adapter} does not fit this model: {sorted(set(own) ^ set(new))[:6]}")
        self.weights = {n: t.to(own[n].device, own[n].dtype) for n, t in new.items()}

    @contextmanager
    def instead(self, model: tw.GenModel):
        own = {n: p.data for n, p in model.named_parameters()}
        try:
            for n, p in model.named_parameters():
                p.data = self.weights[n]
            yield
        finally:
            for n, p in model.named_parameters():
                p.data = own[n]


@torch.no_grad()
def sample(model: tw.GenModel, first: torch.Tensor, feats: torch.Tensor, steps: int, shift: float, guidance: float,
           seed: int, steer: Steer | None = None, want: torch.Tensor | None = None, jump: float = 0.0,
           first_guidance: float | None = None, begin: torch.Tensor | None = None, places: torch.Tensor | None = None,
           hold: float = 0.0, numbers: torch.Tensor | None = None, still: tuple[torch.Tensor, torch.Tensor] | None = None,
           guided_above: float = 0.0, keeps_actions: bool = False, against: Others | None = None, temperature: float = 1.0,
           leap: float = 0.0) -> torch.Tensor:
    """first (B, C, 1, h, w) clean latents of the given images -> (B, C, T, h, w). Every clip starts from the same noise.
    want (B, 16, 6): the commanded relative actions in z units, for `steer`. jump, first_guidance: see wmgen.long_step. begin: latents of a video to repaint from noise
    level `jump` instead of starting from pure noise; at the `places` it is put back after every step down to noise level `hold`.
    numbers: rough videos as the model's input, see wmgen.c3.guide; the other half of the guidance has neither them nor the actions.
    still: latents of a video and the places (B, 1, T - 1, h, w) that are kept as they are in it, see wmgen.c3.hold.
    guided_above: guidance only from this noise level upwards, where the motion is decided. Below it, where the look is, there is none.
    keeps_actions: the other half of the guidance lacks only the rough video. against: it lacks nothing, but these weights compute it.
    temperature: the size of the noise. If the possible videos were spread like a Gaussian, the sampler would carry the noise to a video as far
    from their middle as the noise is large. The score compares with one true video, and the middle is nearer to it than a random one.
    leap: the noise level that the first step from `begin` reaches (0: the sampler's own steps)."""
    b, c, _, h, w = first.shape
    noise = temperature * torch.randn(c, LATENT_FRAMES - 1, h, w, generator=torch.Generator().manual_seed(seed)).to(first)
    x = noise = noise.expand(b, -1, -1, -1, -1)
    scheduler = wt.make_scheduler(steps, shift)
    land = long_step.landing(scheduler, jump)
    told, both = ({}, {}) if numbers is None else ({"rough": numbers}, {"rough": torch.cat([numbers, torch.zeros_like(numbers)])})
    start = 0
    if begin is not None:
        x = long_step.repaint(scheduler, land, begin[:, :, 1:], x)
        start, land = land, max(land, long_step.landing(scheduler, leap))
    for i, t in enumerate(scheduler.timesteps):
        if i < start or start < i < land:
            continue
        lat = torch.cat([first, x], dim=2)
        sigma = torch.full((b,), float(t) / 1000, device=first.device)
        g = guidance if first_guidance is None or i >= land else first_guidance
        if g and float(t) / 1000 >= guided_above:
            if against is not None:
                v = model.velocity(lat, sigma, feats, **told).float()
                with against.instead(model):
                    null = model.velocity(lat, sigma, feats, **told).float()
            else:
                without = feats if keeps_actions else torch.zeros_like(feats)
                v, null = model.velocity(lat.repeat(2, 1, 1, 1, 1), sigma.repeat(2), torch.cat([feats, without]), **both).float().chunk(2)
            v = v + g * (v - null)
        else:
            v = model.velocity(lat, sigma, feats, **told).float()
        if steer is not None:
            v = v + steer.push(lat, sigma, want, v)
        if still is not None:
            v = holding.straight(v, x, float(scheduler.sigmas[i]), still[0][:, :, 1:], still[1])
        x = long_step.step(scheduler, i, land, v, t, x)
        s = float(scheduler.sigmas[max(i + 1, land)])
        if places is not None and s >= hold > 0:
            x = places * ((1 - s) * begin[:, :, 1:] + s * noise) + (1 - places) * x
            scheduler.last_sample = None  # else the sampler's corrector goes back to the state before this
    return torch.cat([first, x], dim=2)


@torch.no_grad()
def generate(model: tw.GenModel, vae: wt.Vae, images: list[np.ndarray], feats: torch.Tensor, height: int, width: int,
             steps: int, shift: float, guidance: float, seed: int, steer: Steer | None = None, want: torch.Tensor | None = None,
             samples: int = 1, notes: list | None = None, jump: float = 0.0, first_guidance: float | None = None,
             repaint: float = 0.0, chooser: ch.Chooser | None = None, keep=None, rough: np.ndarray | None = None,
             rough_level: float = 0.0, rough_hold: float = 0.0, scenes: dict[str, torch.Tensor] | None = None,
             better=None, held: torch.Tensor | None = None, guided_above: float = 0.0, solid=None, keeps_actions: bool = False,
             against: Others | None = None, temperature: float = 1.0, leap: float = 0.0) -> list[np.ndarray]:
    """One 16-frame uint8 video per image; frame 0 is the image itself. Of several samples the one stays whose motion the
    reader (or the chooser) finds closest to the commanded one; with `repaint` their mean is drawn again from that noise level
    instead. notes: receives the reader's error of every sample, one row per image. keep: called with the latents of all samples.
    rough (B, 17, height, width, 3): videos from which every sample starts at noise level `rough_level`, see sample. scenes: for a
    model with rough videos as an input, see wmgen.c3.guide, like better and solid. held: places that keep the given image, see
    wmgen.c3.hold. guided_above, keeps_actions, against, temperature, leap: see sample."""
    small = torch.from_numpy(np.stack([cl.resize_clip(im[None], height, width) for im in images]))
    first = vae.encode(small)
    want = None if want is None else want.to(vae.device)
    start, told = {}, {k: v for k, v in (("guided_above", guided_above), ("keeps_actions", keeps_actions), ("against", against)) if v}
    if temperature != 1:
        told["temperature"] = temperature
    if leap:
        told["leap"] = leap
    if scenes is not None:
        told["numbers"] = guide.numbers(scenes, vae.encode, vae.device, better, solid=solid)
    if held is not None and held.any():
        told["still"] = (vae.encode(small.repeat(1, cl.CLIP, 1, 1, 1)), held.to(vae.device))
    if rough is not None:
        rough = torch.from_numpy(rough)
        jump, start = rough_level, {"begin": vae.encode(rough), "places": guide.moved_places(rough).to(vae.device), "hold": rough_hold}
    lats = [sample(model, first, feats.to(vae.device), steps, shift, guidance, seed + k, steer, want, jump, first_guidance, **start, **told)
            for k in range(samples)]
    lat = lats[0]
    if repaint:
        lat = sample(model, first, feats.to(vae.device), steps, shift, guidance, seed + samples, steer, want, repaint,
                     begin=torch.stack(lats).mean(dim=0), **told)
    elif steer is not None or chooser is not None:
        every = torch.stack(lats)
        errors = (torch.stack([rd.error(steer.reader, x, want) for x in lats]) if chooser is None else  # samples, images
                  chooser(every, feats.to(vae.device), want, lambda x: to_frames(vae, x, images)))
        lat = every[errors.argmin(dim=0).to(lat.device), torch.arange(len(images), device=lat.device)]
        if notes is not None:
            notes.extend(errors.T.tolist())
        if keep is not None:
            keep(every)
    return to_frames(vae, lat, images)


def to_frames(vae: wt.Vae, lat: torch.Tensor, images: list[np.ndarray]) -> list[np.ndarray]:
    """Latents -> 16 uint8 frames per clip in the size of its given image, which itself is frame 0."""
    videos = []
    for image, video in zip(images, vae.decode(lat)):
        frames = F.interpolate(video[:, :NUM_FRAMES].transpose(0, 1), size=image.shape[:2], mode="bicubic", align_corners=False)
        frames = ((frames.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        frames[0] = image
        videos.append(frames)
    return videos


def load_adapted(snapshot: Path, adapter: Path | None, device, store: str, size: tuple[int, int] | None, cache_dir: Path,
                 untouched: dict | None = None):
    """-> model, saved state, (height, width), how it takes the actions. No adapter: the release, set up as `untouched` says."""
    state = {"step": 0, "seen": 0, "args": untouched}
    if adapter is not None:
        state = torch.load(adapter, map_location="cpu", weights_only=False)
    height, width = size or state["args"]["size"]
    cfg = tw.C3Config.from_json(snapshot / "transformer" / "config.json")
    action_input = ActionInput.parse(state["args"].get("action_input", "joints"))
    loras = None if adapter is None else tw.LoraSet(cfg, int(state["args"]["rank"]))
    model = wt.load_model(snapshot, height, width, device, store, loras, action_input, cache_dir=cache_dir,
                          view=state["args"].get("view", wt.VIEW), rough_numbers=guide.NUMBERS if state["args"].get("rough") else 0)
    if adapter is not None:
        load_trainable(model, state["ema"])
    return model.eval(), state, (height, width), action_input


def rough_videos(folder: Path, images: list[Path], height: int, width: int) -> np.ndarray:
    """The rough videos of these images in the model's size, (B, 17, height, width, 3); one of 16 frames gets its last frame twice."""
    out = []
    for p in images:
        v = read_mp4(folder / f"{p.stem}.mp4")
        if len(v) not in (cl.CLIP - 1, cl.CLIP):
            raise SystemExit(f"{folder / p.stem}.mp4 has {len(v)} frames")
        out.append(cl.resize_clip(np.concatenate([v, v[-1:]])[: cl.CLIP], height, width))
    return np.stack(out)


def of_the_first(flags: list[str]) -> list[str]:
    """What the first of two drawings is made with: these flags without those that --again keeps for the second one."""
    own = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    own.add_argument("--again")
    own.add_argument("--again-size", nargs=2)
    own.add_argument("--again-adapter")
    own.add_argument("--again-guidance")
    own.add_argument("--again-against")
    own.add_argument("--again-temperature")
    own.add_argument("--again-jump")
    return own.parse_known_args(flags)[1]


def drawn_once(args: argparse.Namespace) -> argparse.Namespace:
    """--again: makes the first videos, in a process of its own because of the memory. -> what is left to do with them. The cameras of the
    first weights are taken over, unless the second ones count the joints in another way: then these look for the cameras themselves."""
    before, after = ({} if a is None else torch.load(a, map_location="cpu", weights_only=False, mmap=True)["args"]
                     for a in (args.adapter, args.again_adapter or args.adapter))
    alike = (before.get("joints") or "") == (after.get("joints") or "")
    if args.which_arm is not None and not alike:
        raise SystemExit("--which-arm: these two weights count the joints in different ways, so the second might move another arm than the first")
    first = args.out.parents[1] / "first" / "videos"
    run("wmgen.c3.gen", *of_the_first(sys.argv[1:]), "--out", str(first))  # of two --out the last one counts
    cameras = first.parent / "cameras.json"
    halves = 2 if args.again_guidance and args.again_against is None else 1  # of the guidance, on the card together
    then = {"size": args.again_size, "guidance": args.again_guidance, "against": args.again_against, "guided_above": 0.0,
            "temperature": args.again_temperature, "jump": 0.0, "first_guidance": None, "rough_jump": args.again_jump,
            "batch": max(1, args.batch // halves), "rough": first, "rough_level": args.again, "rough_hold": 0.0,
            "adapter": args.again_adapter or args.adapter, "finder": None, "judge": None, "ask_model": False, "which_arm": None,
            "solid": None if after.get("solid") else args.solid}
    return argparse.Namespace(**{**vars(args), **then, "cameras": cameras if alike and cameras.exists() else None})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", type=Path, default=None, help="default: the pinned weights in the Hugging Face cache")
    ap.add_argument("--adapter", type=Path, default=None,
                    help="adapter_<clips>.pt or resume.pt of wmgen.c3.train (default: none, the untouched release)")
    ap.add_argument("--action-input", default="joints", help="without --adapter: how the commands enter, see wmgen.c3.pose")
    ap.add_argument("--view", choices=["third_person_view", "ego_view"], default=wt.VIEW, help="without --adapter: camera sentence")
    ap.add_argument("--eval-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, nargs=2, default=None, metavar=("H", "W"), help="default: as trained")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--shift", type=float, default=None, help="default: as trained")
    ap.add_argument("--guidance", type=float, default=0.0)
    ap.add_argument("--against", type=Path, default=None, metavar="ADAPTER", help="guidance away from what these weights of the same kind would draw (see Others) and "
                                                                                  "not from the video without actions")
    ap.add_argument("--guided-above", type=float, default=0.0, metavar="LEVEL", help="guidance only at noise levels from this one to 1")
    ap.add_argument("--jump", type=float, default=0.0, help="noise level that the first step reaches (0: the sampler's own steps)")
    ap.add_argument("--first-guidance", type=float, default=None, help="guidance of that long first step (default: as the others)")
    ap.add_argument("--abs-mode", choices=["keep", "auto", "rel"], default="keep",
                    help="keep: absolute reading as trained; auto: relative for joints outside the training envelope "
                         "(wmgen.offset_route, sub5 rule); rel: relative for every joint; see read_commands")
    ap.add_argument("--reader", type=Path, default=None, help="motion reader of wmgen.c3.reader")
    ap.add_argument("--reader-weight", type=float, default=0.0, help="strength of its gradient (0: it only chooses)")
    ap.add_argument("--reader-limit", type=float, default=0.5, help="largest push relative to the velocity")
    ap.add_argument("--reader-range", type=float, nargs=2, default=[0.2, 0.99], metavar=("LOW", "HIGH"), help="noise levels it acts on")
    ap.add_argument("--samples", type=int, default=1, help="videos per image, of which the reader keeps one")
    ap.add_argument("--choose", choices=ch.HOW, default=None, help="who keeps one instead of the reader, see wmgen.c3.choose")
    ap.add_argument("--idm", type=Path, default=None, help="our inverse dynamics model for --choose idm and both")
    ap.add_argument("--keep-all", type=Path, default=None, help="folder for every sample: s<k>/videos and what the judges said")
    ap.add_argument("--repaint", type=float, default=0.0, help="average the samples and draw their mean again from this noise level")
    ap.add_argument("--rough", type=Path, default=None, help="folder with a rough video <id>.mp4 of every clip to start from")
    ap.add_argument("--rough-level", type=float, default=0.9, help="noise level at which the sampler starts from it")
    ap.add_argument("--rough-jump", type=float, default=0.0, help="noise level that the first step from there reaches (0: the sampler's own steps)")
    ap.add_argument("--rough-hold", type=float, default=0.0, help="noise level down to which its moved places are put back (0: never)")
    ap.add_argument("--finder", type=Path, default=None, help="network of wmgen.arm.learn for a model that takes rough videos as an input")
    ap.add_argument("--rough-only", action="store_true", help="such a model gets the actions as numbers only where the camera is not known")
    ap.add_argument("--cameras", type=Path, default=None, help="cameras.json of an earlier run or of wmgen.arm.look instead of --finder")
    ap.add_argument("--solid", type=Path, default=None, help="model of the arm (wmgen.arm.solid_fit) that the rough videos show although the training had seven capsules")
    ap.add_argument("--judge", choices=JUDGES, default=None, help="network of wmgen.arm.match for pictures with two arms, beside --finder")
    ap.add_argument("--ask-model", action="store_true", help="where that network prefers the second arm, the model says which of the two moves (wmgen.c3.which)")
    ap.add_argument("--which-arm", type=Path, default=None, metavar="SOLID", help="model of the arm (wmgen.arm.solid_fit) that says which of two arms in a picture is bent like the readings; if it is the second one, that one moves alone (wmgen.arm.which)")
    ap.add_argument("--only-look", action="store_true", help="write cameras.json and make no videos")
    ap.add_argument("--again", type=float, default=None, metavar="LEVEL", help="draw every video again from this noise level, and larger")
    ap.add_argument("--again-size", type=int, nargs=2, default=[480, 640], metavar=("H", "W"))
    ap.add_argument("--again-adapter", type=Path, default=None, help="weights that finish the videos (default: --adapter)")
    ap.add_argument("--again-guidance", type=float, default=0.0, help="guidance of the second drawing. If no training clip of its weights was without actions, "
                                                                      "its other half lacks only the rough video")
    ap.add_argument("--again-against", type=Path, default=None, metavar="ADAPTER", help="--against of the second drawing")
    ap.add_argument("--temperature", type=float, default=1.0, help="size of the noise that the videos start from")
    ap.add_argument("--again-temperature", type=float, default=1.0, help="the same for the second drawing")
    ap.add_argument("--again-jump", type=float, default=0.0, metavar="LEVEL", help="--rough-jump of the second drawing")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--store", choices=["auto", "resident", "stream"], default="auto")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.reader is None and (args.reader_weight or args.samples > 1 and not (args.repaint or args.choose)):
        raise SystemExit("--reader-weight and --samples need --reader (or, for the samples, --choose or --repaint)")
    if args.choose and (args.samples < 2 or args.repaint or (args.choose != "evidence") != (args.idm is not None)):
        raise SystemExit("--choose is for several --samples without --repaint, and idm and both need --idm")
    if args.keep_all is not None and not args.choose:
        raise SystemExit("--keep-all needs --choose")
    if args.rough is not None and (args.jump or args.repaint):
        raise SystemExit("--rough has a start of its own, so not with --jump or --repaint")
    if args.first_guidance is not None and not args.jump:
        raise SystemExit("--first-guidance needs --jump")
    if (args.against and not args.guidance) or (args.again_against and not args.again_guidance) or (args.again_guidance and args.again is None):
        raise SystemExit("--against needs --guidance, --again-against needs --again-guidance, and that needs --again")
    if args.again is None and (args.again_temperature != 1 or args.again_jump):
        raise SystemExit("--again-temperature and --again-jump: this needs --again")
    if args.rough_jump and not (args.rough and args.rough_jump < args.rough_level and not args.rough_hold):
        raise SystemExit("--rough-jump needs --rough and a level below --rough-level, and leaves out the steps that --rough-hold is for")
    if args.again is not None:
        if args.rough or args.repaint or args.reader or args.samples > 1 or args.only_look or args.again_jump >= args.again:
            raise SystemExit("--again is for one plain video of every clip")
        args = drawn_once(args)
    device = torch.device(args.device)
    snapshot = wt.find_snapshot(args.snapshot)
    args.out.mkdir(parents=True, exist_ok=True)
    untouched = {"size": (256, 320), "shift": 5.0, "action_input": args.action_input, "view": args.view}
    model, state, (height, width), action_input = load_adapted(snapshot, args.adapter, device, args.store, args.size,
                                                               (args.adapter or args.out).parent, untouched)
    shift = args.shift if args.shift is not None else float(state["args"]["shift"])
    trained = state["args"]
    vae = wt.Vae(snapshot, device, torch.bfloat16 if device.type == "cuda" else torch.float32)
    env = load_envelope(ENVELOPES[range_of(trained)]) if args.abs_mode == "auto" else None
    keeps_actions, against = trained.get("action_dropout", 1) == 0, Others(model, args.against) if args.against is not None else None
    if args.guidance and against is None and keeps_actions and not trained.get("rough_dropout"):
        raise SystemExit("this model has never seen a clip without its actions or its rough video, so there is nothing to guide it away from")
    steer = Steer(rd.load(args.reader, device, trained), args.reader_weight, args.reader_limit,
                  *args.reader_range) if args.reader else None
    chooser = ch.Chooser(args.choose, model, ch.MotionError(args.idm, device) if args.idm else None) if args.choose else None
    std = torch.from_numpy(wdata.load_action_stats()[1]).float()
    shape, joints, own_solid, own_joints = guide.shapes_of((args.adapter or args.out).parent, device, trained.get("solid"), trained.get("joints"))
    if args.solid is not None:
        if own_solid:
            raise SystemExit(f"this model has learned from rough videos of its own solid model ({own_solid}), so not with --solid")
        shape = sd.load(args.solid, device)
    seer, better = None, guide.drawer(args.adapter.parent, device, trained["drawer"])[0] if trained.get("drawer") else None
    if trained.get("rough"):
        finder = args.finder or (args.adapter.parent / "finder.pt")
        if args.cameras is None and not finder.exists():
            raise SystemExit(f"this model takes rough videos as an input and needs --finder ({finder} does not exist) or --cameras")
        if args.cameras is not None and args.judge is not None:
            raise SystemExit("--judge is for looking, not for cameras that are known")
        if args.which_arm is not None:
            if args.cameras is not None or args.judge is not None:
                raise SystemExit("--which-arm is for looking, not for cameras that are known, and not beside --judge")
            told = sd.load(args.which_arm, device)
            told = two_arms.Fit(shape if shape is not None and shape.sha256 == told.sha256 else told)
        seer = guide.Cameras(finder, args.cameras, device, JUDGES.get(args.judge), shape, joints, own_joints or "", told if args.which_arm else None)
        earlier = args.out.parent / "cameras.json"
        if earlier.exists():  # of a run that was stopped: what its finished videos were made with
            found = json.loads(earlier.read_text(encoding="utf-8"))
            seer.found.update({n: r for n, r in found.items() if (args.out / f"{n}.mp4").exists()})
    elif args.rough_only or args.judge is not None or args.ask_model or args.only_look or args.solid is not None or args.which_arm is not None:
        raise SystemExit("--rough-only, --judge, --ask-model, --which-arm, --only-look and --solid are for a model that takes rough videos as an input")
    if args.ask_model and args.judge is None:
        raise SystemExit("--ask-model needs --judge")
    ask = lambda arms: which.evidence(model, vae.encode, arms, feats[-1], device)
    paths = sorted((args.eval_root / "images").glob("*.png"))[: args.limit or None]
    todo = [p for p in paths if not (args.out / f"{p.stem}.mp4").exists()]
    if seer is not None and args.cameras is not None and (lost := [p.stem for p in todo if p.stem not in seer.found]):
        raise SystemExit(f"{args.cameras} says nothing about {len(lost)} clips, not even that their camera is not known: {lost[:3]}")
    routed, hidden, counted, blind, t0 = {}, [], {"newer": [], "backwards": []}, [], time.time()
    for i in range(0, len(todo), args.batch):
        chunk = todo[i : i + args.batch]
        images = [np.asarray(Image.open(p).convert("RGB")) for p in chunk]
        feats, want, notes, scenes, held = [], [], [], [], []
        for p in chunk:
            actions = np.load(args.eval_root / "actions" / f"{p.stem}.npy")
            commands, rel, hide, counts = read_commands(actions, args.abs_mode, action_input, trained, env)
            if env is not None and rel.any():
                routed[p.stem] = [int(j) for j in np.flatnonzero(rel)]
            hidden += [p.stem] * hide
            if counts != "usual":
                counted[counts].append(p.stem)
            feats.append(action_input.features(commands, rel, hide))
            if seer is not None:
                scenes.append(seer.scene(p.stem, images[len(scenes)], commands, (height, width)))
                found = seer.found.get(p.stem)
                if args.ask_model:
                    scenes[-1] = which.settled(scenes[-1], found, ask)
                held.append(holding.of(scenes[-1], found, commands, seer.joints))
                if args.rough_only and scenes[-1]["known"]:
                    feats[-1] = torch.zeros_like(feats[-1])
            want.append(rd.relative_z(torch.from_numpy(commands)[None].float(), std)[0])

        def keep(every: torch.Tensor) -> None:
            for k, lat in enumerate(every):
                (args.keep_all / f"s{k}" / "videos").mkdir(parents=True, exist_ok=True)
                for p, frames in zip(chunk, to_frames(vae, lat, images)):
                    write_mp4(frames, args.keep_all / f"s{k}" / "videos" / f"{p.stem}.mp4")
            for i, p in enumerate(chunk):
                torch.save({"latents": every[:, i].half().cpu(), **{k: v[:, i].clone() for k, v in chooser.last.items()}},
                           args.keep_all / f"{p.stem}.pt")

        videos = [] if args.only_look else generate(
            model, vae, images, torch.stack(feats), height, width, args.steps, shift, args.guidance, args.seed,
            steer, torch.stack(want), args.samples, notes, args.jump, args.first_guidance, args.repaint, chooser,
            keep if args.keep_all is not None else None,
            rough_videos(args.rough, chunk, height, width) if args.rough else None, args.rough_level, args.rough_hold,
            guide.together(scenes) if scenes else None, better, torch.stack(held) if held else None, args.guided_above, shape, keeps_actions, against,
            args.temperature, args.rough_jump)
        for p, frames in zip(chunk, videos):
            write_mp4(frames, args.out / f"{p.stem}.mp4")
        if notes:
            with (args.out.parent / f"{args.choose or 'reader'}_errors.jsonl").open("a", encoding="utf-8") as f:
                f.writelines(json.dumps({"id": p.stem, "errors": [round(e, 4) for e in row]}) + "\n" for p, row in zip(chunk, notes))
        if seer is not None:
            blind += [p.stem for p, one in zip(chunk, scenes) if not one["known"]]
            (args.out.parent / "cameras.json").write_text(json.dumps(seer.found, indent=0), encoding="utf-8")
    stats = {"adapter": str(args.adapter), "adapter_step": state["step"], "adapter_clips": state["seen"], "steps": args.steps,
             "shift": shift, "guidance": args.guidance, "seed": args.seed, "abs_mode": args.abs_mode, "newer": counted["newer"],
             "routed": routed, **({"guided_above": args.guided_above} if args.guided_above else {}),
             **({"against": str(args.against), "against_clips": against.seen} if against is not None else {}),
             **({"guided_without": "rough video"} if args.guidance and against is None and keeps_actions else {}),
             **({"again": args.again} if args.again is not None else {}), **({"temperature": args.temperature} if args.temperature != 1 else {}),
             **({"jump": args.jump, "first_guidance": args.first_guidance} if args.jump else {}), **({"rough_jump": args.rough_jump} if args.rough_jump else {}),
             **({"samples": args.samples, "repaint": args.repaint} if args.repaint else {}),
             **({"samples": args.samples, "choose": args.choose, "idm": str(args.idm)} if args.choose else {}),
             **({"rough": str(args.rough), "rough_level": args.rough_level, "rough_hold": args.rough_hold} if args.rough else {}),
             **({"without_camera": blind, "rough_only": args.rough_only} if seer is not None else {}),
             **({"judge": str(JUDGES[args.judge]), "judge_sha256": hashlib.sha256(JUDGES[args.judge].read_bytes()).hexdigest(),
                 "second": sorted(n for n, r in seer.found.items() if r["second"])} if args.judge else {}),
             **({"asked": {"levels": which.LEVELS, "seeds": which.SEEDS, "lines": [which.FIRST, which.SECOND],
                           "hold": {"wider": holding.WIDER, "share": holding.SHARE, "near": holding.NEAR, "same": holding.SAME}},
                 "moves": {w: sorted(n for n, r in seer.found.items() if r.get("moves") == w) for w in ("first", "second", "both")}} if args.ask_model else {}),
             **({"which_arm": {"solid_sha256": seer.look.bent.solid.sha256, "alike": two_arms.ALIKE, "clearly": two_arms.CLEARLY, "as_big": two_arms.AS_BIG,
                               "hold": {"wider": holding.WIDER, "share": holding.SHARE, "near": holding.NEAR, "same": holding.SAME},
                               "two": sorted(n for n, r in seer.found.items() if r.get("second")),
                               "second": sorted(n for n, r in seer.found.items() if r.get("moves") == "second")}} if args.which_arm else {}),
             **({"solid": str(args.solid or args.adapter.parent / "solid.npz"), "solid_sha256": shape.sha256,
                 "solid_seconds": {k: round(v / len(todo), 2) for k, v in shape.seconds.items()} if todo else None} if shape is not None else {}),
             **({"joints_sha256": own_joints} if own_joints else {}),
             **({"drawer": str(args.adapter.parent / "paint.pt"), "drawer_sha256": trained["drawer"]} if better is not None else {}),
             **({"turned": counted["backwards"], "mirrored_at": MIRRORED_AT, "pose_hidden": hidden} if action_input.robot else {}),
             "size": [height, width], "action_input": str(action_input), "n": len(todo), "batch": args.batch,
             **({"reader": str(args.reader), "reader_weight": args.reader_weight, "reader_limit": args.reader_limit,
                 "reader_range": args.reader_range, "samples": args.samples} if args.reader else {}),
             "sec_per_sample": round((time.time() - t0) / len(todo), 2) if todo else None,
             "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else 0}
    if todo:  # a resume that generated nothing keeps the earlier stats
        (args.out.parent / "gen_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
