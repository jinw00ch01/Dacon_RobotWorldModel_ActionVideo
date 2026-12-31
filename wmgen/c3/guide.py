"""The rough video of a clip (wmgen.arm) as an input of the video model.

A token of the video stands for 32 x 32 pixels of four frames (the first ones for the given image alone). To every token a linear
layer adds what NUMBERS numbers say about the same place and time: the latents of the rough video, how much of the place each
part of the arm covers, what the rough video shows there (moved, painted, filled in), and a one. A clip whose camera is not
known has zeros instead, so the same model works with and without a rough video. If nobody knows which of two arms the commands move
(wmgen.arm.look), both do in the rough video. No clip of a training has that.

The arm of the rough video consists of seven capsules (wmgen.arm.rough) or, with `solid`, of a model of the arm that was learned from
the training videos (wmgen.arm.solid), which is first brought onto the arm of the given image. Where the joints are at every frame is
worked out from the commands: `joints` is wmgen.c3.pose.measured, or a network of wmgen.arm.shown.
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from wmgen.arm import cameras, look, rough
from wmgen.arm import solid as sd
from wmgen.c3 import tower as tw
from wmgen.c3 import window as wd
from wmgen.c3.clips import CLIP
from wmgen.c3.pose import Corrections, measured

TOKEN = 32  # pixels
CELLS = TOKEN // rough.HINT_CELL
LATENTS = 4 * 48
NUMBERS = LATENTS + tw.TEMPORAL * CELLS**2 * rough.HINTS + 1
LATENT_PIXELS = 16  # of the video per latent place, in both directions
ROUGH_CHANGE = 20  # a grey level difference from the given image by which a place of a rough video counts as moved


def scene(picture: np.ndarray, commands: torch.Tensor, camera: torch.Tensor, zero: torch.Tensor, size: tuple[int, int],
          shape: dict[str, torch.Tensor] | None = None, joints=measured) -> dict[str, torch.Tensor]:
    """What `numbers` needs of one clip: its first picture (H, W, 3) uint8 in full size, (16, 6) commands, the camera (7,) and the
    errors of the joints' zero points (6,). shape: what wmgen.arm.solid.fitted has found from there, if the solid model is to be drawn."""
    q = joints(torch.as_tensor(commands).double()) + zero
    if shape is None:
        return {"known": torch.tensor(True), "q": q.float(), "camera": camera.float(), **rough.still(picture, q[0], camera, size)}
    q = sd.corrected(q.float(), shape["zero"], shape["gain"])
    return {"known": torch.tensor(True), "q": q, "camera": shape["camera"], "lens": shape["lens"], "paint": shape["paint"],
            **rough.still(picture, q[0], shape["camera"], size, mask=shape["mask"].numpy())}


def nothing(size: tuple[int, int], solid: bool = False) -> dict[str, torch.Tensor]:
    """The same for a clip whose camera is not known."""
    black = np.zeros((*size, 3), np.uint8)
    empty = rough.still(black, torch.zeros(6), torch.zeros(7), size, mask=np.zeros(size, bool))
    more = {"lens": torch.tensor(0.0), "paint": torch.zeros(sd.PAINTS, 3)} if solid else {}
    return {"known": torch.tensor(False), "q": torch.zeros(CLIP, 6), "camera": torch.zeros(7), **more, **empty}


class Scenes:
    """The scenes of the clips of a plan (wmgen.c3.clips). The camera of an episode is known better than one picture tells, so it is
    used with such errors as a camera found in a single picture has (wmgen.arm.cameras.disturbed); these depend only on the
    clip's place in the order. shapes (wmgen.c3.shapes.Shapes): where the solid model came to lie in the clips' first pictures when it
    was brought there from these cameras."""

    def __init__(self, plan: dict, corrected: Corrections, size: tuple[int, int], seed: int = 0, table: dict | None = None,
                 joints=measured, shapes=None):
        table = cameras.load_table() if table is None else table
        self.robot, self.episode = plan["dataset"], plan["episode"]
        name = dict(zip(self.episode.tolist(), self.robot.tolist()))  # of the dataset of every episode that the plan uses
        number = [int(re.search(r"episode_(\d+)", str(v))[1]) for v in plan["video"]]
        self.known = [table.get((str(plan["names"][name[e]]), n)) if e in name else None for e, n in enumerate(number)]
        self.corrected, self.size, self.seed, self.joints, self.shapes = corrected, tuple(size), seed, joints, shapes

    def found(self, clip: int, commands: torch.Tensor, change=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Commands (16, 6) as this robot's others count them, the camera (7,) and the errors of the zero points (6,) that the clip's first
        picture might have told. None if the camera of its episode is not known."""
        known = self.known[int(self.episode[clip])]
        if known is None:
            return None
        commands = self.corrected(commands[None], [int(self.robot[clip])])[0]
        camera = known["camera"] if change is None else change.camera(known["camera"])
        return commands, *cameras.disturbed(self.joints(commands.double())[0], camera, known["zero"], np.random.default_rng([self.seed, clip]))

    def __call__(self, clip: int, picture: np.ndarray, commands: torch.Tensor, change=None) -> dict[str, torch.Tensor]:
        """change: what has been done to the picture (wmgen.c3.vary.Change)."""
        if self.shapes is not None and self.known[int(self.episode[clip])] is not None:
            commands = self.corrected(commands[None], [int(self.robot[clip])])[0]
            shape = self.shapes(clip) if change is None else change.shape(self.shapes(clip))
            return scene(picture, commands, shape["camera"], torch.zeros(6), self.size, shape, self.joints)
        found = self.found(clip, commands, change)
        if found is None:
            return nothing(self.size, self.shapes is not None)
        return scene(picture, *found, self.size, joints=self.joints)


class Cameras:
    """The cameras of clips that a trained model is to continue: each found in the clip's first picture, or read from a file of such.
    judge: network of wmgen.arm.match, with which both arms move where nobody knows which one is commanded. bent: a wmgen.arm.which.Fit, which
    says which one it is. solid: the model of wmgen.arm.solid, which then is brought onto the arm of every picture; where it came to lie is
    kept with the camera.
    counted: sha256 of the network `joints`, "" for the usual way. A camera belongs to the joints that it was found with, so a file
    with cameras that were found with others is refused."""

    def __init__(self, finder: Path | None, file: Path | None, device, judge: Path | None = None, solid: sd.Solid | None = None, joints=measured,
                 counted: str = "", bent=None):
        self.solid, self.joints, self.counted = solid, joints, counted
        self.look = look.Looker(finder, device, judge=judge, bent=bent) if file is None else None
        self.found = {} if file is None else json.loads(file.read_text(encoding="utf-8"))
        if any(one.get("joints", "") != counted for one in self.found.values()):
            raise SystemExit(f"the cameras in {file} were found with other joints than this model's ({counted or 'wmgen.c3.pose.measured'})")

    def scene(self, name: str, image: np.ndarray, commands: np.ndarray, size: tuple[int, int]) -> dict[str, torch.Tensor]:
        """The clip's scene, or nothing if the joint readings and the image do not fit together. "more": those of other arms that move too."""
        commands = torch.from_numpy(np.asarray(commands)).double()
        if self.look is not None and name not in self.found:
            self.found[name] = {**look.record(self.look(image, self.joints(commands)[0])), **({"joints": self.counted} if self.counted else {})}
        one = self.found.get(name)
        if one is None or not look.trusted(one):
            return nothing(size, self.solid is not None)
        arms = look.arms(one)
        first, *more = (scene(image, commands, *arm, size, self.shape(one, i, image, commands, *arm), self.joints) for i, arm in enumerate(arms))
        return {**first, "more": more}

    def shape(self, record: dict, i: int, image: np.ndarray, commands: torch.Tensor, camera: torch.Tensor, zero: torch.Tensor):
        """What `scene` needs of the solid model for arm i of a clip: from the clip's record, or found and noted there. A record that
        another model has left counts for nothing."""
        if self.solid is None:
            return None
        q0 = (self.joints(commands)[:1] + zero).float()
        if record.get("shapes", {}).get("model") != self.solid.sha256:
            record["shapes"] = {"model": self.solid.sha256}
        notes = record["shapes"]
        with sd.timed(self.solid, "found"):
            if str(i) not in notes:
                found = sd.align(self.solid, [image], q0, camera[None])
                notes[str(i)] = {k: v[0].cpu().numpy().round(5).tolist() for k, v in found.items()}
            found = {k: torch.tensor(v, dtype=torch.float32) for k, v in notes[str(i)].items()}
            there = {k: v[None].to(self.solid.dark) for k, v in found.items()}
            return {**found, "mask": torch.from_numpy(sd.masks(self.solid, [image], q0, there)[0])}


def moved_places(rough: torch.Tensor) -> torch.Tensor:
    """(B, 17, H, W, 3) uint8 rough videos -> (B, 1, T - 1, h, w): 1 for the latent places after the first frame in which the
    video differs from its first frame."""
    x = rough.permute(0, 1, 4, 2, 3).float()
    x = F.avg_pool2d(x.flatten(0, 1), 4).unflatten(0, x.shape[:2])  # single pixels do not count
    apart = (x[:, 1:] - x[:, :1]).abs().amax(dim=2)  # (B, 16, H / 4, W / 4)
    apart = F.max_pool3d(apart[:, None], (tw.TEMPORAL, LATENT_PIXELS // 4, LATENT_PIXELS // 4))
    return (apart > ROUGH_CHANGE).float()


def tokens(latents: torch.Tensor, hints: torch.Tensor) -> torch.Tensor:
    """Latents (B, 48, T, h, w) of the rough videos and their hints (B, 4 T - 3, 2 h, 2 w, HINTS) -> (B, T h w / 4, NUMBERS)."""
    b, _, t, h, w = latents.shape
    latents = latents.clone()
    latents[:, :, 0] = 0  # the given image, which the model has
    frames = [0] * (tw.TEMPORAL - 1) + list(range(hints.shape[1]))  # the first latent frame holds one frame
    x = hints[:, frames].reshape(b, t, tw.TEMPORAL, h // 2, CELLS, w // 2, CELLS, rough.HINTS)
    x = x.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(b, t * h * w // 4, -1)
    return torch.cat([tw.patchify(latents, 2), x.to(latents), torch.ones_like(x[..., :1]).to(latents)], -1)


def owned(folder: Path, name: str, sha256: str = "") -> tuple[Path, str]:
    """A file in the folder of a run that its rough videos need, and its sha256, which has to be the given one if one is given."""
    path = folder / name
    if not path.exists():
        raise SystemExit(f"the rough videos of this model need a file of their own, and {path} does not exist")
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha256 and found != sha256:
        raise SystemExit(f"{path} is another file than the one of the training ({found}, not {sha256})")
    return path, found


def drawer(folder: Path, device, sha256: str = ""):
    """The network of wmgen.arm.paint in the folder of a run whose model takes its videos instead of the rough ones -> what `numbers`
    needs of it, and its sha256."""
    from wmgen.arm import paint  # which itself needs the scenes of this module

    path, found = owned(folder, "paint.pt", sha256)
    return functools.partial(paint.better, paint.load(path, device)), found


def shapes_of(folder: Path, device, solid: str | None, joints: str | None):
    """The solid model solid.npz (wmgen.arm.solid_fit) and the network joints.pt (wmgen.arm.shown) in the folder of a run whose rough
    videos are made with them, None or wmgen.c3.pose.measured without, and the sha256 of both. solid, joints: the known sha256, "" if
    there is a file of which it is not known, None if there is none."""
    from wmgen.arm import shown  # which itself needs wmgen.c3

    model, answer = None, measured
    if solid is not None:
        path, solid = owned(folder, "solid.npz", solid)
        model = sd.load(path, device)
    if joints is not None:
        path, joints = owned(folder, "joints.pt", joints)
        answer = shown.load(path)
    return model, answer, solid, joints


@torch.no_grad()
def numbers(scenes: dict[str, torch.Tensor], encode, device, better=None, near: list | None = None,
            piece: tuple[tuple[int, int], torch.Tensor] | None = None, solid: sd.Solid | None = None) -> torch.Tensor:
    """A batch of scenes -> (B, N, NUMBERS). encode: uint8 videos (B, T, H, W, 3) -> latents (B, 48, T', h, w). better: see drawer.
    near: gets (B, T' - 1, h, w), 1 at the latent places where the arm moves in the rough video and at those beside them, because a
    camera is only known to about half a place. Clips without a rough video have none.
    piece: size in pixels and corners (B, 2) of the parts of the pictures that the clips consist of (wmgen.c3.window).
    solid: the model that the scenes' shapes belong to, see `scene`."""
    b, height, width = scenes["small"].shape[:3]
    if piece is not None:
        height, width = piece[0]
    out = torch.zeros(b, (1 + (CLIP - 1) // tw.TEMPORAL) * (height // TOKEN) * (width // TOKEN), NUMBERS, device=device)
    videos, hints, known = [], [], scenes["known"].nonzero()[:, 0].tolist()
    more = scenes.get("more", [[]] * b)
    for i in known:
        arms = [{k: v[i] for k, v in scenes.items() if k != "more"}, *more[i]]
        arms = [{k: v.to(device, non_blocking=True) for k, v in arm.items()} for arm in arms]
        if solid is None:
            made = [rough.render(arm, arm["q"], arm["camera"]) for arm in arms]
        else:
            with sd.timed(solid, "drawn"):
                made = [sd.render(solid, arm, arm["q"], arm["camera"]) for arm in arms]
        video, marks = rough.laid(made if better is None else [(better(arm, v, m), m) for arm, (v, m) in zip(arms, made)])
        said = torch.stack([rough.hints(arm["q"], arm["camera"], marks) for arm in arms]).amax(0)
        if piece is not None:
            video, said = wd.cut(video, piece[1][i], piece[0]), wd.cut(said, piece[1][i], piece[0], CELLS)
        videos.append(video)
        hints.append(said)
    if known:
        out[known] = tokens(encode(torch.stack(videos)).to(device), torch.stack(hints))
    if near is not None:
        near.append(torch.zeros(b, (CLIP - 1) // tw.TEMPORAL, height // LATENT_PIXELS, width // LATENT_PIXELS, device=device))
        if known:
            near[-1][known] = F.max_pool2d(moved_places(torch.stack(videos))[:, 0], 3, 1, 1).to(device)
    return out


def together(scenes: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """A batch. "more" stays a list for each clip."""
    return {**{k: torch.stack([s[k] for s in scenes]) for k in scenes[0] if k != "more"}, "more": [s.get("more", []) for s in scenes]}


@torch.no_grad()
def start(model: tw.GenModel, share: float) -> None:
    """The layer of a new training: the latents of the rough video enter like the noisy ones, `share` times as strong; the hints
    not at all. At a high noise level that looks to the model like a trace of the video that it has to find."""
    model.rough_in.weight.zero_()
    model.rough_in.weight[:, :LATENTS] = share * model.s("proj_in.weight")
