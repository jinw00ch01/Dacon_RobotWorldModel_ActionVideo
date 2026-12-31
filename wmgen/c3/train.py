"""LoRA training of Cosmos3's generation pathway on SO-100 clips, on anything from an 8GB laptop card to a 96GB one.

Input: the released snapshot and open/data/train. Clips are decoded, encoded by the Wan2.2 VAE and used once, in the
fixed order of wmgen.c3.clips, so there is no latent cache, and a stopped run continues at the next unseen clip.
Trainable: LoRA on the seven matrices of every generation layer, all small generation modules (norms, input and output
projections, time embedder), and the projection of the actions (--action-input, see wmgen.c3.pose).

python -m wmgen.c3.train --out <run folder> --size 256 320 --samples 64000

GPUs with more than 20GB hold all weights; smaller ones stream them from RAM. How many layers keep their activations
instead of being recomputed follows from the free memory. A run may move between machines through --mirror (Google Drive
on Colab). Creating a file named STOP in the run folder saves and ends the run.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from wmgen.c3 import byhand
from wmgen.c3 import clips as cl
from wmgen.c3 import guide
from wmgen.c3 import reader as rd
from wmgen.c3 import tower as tw
from wmgen.c3 import weights as wt
from wmgen.c3 import window as wd
from wmgen.c3.pose import POSE_NUMBERS, ActionInput, Corrections, measured
from wmgen.c3.shapes import Shapes
from wmgen.c3.vary import Vary
from wmscore import data as wdata

VAL_WINDOWS = wdata.REPO / "configs" / "splits" / "holdout_v1_val_windows.csv"
VAL_CAMERAS = wdata.REPO / "configs" / "arm_val_cameras.json"  # of these windows, found by wmgen.arm.look in their first pictures
VAL_SIGMAS = (0.3, 0.6, 0.85, 1.0)
PLAN_LENGTH = 400_000
# RMS of the action features (6 relative, 6 step, 6 absolute) over the first 64,000 training windows of the plan: noise on
# the actions is given in these units, so that a noise level means the same for actions and video
FEATURE_RMS = (0.87, 0.86, 0.84, 0.87, 0.40, 1.23, 0.59, 0.53, 0.57, 0.69, 0.28, 1.40, 0.28, 0.22, 0.24, 0.28, 0.25, 0.28)


def git_commit() -> str:
    flags = {"creationflags": 0x08000000} if hasattr(subprocess, "CREATE_NO_WINDOW") else {}
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True,
                              **flags).stdout.strip()
    except OSError:
        return "unknown"


def groups(model: tw.GenModel) -> dict[str, list[tuple[str, torch.nn.Parameter]]]:
    out = {"lora": [], "small": [], "action": [], "rough": []}
    for n, p in model.named_parameters():
        if p.requires_grad:
            out[next((k for k, start in (("lora", "lora."), ("action", "act_"), ("rough", "rough_")) if n.startswith(start)), "small")].append((n, p))
    return {k: v for k, v in out.items() if v}


class Ema:
    """Running average of the trainable parameters, on the GPU if there is room and in RAM otherwise."""

    def __init__(self, named: list[tuple[str, torch.nn.Parameter]], decay: float, every: int, device):
        self.named, self.decay, self.every = named, decay, every
        self.avg = {n: p.detach().to(device, copy=True) for n, p in named}

    @torch.no_grad()
    def update(self, step: int) -> None:
        if step % self.every:
            return
        d = min(self.decay, (1 + step) / (10 + step)) ** self.every  # a short memory at the start
        for n, p in self.named:
            a = self.avg[n]
            a.mul_(d).add_(p.detach().to(a.device), alpha=1 - d)


def pack(named) -> dict[str, torch.Tensor]:
    """CPU copy: LoRA in bf16 (as it is applied), the small modules in fp32."""
    return {n: t.detach().to("cpu", torch.bfloat16 if n.startswith("lora.") else torch.float32, copy=True) for n, t in named}


def load_trainable(model: tw.GenModel, state: dict[str, torch.Tensor]) -> None:
    """The output projection of the actions exists only in joint training: sampling leaves it out, a new one starts at zero. An
    adapter that has not seen rough videos leaves their input layer as it is."""
    own = {n: p for n, p in model.named_parameters() if n in state or p.requires_grad and not n.startswith(("act_out.", "rough_in."))}
    state = {n: t for n, t in state.items() if n in own or not n.startswith("act_out.")}
    if set(own) != set(state):
        raise ValueError(f"adapter does not fit this model: {sorted(set(own) ^ set(state))[:6]}")
    with torch.no_grad():
        for n, p in own.items():
            p.copy_(state[n].to(p.device, p.dtype))


def write(path: Path, state: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    for _ in range(120):
        try:
            tmp.replace(path)
            return
        except PermissionError:  # Windows: something still reads the old file (wmgen.c3.carry_on, a virus scanner)
            time.sleep(1)
    tmp.replace(path)


class LatentLog:
    """The encoded clips of a run, kept for later experiments that need latents: files of `size` clips named after the first
    and last position in the clip order. A run that was stopped and resumed may have written some clips twice."""

    def __init__(self, folder: Path | None, size: int = 512):
        self.folder, self.size, self.rows = folder, size, []
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)

    def add(self, clips: torch.Tensor, x0: torch.Tensor, actions: torch.Tensor) -> None:
        if self.folder is None:
            return
        self.rows.append((clips, x0.to("cpu", torch.float16), actions))
        if sum(len(r[0]) for r in self.rows) >= self.size:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        clips, latents, actions = (torch.cat(c) for c in zip(*self.rows))
        write(self.folder / f"clips_{int(clips[0]):07d}_{int(clips[-1]):07d}.pt", {"clip": clips, "latents": latents, "actions": actions})
        self.rows = []


class SavedLatents:
    """Clips that a run over the same plan wrote with --save-latents: read back instead of decoded and encoded again. The
    last two files stay in RAM; none stays mapped, because Windows counts a mapped file as memory in use."""

    def __init__(self, folder: Path | None):
        self.files, self.at, self.open = [], {}, {}
        for path in sorted(folder.glob("clips_*.pt")) if folder is not None else []:
            clips = torch.load(path, map_location="cpu", mmap=True, weights_only=True)["clip"].tolist()
            self.at.update({c: (len(self.files), i) for i, c in enumerate(clips)})
            self.files.append(path)

    def whole_batches(self, first: int, last: int, batch: int) -> set[int]:
        """The clips of all batches that need no video."""
        starts = [s for s in range(first, last, batch) if all(c in self.at for c in range(s, min(s + batch, last)))]
        return {c for s in starts for c in range(s, min(s + batch, last))}

    def get(self, clips: torch.Tensor, recorded: torch.Tensor | None = None) -> torch.Tensor:
        """`recorded`: what the files of the plan say about the actions of these clips. The files here are found by the place of a clip in
        the order alone, and in another order (wmgen.c3.clips --after) the same place is another clip: its actions tell."""
        out = []
        for n, (k, i) in enumerate(map(self.at.__getitem__, clips.tolist())):
            if k not in self.open:
                self.open = dict(list(self.open.items())[-1:])
                self.open[k] = {name: v for name, v in torch.load(self.files[k], map_location="cpu", weights_only=True).items() if name != "clip"}
            if recorded is not None and not torch.equal(self.open[k]["actions"][i], recorded[n]):
                raise SystemExit(f"{self.files[k]} belongs to another order of clips: clip {int(clips[n])} has other actions there")
            out.append(self.open[k]["latents"][i])
        return torch.stack(out)


class MotionJudge:
    """How far the motion in the video that a velocity points to is from the commanded one, for a frozen motion reader.

    The clean estimate x_t - sigma v is noised again to a random level, which the reader knows: it then looks at the
    motion and not at fine detail, and a blurred estimate looks to it like the clips it was trained on.
    """

    def __init__(self, path: Path, device, low: float, high: float, trained: dict):
        self.reader, self.low, self.high = rd.load(path, device, trained), low, high

    def draw(self, shape: torch.Size, rng: torch.Generator, device) -> tuple[torch.Tensor, torch.Tensor]:
        level = self.low + (self.high - self.low) * torch.rand(shape[0], device=device, generator=rng)
        return level, torch.randn(shape, device=device, generator=rng)

    def __call__(self, v: torch.Tensor, xt: torch.Tensor, sigma: torch.Tensor, want: torch.Tensor, drawn: tuple) -> torch.Tensor:
        (level, noise), wide = drawn, (-1, 1, 1, 1, 1)
        x0, s = xt[:, :, 1:].float() - sigma.view(wide) * v.float(), level.view(wide)
        mean, _ = self.reader(torch.cat([xt[:, :, :1].float(), (1 - s) * x0 + s * noise[:, :, 1:]], dim=2), level)
        return F.smooth_l1_loss(mean[:, 1:], want[:, 1:], beta=0.05, reduction="none").mean(dim=(1, 2))


class Mirror:
    """A second copy of the run in a slow or unreliable folder (Google Drive on Colab), written in the background.

    Two resume files take turns, each declared complete by a small .json written after it, so a session that dies during
    a copy still leaves the older one. Files are overwritten in place, and emptied before they are deleted, because
    Drive's trash counts as used space.
    """

    SLOTS = ("resume_a", "resume_b")

    def __init__(self, local: Path, remote: Path | None, keep: int):
        self.local, self.remote, self.keep = local, remote, keep
        self.job: Future | None = None
        self.pool = ThreadPoolExecutor(1)
        if remote is not None:
            remote.mkdir(parents=True, exist_ok=True)

    def notes(self) -> dict[str, int]:
        """slot -> clips seen, for the slots whose file is complete."""
        out = {}
        for s in self.SLOTS:
            pt, note = self.remote / f"{s}.pt", self.remote / f"{s}.json"
            try:
                n = json.loads(note.read_text(encoding="utf-8"))
                if n["bytes"] == pt.stat().st_size:
                    out[s] = n["seen"]
            except (OSError, ValueError, KeyError):
                continue
        return out

    def pull(self) -> None:
        """Before a run: fetch the plan, the log and the newest complete state unless this machine has a state."""
        if self.remote is None or (self.local / "resume.pt").exists():
            return
        for name in ("plan.npz", "log.jsonl", "paint.pt"):
            if (self.remote / name).exists():
                shutil.copyfile(self.remote / name, self.local / name)
        for s, seen in sorted(self.notes().items(), key=lambda x: -x[1]):
            try:
                state = torch.load(self.remote / f"{s}.pt", map_location="cpu", weights_only=False)
            except Exception as e:  # a damaged copy: use the other one
                print(f"mirror: {s} unreadable ({e})", flush=True)
                continue
            write(self.local / "resume.pt", state)
            print(f"mirror: fetched the state at clip {seen}", flush=True)
            return

    def wait(self) -> None:
        if self.job is not None:
            try:
                self.job.result()
            except Exception as e:  # the run goes on without the mirror; the next save tries again
                print(f"mirror: copy failed ({e})", flush=True)
            self.job = None

    def push(self, state: dict, milestone: Path | None) -> None:
        if self.remote is None:
            return
        self.wait()
        self.job = self.pool.submit(self._copy, state, milestone)

    def _copy(self, state: dict, milestone: Path | None) -> None:
        notes = self.notes()
        slot = min(self.SLOTS, key=lambda s: notes.get(s, -1))
        note = self.remote / f"{slot}.json"
        note.write_text(json.dumps({"seen": state["seen"], "bytes": -1}), encoding="utf-8")
        with open(self.remote / f"{slot}.pt", "wb") as f:
            torch.save(state, f)
            size = f.tell()  # Drive shows an older size for a moment after the file is closed
        note.write_text(json.dumps({"seen": state["seen"], "bytes": size}), encoding="utf-8")
        for name in ("plan.npz", "log.jsonl", "config.json", "paint.pt"):
            if (self.local / name).exists() and not (name == "paint.pt" and (self.remote / name).exists()):  # which never changes
                shutil.copyfile(self.local / name, self.remote / name)
        if milestone is not None:
            shutil.copyfile(milestone, self.remote / milestone.name)
            for old in sorted(self.remote.glob("adapter_*.pt"))[: -self.keep]:
                open(old, "wb").close()
                old.unlink()


RECIPE = ("size", "rank", "lr", "small_lr", "action_lr", "warmup", "shift", "grid_prob", "action_dropout", "joint_prob",
          "joint_weight", "motion_loss", "motion_noise", "action_input", "view", "pose_dropout", "fix_mirrored", "fix_wrist",
          "skip_frozen", "rough", "rough_dropout", "rough_only", "rough_lr", "arm_weight", "vary", "noise_below", "window", "drawer", "solid",
          "joints", "ema", "seed")


def changed_settings(saved: dict, now: dict) -> dict[str, tuple]:
    """Settings that shape the training and differ from the saved run. Batch and accumulation may trade places when a run
    moves to another GPU, only their product counts. A run from before an option existed was trained with its default."""
    pairs = {k: (saved.get(k, parser().get_default(k)), now[k]) for k in RECIPE}
    pairs["batch x accum"] = tuple(a["batch"] * a["accum"] for a in (saved, now))
    return {k: (a, b) for k, (a, b) in pairs.items() if a != b}


class Run:
    """Checkpoints of one run folder: resume.pt (parameters, optimizer moments, average) and adapter_<clips>.pt."""

    def __init__(self, out: Path, mirror: Mirror, ema: Ema, opt, args):
        self.out, self.mirror, self.ema, self.opt = out, mirror, ema, opt
        self.meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        self.fresh_at = 0  # step at which the optimizer moments were empty

    def save(self, step: int, seen: int, milestone: bool) -> None:
        self.mirror.wait()  # its thread may still be reading the previous state
        meta = {"step": step, "seen": seen, "args": self.meta}
        ema = pack(self.ema.avg.items())
        moments = [{k: v.detach().to("cpu", torch.bfloat16 if v.ndim else v.dtype) for k, v in self.opt.state[p].items()}
                   for _, p in self.ema.named]
        write(self.out / "resume.pt", {"params": {n: p.detach().cpu() for n, p in self.ema.named}, "moments": moments,
                                       "fresh_at": self.fresh_at, "ema": ema, **meta})
        path = None
        if milestone:
            path = self.out / f"adapter_{seen:07d}.pt"
            write(path, {"ema": ema, **meta})
        if self.mirror.remote is not None:
            self.mirror.push({"params": pack(self.ema.named), "ema": ema, **meta}, path)  # a third of the full state

    def restore(self) -> tuple[int, int]:
        state = torch.load(self.out / "resume.pt", map_location="cpu", weights_only=False)
        if set(state["params"]) != {n for n, _ in self.ema.named}:
            raise SystemExit(f"{self.out / 'resume.pt'} belongs to a different model or rank")
        changed = changed_settings(state["args"], self.meta)
        if changed and not self.meta["change_settings"]:
            raise SystemExit(f"{self.out / 'resume.pt'} was trained with other settings (saved, now): {changed}")
        with torch.no_grad():
            for n, p in self.ema.named:
                p.copy_(state["params"][n].to(p.device, p.dtype))
                self.ema.avg[n].copy_(state["ema"][n])
        self.fresh_at = state.get("fresh_at", state["step"])  # a mirrored state has no moments: warm up again
        for (_, p), m in zip(self.ema.named, state.get("moments", [])):
            self.opt.state[p] = {k: v.to(p.device, torch.float32) for k, v in m.items()}
        return state["step"], state["seen"]


def auto_keep(model: tw.GenModel, opt, batch: int, tokens: int, reserve_gib: float) -> int:
    """How many layers can hold what their backward pass needs."""
    if model.text_k.device.type != "cuda":
        return model.cfg.layers
    if isinstance(model.store, tw.StreamStore) and not model.by_hand:
        return 0  # a graph points to weights that are gone when it is used
    return layers_that_fit(model, opt, batch, tokens, reserve_gib)


def layers_that_fit(model: tw.GenModel, opt, batch: int, tokens: int, reserve_gib: float) -> int:
    """The memory of one layer, measured, against what is free."""
    cfg, device = model.cfg, model.text_k.device
    model.store.plan([0])
    cos = torch.ones(tokens, cfg.head_dim, device=device, dtype=model.dtype)
    rest = model.parts(0, model.store.get(), cos, torch.zeros_like(cos))
    x = torch.randn(batch, tokens, cfg.hidden, device=device, dtype=model.dtype, requires_grad=not model.by_hand)
    before = torch.cuda.memory_allocated()
    if model.by_hand:  # each layer holds two states of the size of x in any case
        torch.cuda.reset_peak_memory_stats()
        y, trace = byhand.forward(cfg, x, *rest, keep=True)
        byhand.backward(cfg, y, trace, *rest)
        model.zero_grad(set_to_none=True)
        per_layer = byhand.kept_bytes(cfg, batch * tokens)
        always = 2 * cfg.layers * x.nbytes + torch.cuda.max_memory_allocated() - before - per_layer
        del trace
    else:
        y = tw.layer_forward(cfg, x, *rest)
        per_layer = torch.cuda.memory_allocated() - before
        always = 2 * per_layer
    del y, x
    model.store.done()
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    to_come = 4 * sum(p.numel() * (1 if p in opt.state else 3) for p in model.parameters() if p.requires_grad)  # gradients, moments
    room = free - to_come - always - reserve_gib * 2**30
    return int(min(max(room // per_layer, 0), cfg.layers))


class Validation:
    """Velocity error on fixed holdout clips and noise, with the actions and with the actions removed. With rough videos the actions
    include them, and two more passes have the actions without the rough video ("bare") and the rough video alone ("rough"). Their
    cameras are those that a new scene would have: found in the first picture, or none.

    skill = 1 - error of the clean-latent estimate at sigma 1 / error of repeating the first latent frame: how much of
    the coming motion the model knows from the image and the actions alone. With a judge also the error of the motion
    that it reads from these estimates.
    """

    def __init__(self, vae: wt.Vae, rows: pd.DataFrame, train_root: Path, height: int, width: int, count: int, batch: int,
                 action_input: ActionInput, judge: MotionJudge | None = None, rough: bool = False, better=None, solid=None, joints=measured):
        rows = rows.iloc[np.unique(np.linspace(0, len(rows) - 1, count).astype(int))]
        lat, act, self.rough = [], [], None
        seer = guide.Cameras(None, VAL_CAMERAS, None, solid=solid, joints=joints) if rough else None
        for r in rows.itertuples():
            a = wdata.read_actions(Path(train_root) / r.parquet)
            s = max(0, min(int(r.start_frame), len(a) - cl.CLIP))
            frames = wdata.decode_frames((Path(train_root) / r.video).resolve(), range(s, s + cl.CLIP))
            lat.append(vae.encode(torch.from_numpy(cl.resize_clip(frames, height, width))[None]).cpu())
            act.append(torch.from_numpy(a[s : s + cl.STEPS]))
            if rough:
                one = guide.together([seer.scene(f"hold_{r.Index:06d}", frames[0], act[-1], (height, width))])
                self.rough = [*(self.rough or []), guide.numbers(one, vae.encode, vae.device, better, solid=solid).cpu()]
        self.x0, self.feats = torch.cat(lat), action_input.features(torch.stack(act))
        self.noise = torch.randn(self.x0.shape, generator=torch.Generator().manual_seed(1234))
        self.still = float((self.x0[:, :, 1:] - self.x0[:, :, :1]).pow(2).mean())
        self.batch, self.judge = batch, judge
        self.want = rd.relative_z(torch.stack(act).float(), torch.from_numpy(wdata.load_action_stats()[1]).float())
        self.again = None if judge is None else judge.draw(self.x0.shape, torch.Generator().manual_seed(4321), "cpu")

    @torch.no_grad()
    def run(self, model: tw.GenModel) -> dict:
        device, out = model.text_k.device, {}
        passes = [("act", 1.0, True), ("noact", 0.0, False), *([("bare", 1.0, False), ("rough", 0.0, True)] if self.rough else [])]
        for name, keep, seen in passes:
            for s in VAL_SIGMAS:
                err, moved = [], []
                for i, (x0, noise, feats) in enumerate(zip(*(t.split(self.batch) for t in (self.x0, self.noise, self.feats)))):
                    x0, noise = x0.to(device), noise.to(device)
                    xt = (1 - s) * x0 + s * noise
                    xt[:, :, 0] = x0[:, :, 0]
                    rough = torch.cat(self.rough[i * self.batch :][: self.batch]).to(device) if self.rough and seen else None
                    v = model.velocity(xt, torch.full((len(x0),), s, device=device), feats.to(device) * keep, rough=rough)
                    err.append((v.float() - (noise - x0)[:, :, 1:]).pow(2).mean(dim=(1, 2, 3, 4)).cpu())
                    if self.judge is not None:
                        part = slice(i * self.batch, i * self.batch + len(x0))
                        moved.append(self.judge(v, xt, torch.full((len(x0),), s, device=device), self.want[part].to(device),
                                                tuple(t[part].to(device) for t in self.again)).cpu())
                e = float(torch.cat(err).mean())
                out[f"{name}_{s}"] = round(e, 4)
                if moved:
                    out[f"{name}_motion_{s}"] = round(float(torch.cat(moved).mean()), 4)
                if s == 1.0:
                    out[f"{name}_skill"] = round(1 - e / self.still, 4)
        return out


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", type=Path, default=None, help="default: the pinned weights in the Hugging Face cache")
    ap.add_argument("--out", type=Path, required=True, help="run folder on a local disk")
    ap.add_argument("--mirror", type=Path, default=None, help="second copy of the state, e.g. a Google Drive folder")
    ap.add_argument("--mirror-keep", type=int, default=4, help="newest adapters kept in the mirror (0: all)")
    ap.add_argument("--train-root", type=Path, default=wdata.TRAIN_ROOT)
    ap.add_argument("--size", type=int, nargs=2, default=[256, 320], metavar=("H", "W"))
    ap.add_argument("--samples", type=int, default=64_000, help="stop at this position of the clip order")
    ap.add_argument("--max-hours", type=float, default=0, help="save and stop after this long (0: no limit)")
    ap.add_argument("--batch", type=int, default=4, help="clips per forward pass")
    ap.add_argument("--accum", type=int, default=2, help="forward passes per optimizer step")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--small-lr", type=float, default=5e-5, help="norms, input and output projections, time embedder")
    ap.add_argument("--action-lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--final-clips", type=int, default=0,
                    help="over the last this many clips before --samples the learning rates fall linearly to a tenth")
    ap.add_argument("--finish-in-session", action="store_true",
                    help="if --max-hours ends the run before --samples, spend the last --final-clips of that time on the same fall")
    ap.add_argument("--shift", type=float, default=5.0, help="flow shift of the noise levels, also used for sampling")
    ap.add_argument("--grid-prob", type=float, default=0.5, help="share of noise levels taken from the 30-step sampler")
    ap.add_argument("--action-dropout", type=float, default=0.1)
    ap.add_argument("--action-input", type=lambda s: str(ActionInput.parse(s)), default="joints",
                    help="joints, or pose:<robot>:<scaled|raw>:<roll offset|none> to start from what the release knows")
    ap.add_argument("--pose-dropout", type=float, default=0.0,
                    help="share of the clips in which the release's ten numbers of a pose input are hidden, so that the model also "
                         "learns to follow the joint features alone (robots with another zero point)")
    ap.add_argument("--fix-mirrored", action="store_true",
                    help="read the training robots that count lift and elbow backwards (wmgen.mirrored) like the others")
    ap.add_argument("--fix-wrist", action="store_true",
                    help="the same for the training robots that count the wrist roll in their own way or were filmed in a mirror (wmgen.wrist)")
    ap.add_argument("--skip-frozen", action="store_true",
                    help="clips of videos that stand still although the commands move (configs/frozen_videos.json) do not count")
    ap.add_argument("--rough", action="store_true",
                    help="the rough video of a clip as a further input (wmgen.c3.guide), for the episodes in configs/arm_cameras.npz")
    ap.add_argument("--rough-dropout", type=float, default=0.1, help="share of these clips that do without; those without actions always do")
    ap.add_argument("--rough-only", type=float, default=0.5,
                    help="share of the clips with a rough video that do not get the actions as numbers, so that the model does not lean on "
                         "what numbers mean for the robots it has seen")
    ap.add_argument("--rough-lr", type=float, default=1e-4, help="input layer of the rough video")
    ap.add_argument("--arm-weight", type=float, default=1.0,
                    help="how many times as much the error counts near the arm that moves in the rough video as elsewhere. The places come "
                         "from the rough video and not from the true one, so the answer that is best stays the same at every place")
    ap.add_argument("--vary", type=float, default=0.0,
                    help="share of the clips that are shown in other colours and from a slightly turned and nearer camera (wmgen.c3.vary)")
    ap.add_argument("--noise-below", type=float, default=1.0, metavar="LEVEL",
                    help="only noise levels up to this one are learned, for a model that finishes videos from there (wmgen.c3.gen --again)")
    ap.add_argument("--window", type=int, nargs=2, default=None, metavar=("H", "W"),
                    help="learn from pieces of this size of pictures of --size, mostly from where something moves (wmgen.c3.window)")
    ap.add_argument("--drawer", nargs="?", const="", default=None, metavar="SHA256",
                    help="the network paint.pt (wmgen.arm.paint) in the run folder draws the arm of the rough videos first")
    ap.add_argument("--solid", nargs="?", const="", default=None, metavar="SHA256",
                    help="the solid model of the arm solid.npz (wmgen.arm.solid_fit) in the run folder draws the rough videos, not seven "
                         "capsules; where it lies in the clips' first pictures is in --shapes")
    ap.add_argument("--joints", nargs="?", const="", default=None, metavar="SHA256",
                    help="where the joints are in the rough videos is worked out by the network joints.pt (wmgen.arm.shown) in the run folder")
    ap.add_argument("--shapes", type=Path, nargs="+", default=None, help="folders of wmgen.c3.shapes (default: shapes in the run folder)")
    ap.add_argument("--rough-start", type=float, default=0.1, help="how strongly a new input layer lets the rough video in, see wmgen.c3.guide.start")
    ap.add_argument("--view", choices=["third_person_view", "ego_view"], default=wt.VIEW, help="camera sentence of the prompt")
    ap.add_argument("--joint-prob", type=float, default=0.0,
                    help="share of clips whose actions are noised like the video and have to be predicted too")
    ap.add_argument("--joint-weight", type=float, default=0.1, help="weight of the action error of those clips")
    ap.add_argument("--motion-reader", type=Path, default=None, help="reader of wmgen.c3.reader for --motion-loss")
    ap.add_argument("--motion-loss", type=float, default=0.0, help="weight of its error of the commanded motion")
    ap.add_argument("--motion-noise", type=float, nargs=2, default=[0.1, 0.7], metavar=("LOW", "HIGH"),
                    help="noise levels at which the reader looks at the clean estimate")
    ap.add_argument("--val-reader", type=Path, default=None, help="another reader, for the motion errors of the validation")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--store", choices=["auto", "resident", "stream"], default="auto")
    ap.add_argument("--slots", type=int, default=3, help="layers on the GPU at a time when streaming")
    ap.add_argument("--keep", type=int, default=-1, help="layers that hold their activations (-1: from the free memory)")
    ap.add_argument("--autograd", action="store_true", help="backward pass by autograd instead of wmgen.c3.byhand (slower)")
    ap.add_argument("--reserve-gib", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=2, help="processes that decode videos")
    ap.add_argument("--save-minutes", type=float, default=25)
    ap.add_argument("--milestone", type=int, default=16_000, help="keep an adapter every this many clips")
    ap.add_argument("--val-every", type=int, default=4_000, help="clips between validation passes (0: never)")
    ap.add_argument("--val-clips", type=int, default=24)
    ap.add_argument("--save-latents", type=Path, default=None, help="also write every encoded clip to this folder")
    ap.add_argument("--read-latents", type=Path, default=None, help="take clips from this folder if they are there")
    ap.add_argument("--init-adapter", type=Path, default=None, help="start from this adapter's average")
    ap.add_argument("--first-sample", type=int, default=0, help="where a new run starts in the clip order")
    ap.add_argument("--change-settings", action="store_true", help="let a resumed run go on with other learning settings")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    return ap


def session_end(seen: int, end: int, seconds: float, paces: list[float], final_clips: int, unit: int) -> int:
    """Where a run that has `seconds` left should end so that its last clips still see the falling learning rates. The place is
    fixed once, when the time left is that of the final clips, with a twentieth to spare: a repetition of the run only needs
    this number. Until then `end` comes back as it is. paces: seconds per clip in the log lines of this session. The median of
    the last nine counts and nothing is fixed before the fifth, because the first line holds the start of the loader, and one
    pause of a few minutes must not end the run hours early."""
    if len(paces) < 5:
        return end
    reach = seen + 0.95 * max(seconds, 0) / float(np.median(paces[-9:]))
    return max(seen, int(reach) // unit * unit) if reach < end and reach - seen <= final_clips else end


def planned_end(log: Path) -> int | None:
    """The end that --finish-in-session has fixed for a run, from its log. A session that is cut on the way there goes on to it."""
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    return next((r["ends_at"] for r in reversed(rows) if "ends_at" in r), None)


def main() -> None:
    args = parser().parse_args()
    device = torch.device(args.device)
    if args.finish_in_session and not (args.final_clips and args.max_hours):
        raise SystemExit("--finish-in-session needs --final-clips and --max-hours")
    if device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit(f"{torch.cuda.get_device_name(0)} has no bf16 units: use an L4, A100 or newer GPU")
    height, width = args.size
    if height % 32 or width % 32:
        raise SystemExit("--size must be multiples of 32")
    if args.window and any(n % 32 or n > whole for n, whole in zip(args.window, args.size)):
        raise SystemExit("--window must be multiples of 32 and fit into --size")
    args.snapshot = wt.find_snapshot(args.snapshot)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    mirror = Mirror(args.out, args.mirror, args.mirror_keep)
    mirror.pull()
    args.commit = git_commit()
    action_input = ActionInput.parse(args.action_input)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=1), encoding="utf-8")

    def log(row: dict) -> None:
        print(json.dumps(row), flush=True)
        with (args.out / "log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def log_clips(rows: list[tuple], name: str = "clip_errors.csv") -> None:
        """clip, sigma, error of every training clip: runs over the same clips can be compared pairwise
        (tools/analysis/compare_runs.py). A resumed run repeats some clips; the last line counts. near_errors.csv has the errors
        near the arm that moves in the rough video, for the clips that were shown one."""
        if rows:
            with (args.out / name).open("a", encoding="utf-8") as f:
                f.writelines(f"{c},{s:.4f},{e:.5f}\n" for c, s, e in rows)

    plan_path = args.out / "plan.npz"
    if not plan_path.exists():
        np.savez_compressed(plan_path, **cl.build_plan(args.train_root, PLAN_LENGTH, seed=args.seed))
    plan = dict(np.load(plan_path))

    vae = wt.Vae(args.snapshot, device, torch.bfloat16 if device.type == "cuda" else torch.float32, parts="encode")
    val = better = None
    if args.drawer is not None:
        better, args.drawer = guide.drawer(args.out, device, args.drawer)
    solid, joints, args.solid, args.joints = guide.shapes_of(args.out, device, args.solid, args.joints)
    if (solid is not None or args.joints is not None) and not args.rough:
        raise SystemExit("--solid and --joints are for --rough")
    if args.val_every:
        val_judge = MotionJudge(args.val_reader, device, 0.3, 0.3, vars(args)) if args.val_reader is not None else None
        val = Validation(vae, pd.read_csv(VAL_WINDOWS), args.train_root, height, width, args.val_clips, args.batch, action_input,
                         val_judge, args.rough, better, solid, joints)
    if args.motion_loss and args.motion_reader is None:
        raise SystemExit("--motion-loss needs --motion-reader")
    if args.arm_weight != 1 and not args.rough:
        raise SystemExit("--arm-weight needs --rough")
    if (args.vary or args.window) and (args.read_latents or args.save_latents):
        raise SystemExit("--vary and --window change the clips, so their latents are neither those of other runs nor of use to them")
    if args.vary and solid is not None:
        raise SystemExit("--vary changes the pictures, and the solid model was brought onto them as they are")
    if args.joint_prob and action_input.robot:
        raise SystemExit("--joint-prob only knows the noise scale of the joint features")
    judge = MotionJudge(args.motion_reader, device, *args.motion_noise, vars(args)) if args.motion_loss else None
    action_std = torch.from_numpy(wdata.load_action_stats()[1]).float()
    store = wt.pick_store(device) if args.store == "auto" else args.store
    lora = tw.LoraSet(tw.C3Config.from_json(args.snapshot / "transformer" / "config.json"), args.rank)
    model = wt.load_model(args.snapshot, height, width, device, store, lora, action_input, train_small=True,
                          slots=args.slots, cache_dir=args.out, joint=args.joint_prob > 0, view=args.view,
                          rough_numbers=guide.NUMBERS if args.rough else 0)
    model.by_hand &= not args.autograd
    if args.init_adapter is not None:
        load_trainable(model, torch.load(args.init_adapter, map_location="cpu", weights_only=False)["ema"])
    if args.rough:  # an adapter that knows rough videos keeps its layer
        known = args.init_adapter is not None and bool(model.rough_in.weight.any())
        if not known:
            guide.start(model, args.rough_start)
    g = groups(model)
    lrs = {"lora": args.lr, "small": args.small_lr, "action": args.action_lr, "rough": args.rough_lr}
    opt = torch.optim.AdamW([{"params": [p for _, p in g[k]], "lr": 0.0, "peak": lrs[k]} for k in g], betas=(0.9, 0.99),
                            weight_decay=0.0, fused=device.type == "cuda")
    named = [x for k in g for x in g[k]]
    params = [p for _, p in named]
    ema = Ema(named, args.ema, *((1, device) if store == "resident" else (10, "cpu")))
    run = Run(args.out, mirror, ema, opt, args)
    step, seen, planned = 0, args.first_sample, None
    if (args.out / "resume.pt").exists():
        step, seen = run.restore()
        print(f"resumed at step {step}, clip {seen}", flush=True)
        planned = planned_end(args.out / "log.jsonl") if args.finish_in_session else None
        if planned is not None and seen >= planned:  # started once more by mistake: the learning rates would go up again
            raise SystemExit(f"this run has ended as planned at clip {planned}")
    whole = height // 32, width // 32  # the pictures in tokens
    tokens = 5 * math.prod(n // 32 for n in args.window or args.size) + tw.ACTION_STEPS
    keep = args.keep if args.keep >= 0 else auto_keep(model, opt, args.batch, tokens, args.reserve_gib)
    log({"gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "store": store, "keep": keep,
         "by_hand": model.by_hand,
         "batch": args.batch, "accum": args.accum, "tokens": tokens, "windows": int(plan["windows"]),
         "datasets": len(plan["names"]), "from_clip": seen, "commit": args.commit,
         "trainable_m": {k: round(sum(p.numel() for _, p in g[k]) / 1e6, 2) for k in g}})

    corrected = Corrections(plan["names"], args.fix_mirrored, args.fix_wrist)
    shapes = Shapes(args.shapes or [args.out / "shapes"], plan, args.solid, args.joints or "") if solid is not None else None
    scenes = guide.Scenes(plan, corrected, (height, width), args.seed, joints=joints, shapes=shapes) if args.rough else None
    data = cl.PlannedClips(plan, args.train_root, height, width, scenes, Vary(args.vary, args.seed) if args.vary else None)
    last = max(seen, min(args.samples, len(data)))
    if shapes is not None and (lost := [i for i in shapes.missing(range(seen, last)) if scenes.known[plan["episode"][i]] is not None]):
        raise SystemExit(f"where the solid model lies is not known for {len(lost)} clips, {lost[0]} for one: wmgen.c3.shapes")
    kept = SavedLatents(args.read_latents)
    data.without_video = kept.whole_batches(seen, last, args.batch)
    if data.without_video:
        print(f"{len(data.without_video)} of {last - seen} clips are read from {args.read_latents}", flush=True)
    loader = DataLoader(Subset(data, range(seen, last)), batch_size=args.batch,
                        num_workers=args.workers, pin_memory=device.type == "cuda", drop_last=True,
                        prefetch_factor=4 if args.workers else None)
    grid = wt.make_scheduler(30, args.shift).sigmas[:-1].float()
    latents = LatentLog(args.save_latents)
    rms = torch.tensor(FEATURE_RMS, device=device)
    frozen = torch.from_numpy(cl.frozen_clips(plan)) if args.skip_frozen else None
    start = saved = mark = time.time()
    mark_seen, waited, losses, bins, joint_losses, motion_losses, rows, near_rows = seen, 0.0, [], {}, [], [], [], []
    before, end, paces = seen, planned or args.samples, []  # clips seen at the last optimizer step, where the run is to end, its speed
    fetch = time.time()
    for micro, (frames, actions, clips, *scene) in enumerate(loader, 1):
        waited += time.time() - fetch
        rng = torch.Generator(device).manual_seed(args.seed * 1_000_003 + seen)  # the noise depends only on the position
        encode, corner = frames.numel() > 0, None
        if args.window:
            frames = frames.to(device)
            corner = wd.corners(frames, args.window, rng)
            frames = torch.stack([wd.cut(f, c, args.window) for f, c in zip(frames, corner)])
        x0 = vae.encode(frames) if encode else kept.get(clips, actions).to(device, torch.float32)
        b = len(x0)
        used = torch.rand(b, device=device, generator=rng) >= args.action_dropout
        recorded = actions  # as in the files
        actions = corrected(actions, plan["dataset"][clips.numpy()])
        feats = action_input.features(actions).to(device) * used[:, None, None]
        sigma = wt.sample_sigma(b, device, args.shift, args.grid_prob, grid, rng, args.noise_below)
        noise = torch.randn(x0.shape, device=device, generator=rng)
        s = sigma.view(b, 1, 1, 1, 1)
        xt = (1 - s) * x0 + s * noise
        xt[:, :, 0] = x0[:, :, 0]  # the first latent frame is the given image
        target = (noise - x0)[:, :, 1:]
        noisy = act_target = None
        if args.joint_prob > 0:
            noisy = torch.rand(b, device=device, generator=rng) < args.joint_prob
            clean = action_input.features(actions).to(device)
            act_noise = torch.randn(clean.shape, device=device, generator=rng)
            act_target = act_noise - clean / rms
            level = sigma.view(b, 1, 1)
            feats = torch.where(noisy[:, None, None], (1 - level) * clean + level * act_noise * rms, feats)
        if judge is not None:  # a clip whose actions were hidden cannot follow them
            drawn, want = judge.draw(x0.shape, rng, device), rd.relative_z(actions.float(), action_std).to(device)
            told = used if noisy is None else used & ~noisy
        if args.pose_dropout and action_input.robot:  # the last draw, so that all others stay those of a run without it
            feats[torch.rand(b, device=device, generator=rng) < args.pose_dropout, :, :POSE_NUMBERS] = 0
        rough, near, errors_near = None, [], []
        if args.rough:
            shown = scene[0]["known"].to(device) & used & (torch.rand(b, device=device, generator=rng) >= args.rough_dropout)
            feats[shown & (torch.rand(b, device=device, generator=rng) < args.rough_only)] = 0
            rough = guide.numbers({**scene[0], "known": shown.cpu()}, vae.encode, device, better, near, args.window and (args.window, corner), solid)
        errors, counts = [], None if frozen is None else (~frozen[clips]).float().to(device)

        def loss_fn(v: torch.Tensor, v_act: torch.Tensor | None = None) -> torch.Tensor:
            e = (v.float() - target).pow(2)
            if near:  # of every clip near the arm that moves in its rough video
                errors_near.append((e.detach().mean(dim=1) * near[0]).sum(dim=(1, 2, 3)) / near[0].sum(dim=(1, 2, 3)))
            weight = 1 + (args.arm_weight - 1) * near[0][:, None] if near and args.arm_weight != 1 else None
            errors.append(e.detach().mean(dim=(1, 2, 3, 4)))
            e = e.mean(dim=(1, 2, 3, 4)) if weight is None else (e.mean(dim=1, keepdim=True) * weight).sum(dim=(1, 2, 3, 4)) / weight.sum(dim=(1, 2, 3, 4))
            if v_act is not None:
                e_act = (v_act.float() - act_target).pow(2).mean(dim=(1, 2)) * noisy
                joint_losses.append((e_act.sum().detach(), noisy.sum()))
                e = e + args.joint_weight * e_act
            if judge is not None:
                e_motion = judge(v, xt, sigma, want, drawn) * told
                motion_losses.append((e_motion.sum().detach(), told.sum()))
                e = e + args.motion_loss * e_motion
            return (e if counts is None else e * counts).mean() / args.accum

        model.loss_backward(xt, sigma, feats, loss_fn, keep=keep, noisy=noisy, rough=rough, piece=args.window and (whole, corner))
        seen += b
        if encode:
            latents.add(clips, x0, recorded)
        for c, lvl, e in zip(clips.tolist(), sigma.tolist(), errors[0].tolist()):
            bins.setdefault(min(int(lvl * 4), 3), []).append(e)
            losses.append(e)
            rows.append((c, lvl, e))
        if near:  # nothing for clips without a rough video or without motion in it
            near_rows += [r for r in zip(clips.tolist(), sigma.tolist(), errors_near[0].tolist()) if math.isfinite(r[2])]
        if micro % args.accum:
            fetch = time.time()
            continue
        step += 1
        scale = min(1.0, (step - run.fresh_at) / args.warmup)
        if args.final_clips:
            scale *= 0.1 + 0.9 * min(1.0, max(end - seen, 0) / args.final_clips)
        for group in opt.param_groups:
            group["lr"] = group["peak"] * scale
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if not math.isfinite(norm):
            log({"failed": "gradient is not finite", "step": step, "clip": seen})
            raise SystemExit(f"gradient is not finite at step {step}")
        opt.step()
        opt.zero_grad(set_to_none=True)
        ema.update(step)
        if step % 50 == 0 or step <= 2:
            pace = (time.time() - mark) / (seen - mark_seen)
            left = args.max_hours * 3600 - (time.time() - start) if args.max_hours else math.inf  # seconds of this session
            log({"step": step, "clip": seen, "loss": round(float(np.mean(losses)), 4), "grad": round(norm, 3), "lr_scale": round(scale, 3),
                 "by_sigma": [round(float(np.mean(bins[k])), 3) if k in bins else None for k in range(4)],
                 **({"action": round(float(sum(e for e, _ in joint_losses) / max(sum(int(n) for _, n in joint_losses), 1)), 4)}
                    if joint_losses else {}),
                 **({"motion": round(float(sum(e for e, _ in motion_losses) / max(sum(int(n) for _, n in motion_losses), 1)), 4)}
                    if motion_losses else {}),
                 **({"near_arm": round(float(np.mean([e for _, _, e in near_rows])), 4)} if near_rows else {}),
                 "s_per_clip": round(pace, 3), "hours_to_go": round((end - seen) * pace / 3600, 1),
                 "session_reaches": int(min(end, seen + max(left, 0) / pace)),
                 "wait_share": round(waited / (time.time() - mark), 2),
                 "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else 0})
            log_clips(rows)
            log_clips(near_rows, "near_errors.csv")
            losses, bins, waited, mark, mark_seen, joint_losses, motion_losses, rows, near_rows = [], {}, 0.0, time.time(), seen, [], [], [], []
            paces.append(pace)
            if args.finish_in_session and end == args.samples:
                end = session_end(seen, end, left, paces, args.final_clips, args.batch * args.accum)
                if end < args.samples:
                    log({"ends_at": end, "clip": seen, "final_clips": args.final_clips})
        crossed = lambda every, was=before: bool(every) and seen // every > was // every
        before = seen
        if val is not None and (crossed(args.val_every) or step == 1):
            t = time.time()
            log({"step": step, "clip": seen, "val": val.run(model), "sec": round(time.time() - t, 1)})
            mark += time.time() - t
        over = args.max_hours and time.time() - start > args.max_hours * 3600
        if over or seen >= end or (args.out / "STOP").exists():
            break
        if crossed(args.milestone) or time.time() - saved > args.save_minutes * 60:
            t = time.time()
            latents.flush()  # a restart continues from this checkpoint, so nothing before it may be missing
            run.save(step, seen, milestone=crossed(args.milestone))
            saved = time.time()
            mark += saved - t
        fetch = time.time()
    latents.flush()
    run.save(step, before, milestone=True)
    log_clips(rows)
    log_clips(near_rows, "near_errors.csv")
    mirror.wait()
    log({"done": before >= min(end, len(data)) - args.batch * args.accum, "step": step, "clip": before,
         "hours": round((time.time() - start) / 3600, 2)})


if __name__ == "__main__":
    main()
