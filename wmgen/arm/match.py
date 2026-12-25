"""Which of two arms in a picture is the one that the joint readings belong to?

wmgen.arm.look finds a camera that lays an arm bent like the readings over an arm in the picture. When two arms are to be seen it may
have taken the wrong one, and nothing in its answer tells: with a camera to choose freely, an arm bent in one way lies quite well over
an arm bent in another way. This network sees the piece of the picture around such an answer together with the arm that the answer
draws there, and says whether the arm in the picture is bent like that.

It is trained on frames of the training robots (wmgen.arm.frames), whose cameras are known. A wrong answer is made by laying the
readings of another frame over the arm, in the way of the solver: the camera and small errors of the zero points for which the nine
points come closest. Right answers are made in the same way from the arm's own readings, with the same errors of the points, so that
only the shape of the arm tells them apart. The pan joint does not count: turning it is the same as walking around the robot. Some
wrong answers lie beside every arm: those that are right in another picture.

python -m wmgen.arm.match --frames C:/Dacon/WM_Shared/arm/episodes C:/Dacon/WM_Shared/arm/holdout --out <judge.pt>
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from wmgen.arm import body, finder, fit, learn
from wmgen.arm.rough import surface

SIDE = 160  # pixels of the piece of the picture that the network sees
SHAPES = len(body.CAPSULES)
CHANNELS = 3 + 1 + SHAPES + 2  # colours, inside of the picture, the seven capsules, depth, how near to the arm
APART = 12.0  # degrees by which lift, elbow or wrist flex have to differ to be another pose
SHOWN = 4  # of the nine points have to be in the picture, or nothing can be learned from an arm
TALL = finder.H / finder.W / 2  # half the height of the network's picture in picture widths
JUDGES = {"j1": Path(r"C:\Dacon\WM_Shared\arm\match\judge.pt")}  # networks for the option --judge of the programs that make videos


# cameras as (log of the focal length (N,), rotation (N, 3, 3), translation (N, 3))

def seen(cam: tuple[torch.Tensor, torch.Tensor, torch.Tensor], x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x (N, K, 3) in the robot's axes -> places (N, K, 2) in picture widths and depths (N, K)."""
    y = torch.einsum("nij,nkj->nki", cam[1], x) + cam[2][:, None]
    return cam[0].exp()[:, None, None] * y[..., :2] / y[..., 2:].clamp_min(0.05), y[..., 2]


def laid_over(q: torch.Tensor, places: torch.Tensor, arm: torch.Tensor, focal: torch.Tensor, steps: int = 12, prior: finder.Prior = finder.Prior()):
    """The camera and the zero points with which an arm bent like q (N, 6) lies best over the points of another arm: places (N, 9, 2) in
    the picture and arm (N, 9, 3) in the axes of the camera that sees them with focal (N,), the log of its focal length. Levenberg-
    Marquardt as in `finder.solve`, from the rotation and translation that bring the points together in space.
    -> (camera, q with the zero points added (N, 6), cost (N,))"""
    q, places, arm, focal = (t.double() for t in (q, places, arm, focal))
    n, inside = len(q), (places[..., 0].abs() < 0.5) & (places[..., 1].abs() < TALL)
    w = torch.where(inside, 1.0, 0.05).to(q)
    x = body.marks(q)
    a, b = ((t * w[..., None]).sum(1, keepdim=True) / w.sum(1)[:, None, None] for t in (x, arm))
    u, _, vt = torch.linalg.svd(torch.einsum("nki,nkj,nk->nij", arm - b, x - a, w))
    flip = torch.ones(n, 3, dtype=q.dtype, device=q.device)
    flip[:, 2] = torch.det(u @ vt)
    turn = u @ (flip[..., None] * vt)
    state = [focal.clone(), turn, (b - torch.einsum("nij,nkj->nki", turn, a))[:, 0], torch.zeros(n, 4, dtype=q.dtype, device=q.device)]
    spread, sigma = torch.tensor(prior.zero, dtype=q.dtype, device=q.device), torch.where(inside, 6 / 640, 40 / 640).to(q)[..., None]

    def moved(s, d):  # d (..., 11): changes of the focal length, rotation, translation and zero points
        return [s[0] + d[..., 0], body.rotation(d[..., 1:4]) @ s[1], s[2] + d[..., 4:7], s[3] + d[..., 7:]]

    def residuals(s):  # everything (N, M, ...) -> (N, M, R)
        p = body.marks(q[:, None] + F.pad(s[3], (1, 1)))
        y = torch.einsum("nmij,nmkj->nmki", s[1], p) + s[2][:, :, None]
        z = F.softplus((y[..., 2] - 0.05) * 40) / 40 + 0.05
        r = (s[0].exp()[..., None, None] * y[..., :2] / z[..., None] - places[:, None]) / sigma[:, None]
        size = (r.pow(2).sum(-1) + 1e-12).sqrt()
        robust = torch.where(size < 2, torch.ones_like(size), (2 * (2 * size - 2).clamp_min(1e-6)).sqrt() / size)
        height = -(s[1][..., :, 2] * s[2]).sum(-1)
        return torch.cat([(r * robust[..., None]).flatten(2), F.softplus((0.08 - y[..., 2]) * 40) / 4,
                          F.softplus((prior.height - height) * 100)[..., None], ((s[0] - focal[:, None]) / prior.focal[1])[..., None], s[3] / spread], -1)

    small = 1e-6
    around = torch.cat([torch.zeros(1, 11), small * torch.eye(11)]).to(q)
    one = lambda s: [t[:, None] for t in s]
    damping = torch.full((n,), 1e-2, dtype=q.dtype, device=q.device)
    for _ in range(steps):
        r = residuals(moved([t[:, None] for t in state], around[None].expand(n, -1, -1)))
        j, r = ((r[:, 1:] - r[:, :1]) / small).transpose(1, 2), r[:, 0]
        h, g = j.transpose(1, 2) @ j, (j.transpose(1, 2) @ r[..., None])[..., 0]
        step = torch.linalg.solve(h + damping[:, None, None] * torch.diag_embed(torch.diagonal(h, dim1=1, dim2=2).clamp_min(1e-6)), -g)
        new = moved(state, torch.cat([step[:, :7].clamp(-0.6, 0.6), step[:, 7:].clamp(-6, 6)], 1))
        better = residuals(one(new))[:, 0].pow(2).sum(1) < r.pow(2).sum(1)
        state = [torch.where(better.view(-1, *[1] * (t.dim() - 1)), t, s) for t, s in zip(new, state)]
        damping = torch.where(better, damping * 0.3, damping * 5).clamp(1e-9, 1e6)
    cost = residuals(one(state))[:, 0].pow(2).sum(1)
    return tuple(t.float() for t in state[:3]), (q + F.pad(state[3], (1, 1))).float(), cost.float()


def views(picture: torch.Tensor, which: torch.Tensor, cam: tuple[torch.Tensor, ...], q: torch.Tensor) -> torch.Tensor:
    """What the network sees of N answers: picture (B, 3, 256, 320) in 0..1, which (N,) picture an answer is for, its camera, and the
    joints with the zero points (N, 6) -> (N, CHANNELS, SIDE, SIDE)."""
    a, b = (torch.einsum("nij,nkj->nki", cam[1], x) + cam[2][:, None] for x in body.capsules(q))
    radius, f = body.RADIUS.to(q), cam[0].exp()
    ends, depth = torch.cat([a, b], 1), torch.cat([a, b], 1)[..., 2]
    p, wide = f[:, None, None] * ends[..., :2] / depth[..., None].clamp_min(0.05), f[:, None] * radius.repeat(2) / depth.clamp_min(0.05)
    limit = torch.tensor([0.5, TALL], device=q.device)
    on = (depth > 0.05)[..., None]
    low = torch.where(on, (p - wide[..., None]), torch.full_like(p, 9.0)).amin(1).clamp_min(-limit).clamp_max(limit)
    high = torch.where(on, (p + wide[..., None]), torch.full_like(p, -9.0)).amax(1).clamp_max(limit).clamp_min(-limit)
    middle, half = (low + high) / 2, ((high - low).amax(1) * 0.65).clamp(0.12, 0.6)
    line = (torch.arange(SIDE, device=q.device) + 0.5) / SIDE * 2 - 1
    v, u = torch.meshgrid(line, line, indexing="ij")
    at = torch.stack([u, v], -1)[None] * half[:, None, None, None] + middle[:, None, None]
    grid = at / limit
    colour = F.grid_sample(picture[which], grid, mode="bilinear", padding_mode="border", align_corners=False)
    inside = (grid.abs() <= 1).all(-1)[:, None].float()
    rough_at = F.avg_pool2d(at.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1).flatten(1, 2) / f[:, None, None]
    shape, miss, z, _ = surface(torch.cat([rough_at, torch.ones_like(rough_at[..., :1])], -1), a[:, None], b[:, None], radius)
    hit = torch.sigmoid(-miss / 0.004)
    far = z / (z * hit).sum(1, keepdim=True).clamp_min(1e-6) * hit.sum(1, keepdim=True).clamp_min(1e-6) - 1
    drawn = torch.cat([F.one_hot(shape, SHAPES).to(q) * hit[..., None], (far * hit)[..., None].clamp(-1, 1) * 3, torch.exp(-miss.clamp_min(0) / 0.03)[..., None]], -1)
    drawn = F.interpolate(drawn.transpose(1, 2).unflatten(2, (SIDE // 2, SIDE // 2)), scale_factor=2, mode="bilinear", align_corners=False)
    mean, std = (torch.tensor(t, device=q.device).view(1, 3, 1, 1) for t in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    return torch.cat([(colour - mean) / std * inside, inside, drawn], 1)


class Matcher(nn.Module):
    def __init__(self, pretrained: bool = True):
        import torchvision

        super().__init__()
        self.net = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        old = self.net.conv1
        self.net.conv1 = nn.Conv2d(CHANNELS, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            self.net.conv1.weight.mul_(0.5)
            self.net.conv1.weight[:, :3] = old.weight
        self.net.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(512, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)[:, 0]


def changed_camera(camera: torch.Tensor, c: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cameras (B, 7) after the changes c of `learn.Changes`; for a mirrored picture the one that sees the mirrored arm."""
    turn, shift = c["turn"] @ body.rotation(camera[:, 1:4]), torch.einsum("bij,bj->bi", c["turn"], camera[:, 4:7])
    d, s = (torch.tensor(v, device=camera.device) for v in ((-1.0, 1.0, 1.0), (1.0, -1.0, 1.0)))
    m = c["mirror"]
    return camera[:, 0] + c["zoom"].log(), torch.where(m[:, None, None], d[:, None] * turn * s, turn), torch.where(m[:, None], d * shift, shift)


def examples(ch: learn.Changes, b: dict[str, torch.Tensor], other: dict[str, torch.Tensor], cut: float, colours: bool = True) -> dict[str, torch.Tensor]:
    """Two batches of `learn.Frames` -> pictures and answers for them. Every picture shows the arm of b, and at most `cut` of them the arm
    of `other` too, one laid over the other. Answers: b's arm with its own readings and with the other's, and where there is a second arm
    the same for it. told: whose readings an answer uses (0 b, 1 other), over: on whose arm it lies, right (N,): are they the same?
    The last ones are right answers of other pictures (over 2), for at most a quarter of the pictures."""
    def shown(t, v):
        focal = t["camera"][:, 0].exp()
        return *ch.look(t["x"].permute(0, 3, 1, 2).float() / 255, focal, v), ch.look(learn.arm_pixels(t["mask"], t["true"], t["camera"]), focal, v, "zeros")[0]

    n, c = len(b["x"]), ch.camera(len(b["x"]))
    v = ch.aside(c)
    x, inside, arm = shown(b, c)
    y, _, second = shown(other, v)
    x = torch.where((inside > 0) | (ch.uniform(n, 1, 1, 1) < 0.5), x, y)
    size = lambda a: a.sum((1, 2, 3))
    two = (size(arm * second) < 0.35 * torch.minimum(size(arm), size(second)).clamp_min(1)) & (size(second) > 1000) & (ch.uniform(n) < cut)
    how = two * torch.where(ch.uniform(n) < 0.5, 1, 2)
    first, last = ((how == k)[:, None, None, None] for k in (1, 2))
    x = torch.where(first, x * arm + y * (1 - arm), torch.where(last, y * second + x * (1 - second), x))
    x = ch.pieces(ch.colours(x)) if colours else x

    poses, cams = (b["true"], other["true"]), (changed_camera(b["camera"], c), changed_camera(other["camera"], v))
    apart = (poses[0] - poses[1])[:, 1:4].abs().amax(1) > APART
    noise = (ch.normal(n, 1, 1) * 0.6).exp() * 5 / 640  # errors of the points that the network finds, one size for all answers of a picture
    out = {k: [] for k in ("which", "told", "over", "q", "places", "arm", "focal")}
    enough = []
    for pose, cam, change in zip(poses, cams, (c, v)):
        places, depth = seen(cam, body.marks(torch.where(change["mirror"][:, None], body.mirrored(pose), pose)))
        enough.append(((places[..., 0].abs() < 0.48) & (places[..., 1].abs() < 0.96 * TALL) & (depth > 0.05)).sum(1) >= SHOWN)
    for told, over in ((0, 0), (1, 0), (0, 1), (1, 1)):
        use = (apart if told != over else torch.ones_like(apart)) & (two if over else torch.ones_like(two)) & enough[over]
        k = use.nonzero()[:, 0]
        mirror = (c, v)[over]["mirror"][k][:, None]
        turned = lambda q: torch.where(mirror, body.mirrored(q), q)
        cam = tuple(t[k] for t in cams[over])
        points = body.marks(turned(poses[over][k]))
        places, _ = seen(cam, points)
        error = (ch.normal(len(k), 1, 2) + ch.normal(len(k), 9, 2)) * noise[k]
        beside = (places[..., 0].abs() > 0.5) | (places[..., 1].abs() > TALL)
        q = turned(poses[told][k]) + ch.normal(len(k), 6) * learn.ZERO_NOISE
        q[:, 4] += (ch.uniform(len(k)) < 0.1) * 90 * torch.randint(1, 4, (len(k),), device=q.device, generator=ch.rng)
        for name, value in (("which", k), ("told", torch.full_like(k, told)), ("over", torch.full_like(k, over)), ("q", q), ("focal", cam[0] + ch.normal(len(k)) * 0.08),
                            ("places", places + error * torch.where(beside, 4.0, 1.0)[..., None]), ("arm", torch.einsum("nij,nkj->nki", cam[1], points) + cam[2][:, None])):
            out[name].append(value)
    out = {k: torch.cat(t) for k, t in out.items()}
    cam, q, cost = laid_over(out["q"], out["places"], out["arm"], out["focal"])
    k = ((out["over"] == 0) & (out["told"] == 0) & (out["which"] % 4 == 0)).nonzero()[:, 0]
    more = lambda t, v=None: torch.cat([t, t[k] if v is None else v])
    told, over = more(out["told"]), more(out["over"], torch.full_like(k, 2))
    return {"picture": x, "which": more(out["which"], (out["which"][k] + 1) % n), "camera": tuple(more(t) for t in cam), "q": more(q), "cost": more(cost),
            "told": told, "over": over, "right": told == over, "two": two}


def pairs(e: dict[str, torch.Tensor], score: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For the pictures with two arms and either's readings: is the score higher on the arm that they belong to? Also the same for minus the cost."""
    n, wins = len(e["picture"]), []
    for value in (score, -e["cost"]):
        table, k = torch.full((n, 2, 2), float("nan"), device=score.device), e["over"] < 2
        table[e["which"][k], e["told"][k], e["over"][k]] = value.float()[k]
        good = torch.stack([table[:, 0, 0] - table[:, 0, 1], table[:, 1, 1] - table[:, 1, 0]], 1)
        wins.append(good[~good.isnan()] > 0)
    return tuple(wins)


def without(table: dict, windows: Path | None) -> dict:
    """The table of wmgen.arm.fit without the episodes of the clips in windows.csv that serve the gates (all but every third)."""
    if windows is None:
        return table
    import pandas as pd

    w = pd.read_csv(windows)
    w = w[w.sample_id.str[-6:].astype(int) % 3 != 0]
    gone = {(f"{r.user}/{r.dataset}", int(r.episode_index)) for r in w.itertuples()}
    return {k: {**v, "episodes": [e for e in v["episodes"] if (k, int(e)) not in gone]} for k, v in table.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=Path, nargs="+", required=True, help="folders of wmgen.arm.frames")
    ap.add_argument("--fits", type=Path, default=fit.TABLE)
    ap.add_argument("--windows", type=Path, default=Path(r"C:\Dacon\WM_Shared\holdout_v1\windows.csv"), help="clips of the gates, whose episodes are not looked at")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=40, help="pictures; there are two to five answers for each")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--cut", type=float, default=0.7, help="share of the pictures with a second arm")
    ap.add_argument("--most", type=int, default=300, help="frames of a robot")
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device)
    table = without(json.loads(args.fits.read_text(encoding="utf-8")), args.windows)
    keys = {s: sorted(k for k, v in table.items() if v["episodes"] and v["split"] == s) for s in ("train", "holdout")}
    frames, unseen = learn.Frames(args.frames, table, keys["train"], args.most), learn.Frames(args.frames, table, keys["holdout"], most=100)
    print(json.dumps({"robots": len(keys["train"]), "frames": len(frames.jpg), "unseen robots": len(keys["holdout"]), "unseen frames": len(unseen.jpg)}), flush=True)
    torch.manual_seed(args.seed)
    net = Matcher().to(device, memory_format=torch.channels_last)
    mean = {k: v.detach().clone() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.05)
    ch, start, log, sums = learn.Changes(device, args.seed), time.time(), [], {}
    half = lambda: torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    to = lambda t: {k: v.to(device, non_blocking=True) for k, v in t.items()}

    def check(step: int, batches: int = 16) -> None:
        own = {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(mean)
        net.eval()
        still, right, pair, cost = learn.Changes(device, 1), [], [], []
        with torch.no_grad():
            for b, other in learn.ahead(unseen, args.batch, batches, 1):
                e = examples(still, to(b), to(other), 1.0, colours=False)
                with half():
                    s = net(views(e["picture"], e["which"], e["camera"], e["q"]).to(memory_format=torch.channels_last)).float()
                p, k = pairs(e, s)
                right.append((s > 0) == e["right"]), pair.append(p), cost.append(k)
        log.append({"step": step, "minutes": round((time.time() - start) / 60, 1), "unseen robots": {
            "right answer": round(float(torch.cat(right).float().mean()), 4), "told arm of two": round(float(torch.cat(pair).float().mean()), 4),
            "the same by the cost": round(float(torch.cat(cost).float().mean()), 4), "pairs": len(torch.cat(pair))}})
        print(json.dumps(log[-1]), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"net": {k: v.half().cpu() if v.dtype.is_floating_point else v.cpu() for k, v in mean.items()}, "step": step, "steps": args.steps,
                    "args": {k: str(v) for k, v in vars(args).items()}, "log": log}, args.out.with_suffix(".tmp"))
        args.out.with_suffix(".tmp").replace(args.out)
        net.load_state_dict(own)
        net.train()

    for step, (b, other) in enumerate(learn.ahead(frames, args.batch, args.steps, args.seed), 1):
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, step / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        with torch.no_grad():
            e = examples(ch, to(b), to(other), args.cut)
            x = views(e["picture"], e["which"], e["camera"], e["q"]).to(memory_format=torch.channels_last)
        with half():
            s = net(x)
        good = e["right"].float()
        weight = torch.where(e["right"], (1 - good).sum(), good.sum()) / len(good) * 2  # both kinds count the same
        loss = (F.binary_cross_entropy_with_logits(s.float(), good, reduction="none") * weight).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            keep = min(0.998, step / (step + 10))
            for k, v in net.state_dict().items():
                mean[k].lerp_(v, 1 - keep) if v.dtype.is_floating_point else mean[k].copy_(v)
            p, k = pairs(e, s.detach().float())
        for name, v in (("loss", loss.detach()), ("right", ((s.detach() > 0) == e["right"]).float().mean()), ("pair", p.float().mean()), ("cost", k.float().mean())):
            sums[name] = sums.get(name, 0) + torch.nan_to_num(v.float())
        if step % 100 == 0:
            print(json.dumps({"step": step, "minutes": round((time.time() - start) / 60, 1), **{k: round(float(v) / 100, 4) for k, v in sums.items()}, "answers": len(s)}), flush=True)
            sums = {}
        if step % args.every == 0 or step == args.steps:
            check(step)


# use

class Judge:
    def __init__(self, path: Path, device="cuda"):
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["step"] != state["steps"]:
            raise SystemExit(f"{path} is not trained to the end: {state['step']} of {state['steps']} steps")
        self.device, self.net = torch.device(device), Matcher(pretrained=False)
        self.net.load_state_dict({k: v.float() if v.dtype.is_floating_point else v for k, v in state["net"].items()})
        self.net.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, picture: np.ndarray, q: torch.Tensor, answers: list[dict[str, torch.Tensor]]) -> list[float]:
        """picture (H, W, 3) uint8 RGB, q (6,) the joint readings, answers of `look.Looker` -> how sure the arm of each is bent like that."""
        x = finder.prepared(picture).to(self.device)[None]
        camera = torch.stack([a["camera"] for a in answers]).float().to(self.device)
        joints = torch.stack([q + a["zero"] for a in answers]).float().to(self.device)
        cam = (camera[:, 0], body.rotation(camera[:, 1:4]), camera[:, 4:7])
        x = torch.cat([views(x, torch.zeros(len(answers), dtype=torch.long, device=self.device), cam, joints),
                       views(x.flip(3), torch.zeros(len(answers), dtype=torch.long, device=self.device), *mirrored(cam, joints))])
        return self.net(x).float().unflatten(0, (2, -1)).mean(0).tolist()


def mirrored(cam: tuple[torch.Tensor, ...], q: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """The camera and the joints of the same arm in the mirrored picture."""
    d, s = (torch.tensor(v, device=q.device) for v in ((-1.0, 1.0, 1.0), (1.0, -1.0, 1.0)))
    return (cam[0], d[:, None] * cam[1] * s, d * cam[2]), body.mirrored(q)


if __name__ == "__main__":
    main()
