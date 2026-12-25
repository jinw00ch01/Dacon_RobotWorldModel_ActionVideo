"""A network that finds nine points of the arm in one picture, given the joint readings, and the camera that follows from them.

The answer for every point is a map of probabilities on a canvas twice as wide and high as the picture, because the foot of the
arm and its elbow are often outside of it. `solve` turns the peaks of the maps into a camera and into small errors of the joints'
zero points. Trained by wmgen.arm.learn on training videos only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from wmgen.arm import body

W, H, CELL = 320, 256, 4  # pixels of the picture given to the network (the scene fills 320 x 240 of it) and of one cell
POINTS = len(body.MARKS)
CW, CH = 2 * W // CELL, 2 * H // CELL
STATE = 12 + 3 * POINTS
BACKBONE = "convnext_tiny.fb_in22k_ft_in1k"


def state(q: torch.Tensor, sure: torch.Tensor | None = None) -> torch.Tensor:
    """(B, 6) joint readings -> (B, STATE) numbers: sines and cosines, the gripper, the points in the robot's axes, and whether the
    wrist roll can be trusted (sure (B,), by default everywhere). Where it cannot, nothing in the numbers depends on it: the points
    beside the gripper's axis are then given on the axis."""
    sure = torch.ones(len(q), dtype=torch.bool, device=q.device) if sure is None else sure.bool()
    a, half = torch.deg2rad(q[:, :5]), torch.zeros_like(q)
    half[:, 4] = 180
    points = body.marks(q)
    points = torch.where(sure[:, None, None], points, (points + body.marks(q + half)) / 2)
    turn = torch.stack([a.sin(), a.cos()], 1)
    turn = torch.cat([turn[..., :4], turn[..., 4:] * sure[:, None, None]], -1)
    return torch.cat([turn.flatten(1), q[:, 5:6] / 50, sure[:, None].to(q), 4 * points.flatten(1)], 1).float()


class Block(nn.Module):
    def __init__(self, d: int, heads: int = 8):
        super().__init__()
        self.a, self.b = nn.LayerNorm(d), nn.LayerNorm(d)
        self.at = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.a(x)
        x = x + self.at(y, y, y, need_weights=False)[0]
        return x + self.ff(self.b(x))


def conv(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())


def on_canvas(x: torch.Tensor) -> torch.Tensor:
    """(B, C, h, w) of the picture -> (B, C, 2h, 2w) of the canvas around it."""
    h, w = x.shape[-2:]
    return F.pad(x, (w // 2, w // 2, h // 2, h // 2))


class Finder(nn.Module):
    def __init__(self, backbone: str = BACKBONE, pretrained: bool = True, d: int = 256, depth: int = 3):
        import timm  # only here: the video model's training reads this module too, and its Colab notebook does not install timm

        super().__init__()
        self.back = timm.create_model(backbone, pretrained=pretrained, features_only=True)
        c = self.back.feature_info.channels()[-4:]
        self.p32, self.p16, self.p8, self.p4 = (nn.Conv2d(k, o, 1) for k, o in zip(c[::-1], (d, 128, 96, 64)))
        self.outside = nn.Parameter(torch.zeros(1, d, 1, 1))
        self.place = nn.Parameter(torch.randn(1, d, CH // 8, CW // 8) * 0.02)
        self.state, self.no_state = nn.Sequential(nn.Linear(STATE, d), nn.GELU(), nn.Linear(d, d)), nn.Parameter(torch.zeros(d))
        self.blocks, self.film = nn.ModuleList(Block(d) for _ in range(depth)), nn.Linear(d, 2 * d)
        self.u1, self.u2, self.u3 = conv(d + 128, 128), conv(128 + 96, 96), conv(96 + 64, 64)
        self.head, self.beyond = nn.Sequential(conv(64, 64), nn.Conv2d(64, POINTS + 1, 1)), nn.Linear(d, POINTS)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor, st: torch.Tensor, known: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """x (B, 3, 256, 320) in 0..1, st from `state`, known (B,): is the state given? -> log probabilities (B, 9, cells + 1),
        the last one for "not on the canvas", and logits of the arm's pixels (B, 64, 80)."""
        f4, f8, f16, f32 = self.back((x - self.mean) / self.std)[-4:]
        s = self.state(st)
        if known is not None:
            k = known.to(s)[:, None]
            s = s * k + self.no_state * (1 - k)
        y = self.p32(f32)
        b, d, h, w = y.shape
        inside = on_canvas(torch.ones_like(y[:, :1]))
        y = on_canvas(y) + self.outside * (1 - inside) + self.place
        scale, shift = self.film(s)[..., None, None].chunk(2, 1)
        t = torch.cat([s[:, None], (y * (1 + scale) + shift).flatten(2).transpose(1, 2)], 1)
        for m in self.blocks:
            t = m(t)
        y = t[:, 1:].transpose(1, 2).reshape(b, d, 2 * h, 2 * w)
        for up, side in ((self.u1, self.p16(f16)), (self.u2, self.p8(f8)), (self.u3, self.p4(f4))):
            y = up(torch.cat([F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False), on_canvas(side)], 1))
        y = self.head(y).float()
        logp = torch.cat([y[:, :POINTS].flatten(2), self.beyond(t[:, 0]).float()[..., None]], 2).log_softmax(-1)
        return logp, y[:, POINTS, CH // 4 : 3 * CH // 4, CW // 4 : 3 * CW // 4]


def cells(u: torch.Tensor) -> torch.Tensor:
    """Places in picture widths from the middle -> in cells of the canvas (x, y); a cell's centre is a whole number."""
    return u * W / CELL + torch.tensor([CW, CH], dtype=u.dtype, device=u.device) / 2 - 0.5


def targets(u: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """(B, 9, 2) -> (B, 9, cells + 1): a bump of `sigma` cells, or the last entry for a point outside of the canvas."""
    c = cells(u)
    x, y = (torch.arange(n, device=u.device, dtype=u.dtype) for n in (CW, CH))
    gx = (-((x - c[..., :1]) ** 2) / (2 * sigma**2)).exp()
    gy = (-((y - c[..., 1:]) ** 2) / (2 * sigma**2)).exp()
    g = (gy[..., :, None] * gx[..., None, :]).flatten(2)
    total = g.sum(-1, keepdim=True)
    size = torch.tensor([CW, CH], dtype=u.dtype, device=u.device)
    out = ((c < -0.5) | (c > size - 0.5)).any(-1, keepdim=True) | (total < 1e-3)
    return torch.cat([g / total.clamp_min(1e-6) * ~out, out.to(u)], -1)


def modes(logp: torch.Tensor, count: int = 3, reach: int = 4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(9, cells + 1) -> the highest `count` separate peaks of every point: places (9, count, 2) in picture widths, their standard
    errors (9, count) and the probability in each (9, count)."""
    p = logp[:, :-1].double().exp().reshape(-1, 1, CH, CW)
    x, y = (torch.arange(n, device=p.device, dtype=p.dtype) for n in (CW, CH))
    out = []
    for _ in range(count):
        k = F.avg_pool2d(p, 3, 1, 1).flatten(1).argmax(1)
        near_x = ((x - (k % CW)[:, None]).abs() <= reach).to(p)
        near_y = ((y - (k // CW)[:, None]).abs() <= reach).to(p)
        near = near_y[:, :, None] * near_x[:, None]
        q = p[:, 0] * near
        mass = q.sum((1, 2)).clamp_min(1e-12)
        cx, cy = (q.sum(1) * x).sum(1) / mass, (q.sum(2) * y).sum(1) / mass
        var = ((q.sum(1) * (x - cx[:, None]) ** 2).sum(1) + (q.sum(2) * (y - cy[:, None]) ** 2).sum(1)) / mass / 2
        place = (torch.stack([cx, cy], -1) + 0.5 - torch.tensor([CW, CH], device=p.device) / 2) * CELL / W
        out.append((place, var.sqrt() * CELL / W, mass))
        p = p * (1 - near[:, None])
    return tuple(torch.stack(t, 1) for t in zip(*out))


@dataclass(frozen=True)
class Prior:
    """What is known of cameras and of the joints' zero points before the picture is seen."""

    focal: tuple[float, float] = (math.log(0.9), 0.12)  # log of the focal length in picture widths
    zero: tuple[float, ...] = (4.0, 4.0, 4.0, 5.0)  # standard deviations of lift, elbow, wrist flex, wrist roll in degrees
    least: float = 3 / 640  # no point is trusted to be better than this
    height: float = 0.05  # meters above the robot's foot: a camera does not look through the desk


def first_cameras() -> torch.Tensor:
    """(S, 7) cameras all around that look at the origin."""
    out = []
    for azimuth in range(0, 360, 30):
        for height in (15, 40, 65, 88):
            for distance in (0.45, 0.8, 1.3):
                a, e = math.radians(azimuth), math.radians(height)
                away = torch.tensor([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)], dtype=torch.float64)
                x = torch.tensor([math.sin(a), -math.cos(a), 0], dtype=torch.float64)  # to the right, level
                x = -x
                y = torch.linalg.cross(-away, x)
                r = torch.stack([x, y, -away])
                out.append(torch.cat([torch.tensor([math.log(0.9)], dtype=torch.float64), rotation_vector(r), torch.tensor([0, 0, distance], dtype=torch.float64)]))
    return torch.stack(out)


def rotation_vector(r: torch.Tensor) -> torch.Tensor:
    """(3, 3) -> (3,)."""
    import cv2

    return torch.from_numpy(cv2.Rodrigues(r.double().numpy())[0][:, 0])


def solve(q: torch.Tensor, places: torch.Tensor, errors: torch.Tensor, mass: torch.Tensor, prior: Prior = Prior(), steps: int = 40,
          start: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """q (6,) joint readings and the peaks from `modes`, also of several views (V, 9, count, ...) of the same picture; or q (V, 6) and
    the peaks of V pictures from the same camera -> {"camera" (7,), "zero" (6,) degrees to add to the readings, "cost", "share" (9,):
    in how many of the views each point agrees with the camera within three errors, "used" (9,): in more than half of them, "others"
    (K, 11): the different answers from all the starts, the best first (cameras and the zero points of lift, elbow, flex and roll), to
    start from again}.

    Levenberg-Marquardt from cameras all around. At every step each point is compared with that of its peaks that fits best, so
    points found on another arm do not count. The nine points nearly lie in one plane, the one in which the arm bends, so a single
    picture has almost the same answer twice: a camera in front of the arm and above it, and one behind it and below it. Only the
    desk tells them apart (Prior.height).
    """
    q, places, errors, mass = (t.double().cpu() for t in (q, places, errors, mass))
    if places.dim() == 3:
        places, errors, mass = places[None], errors[None], mass[None]
    views, count = places.shape[0], places.shape[2]
    if q.dim() == 1:
        q, group, weight = q[None], (1, views), 1.0 / views  # the same picture again tells nothing new
    else:
        group, weight = (views, 1), 1.0
    places, errors, mass = (t.reshape(*group, POINTS, count, *t.shape[3:]) for t in (places, errors.clamp_min(prior.least), mass))
    middle, trust = body.marks(q), mass.sum(-1).sum(1)
    middle = (middle * trust[..., None]).sum((0, 1)) / trust.sum().clamp_min(1e-9)
    spread = torch.tensor(prior.zero, dtype=torch.float64)

    def seen(v):  # v (S, 11): cameras whose translation belongs to `middle`, zero points -> places (S, pictures, 9, 2) and depths
        x = body.marks(q + F.pad(v[:, None, 7:], (1, 1))) - middle
        y = torch.einsum("sij,spkj->spki", body.rotation(v[:, 1:4]), x) + v[:, None, None, 4:7]
        z = F.softplus((y[..., 2] - 0.05) * 40) / 40 + 0.05
        return v[:, 0, None, None, None].exp() * y[..., :2] / z[..., None], y[..., 2]

    def residuals(v, u, s, w):  # (S, 11) against the peaks (S, pictures, views, 9, ...) -> (S, R)
        p, z = seen(v)
        height = middle[2:] - (body.rotation(v[:, 1:4])[:, :, 2] * v[:, 4:7]).sum(1, keepdim=True)
        r = (p[:, :, None] - u) / s[..., None]
        n = (r.pow(2).sum(-1) + 1e-12).sqrt()
        robust = torch.where(n < 2, torch.ones_like(n), (2 * (2 * n - 2).clamp_min(1e-6)).sqrt() / n)  # Huber
        return torch.cat([(r * (robust * (w * weight).sqrt())[..., None]).flatten(1), (F.softplus((0.08 - z) * 40) / 4).flatten(1),
                          F.softplus((prior.height - height) * 100), ((v[:, :1] - prior.focal[0]) / prior.focal[1]), v[:, 7:] / spread], 1)

    def nearest(v):  # for every point its peak that fits best to the cameras v
        far = (seen(v)[0][:, :, None, :, None] - places).pow(2).sum(-1) / errors**2
        k = (far.clamp_max(100) - 2 * mass.clamp_min(1e-6).log()).argmin(-1, keepdim=True)
        take = lambda t: t[None].expand(len(v), *t.shape).gather(-1, k)[..., 0]
        return torch.stack([take(places[..., 0]), take(places[..., 1])], -1), take(errors), take(mass)

    if start is None:
        v = F.pad(first_cameras(), (0, 4))
    else:  # cameras (7,) and zero points (4,) as they come out
        v = start.double().clone()
        v[:, 4:7] += body.rotation(v[:, 1:4]) @ middle
    small, numbers = 1e-6, v.shape[1]
    around = torch.cat([torch.zeros(1, numbers, dtype=torch.float64), small * torch.eye(numbers, dtype=torch.float64)])
    damping = torch.full((len(v),), 1e-2, dtype=torch.float64)
    for i in range(steps):
        aim = nearest(v)
        r = residuals((v[:, None] + around).flatten(0, 1), *(t.repeat_interleave(numbers + 1, 0) for t in aim)).unflatten(0, (-1, numbers + 1))
        r, j = r[:, 0], ((r[:, 1:] - r[:, :1]) / small).transpose(1, 2)
        cost = r.pow(2).sum(1)
        a = j.transpose(1, 2) @ j
        g = (j.transpose(1, 2) @ r[..., None])[..., 0]
        move = torch.linalg.solve(a + damping[:, None, None] * torch.diag_embed(torch.diagonal(a, dim1=1, dim2=2).clamp_min(1e-6)), -g)
        new = v + torch.cat([move[:, :7].clamp(-0.6, 0.6), move[:, 7:].clamp(-6, 6)], 1)
        better = residuals(new, *aim).pow(2).sum(1) < cost
        v = torch.where(better[:, None], new, v)
        damping = torch.where(better, damping * 0.3, damping * 5).clamp(1e-9, 1e6)
        if i == steps // 3 and len(v) > 24:  # go on with the best ones
            best = cost.argsort()[:24]
            v, damping = v[best], damping[best]
    aim = nearest(v)
    cost = residuals(v, *aim).pow(2).sum(1)
    k = int(cost.argmin())
    p, _ = seen(v[k : k + 1])
    share = ((p[0, :, None] - aim[0][k]).norm(dim=-1) < 3 * aim[1][k]) & (aim[2][k] > 0.1)
    share = share.double().mean((0, 1))
    different = []
    for i in cost.argsort().tolist():
        if all((v[i, :7] - v[j, :7]).abs().max() > 0.05 for j in different):
            different.append(i)
    others = v[different].clone()
    others[:, 4:7] -= (body.rotation(others[:, 1:4]) @ middle)
    return {"camera": others[0, :7].clone(), "zero": F.pad(others[0, 7:], (1, 1)), "cost": cost[k], "share": share, "used": share > 0.5,
            "others": others}


def prepared(picture) -> torch.Tensor:
    """(H, W, 3) uint8 RGB of a scene of the shape 3:4 -> (3, 256, 320) in 0..1 as the network expects it."""
    import cv2

    small = cv2.resize(picture, (W, W * 3 // 4), interpolation=cv2.INTER_AREA)
    pad = (H - W * 3 // 4) // 2
    return torch.from_numpy(cv2.copyMakeBorder(small, pad, pad, 0, 0, cv2.BORDER_REPLICATE)).permute(2, 0, 1).float() / 255
