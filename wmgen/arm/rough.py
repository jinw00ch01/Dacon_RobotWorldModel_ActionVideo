"""Rough video of a clip without any network: the arm's pixels of the first picture move with the parts of the arm.

The camera says which part of the arm every pixel of the first picture shows, and the commands say where the parts are in
every later frame. Places of a part that the first picture does not show get the colour that the same place of the part had, or
the part's mean colour. Behind the arm the background is filled in from around.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from wmgen.arm import body

BINS = 8  # pieces along a capsule for which "seen in the first picture" is noted
KEPT, MOVED, PAINTED, FILLED = 0, 1, 2, 3  # what a pixel is: background as in the first picture, moved arm, painted arm, background filled in
HINT_CELL = 8  # pixels
HINTS = body.PARTS + 3


@dataclass
class View:
    """A camera for pictures of h x w pixels."""

    camera: torch.Tensor
    h: int
    w: int
    aspect: float = body.ASPECT

    def rays(self, device=None) -> torch.Tensor:
        """(h * w, 3): directions through the pixels' centres, with 1 metre of depth."""
        x = (torch.arange(self.w, device=device) + 0.5) / self.w - 0.5
        y = ((torch.arange(self.h, device=device) + 0.5) / self.h - 0.5) * self.aspect
        y, x = torch.meshgrid(y, x, indexing="ij")
        return torch.stack([x, y, torch.ones_like(x)], -1).reshape(-1, 3) / torch.stack([self.camera[0].exp()] * 2 + [torch.ones_like(self.camera[0])])

    def pixels(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(..., 3) in the camera's axes -> column and row of the nearest pixel; may lie outside of the picture."""
        z, f = x[..., 2].clamp_min(0.05), self.camera[0].exp()
        col = ((f * x[..., 0] / z + 0.5) * self.w).floor()
        row = ((f * x[..., 1] / z / self.aspect + 0.5) * self.h).floor()
        return col.clamp(-1, self.w).long(), row.clamp(-1, self.h).long()


def surface(rays: torch.Tensor, a: torch.Tensor, b: torch.Tensor, radius: torch.Tensor):
    """Rays from the origin (..., N, 3) against capsules (..., N or 1, 7, 3): the first capsule hit or else the least missed one,
    how far outside of it the ray passes (metres, negative: inside), depth of the surface, place along the axis 0..1, all (..., N)."""
    u = b - a
    rr, uu, ua, aa = (rays**2).sum(-1)[..., None], (u**2).sum(-1).clamp_min(1e-12), (u * a).sum(-1), (a**2).sum(-1)
    ru, ra = (rays[..., None, :] * u).sum(-1), (rays[..., None, :] * a).sum(-1)
    t = ((ru * ra - rr * ua) / (rr * uu - ru**2).clamp_min(1e-12)).clamp(0, 1)
    s = ((ra + t * ru) / rr).clamp_min(0.02)
    gap2 = (s * s * rr - 2 * s * (ra + t * ru) + aa + 2 * t * ua + t * t * uu).clamp_min(0)
    miss = gap2.sqrt() - radius
    front = s - ((radius**2 - gap2).clamp_min(0) / rr).sqrt()
    hit = miss < 0
    k = torch.where(hit.any(-1), torch.where(hit, front, torch.full_like(front, 1e9)).argmin(-1), miss.argmin(-1))[..., None]
    z = front.gather(-1, k)
    along = ((z * ru.gather(-1, k) - ua.expand_as(ru).gather(-1, k)) / uu.expand_as(ru).gather(-1, k)).clamp(0, 1)
    return k[..., 0], miss.gather(-1, k)[..., 0], z[..., 0], along[..., 0]


def arm_mask(picture: np.ndarray, camera: torch.Tensor, q: torch.Tensor) -> np.ndarray:
    """Pixels of the arm in a small RGB picture (h, w, 3), starting from the capsules: colours decide near their outline."""
    h, w = picture.shape[:2]
    a, b = (body.to_camera(camera, x)[None] for x in body.capsules(q))
    miss = surface(View(camera, h, w).rays(), a, b, body.RADIUS.to(q))[1].reshape(h, w).numpy()
    sure, near = miss < -0.004, miss < 0.03
    mask = np.where(miss < -0.008, cv2.GC_FGD, np.where(miss < 0.004, cv2.GC_PR_FGD, np.where(near, cv2.GC_PR_BGD, cv2.GC_BGD)))
    mask = mask.astype(np.uint8)
    if (mask == cv2.GC_FGD).sum() > 30:
        try:
            cv2.setRNGSeed(0)
            cv2.grabCut(picture, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            pass
    return (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD) | sure


def still(picture: np.ndarray, q0: torch.Tensor, camera: torch.Tensor, size: tuple[int, int] = (240, 320), mask: np.ndarray | None = None,
          source: int = 2) -> dict[str, torch.Tensor]:
    """What `render` needs of the first picture (H, W, 3) uint8, made with OpenCV on the CPU. q0 (6,): the joints in it.

    mask (any size): the arm's pixels in the picture (default: arm_mask). source: the moved pixels are taken from the picture at this
    multiple of the output's size, so that few cracks open when the arm comes nearer.
    """
    h, w = size
    if mask is None:
        mask = arm_mask(cv2.resize(picture, (320, 240), interpolation=cv2.INTER_AREA), camera.float(), q0.float())
    small = cv2.resize(picture, (w, h), interpolation=cv2.INTER_AREA)
    m0 = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
    hole = cv2.dilate(m0.astype(np.uint8), np.ones((5, 5), np.uint8)) if m0.any() else m0.astype(np.uint8)
    k = max(1, round(w / 320))  # the filling is smooth, so a small picture is enough
    fill = cv2.inpaint(small[::k, ::k], hole[::k, ::k], 4, cv2.INPAINT_TELEA)
    fill = cv2.resize(fill, (w, h), interpolation=cv2.INTER_CUBIC) if k > 1 else fill
    soft = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 0.75 * k)[..., None]
    back = (small * (1 - soft) + fill * soft).round().clip(0, 255).astype(np.uint8)
    bw, bh = w * source, h * source
    big = cv2.resize(picture, (bw, bh), interpolation=cv2.INTER_AREA if picture.shape[1] >= bw else cv2.INTER_LINEAR)
    where = cv2.resize(mask.astype(np.float32), (bw, bh), interpolation=cv2.INTER_LINEAR) > 0.5
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in (("small", small), ("arm", m0), ("hole", hole), ("back", back), ("big", big), ("where", where))}


def rough_video(picture: np.ndarray, q: torch.Tensor, camera: torch.Tensor, size: tuple[int, int] = (240, 320), mask: np.ndarray | None = None,
                source: int = 2, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """picture (H, W, 3) uint8, q (T, 6) joints at the frames, camera (7,) -> (T, h, w, 3) uint8 and (T, h, w) uint8 of KEPT, MOVED, ..."""
    scene = still(picture, q[0], camera, size, mask, source)
    return render({k: v.to(device) for k, v in scene.items()}, q.to(device), camera.to(device))


def render(scene: dict[str, torch.Tensor], q: torch.Tensor, camera: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The video of `rough_video` from what `still` made, on the device of its arguments."""
    (h, w), frames, device = scene["small"].shape[:2], len(q), q.device
    q, camera, back = q.float(), camera.float(), scene["back"].float()
    radius, part = body.RADIUS.to(device), body.PART.to(device)
    a, b = (body.to_camera(camera, x) for x in body.capsules(q))  # (T, 7, 3)
    turn, origin = body.parts(q)
    cam = body.rotation(camera[1:4])
    turn, origin = cam @ turn, origin @ cam.T + camera[4:7]  # of the parts, in the camera's axes

    # the arm's pixels of the first picture, in the axes of the part that they show
    big = View(camera, *scene["big"].shape[:2])
    source = big.w // w
    at = scene["where"].reshape(-1).nonzero()[:, 0]
    pixels = scene["big"].reshape(-1, 3)[at].float()
    rays = big.rays(device)[at]
    shape, _, depth, along = surface(rays, a[:1], b[:1], radius)
    owner = part[shape]
    local = torch.einsum("nji,nj->ni", turn[0][owner], rays * depth[:, None] - origin[0][owner])
    seen = torch.zeros(len(radius), BINS, dtype=torch.bool, device=device)
    seen[shape, (along * BINS).long().clamp_max(BINS - 1)] = True
    any_colour = pixels.median(0).values if len(at) > 20 else torch.full((3,), 90.0, device=device)
    count = torch.zeros(body.PARTS, device=device).index_add_(0, owner, torch.ones_like(depth))
    mean = torch.zeros(body.PARTS, 3, device=device).index_add_(0, owner, pixels) / count.clamp_min(1)[:, None]
    mean = torch.where(count[:, None] > 15 * source**2, mean, any_colour)

    # moved to their places in every frame; the nearest one wins
    view, cells = View(camera, h, w), h * w
    moved = torch.einsum("tnij,nj->tni", turn[:, owner], local) + origin[:, owner]
    col, row = view.pixels(moved)
    good = (col >= 0) & (col < w) & (row >= 0) & (row < h) & (moved[..., 2] > 0.05)
    t, n = good.nonzero(as_tuple=True)
    cell, z = (t * h + row[t, n]) * w + col[t, n], moved[t, n, 2]
    front = torch.full((frames * cells,), 1e9, device=device).scatter_reduce_(0, cell, z, "amin")
    first = z <= front[cell]
    layer = torch.zeros(frames * cells, 3, device=device)
    layer[cell[first]] = pixels[n[first]]
    have = (front < 1e8).float()

    # cracks get the mean of their neighbours
    grid = torch.cat([layer * have[:, None], have[:, None]], 1).reshape(frames, h, w, 4).permute(0, 3, 1, 2)
    around = F.avg_pool2d(grid, 3, 1, 1)
    crack = ((have == 0) & (around[:, 3].reshape(-1) > 0.5)).nonzero()[:, 0]
    around = around.permute(0, 2, 3, 1).reshape(-1, 4)
    layer[crack] = around[crack, :3] / around[crack, 3:]
    near = -F.max_pool2d(-front.reshape(frames, 1, h, w), 3, 1, 1).reshape(-1)
    front[crack], have[crack] = near[crack], 1

    # places of the arm that the first picture does not show
    step = 4
    coarse = View(camera, h // step, w // step)
    rough_rays = coarse.rays(device)
    margin = 1.2 * step / w / camera[0].exp()  # half a cell's diagonal, per metre of depth
    boxes = []
    for i in range(1, frames):
        _, miss, zc, _ = surface(rough_rays, a[i : i + 1], b[i : i + 1], radius)
        boxes.append((miss < margin * zc.clamp_min(0.05)).reshape(coarse.h, coarse.w).repeat_interleave(step, 0).repeat_interleave(step, 1))
    if boxes:
        i, row, col = torch.stack(boxes).nonzero(as_tuple=True)
        i = i + 1
        rays = view.rays(device)[row * w + col]
        shape, miss, z, along = surface(rays, a[i], b[i], radius)
        known = seen[shape, (along * BINS).long().clamp_max(BINS - 1)]
        cell = (i * h + row) * w + col
        inside = (miss < torch.where(known, -0.25 * radius[shape], torch.zeros_like(miss))) & (z > 0.05)
        paint = (inside & ((have[cell] == 0) | (front[cell] > z + 0.03))).nonzero()[:, 0]
        i, shape, cell, owner = i[paint], shape[paint], cell[paint], part[shape[paint]]
        x = torch.einsum("nji,nj->ni", turn[i, owner], rays[paint] * z[paint, None] - origin[i, owner])
        x = torch.einsum("nij,nj->ni", turn[0][owner], x) + origin[0][owner]  # the same place of the part in the first frame
        col, row = view.pixels(x)
        good = (col >= 0) & (col < w) & (row >= 0) & (row < h)
        first = row.clamp(0, h - 1) * w + col.clamp(0, w - 1)
        good &= scene["arm"].reshape(-1)[first]
        colours = scene["small"].reshape(-1, 3).float()
        layer[cell] = torch.where(good[:, None], colours[first], mean[owner])
        have[cell] = 2

    marks = scene["hole"].reshape(1, -1).expand(frames, -1).reshape(-1) * FILLED
    marks = torch.where(have > 0, have.to(marks), marks).reshape(frames, h, w)
    grid = torch.cat([layer, torch.ones_like(layer[:, :1])], 1) * (have[:, None] > 0)
    kernel = torch.tensor([0.25, 0.5, 0.25], device=device)
    grid = grid.reshape(frames, h, w, 4).permute(0, 3, 1, 2)
    grid = F.conv2d(grid, (kernel[:, None] * kernel)[None, None].expand(4, 1, 3, 3), padding=1, groups=4)  # soft edge of the arm
    alpha = grid[:, 3:]
    sharp = layer.reshape(frames, h, w, 3).permute(0, 3, 1, 2)
    colour = torch.where(have.reshape(frames, 1, h, w) > 0, sharp, grid[:, :3] / alpha.clamp_min(1e-3))
    video = back.permute(2, 0, 1)[None] * (1 - alpha) + colour * alpha
    video = video.clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
    video[0] = scene["small"]
    marks[0] = KEPT
    return video, marks


def laid(videos: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Rough videos of one picture with their marks, in each of which another arm moves -> the one in which all these arms move."""
    video, marks = videos[0]
    for v, m in videos[1:]:
        on = (m == MOVED) | (m == PAINTED) | (m == FILLED) & (marks != MOVED) & (marks != PAINTED)
        video, marks = torch.where(on[..., None], v, video), torch.where(on, m, marks)
    return video, marks


def hints(q: torch.Tensor, camera: torch.Tensor, marks: torch.Tensor) -> torch.Tensor:
    """What the rough video cannot show, for cells of 8 x 8 pixels: (T, h / 8, w / 8, HINTS) in 0..1. How much of the cell each of the
    six parts of the arm covers (the nearest one counts), and which share of it is MOVED, PAINTED and FILLED (marks (T, h, w))."""
    frames, h, w = marks.shape
    view, q, camera = View(camera.float(), h // HINT_CELL, w // HINT_CELL), q.float(), camera.float()
    a, b = (body.to_camera(camera, x)[:, None] for x in body.capsules(q))
    shape, miss, z, _ = surface(view.rays(q.device)[None], a, b, body.RADIUS.to(q))
    covered = (0.5 - miss * camera[0].exp() * view.w / z.clamp_min(0.05)).clamp(0, 1) * (z > 0.05)
    parts = torch.zeros(*shape.shape, body.PARTS, device=q.device).scatter_(-1, body.PART.to(q.device)[shape][..., None], covered[..., None])
    kinds = torch.stack([marks == k for k in (MOVED, PAINTED, FILLED)], 1).float()
    kinds = F.avg_pool2d(kinds, HINT_CELL).permute(0, 2, 3, 1).to(q.device)
    return torch.cat([parts.reshape(frames, view.h, view.w, -1), kinds], -1)
