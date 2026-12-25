"""The camera of a scene from one picture and the joint readings in it, with the network of wmgen.arm.learn.

The picture is shown to the network several times, also turned a little, nearer, farther and in a mirror. What it finds is
carried back into the picture, and one camera has to explain all of it (wmgen.arm.finder.solve). A robot whose zero point of the
wrist roll is unknown can be tried with several.

python -m wmgen.arm.look --finder <finder.pt> --root <folder with images/ and actions/> --out cameras.json --sheet overlays.jpg
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from wmgen.arm import body, finder
from wmgen.c3.pose import measured
from wmgen.conventions import looks_newer, to_older

# roll in degrees, zoom, mirror: changes of a picture that are exact whatever its camera is
VIEWS = ((0, 1.0, False), (0, 1.0, True), (12, 0.85, False), (-12, 0.85, True), (-10, 1.2, False), (10, 1.2, True))
LINES = (("foot", "lift", (0, 200, 255)), ("lift", "corner", (0, 160, 255)), ("corner", "elbow", (0, 160, 255)), ("elbow", "wrist", (0, 255, 0)),
         ("wrist", "body", (255, 200, 0)), ("body", "tip", (255, 60, 60)), ("hinge", "moving", (255, 0, 255)))


class Looker:
    def __init__(self, path: Path, device="cuda", views: int = len(VIEWS)):
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.device, self.views = torch.device(device), VIEWS[:views]
        self.net = finder.Finder(state["backbone"], pretrained=False)
        self.net.load_state_dict({k: v.float() if v.dtype.is_floating_point else v for k, v in state["net"].items()})
        self.net.to(self.device).eval()

    @torch.no_grad()
    def peaks(self, picture: np.ndarray, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Places (views, 9, 3, 2) in the picture, their errors and masses (views, 9, 3)."""
        x = finder.prepared(picture).to(self.device)[None]
        v, u = torch.meshgrid((torch.arange(finder.H, device=self.device) + 0.5 - finder.H / 2) / finder.W,
                              (torch.arange(finder.W, device=self.device) + 0.5 - finder.W / 2) / finder.W, indexing="ij")
        pictures, readings = [], []
        for roll, zoom, mirror in self.views:
            c, s, m = math.cos(math.radians(roll)) / zoom, math.sin(math.radians(roll)) / zoom, -1 if mirror else 1
            old = torch.stack([m * u * c + v * s, -m * u * s + v * c], -1)  # where the changed picture looks in the old one
            grid = old * 2 * torch.tensor([1, finder.W / finder.H], device=self.device)
            pictures.append(F.grid_sample(x, grid[None], mode="bilinear", padding_mode="border", align_corners=False))
            readings.append(body.mirrored(q) if mirror else q)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            logp, _ = self.net(torch.cat(pictures), finder.state(torch.stack(readings).float().to(self.device)))
        places, errors, masses = (torch.stack(t).cpu() for t in zip(*(finder.modes(p) for p in logp)))
        for i, (roll, zoom, mirror) in enumerate(self.views):
            c, s, m = math.cos(math.radians(roll)) / zoom, math.sin(math.radians(roll)) / zoom, -1 if mirror else 1
            a, b = places[i, ..., 0].clone(), places[i, ..., 1].clone()
            places[i] = torch.stack([m * a * c + b * s, -m * a * s + b * c], -1)
            errors[i] /= zoom
        return places, errors, masses

    def __call__(self, picture: np.ndarray, q: torch.Tensor) -> dict[str, torch.Tensor]:
        """picture (H, W, 3) uint8 RGB, q (6,) joint readings in it -> what `finder.solve` returns."""
        return finder.solve(q, *self.peaks(picture, q))


def commands_of(path: Path) -> torch.Tensor:
    """(16, 6) commands of a clip in the older way of counting."""
    a = np.load(path)
    return torch.from_numpy(to_older(a) if looks_newer(a) else a).double()


def drawn(picture: np.ndarray, q: torch.Tensor, camera: torch.Tensor, zero: torch.Tensor, width: int = 320) -> np.ndarray:
    """The picture with the arm that the camera sees drawn over it."""
    im = cv2.resize(picture, (width, width * 3 // 4), interpolation=cv2.INTER_AREA)
    u, _ = body.project(camera, body.marks(q + zero))
    p = {n: tuple(int(v) for v in ((x * width + torch.tensor([width / 2, width * 3 / 8])).clamp(-9999, 9999)).tolist()) for n, x in zip(body.MARKS, u)}
    for a, b, colour in LINES:
        cv2.line(im, p[a], p[b], colour, 2, cv2.LINE_AA)
    return im


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finder", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sheet", type=Path, default=None, help="picture of all scenes with the arm drawn over them")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    look, out, sheet = Looker(args.finder, args.device), {}, []
    for path in sorted((args.root / "images").glob("*.png")):
        picture = np.asarray(Image.open(path).convert("RGB"))
        q = measured(commands_of(args.root / "actions" / f"{path.stem}.npy"))[0]
        r = look(picture, q)
        out[path.stem] = {"camera": [round(x, 5) for x in r["camera"].tolist()], "zero": [round(x, 2) for x in r["zero"].tolist()],
                          "cost": round(float(r["cost"]), 2), "used": int(r["used"].sum())}
        sheet.append(cv2.putText(drawn(picture, q, r["camera"], r["zero"]), f"{path.stem} {out[path.stem]['cost']} {out[path.stem]['used']}", (4, 14),
                                 cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1, cv2.LINE_AA))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=0), encoding="utf-8")
    if args.sheet is not None:
        sheet += [np.zeros_like(sheet[0])] * (-len(sheet) % 6)
        rows = [np.concatenate(sheet[i : i + 6], 1) for i in range(0, len(sheet), 6)]
        cv2.imwrite(str(args.sheet), np.concatenate(rows)[:, :, ::-1])


if __name__ == "__main__":
    main()
