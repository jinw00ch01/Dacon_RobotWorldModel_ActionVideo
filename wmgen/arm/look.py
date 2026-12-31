"""The camera of a scene from one picture and the joint readings in it, with the network of wmgen.arm.learn.

The picture is shown to the network several times, also turned a little, nearer, farther and in a mirror. What it finds is
carried back into the picture, and one camera has to explain all of it (wmgen.arm.finder.solve). About a quarter of the training
robots count the wrist roll from another zero point (configs/wrist_zero.json), so the network first looks for the gripper without
being told the roll, and the zero point that agrees with what it finds is used.

With a judge (wmgen.arm.match) the arm that was found is then wiped out of the picture and the network looks again. If it finds
another arm and the judge says that this one rather is bent like the readings, nobody knows which arm they belong to. Then both move.
With the solid model instead (wmgen.arm.which) the second one moves alone if that model, bent like the readings, agrees with it clearly better.

python -m wmgen.arm.look --finder <finder.pt> --root <folder with images/ and actions/> --out cameras.json --sheet overlays.jpg
With --windows <windows.csv> of holdout clips also: how far the arm's points are from where the cameras of wmgen.arm.fit see them.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from wmgen.arm import body, finder, fit, solid, which
from wmgen.arm.rough import View, surface
from wmgen.c3.pose import measured
from wmgen.mirrored import MIRRORED_AT, looks_mirrored, turn_round

# roll in degrees, zoom, mirror: changes of a picture that are exact whatever its camera is
VIEWS = ((0, 1.0, False), (0, 1.0, True), (12, 0.85, False), (-12, 0.85, True), (-10, 1.2, False), (10, 1.2, True))
ROLLS = (0, 90, -90, 180)  # zero points of the wrist roll that are tried
RARE = 4.3  # how much lower the cost has to be with one of the last three: twice the log of 0.74 / 0.086, the shares of the training robots
OTHER_ROLL = finder.Prior(zero=(4.0, 4.0, 4.0, 12.0))  # the zero points in the table lie up to 15 degrees from a multiple of 90
SURE_POINTS = 5  # of the arm's nine points have to agree with a camera that was found in one picture
WIPED = 0.045  # metres around the arm's capsules that are wiped out with it
BESIDE = [body.MARKS.index(n) for n in ("hinge", "moving")]  # the points that show the roll
LINES = (("foot", "lift", (0, 200, 255)), ("lift", "corner", (0, 160, 255)), ("corner", "elbow", (0, 160, 255)), ("elbow", "wrist", (0, 255, 0)),
         ("wrist", "body", (255, 200, 0)), ("body", "tip", (255, 60, 60)), ("hinge", "moving", (255, 0, 255)))


class Looker:
    judge = bent = None  # say of two arms how well they are bent like the readings

    def __init__(self, path: Path, device="cuda", views: int = len(VIEWS), judge: Path | None = None, bent=None):
        """judge: network of wmgen.arm.match. bent: a wmgen.arm.which.Fit"""
        self.bent = bent
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.device, self.views = torch.device(device), VIEWS[:views]
        self.net = finder.Finder(state["backbone"], pretrained=False)
        self.net.load_state_dict({k: v.float() if v.dtype.is_floating_point else v for k, v in state["net"].items()})
        self.net.to(self.device).eval()
        if judge is not None:
            from wmgen.arm.match import Judge

            self.judge = Judge(judge, device)

    @torch.no_grad()
    def peaks(self, picture: np.ndarray, q: torch.Tensor, sure: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Places (views, 9, 3, 2) in the picture, their errors and masses (views, 9, 3). sure: is the wrist roll told?"""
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
            told = finder.state(torch.stack(readings).float().to(self.device), torch.full((len(readings),), sure, device=self.device))
            logp, _ = self.net(torch.cat(pictures), told)
        places, errors, masses = (torch.stack(t).cpu() for t in zip(*(finder.modes(p) for p in logp)))
        for i, (roll, zoom, mirror) in enumerate(self.views):
            c, s, m = math.cos(math.radians(roll)) / zoom, math.sin(math.radians(roll)) / zoom, -1 if mirror else 1
            a, b = places[i, ..., 0].clone(), places[i, ..., 1].clone()
            places[i] = torch.stack([m * a * c + b * s, -m * a * s + b * c], -1)
            errors[i] /= zoom
        return places, errors, masses

    def __call__(self, picture: np.ndarray, q: torch.Tensor) -> dict[str, torch.Tensor]:
        """picture (H, W, 3) uint8 RGB, q (6,) joint readings in it -> what `finder.solve` returns; with a judge also "scores", what it
        says of this answer and of the one for the picture without its arm, and "second": that other answer if its arm is to move too, or None.
        With `bent` "fits", what that says of both, "second": that other answer if both are to be trusted, or None, and "moves": which arm does"""
        first = self.answer(picture, q)
        if self.judge is None and self.bent is None:
            return first
        second = self.answer(wiped(picture, q, first), q)
        two = min(int(r["used"].sum()) for r in (first, second)) >= SURE_POINTS
        if self.bent is not None:
            fits = self.bent(picture, q, [first, second]) if two else []
            return {**first, "fits": fits, "second": second if two else None, "moves": "second" if two and which.second_moves(fits) else "first"}
        scores = self.judge(picture, q, [first, second])
        return {**first, "scores": scores, "second": second if two and scores[1] > scores[0] else None}

    def answer(self, picture: np.ndarray, q: torch.Tensor) -> dict[str, torch.Tensor]:
        places, errors, masses = self.peaks(picture, q, sure=False)
        axis = masses.clone()
        axis[:, BESIDE] = 1e-6
        start = finder.solve(q, places, errors, axis)["others"][:8]
        tries = []
        for roll in ROLLS:
            r = finder.solve(turned(q, roll), places, errors, masses, OTHER_ROLL if roll else finder.Prior(), steps=12, start=start)
            tries.append((float(r["cost"]) + (RARE if roll else 0), roll, r["others"][:4]))
        _, roll, start = min(tries, key=lambda t: t[0])
        r = finder.solve(turned(q, roll), *self.peaks(picture, turned(q, roll)), OTHER_ROLL if roll else finder.Prior(), steps=20, start=start)
        r["zero"] = turned(r["zero"], roll)
        return r


def wiped(picture: np.ndarray, q: torch.Tensor, r: dict[str, torch.Tensor]) -> np.ndarray:
    """The picture (240, 320, 3) without the arm that the answer r sees in it: its place is filled from around."""
    h, w, k = 240, 320, 4
    a, b = (body.to_camera(r["camera"], x)[None] for x in body.capsules(q + r["zero"]))
    miss = surface(View(r["camera"], h, w).rays().double(), a, b, body.RADIUS.double())[1].reshape(h, w).numpy()
    hole = (miss < WIPED).astype(np.uint8)
    small = cv2.resize(picture, (w, h), interpolation=cv2.INTER_AREA)
    fill = cv2.inpaint(small[::k, ::k].copy(), cv2.dilate(hole[::k, ::k].copy(), np.ones((3, 3), np.uint8)), 3, cv2.INPAINT_TELEA)
    fill = cv2.resize(fill, (w, h), interpolation=cv2.INTER_CUBIC)
    soft = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.0)[..., None]
    return (small * (1 - soft) + fill * soft).round().clip(0, 255).astype(np.uint8)


def record(r: dict[str, torch.Tensor]) -> dict:
    """What is kept of an answer of `Looker`."""
    judged = {"scores": [round(x, 2) for x in r["scores"]], "second": r["second"] and record(r["second"])} if "scores" in r else {}
    if "fits" in r:
        judged = {"fits": [[round(x, 3) for x in one] for one in r["fits"]], "second": r["second"] and record(r["second"]), "moves": r["moves"]}
    return {"camera": [round(x, 5) for x in r["camera"].tolist()], "zero": [round(x, 2) for x in r["zero"].tolist()],
            "cost": round(float(r["cost"]), 2), "used": int(r["used"].sum()), **judged}


def trusted(found: dict) -> bool:
    """Do enough of the nine points agree with the camera of this record?"""
    return found.get("used", len(body.MARKS)) >= SURE_POINTS


def arms(found: dict) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Camera and zero points of every arm that is to move by this record: of both, unless wmgen.c3.which or wmgen.arm.which has said which
    one ("moves")."""
    two = {"first": found, "second": found.get("second")}
    return [tuple(torch.tensor(r[k], dtype=torch.float64) for k in ("camera", "zero")) for n, r in two.items() if r and found.get("moves", "both") in (n, "both")]


def turned(q: torch.Tensor, roll: float) -> torch.Tensor:
    """Joints (..., 6) with `roll` degrees added to the wrist roll."""
    return q + torch.tensor([0, 0, 0, 0, roll, 0]).to(q)


def commands_of(path: Path) -> torch.Tensor:
    """(16, 6) commands of a clip in the way of counting that the arm's geometry needs, as wmgen.c3.gen reads them."""
    from wmgen.conventions import looks_newer, to_older  # for inference only, and the trainings import this module too

    a = np.load(path)
    if looks_newer(a):
        a = to_older(a)
    elif looks_mirrored(a, MIRRORED_AT):
        a = turn_round(a)
    return torch.from_numpy(a).double()


def drawn(picture: np.ndarray, q: torch.Tensor, camera: torch.Tensor, zero: torch.Tensor, width: int = 320) -> np.ndarray:
    """The picture with the arm that the camera sees drawn over it."""
    im = cv2.resize(picture, (width, width * 3 // 4), interpolation=cv2.INTER_AREA)
    u, _ = body.project(camera, body.marks(q + zero))
    p = {n: tuple(int(v) for v in ((x * width + torch.tensor([width / 2, width * 3 / 8])).clamp(-9999, 9999)).tolist()) for n, x in zip(body.MARKS, u)}
    for a, b, colour in LINES:
        cv2.line(im, p[a], p[b], colour, 2, cv2.LINE_AA)
    return im


def errors(q: torch.Tensor, r: dict, known: dict, wrong: float = 0.0, own: torch.Tensor | None = None) -> dict[str, float]:
    """Pixels of a 640 px wide picture between the arm's points seen by the found camera and by the known one, over the frames
    q (T, 6) of a clip: "place", and "motion" for the way that each point goes from the first frame on. wrong: degrees that had been
    added to the readings of the wrist roll when r was found. own (T, 6): the readings that r was found with, if q, which the known camera
    belongs to, was not."""
    camera, zero = (torch.tensor(known[k], dtype=torch.float64) for k in ("camera", "zero"))
    a, depth = body.project(camera, body.marks(q + zero))
    b, _ = body.project(r["camera"], body.marks(turned(q if own is None else own, wrong) + r["zero"]))
    seen = (a[..., 0].abs() < 0.5) & (a[..., 1].abs() < body.ASPECT / 2) & (depth > 0.05)
    way = (a[1:] - a[:1]) - (b[1:] - b[:1])
    middle = lambda e, on: round(float(e.norm(dim=-1)[on].median()) * 640, 1) if on.any() else None
    return {"place": middle(a - b, seen), "motion": middle(way, seen[1:] & seen[:1])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finder", type=Path, required=True)
    ap.add_argument("--judge", type=Path, default=None, help="network of wmgen.arm.match, for pictures with two arms")
    ap.add_argument("--which-arm", type=Path, default=None, metavar="SOLID", help="model of the arm that says which of two arms in a picture is the right one (wmgen.arm.which)")
    ap.add_argument("--joints", type=Path, default=None, help="network of wmgen.arm.shown that says how the arm in the picture is bent, instead of wmgen.c3.pose.measured")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sheet", type=Path, default=None, help="picture of all scenes with the arm drawn over them")
    ap.add_argument("--windows", type=Path, default=None, help="windows.csv of the clips in --root, for the errors")
    ap.add_argument("--fits", type=Path, default=fit.TABLE)
    ap.add_argument("--wrong-roll", type=float, default=0.0, help="degrees added to the wrist roll, to see whether it is found")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    from wmgen.arm import shown  # which imports what imports this module

    joints, bent = shown.load(args.joints) if args.joints else measured, which.Fit(solid.load(args.which_arm, args.device)) if args.which_arm else None
    look, out, sheet, known = Looker(args.finder, args.device, judge=args.judge, bent=bent), {}, [], {}
    if args.windows is not None:
        fits = json.loads(args.fits.read_text(encoding="utf-8"))
        known = {w.sample_id: fits.get(f"{w.user}/{w.dataset}") for w in pd.read_csv(args.windows).itertuples()}
    for path in sorted((args.root / "images").glob("*.png")):
        picture = np.asarray(Image.open(path).convert("RGB"))
        q = joints(commands_of(args.root / "actions" / f"{path.stem}.npy"))
        r = look(picture, turned(q[0], args.wrong_roll))
        out[path.stem] = record(r)
        if known.get(path.stem):
            out[path.stem].update(errors(q, r, known[path.stem], args.wrong_roll))
        words = " ".join(str(out[path.stem].get(k, "")) for k in ("cost", "used", "place", "motion"))
        sheet.append(cv2.putText(drawn(picture, turned(q[0], args.wrong_roll), r["camera"], r["zero"]), f"{path.stem} {words}", (4, 14),
                                 cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1, cv2.LINE_AA))
    rolls = np.array([v["zero"][4] for v in out.values()]) + args.wrong_roll
    print(json.dumps({"clips": len(out), "trusted": sum(map(trusted, out.values())),
                      "wrist roll within 30 degrees of the readings": int((np.abs((rolls + 180) % 360 - 180) < 30).sum())}), flush=True)
    for k in ("place", "motion"):
        for name, sure in (("trusted", True), ("others", False)):
            e = np.array([v[k] for v in out.values() if v.get(k) is not None and trusted(v) == sure])
            if len(e):
                print(json.dumps({k: name, "clips": len(e), **{f"{p}%": round(float(np.percentile(e, p)), 1) for p in (25, 50, 75, 90)}}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=0), encoding="utf-8")
    if args.sheet is not None:
        sheet += [np.zeros_like(sheet[0])] * (-len(sheet) % 6)
        rows = [np.concatenate(sheet[i : i + 6], 1) for i in range(0, len(sheet), 6)]
        cv2.imwrite(str(args.sheet), np.concatenate(rows)[:, :, ::-1])


if __name__ == "__main__":
    main()
