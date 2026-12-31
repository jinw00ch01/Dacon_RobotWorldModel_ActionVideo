"""Training clips with other colours and from slightly turned and nearer cameras, so that a model learns to continue the robot in the given
picture and not the robots that it has learned (docs/STATUS.md 60).

A clip is changed as a whole: every frame, the given picture and the rough video that is made from it get the same colours and the same
view. Commands and joints stay as they are. The picture is only turned about its middle and enlarged, which is what a camera with a longer
lens and a turned housing would show, so the camera of the rough video (wmgen.arm) changes in a way that is exactly known.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from wmgen.arm import body, finder

ALL_HUES = 0.5  # share of the changed clips whose hues are turned by any angle. In the others the colours change as between two cameras
LUMA = np.array([0.213, 0.715, 0.072])


@dataclass
class Change:
    hue: float = 0.0  # degrees
    saturation: float = 1.0
    gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    gamma: float = 1.0
    turn: float = 0.0  # degrees, clockwise on the screen
    zoom: float = 1.0

    @classmethod
    def draw(cls, rng: np.random.Generator) -> "Change":
        hue = rng.uniform(-180, 180) if rng.random() < ALL_HUES else rng.normal() * 8
        light = math.exp(rng.uniform(-0.25, 0.25))
        gains = tuple(float(g) for g in light * np.exp(rng.normal(size=3) * 0.06))
        turn = float(np.clip(rng.normal() * 3, -8, 8))
        t = math.radians(abs(turn))
        whole = math.cos(t) + math.sin(t) / body.ASPECT  # the smallest enlargement that leaves no empty corner
        return cls(float(hue), float(np.exp(rng.normal() * 0.2)), gains, float(np.exp(rng.normal() * 0.15)), turn, whole * float(rng.uniform(1.0, 1.25)))

    def colours(self) -> tuple[np.ndarray, np.ndarray]:
        """(3, 3) for RGB from 0 to 1, and a table for the 256 levels afterwards."""
        c, s, one = math.cos(math.radians(self.hue)), math.sin(math.radians(self.hue)), np.eye(3)
        grey = np.tile(LUMA, (3, 1))
        turned = np.array([[-0.213, -0.715, 0.928], [0.143, 0.140, -0.283], [-0.787, 0.715, 0.072]])  # at a quarter of the circle
        matrix = grey + c * (one - grey) + s * turned
        matrix = (grey + self.saturation * (one - grey)) @ matrix
        return np.diag(self.gains) @ matrix, (255 * (np.arange(256) / 255) ** self.gamma).round().clip(0, 255).astype(np.uint8)

    def frames(self, x: np.ndarray) -> np.ndarray:
        """(T, H, W, 3) uint8 RGB -> the same video changed."""
        matrix, table = self.colours()
        h, w = x.shape[1:3]
        back = np.linalg.inv(self._view(h, w))
        out = []
        for frame in x:
            frame = cv2.LUT(cv2.transform(frame, matrix), table)
            out.append(cv2.warpAffine(frame, back[:2], (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE))
        return np.stack(out)

    def _view(self, h: int, w: int) -> np.ndarray:
        """(3, 3): where a pixel of the picture goes. Lengths are measured in the picture as the camera model has it, 4 to 3."""
        t = math.radians(self.turn)
        unit = np.diag([1 / w, body.ASPECT / h, 1.0]) @ np.array([[1, 0, 0.5 - w / 2], [0, 1, 0.5 - h / 2], [0, 0, 1.0]])
        turn = np.diag([self.zoom, self.zoom, 1.0]) @ np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1.0]])
        return np.linalg.inv(unit) @ turn @ unit

    def camera(self, camera: torch.Tensor) -> torch.Tensor:
        """(7,) of wmgen.arm.body: the camera that shows the arm like this."""
        camera = camera.double()
        turn = body.rotation(torch.tensor([0.0, 0.0, math.radians(self.turn)], dtype=torch.float64))
        return torch.cat([camera[:1] + math.log(self.zoom), finder.rotation_vector(turn @ body.rotation(camera[1:4])), turn @ camera[4:7]])

    def shape(self, shape: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Where the solid model of the arm lies in the changed picture, from where it lies in the picture as it is
        (wmgen.arm.solid.fitted): the joints are the same, the lens bends as much at the same places, and the model has other paint."""
        matrix, table = self.colours()
        paint = table[(shape["paint"].numpy().astype(np.float64) @ matrix.T * 255).round().clip(0, 255).astype(np.uint8)]
        mask = shape["mask"].numpy()
        h, w = mask.shape
        back = np.linalg.inv(self._view(h, w))[:2]
        mask = cv2.warpAffine(mask.astype(np.uint8), back, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        return {**shape, "camera": self.camera(shape["camera"]).float(), "lens": shape["lens"] / self.zoom**2,
                "paint": torch.from_numpy(paint.astype(np.float32) / 255), "mask": torch.from_numpy(mask > 0)}


class Vary:
    """The change of each clip of an order, or None for the clips that stay as they are. It depends only on the clip's place."""

    def __init__(self, share: float, seed: int):
        self.share, self.seed = share, seed

    def __call__(self, clip: int) -> Change | None:
        rng = np.random.default_rng([self.seed, clip, 7])
        return Change.draw(rng) if rng.random() < self.share else None
