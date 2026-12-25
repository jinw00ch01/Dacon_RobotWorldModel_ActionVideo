"""The SO-100 as seven capsules on six rigid parts, and a pinhole camera that looks at it.

Robot's axes: x forward, y left, z up (metres), origin on the table under the pan axis. Joint readings in degrees, counted as
in wmgen.c3.pose. A camera is seven numbers: log of the focal length in picture widths, rotation vector, translation; a point X
of the robot's axes is at rotation @ X + translation in the camera's axes (x right, y down, z ahead). Places in the picture are
measured in picture widths from its middle, so they do not depend on its size; `ASPECT` is height / width of the scene shown.
"""
from __future__ import annotations

import torch

from wmgen.c3.pose import BASE_TO_LIFT, FINGERS, FOREARM, UPPER_ARM, WRIST

ASPECT = 0.75
ROLL_ZERO = -90.0  # at roll 0 the moving finger is on the upper side
GRIPPER_TURN = 0.9  # degrees of the moving finger per unit of the gripper reading
HINGE = 0.02  # the moving finger's hinge: this far to the side of the body and this far ahead
MOVING = 0.075  # length of the moving finger

# start, end, radius, part (0 shoulder, 1 upper arm, 2 forearm, 3 hand, 4 gripper, 5 moving finger)
CAPSULES = (("low", "lift", 0.034, 0), ("lift", "corner", 0.031, 1), ("corner", "elbow", 0.031, 1), ("elbow", "wrist", 0.031, 2),
            ("wrist", "body", 0.036, 3), ("body", "tip", 0.021, 4), ("hinge", "moving", 0.015, 5))
RADIUS = torch.tensor([c[2] for c in CAPSULES])
PART = torch.tensor([c[3] for c in CAPSULES])
PARTS = 6
MARKS = ("foot", "lift", "corner", "elbow", "wrist", "body", "tip", "hinge", "moving")  # the points that wmgen.arm.finder looks for


def points(q: torch.Tensor) -> dict[str, torch.Tensor]:
    """(..., 6) joint readings -> named points (..., 3), and the gripper's axes x (to the moving finger), y, along."""
    pan, lift, elbow, flex, roll = (torch.deg2rad(q[..., k]) for k in range(5))
    lower, hand, zero = lift - elbow, lift - elbow - flex, torch.zeros_like(pan)  # angles above the horizon
    ahead = torch.stack([pan.cos(), -pan.sin(), zero], -1)
    right = torch.stack([-pan.sin(), -pan.cos(), zero], -1)
    up = torch.stack([zero, zero, zero + 1], -1)

    def at(forward, height):
        return ahead * forward[..., None] + up * height[..., None]

    r0, h0 = zero + BASE_TO_LIFT[0], zero + BASE_TO_LIFT[1]
    rc, hc = r0 + UPPER_ARM[0] * lift.cos(), h0 + UPPER_ARM[0] * lift.sin()
    r1, h1 = rc + UPPER_ARM[1] * lift.sin(), hc - UPPER_ARM[1] * lift.cos()
    r2, h2 = r1 + FOREARM[0] * lower.cos() - FOREARM[1] * lower.sin(), h1 + FOREARM[0] * lower.sin() + FOREARM[1] * lower.cos()
    r3, h3 = r2 + WRIST * hand.cos(), h2 + WRIST * hand.sin()
    along = ahead * hand.cos()[..., None] + up * hand.sin()[..., None]
    down = torch.linalg.cross(along, right, dim=-1)
    turn = torch.deg2rad(q[..., 4] + ROLL_ZERO)
    x = right * turn.cos()[..., None] + down * turn.sin()[..., None]
    y = torch.linalg.cross(along, x, dim=-1)
    p = {"foot": at(zero, zero), "low": at(zero, zero + 0.055), "lift": at(r0, h0), "corner": at(rc, hc), "elbow": at(r1, h1),
         "wrist": at(r2, h2), "body": at(r3, h3), "x": x, "y": y, "along": along}
    p["tip"] = p["body"] + along * FINGERS
    p["hinge"] = p["body"] + (x + along) * HINGE
    a = torch.deg2rad(q[..., 5].clamp(-5, 100) * GRIPPER_TURN)
    p["moving"] = p["hinge"] + (along * a.cos()[..., None] + x * a.sin()[..., None]) * MOVING
    return p


def marks(q: torch.Tensor) -> torch.Tensor:
    """(..., 6) -> (..., 9, 3): the points named in MARKS."""
    p = points(q)
    return torch.stack([p[n] for n in MARKS], -2)


def capsules(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(..., 6) -> starts and ends (..., 7, 3) of the capsules."""
    p = points(q)
    return torch.stack([p[c[0]] for c in CAPSULES], -2), torch.stack([p[c[1]] for c in CAPSULES], -2)


def parts(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(..., 6) -> rotations (..., 6, 3, 3) and origins (..., 6, 3) of the six rigid parts."""
    p = points(q)
    pan, lift, elbow, flex = (torch.deg2rad(q[..., k]) for k in range(4))
    zero = torch.zeros_like(pan)
    ahead = torch.stack([pan.cos(), -pan.sin(), zero], -1)
    right = torch.stack([-pan.sin(), -pan.cos(), zero], -1)
    up = torch.stack([zero, zero, zero + 1], -1)

    def in_plane(angle):  # a part that lies in the arm's vertical plane, `angle` above the horizon
        d = ahead * angle.cos()[..., None] + up * angle.sin()[..., None]
        return torch.stack([d, right, torch.linalg.cross(d, right, dim=-1)], -1)

    a = torch.deg2rad(q[..., 5].clamp(-5, 100) * GRIPPER_TURN)
    finger = p["along"] * a.cos()[..., None] + p["x"] * a.sin()[..., None]
    r = torch.stack([in_plane(zero), in_plane(lift), in_plane(lift - elbow), in_plane(lift - elbow - flex),
                     torch.stack([p["x"], p["y"], p["along"]], -1),
                     torch.stack([torch.linalg.cross(p["y"], finger, dim=-1), p["y"], finger], -1)], -3)
    return r, torch.stack([p[n] for n in ("foot", "lift", "elbow", "wrist", "body", "hinge")], -2)


def rotation(w: torch.Tensor) -> torch.Tensor:
    """(..., 3) rotation vectors -> (..., 3, 3)."""
    angle = w.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    k = w / angle
    zero = torch.zeros_like(k[..., 0])
    cross = torch.stack([zero, -k[..., 2], k[..., 1], k[..., 2], zero, -k[..., 0], -k[..., 1], k[..., 0], zero], -1)
    cross = cross.reshape(*w.shape[:-1], 3, 3)
    eye = torch.eye(3, dtype=w.dtype, device=w.device)
    return eye + angle.sin()[..., None] * cross + (1 - angle.cos()[..., None]) * cross @ cross


def to_camera(camera: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """camera (7,), x (..., 3) in the robot's axes -> (..., 3) in the camera's."""
    return x @ rotation(camera[1:4]).T + camera[4:7]


def project(camera: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """camera (7,), x (..., 3) -> places (..., 2) in picture widths from the middle, and depth (...)."""
    y = to_camera(camera, x)
    return camera[0].exp() * y[..., :2] / y[..., 2:].clamp_min(0.05), y[..., 2]


def mirrored(q: torch.Tensor) -> torch.Tensor:
    """Joint readings of the arm seen in a mirror (its y axis turned round)."""
    return q * torch.tensor([-1.0, 1, 1, 1, -1, 1], dtype=q.dtype, device=q.device)
