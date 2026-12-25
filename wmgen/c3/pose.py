"""SO-100 joint commands in the action format that the released Cosmos3 models were trained on.

For its single-arm robots the release takes ten numbers per video step (NVIDIA cosmos-framework, OpenMDW 1.1): how the
gripper moves from frame i to frame i + 1 seen from the gripper itself (3 metres, then the first two columns of the
rotation matrix), and how far it is open (1 = open). The gripper's axes are x along the opening of the fingers, y away
from its upper side, z along the fingers. We only know the joint commands, so this module estimates where the joints are
at every frame and applies the arm's geometry.

Joint angles of the data in degrees (directions read off training videos): pan + turns to the robot's right; lift 0 is a
level upper arm and 90 an upright one; elbow + and wrist flex + bend downwards; at roll 0 the moving finger is on the
upper side, roll + turns it to the robot's right; gripper + opens.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from wmgen.actions import FEATURES_PER_STEP, action_features
from wmgen.mirrored import MIRRORED, TURNED
from wmgen.wrist import FLIPPED, PAN, ROLL, load_table
from wmscore.data import load_action_stats

STEPS = 16
POSE_NUMBERS = 10

# The arm in its own vertical plane, metres (forward, up); so100.urdf of TheRobotStudio/SO-ARM100 (Apache 2.0).
BASE_TO_LIFT = (0.0306, 0.0165 + 0.1025)
UPPER_ARM = (0.11257, 0.0280)  # along the link, and towards its lower side when it points forward
FOREARM = (0.1349, 0.0052)  # along the link, and towards its upper side
WRIST = 0.0601  # wrist flex axis to the gripper body
FINGERS = 0.0981  # gripper body to the finger tips
OPEN_DEGREES = 30.0  # a gripper reading that counts as fully open

# How the measured joints follow the commands, fitted on 865 training episodes (R2 0.97 for the five arm joints):
# step i -> i + 1 of the joints = FOLLOW[0] * command step i - 1 -> i  +  FOLLOW[1] * command step i -> i + 1.
FOLLOW = (0.63, 0.37)
BEFORE = (1.1, -0.35)  # the unseen command step before the clip, from the first two steps of the clip

# 1st and 99th percentile of the ten numbers, by which the release scales them to -1..1 (its normalizer_stats files)
QUANTILES = {
    "bridge_orig_lerobot": ((-0.038884, -0.028667, -0.037840, 0.976292, -0.163098, -0.081545, -0.160193, 0.976322, -0.078872, 0.0),
                            (0.039722, 0.029068, 0.026702, 1.0, 0.160195, 0.081655, 0.163227, 1.0, 0.095189, 1.0)),
    "droid_lerobot": ((-0.014200, -0.013416, -0.015206, 0.998459, -0.047659, -0.034774, -0.047609, 0.998428, -0.035553, 0.0),
                      (0.014515, 0.011517, 0.014520, 1.0, 0.047596, 0.034660, 0.047654, 1.0, 0.038888, 1.0)),
    "robomind-franka": ((-0.065029, -0.030683, -0.075321, 0.981664, -0.137429, -0.069593, -0.140220, 0.976885, -0.140399, 0.0),
                        (0.068546, 0.036309, 0.051772, 1.0, 0.140290, 0.079942, 0.137529, 1.0, 0.113651, 1.0)),
    "robomind-ur": ((-0.050087, -0.032055, -0.045222, 0.986554, -0.114343, -0.074432, -0.128455, 0.982298, -0.132509, 0.0),
                    (0.040385, 0.036577, 0.032376, 1.0, 0.129744, 0.095558, 0.115080, 1.0, 0.121987, 1.0)),
    "fractal": ((-0.039816, -0.049270, -0.056266, 0.983667, -0.134543, -0.107048, -0.126518, 0.977277, -0.091363, 0.0),
                (0.043860, 0.050352, 0.072505, 1.0, 0.127404, 0.107273, 0.134140, 1.0, 0.179731, 1.0)),
}


def turned_robots(plan: dict) -> torch.Tensor:
    """For every clip of a training plan: is it from a robot that counts lift and elbow backwards (wmgen.mirrored)?"""
    return torch.from_numpy(np.isin(plan["names"], sorted(MIRRORED))[plan["dataset"]])


class Corrections:
    """The commands of training robots that count a joint in their own way, rewritten to the way of all others: recorded value
    -> sign * value + zero, for every robot and joint. mirrored: lift and elbow (wmgen.mirrored); wrist: wrist roll, and
    pan and wrist roll of a robot filmed in a mirror (wmgen.wrist)."""

    def __init__(self, names, mirrored: bool = False, wrist: bool = False):
        table = load_table() if wrist else {}
        self.sign, self.zero = torch.ones(len(names), 1, 6), torch.zeros(len(names), 1, 6)
        for i, name in enumerate(map(str, names)):
            if mirrored and name in MIRRORED:
                self.sign[i, :, TURNED], self.zero[i, :, TURNED] = -1, 180
            if name in table:
                self.sign[i, :, ROLL], self.zero[i, :, ROLL] = table[name]
            if wrist and name in FLIPPED:
                self.sign[i, :, [PAN, ROLL]] *= -1

    def __call__(self, commands: torch.Tensor, robots) -> torch.Tensor:
        """(B, 16, 6) commands as recorded; robots: for each of the B clips the place of its robot in `names`."""
        robots = torch.as_tensor(np.asarray(robots), dtype=torch.long)
        return commands * self.sign[robots] + self.zero[robots]


def follow_matrix() -> np.ndarray:
    """(17, 16): joints at frames 0..16 from the 16 commands of a clip. Every row sums to 1."""
    now, step = np.eye(STEPS), np.zeros((STEPS + 1, STEPS))  # step[k + 1] = command k + 1 - command k, step[0]: before the clip
    step[1:STEPS] = now[1:] - now[:-1]
    step[0] = BEFORE[0] * step[1] + BEFORE[1] * step[2]
    step[STEPS] = BEFORE[0] * step[STEPS - 1] + BEFORE[1] * step[STEPS - 2]  # the same guess at the other end
    out = np.zeros((STEPS + 1, STEPS))
    out[0] = now[0] - FOLLOW[0] * step[0]
    for i in range(STEPS):
        out[i + 1] = out[i] + FOLLOW[0] * step[i] + FOLLOW[1] * step[i + 1]
    return out


def measured(commands: torch.Tensor) -> torch.Tensor:
    """(..., 16, 6) commands -> (..., 17, 6) estimated joint readings at the 17 frames of a clip."""
    return torch.einsum("fs,...sj->...fj", torch.from_numpy(follow_matrix()).to(commands), commands)


def gripper_pose(joints: torch.Tensor, roll_offset: float = -90.0, use_roll: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """(..., 6) degrees -> position (..., 3) of the gripper body and rotation (..., 3, 3), in x forward, y left, z up.

    The columns of the rotation are the gripper's own axes: finger opening, away from the upper side, along the fingers.
    roll_offset -90 puts the first axis on the side of the moving finger. use_roll=False leaves the wrist roll out: the
    first axis then always points to the robot's right.
    """
    pan, lift, elbow, flex, roll = (torch.deg2rad(joints[..., k]) for k in range(5))
    lower, hand = lift - elbow, lift - elbow - flex  # angles above the horizon of the forearm and of the gripper
    reach = (BASE_TO_LIFT[0] + UPPER_ARM[0] * lift.cos() + UPPER_ARM[1] * lift.sin()
             + FOREARM[0] * lower.cos() - FOREARM[1] * lower.sin() + WRIST * hand.cos())
    height = (BASE_TO_LIFT[1] + UPPER_ARM[0] * lift.sin() - UPPER_ARM[1] * lift.cos()
              + FOREARM[0] * lower.sin() + FOREARM[1] * lower.cos() + WRIST * hand.sin())
    zero = torch.zeros_like(pan)
    ahead = torch.stack([pan.cos(), -pan.sin(), zero], dim=-1)  # pan + turns right
    right = torch.stack([-pan.sin(), -pan.cos(), zero], dim=-1)
    up = torch.stack([zero, zero, zero + 1], dim=-1)
    along = ahead * hand.cos()[..., None] + up * hand.sin()[..., None]
    down = torch.linalg.cross(along, right, dim=-1)
    turn = torch.deg2rad(joints[..., 4] + roll_offset) if use_roll else zero
    x = right * turn.cos()[..., None] + down * turn.sin()[..., None]
    y = down * turn.cos()[..., None] - right * turn.sin()[..., None]
    return ahead * reach[..., None] + up * height[..., None], torch.stack([x, y, along], dim=-1)


def pose_steps(commands: torch.Tensor, roll_offset: float = -90.0, use_roll: bool = True) -> torch.Tensor:
    """(..., 16, 6) joint commands -> (..., 16, 10): step in metres, rotation (first two columns), opening after the step."""
    joints = measured(commands.double())
    at, axes = gripper_pose(joints, roll_offset, use_roll)
    back = axes[..., :-1, :, :].transpose(-1, -2)
    move = torch.einsum("...ij,...j->...i", back, at[..., 1:, :] - at[..., :-1, :])
    turn = back @ axes[..., 1:, :, :]
    opening = (joints[..., 1:, 5:] / OPEN_DEGREES).clamp(0, 1)
    return torch.cat([move, turn[..., :, 0], turn[..., :, 1], opening], dim=-1).float()


def scaled(raw: torch.Tensor, robot: str) -> torch.Tensor:
    """The ten numbers as the release scales them for one of its robots."""
    low, high = (torch.tensor(q).to(raw) for q in QUANTILES[robot])
    return 2 * (raw - low) / (high - low) - 1


@dataclass(frozen=True)
class ActionInput:
    """How the commands enter the model.

    joints: the 18 features of wmgen.actions through a projection that starts at zero.
    pose:<robot>:<scaled or raw>:<roll offset or none>: the ten numbers through the release's own projection for that robot,
    followed by the 18 features, whose part of the projection starts at zero.

    The ten numbers need the true joint angles, so they point the wrong way for a robot whose joints have another zero
    point. Trainings therefore hide them (all zero) in part of the clips, and `features` can do the same.
    """

    robot: str | None = None  # None: joints only
    scale: bool = True
    roll: float | None = -90.0  # None: the wrist roll is left out of the gripper's axes

    @classmethod
    def parse(cls, text: str) -> "ActionInput":
        if text == "joints":
            return cls()
        kind, robot, scale, roll = text.split(":")
        if kind != "pose" or robot not in QUANTILES or scale not in ("scaled", "raw"):
            raise ValueError(f"unknown action input {text!r}")
        return cls(robot, scale == "scaled", None if roll == "none" else float(roll))

    def __str__(self) -> str:
        if self.robot is None:
            return "joints"
        roll = "none" if self.roll is None else f"{self.roll:g}"
        return f"pose:{self.robot}:{'scaled' if self.scale else 'raw'}:{roll}"

    @property
    def width(self) -> int:
        return FEATURES_PER_STEP + (POSE_NUMBERS if self.robot else 0)

    def pose(self, commands: torch.Tensor) -> torch.Tensor:
        """(..., 16, 6) commands -> (..., 16, 10) as the release's projection expects them."""
        raw = pose_steps(commands, 0.0 if self.roll is None else self.roll, self.roll is not None)
        return scaled(raw, self.robot) if self.scale else raw

    def needs(self, joints: np.ndarray) -> bool:
        """Do the ten numbers need the true angle of one of these joints? The pan and the gripper do not matter to them."""
        return self.robot is not None and bool(np.any(np.asarray(joints)[1 : 4 if self.roll is None else 5]))

    def features(self, commands: np.ndarray | torch.Tensor, rel_joints: np.ndarray | None = None, hide: bool = False) -> torch.Tensor:
        """(..., 16, 6) commands -> (..., 16, width). rel_joints: see wmgen.actions. hide: leave the ten numbers out."""
        joints = action_features(commands, rel_joints)
        if self.robot is None:
            return joints
        commands = torch.as_tensor(commands, dtype=torch.float32)
        if hide:
            return torch.cat([joints.new_zeros(*joints.shape[:-1], POSE_NUMBERS), joints], dim=-1)
        if rel_joints is not None and np.any(rel_joints):  # their readings are shifted, so they start at the training mean
            mean = torch.from_numpy(load_action_stats()[0]).float()
            moved = commands - commands[..., :1, :] + mean
            commands = torch.where(torch.as_tensor(np.asarray(rel_joints, bool)), moved, commands)
        return torch.cat([self.pose(commands), joints], dim=-1)

    def start(self, read) -> dict[str, torch.Tensor]:
        """Weight (hidden, width) and bias of the projection at the start of a training; read(name) gives a tensor of the release."""
        weight, bias = released_projection(read, self.robot or "bridge_orig_lerobot")
        joints = torch.zeros(len(bias), FEATURES_PER_STEP)
        return {"weight": torch.cat([weight, joints], dim=1) if self.robot else joints, "bias": bias}


def released_projection(read, robot: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The release's projection of its ten numbers for one robot: weight (hidden, 10) and bias (hidden,)."""
    from diffusers.pipelines.cosmos.pipeline_cosmos3_omni import _EMBODIMENT_TO_DOMAIN_ID

    slot = _EMBODIMENT_TO_DOMAIN_ID[robot]
    bias = read("action_proj_in.bias.weight")[slot].float().clone()
    weight = read("action_proj_in.fc.weight")[slot].view(-1, len(bias))[:POSE_NUMBERS].float().T.clone()
    return weight, bias
