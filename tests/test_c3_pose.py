"""SO-100 joint commands as the gripper steps the released Cosmos3 models know."""
import unittest

import numpy as np
import torch

from wmgen.c3 import pose


def rebuild(steps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Position and axes after all steps, seen from the first gripper pose."""
    at, axes = torch.zeros(3, dtype=torch.float64), torch.eye(3, dtype=torch.float64)
    for s in steps.double():
        a, b = s[3:6], s[6:9]
        at = at + axes @ s[:3]
        axes = axes @ torch.stack([a, b, torch.linalg.cross(a, b)], dim=1)
    return at, axes


class PoseTest(unittest.TestCase):
    def test_known_poses(self):
        """Level arm, upright arm with a level forearm, and the directions of pan, wrist flex and roll."""
        level, axes = pose.gripper_pose(torch.tensor([0.0, 0, 0, 0, 90]))
        torch.testing.assert_close(level, torch.tensor([0.0306 + 0.11257 + 0.1349 + 0.0601, 0, 0.119 - 0.0280 + 0.0052]))
        torch.testing.assert_close(axes, torch.tensor([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]]), atol=1e-6, rtol=0)  # x right, y down, z ahead
        bent, axes = pose.gripper_pose(torch.tensor([0.0, 90, 90, 90, 90]))  # the gripper points straight down
        torch.testing.assert_close(bent, torch.tensor([0.0306 + 0.0280 + 0.1349, 0, 0.119 + 0.11257 + 0.0052 - 0.0601]))
        torch.testing.assert_close(axes[:, 2], torch.tensor([0.0, 0, -1]), atol=1e-6, rtol=0)
        right, _ = pose.gripper_pose(torch.tensor([30.0, 0, 0, 0, 0]))
        self.assertLess(float(right[1]), -0.1)  # pan + goes to the robot's right, which is -y
        _, axes = pose.gripper_pose(torch.tensor([0.0, 0, 0, 0, 0]))
        torch.testing.assert_close(axes[:, 0], torch.tensor([0.0, 0, 1]), atol=1e-6, rtol=0)  # the moving finger is on top at roll 0
        _, axes = pose.gripper_pose(torch.tensor([0.0, 0, 0, 0, 40]), use_roll=False)
        torch.testing.assert_close(axes[:, 0], torch.tensor([0.0, -1, 0]), atol=1e-6, rtol=0)

    def test_follow(self):
        """Joints at rest stay, and a steady command is followed 0.63 steps later."""
        m = torch.from_numpy(pose.follow_matrix())
        self.assertEqual(tuple(m.shape), (17, 16))
        torch.testing.assert_close(m.sum(1), torch.ones(17, dtype=torch.float64))
        ramp = pose.measured(torch.arange(16.0)[:, None].expand(16, 6))
        torch.testing.assert_close(ramp[1:16, 0], torch.arange(1.0, 16) - 0.63 * 0.75 - (1 - 0.75) * 0, atol=0.7, rtol=0)
        torch.testing.assert_close(ramp[2:16, 0] - ramp[1:15, 0], torch.ones(14))

    def test_steps_add_up_to_the_whole_motion(self):
        rng = np.random.default_rng(0)
        start = np.array([10, 120, 100, 60, 20, 5.0])
        commands = torch.from_numpy(start + np.cumsum(rng.normal(0, 4, (16, 6)), axis=0))
        for roll, use in ((-90.0, True), (90.0, True), (0.0, False)):
            steps = pose.pose_steps(commands, roll, use)
            self.assertEqual(tuple(steps.shape), (16, 10))
            joints = pose.measured(commands)
            at, axes = pose.gripper_pose(joints, roll, use)
            end, turned = rebuild(steps)
            torch.testing.assert_close(end, axes[0].T @ (at[-1] - at[0]), atol=1e-5, rtol=0)
            torch.testing.assert_close(turned, axes[0].T @ axes[-1], atol=1e-5, rtol=0)
        still = pose.pose_steps(commands[:1].expand(16, 6))
        torch.testing.assert_close(still[:, :9], torch.tensor([0.0, 0, 0, 1, 0, 0, 0, 1, 0]).expand(16, 9), atol=1e-6, rtol=0)

    def test_input_names_and_features(self):
        self.assertEqual(str(pose.ActionInput.parse("joints")), "joints")
        for name in ("pose:bridge_orig_lerobot:scaled:-90", "pose:droid_lerobot:raw:none"):
            self.assertEqual(str(pose.ActionInput.parse(name)), name)
        for bad in ("pose", "pose:nobody:raw:0", "pose:droid_lerobot:maybe:0"):
            with self.assertRaises(ValueError):
                pose.ActionInput.parse(bad)
        mean, std = pose.load_action_stats()
        commands = torch.from_numpy(mean + std * np.linspace(0, 1, 16)[:, None]).float()[None]
        both = pose.ActionInput.parse("pose:bridge_orig_lerobot:scaled:-90")
        x = both.features(commands)
        self.assertEqual((tuple(x.shape), both.width), ((1, 16, 28), 28))
        torch.testing.assert_close(x[..., 10:], pose.ActionInput().features(commands))
        shifted = both.features(commands + torch.tensor([0, 90.0, 0, 0, 0, 0]), np.array([0, 1, 0, 0, 0, 0], bool))
        torch.testing.assert_close(shifted[..., :10], x[..., :10], atol=1e-4, rtol=1e-4)  # a shifted reading of a routed joint


if __name__ == "__main__":
    unittest.main()
