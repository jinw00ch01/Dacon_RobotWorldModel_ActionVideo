"""SO-100 joint commands as the gripper steps the released Cosmos3 models know."""
import unittest

import numpy as np
import torch

from unittest import mock

from wmgen.c3 import gen, pose
from wmgen.mirrored import turn_round
from wmscore.data import load_action_stats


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

    def test_reading_order_of_a_trained_model(self):
        """Turn a robot that counts backwards, then find the joints outside the range, then hide the ten numbers if they need one."""
        mean, std = load_action_stats()
        env = {"lo": [-1.0] * 6, "hi": [1.0] * 6, "delta": 0.0}
        clip = lambda **z: (mean + std * np.array([z.get(k, 0) for k in ("pan", "lift", "elbow", "flex", "roll", "grip")]))[None] + np.zeros((16, 1))
        new, old = pose.ActionInput.parse("pose:bridge_orig_lerobot:scaled:-90"), pose.ActionInput()
        trained = {"pose_dropout": 0.25, "fix_mirrored": True}

        def read(a, mode, turned=False):
            with mock.patch.object(gen, "looks_mirrored", lambda commands, threshold: turned):
                return gen.read_commands(a, mode, new, trained, env)

        joints = lambda rel: None if rel is None else np.flatnonzero(rel).tolist()
        for a, mode, turned, want in ((clip(), "auto", False, ([], False, False)), (clip(pan=2), "auto", False, ([0], False, False)),
                                      (clip(grip=2), "auto", False, ([5], False, False)), (clip(lift=2), "auto", False, ([1], True, False)),
                                      (clip(roll=-2), "auto", False, ([4], True, False)), (clip(), "rel", False, ([0, 1, 2, 3, 4, 5], True, False)),
                                      (clip(), "keep", True, (None, True, False))):
            commands, rel, hide, turn = read(a, mode, turned)
            self.assertEqual((joints(rel), hide, turn), want)
            np.testing.assert_array_equal(commands, a)
        backwards = turn_round(clip(lift=0.5, elbow=-0.5))  # as such a robot writes a pose in the middle of the range
        self.assertEqual(joints(read(backwards, "auto", False)[1]) != [], True)
        commands, rel, hide, turn = read(backwards, "auto", True)
        self.assertEqual((joints(rel), hide, turn), ([], False, True))
        np.testing.assert_allclose(commands, clip(lift=0.5, elbow=-0.5))
        # a model that was trained without either gets its commands as before
        self.assertEqual(gen.read_commands(backwards, "keep", old, {})[1:], (None, False, False))
        commands, rel, hide, turn = gen.read_commands(backwards, "auto", old, {}, env)
        self.assertEqual((commands is backwards, joints(rel) != [], hide, turn), (True, True, False, False))

    def test_folded_pose_of_a_robot_that_counts_backwards(self):
        """The rule of wmgen.mirrored in the generator: only for a model whose training robots were corrected too."""
        folded, new = np.tile([0.0, 190, 166, 60, 0, 5], (16, 1)), pose.ActionInput.parse("pose:bridge_orig_lerobot:scaled:-90")
        env = {"lo": [-9.0] * 6, "hi": [9.0] * 6, "delta": 0.0}
        for actions, trained, want in ((folded, {"fix_mirrored": True}, False), (turn_round(folded), {"fix_mirrored": True}, True),
                                       (turn_round(folded), {}, False)):
            commands, _, _, turned = gen.read_commands(actions, "auto", new, trained, env)
            self.assertEqual(turned, want)
            np.testing.assert_allclose(commands, folded if trained else actions)

    def test_clips_of_robots_that_count_backwards(self):
        plan = {"names": np.array(["a/b", "sihyun77/mond_1", "paszea/so100_lego_2cam"]), "dataset": np.array([0, 1, 0, 2, 2])}
        self.assertEqual(pose.turned_robots(plan).tolist(), [False, True, False, True, True])
        self.assertEqual(len(pose.MIRRORED), 9)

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

    def test_joints_with_another_zero_point(self):
        """The pan does not matter for the gripper's own steps; the ten numbers can be hidden when the lift does not fit."""
        rng = np.random.default_rng(1)
        commands = np.array([10, 120, 100, 60, 20, 5.0]) + np.cumsum(rng.normal(0, 4, (16, 6)), axis=0)
        both, joint = pose.ActionInput.parse("pose:bridge_orig_lerobot:scaled:-90"), lambda *k: np.isin(np.arange(6), k)
        x = both.features(commands)
        turned = both.features(commands + [70, 0, 0, 0, 0, 0])
        torch.testing.assert_close(turned[:, :10], x[:, :10], atol=1e-4, rtol=0)
        self.assertGreater(float((both.features(commands + [0, 70, 0, 0, 0, 0])[:, :10] - x[:, :10]).abs().max()), 0.5)
        for rel, needed in ((joint(1), True), (joint(4), True), (joint(0, 5), False), (joint(), False)):
            self.assertEqual((both.needs(rel), pose.ActionInput().needs(rel)), (needed, False))
            y = both.features(commands, rel, hide=True)
            self.assertTrue(bool((y[:, :10] == 0).all()))
            torch.testing.assert_close(y[:, 10:], pose.ActionInput().features(commands, rel))
        no_roll = pose.ActionInput.parse("pose:bridge_orig_lerobot:scaled:none")
        self.assertEqual([no_roll.needs(joint(j)) for j in (1, 4)], [True, False])


if __name__ == "__main__":
    unittest.main()
