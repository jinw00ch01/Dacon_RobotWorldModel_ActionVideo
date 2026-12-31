"""The joints that the pictures show, worked out from the commands (CPU, no data)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from wmgen.arm import shown
from wmgen.c3.pose import measured


def moves(n: int, seed: int) -> torch.Tensor:
    """(n, 16, 6) smooth commands from many poses."""
    rng = torch.Generator().manual_seed(seed)
    speed = torch.nn.functional.interpolate(torch.randn(n, 6, 5, generator=rng), 16, mode="linear").transpose(1, 2)
    return (torch.randn(n, 1, 6, generator=rng) * 20 + speed.cumsum(1) * 3).double()


def arm(commands: torch.Tensor) -> torch.Tensor:
    """An arm that is seen late and hangs lower the farther it reaches out."""
    q = shown.late(commands)
    hang = 4 * torch.cos(torch.deg2rad(q[..., 1:2] - q[..., 2:3]))
    return torch.cat([q[..., :1], q[..., 1:2] + hang, q[..., 2:]], -1)


class ShownTest(unittest.TestCase):
    def test_an_even_movement_is_seen_late(self):
        steps = torch.tensor([1.0, -2, 0.5, 3, 0, -1], dtype=torch.float64)
        commands = torch.arange(16.0, dtype=torch.float64)[:, None] * steps
        q, late = measured(commands), shown.late(commands)
        self.assertEqual((late.shape, late.dtype), ((17, 6), torch.float64))
        torch.testing.assert_close(late[4:16], q[4:16] - shown.LAG * steps, atol=0.02, rtol=0)  # the last frame has no command of its own
        still = commands[:1].expand(16, -1) + 7
        torch.testing.assert_close(shown.late(still), measured(still))

    def test_learns_how_the_arm_hangs(self):
        known, others = moves(6000, 0), moves(500, 1)
        net = shown.fit(known, arm(known), passes=6)
        before, after = (shown.errors(f, others, arm(others)) for f in (shown.late, net))
        self.assertGreater(before["lift"], 2)
        self.assertLess(after["lift"], 0.35 * before["lift"])
        self.assertLess(max(after[j] for j in shown.JOINTS if j != "lift"), 0.5)
        self.assertEqual(tuple(net(others[0]).shape), (17, 6))  # like measured, with or without a batch
        torch.testing.assert_close(net(others)[0], net(others[0]), atol=1e-4, rtol=0)
        self.assertLessEqual(float((net(others * 50) - shown.late(others * 50)).abs().max()), shown.LIMIT + 1e-4)  # never far off
        with tempfile.TemporaryDirectory() as tmp:
            torch.save(net.state_dict(), Path(tmp) / "joints.pt")
            again = shown.load(Path(tmp) / "joints.pt")
        self.assertTrue(torch.equal(again(others), net(others)))

    def test_windows_of_episodes(self):
        """The joints of a window are those between its own recorded ones and the ones a frame earlier. An arm that somebody holds
        teaches nothing."""
        with tempfile.TemporaryDirectory() as tmp:
            for name, off in (("a", 0.0), ("b", 60.0)):
                commands = moves(3, 2).reshape(48, 6).numpy().astype(np.float32) * 0.2
                joints = np.concatenate([commands[:1], commands[:-1]]) + off
                pd.DataFrame({"action": list(commands), "observation.state": list(joints)}).to_parquet(Path(tmp) / f"{name}.parquet")
            episodes = pd.DataFrame({"key": ["u/a", "u/b"], "parquet": ["a.parquet", "b.parquet"], "rows": [48, 48]})
            commands, seen = shown.windows(Path(tmp), episodes, 5, 1)
        self.assertEqual((tuple(commands.shape), tuple(seen.shape)), ((5, 16, 6), (5, 17, 6)))
        at = torch.cat([commands[:, :1] * 0, commands], 1)  # recorded one frame after the command
        torch.testing.assert_close(seen[:, 2:], shown.LAG * at[:, 1:-1] + (1 - shown.LAG) * at[:, 2:])


if __name__ == "__main__":
    unittest.main()
