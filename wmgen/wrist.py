"""Training robots whose wrist roll is written from another zero point or in the other direction, and the table that says how.

configs/wrist_zero.json: actual roll = sign * recorded + zero, in degrees and in the counting of wmgen.c3.pose (at 0 the moving
finger is on the upper side of the gripper, + turns it to the robot's right). A robot that is not listed reads as it should,
or it could not be told. The table was measured in the training data alone (docs/STATUS.md 41):
- enlarged frames show on which side of the gripper its motor and the moving finger are, and wmgen.c3.pose says from the
  joints where they should be; a robot is listed if that only fits with another zero point or the other direction;
- robots of one user at the same desk hold the gripper the same way and write different numbers for it;
- a gripper that keeps its direction while the arm swings has to turn against pan, and some robots write it as turning along.

The videos of one more robot (FLIPPED) are mirror images: turned over they look like every other SO-100, and in the picture the
arm swings and the wrist turns the other way than its commands say. Its pan and wrist roll change their signs.

Training uses both (--fix-wrist of wmgen.c3.train): a wrong zero point turns the axes in which the motion is given, so the
video would show another direction than the numbers say. Nothing is known about the wrist of an unknown robot, so inference
does not use it, except that the range of the training robots (wmgen.offset_route) is that of the corrected readings.

python -m wmgen.wrist     writes configs/offset_envelope_wrist.json (needs open/data/train)
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
TABLE_PATH = REPO / "configs" / "wrist_zero.json"
PAN, ROLL = 0, 4  # shoulder pan and wrist roll among the six joints
FLIPPED = ("nbaron99/so100_pick_and_place4",)


@lru_cache(maxsize=1)
def load_table() -> dict[str, tuple[int, float]]:
    """user/dataset -> sign and zero of every listed robot."""
    rows = json.loads(TABLE_PATH.read_text(encoding="utf-8"))["robots"]
    table = {name: (int(row["sign"]), float(row["zero"])) for name, row in rows.items()}
    if any(sign not in (1, -1) for sign, _ in table.values()):
        raise ValueError(f"{TABLE_PATH}: a sign is not 1 or -1")
    return table


def straightened(commands, sign: int, zero: float) -> np.ndarray:
    """(..., 6) readings of one robot -> with its actual wrist roll."""
    out = np.array(commands)
    out[..., ROLL] = sign * out[..., ROLL] + zero
    return out


def in_a_mirror(commands) -> np.ndarray:
    """(..., 6) commands of an arm -> of the arm that its mirror image shows."""
    out = np.array(commands)
    out[..., [PAN, ROLL]] *= -1
    return out


def main() -> None:
    import argparse

    from wmgen.mirrored import build_envelope

    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    print(json.dumps(build_envelope(wrist=True), indent=1))


if __name__ == "__main__":
    main()
