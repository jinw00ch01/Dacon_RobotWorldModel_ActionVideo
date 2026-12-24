"""How to judge two candidates from one training run on the board: false wins, and which rule keeps the better model.

C of a submission is noisy: SIGMA per clip and pair of submissions, all 216 clips changed. Both candidates are compared
with the same baseline, so their errors share its noise (correlation 0.5; 0 and 0.8 bracket it). True effects are assumed,
not measured. Used for docs/STATUS.md 25 and docs/VERIFY_D1_V5.md.

  python tools/verify/diagnostics/two_looks.py
"""
import numpy as np

SIGMA, CLIPS, BASE = 0.13, 216, 0.2178  # as in tools/targets.py; BASE = C of submission 5
WIN, WIN_EXTRA, LOSS, BAND = 0.2001, 0.1976, 0.2355, 0.0177  # registered in STATUS 25; the extra look has the stricter one
N = 1_000_000
rng = np.random.default_rng(0)


def board(first, second, rho=0.5):
    """C of both candidates for their true differences from the baseline."""
    z = rng.standard_normal((2, N))
    se = SIGMA / np.sqrt(CLIPS)
    return BASE + first + se * z[0], BASE + second + se * (rho * z[0] + np.sqrt(1 - rho**2) * z[1])


def must_beat_first(c1, c2):
    """-> (first is the new baseline, second is): once the first has won, the second has to beat it by the tie band."""
    won = c1 <= WIN_EXTRA
    second = np.where(won, c2 <= c1 - BAND, c2 <= WIN)
    return won & ~second, second


def lower_of_winners(c1, c2):
    """-> the same, both compared with the baseline; the lower C if both win."""
    w1, w2 = c1 <= WIN_EXTRA, c2 <= WIN
    second = w2 & (~w1 | (c2 < c1))
    return w1 & ~second, second


def main():
    print("candidates no better than the baseline: chance of any win")
    for rho in (0.0, 0.5, 0.8):
        c1, c2 = board(0, 0, rho)
        print(f"  correlation {rho}: one look {(c2 <= WIN).mean():.3f}, two at {WIN} {((c1 <= WIN) | (c2 <= WIN)).mean():.3f}, "
              f"two at {WIN_EXTRA} and {WIN} {((c1 <= WIN_EXTRA) | (c2 <= WIN)).mean():.3f}")
    print("first candidate truly 0.03 better than the baseline: chance that the second becomes the baseline, mean true C of the baseline")
    for extra in (-0.02, -0.01, -0.005, 0.005, 0.01):
        c, row = board(-0.03, -0.03 + extra), []
        for rule in (must_beat_first, lower_of_winners):
            first, second = rule(*c)
            true_c = np.where(second, BASE - 0.03 + extra, np.where(first, BASE - 0.03, BASE)).mean()
            row.append(f"{rule.__name__} {second.mean():.2f}, {true_c:.4f}")
        print(f"  second {extra:+.3f}:  " + "   ".join(row))
    print("chance that the second wins after the first has lost, for three beliefs about the true gains")
    for gain, more in ((-0.03, -0.01), (-0.02, -0.005), (-0.01, 0.0)):
        d1 = rng.normal(gain, 0.02, N)
        c1, c2 = board(d1, d1 + rng.normal(more, 0.01, N))
        print(f"  first {gain:+.2f}±0.02, second {more:+.3f}±0.01 more: {(c2 <= WIN)[c1 >= LOSS].mean():.3f}")


if __name__ == "__main__":
    main()
