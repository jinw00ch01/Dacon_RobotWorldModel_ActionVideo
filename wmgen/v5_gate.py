"""Gate for the v5 candidates (5.4x clips, latent-IDM loss, shift-5 noise levels) and for larger models, fixed before their
GPU runs (docs/STATUS.md 23, 25, 26).

The clean holdout ranked longer-trained weights wrongly twice (submissions 4 and 7), so here it only screens for breakage;
the board judges the gain. G1 and G2 compare v5 with submission 5's model and pipeline on the same windows.

Anchor choice, first: v5's clean-holdout videos are scored with the t20 background anchor and without it. The pipeline
drops the anchor only if the raw videos score lower by more than ANCHOR_MARGIN under both IDMs (the anchor made a
near-perfect VAE reconstruction worse, docs/STATUS.md 18, so a better generator may not need it); otherwise t20 stays.
G1, clean holdout_v1 (192 windows, true targets), v5 - 16k (16k = submission 5's videos: KEEP with the 5 routed windows
    replaced by AUTO): mean dT(idm_v2) <= G1_MAX_DT, mean dT(idm_v1) <= G1_MAX_DT, mean d(visual) <= G1_MAX_VISUAL, at most
    G1_MAX_BLOWUPS windows with dDINO > DINO_BLOWUP. --net-blowups, for another backbone: windows with dDINO < -DINO_BLOWUP
    are subtracted from that count, because two equally good models that draw unrelated samples differ by that much in
    many windows, in both directions (docs/VERIFY_C3_GATE.md).
G2, diagnostic D1's offset set (holdout_v1_sub64_d1: every joint read through another training robot's zero; true
    targets), v5 - 16k keep, with the chosen anchor setting: mean dT(idm_v2) <= G2_MAX_DT.
G3, the relative route: clean holdout_v1_sub64 with every joint read relatively, v5 - 16k the same way, with the chosen
    anchor setting: mean dT(idm_v2) <= G3_MAX_DT. A quarter of the eval clips take this route for a joint, 5 of the 192
    clean windows do, so G1 cannot see it break. The limit is loose: it looks for breakage only.
PASS = G1, G2 and G3. Also reported: per-uploader dT, the components, the window and uploader-cluster CIs.

--true-angles, for a model that also gets the gripper's path, which only follows from true joint angles (docs/STATUS.md 31):
the offset set and the relative route take the zero points away, so both are generated and reported but not judged. G2 is
instead holdout_v1_sub64_newer, the 64 windows with their commands written the way newer LeRobot versions count, which
the pipeline has to recognize and rewrite: mean dT(idm_v2) <= G2_MAX_DT against the model's own videos of the same windows.
PASS = G1 and this G2, with the two other sets complete.
--judged-only beside it: these two sets were not made, because nothing depends on them, and PASS = G1 and this G2.

python -m wmgen.v5_gate --dir C:/Dacon/WM_Shared/v5_gates
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from wmgen.c2_gate import BOOTSTRAP, bootstrap_ci, cluster_ci, per_window
from wmgen.v4_gate import SH, baseline_full, diff

G1_MAX_DT = 0.005
G1_MAX_VISUAL = 0.005
G1_MAX_BLOWUPS = 4
G2_MAX_DT = 0.005
G3_MAX_DT = 0.02
ANCHOR_MARGIN = 0.003
DINO_BLOWUP = 0.15
IDMS = ("idm_v2", "idm_v1")
NOT_JUDGED = ("shift", "rel")  # by --true-angles
D1 = SH / "d1_shift"


def summary(d) -> dict:
    t = d["T"].to_numpy()
    return {"n": len(d), "dT": float(t.mean()), "ci95": bootstrap_ci(t), "cluster_ci95": cluster_ci(t, d["user"].to_numpy()),
            "d_dino": float(d["dino"].mean()), "d_r3d": float(d["r3d"].mean()), "d_action": float(d["action"].mean()),
            "d_visual": float(d["visual"].mean()), "dino_blowups": int((d["dino"] > DINO_BLOWUP).sum()),
            "dino_rescues": int((d["dino"] < -DINO_BLOWUP).sum()),
            "by_user_dT": d.groupby("user")["T"].mean().round(4).to_dict()}


def anchor_choice(d: Path) -> dict:
    t = {(a, idm): float(per_window(d / f"full_v5{a}_{idm}.csv")["T"].mean()) for a in ("", "raw") for idm in IDMS}
    raw_better = all(t[("raw", idm)] - t[("", idm)] < -ANCHOR_MARGIN for idm in IDMS)
    return {"anchor": "none" if raw_better else "t20", "suffix": "raw" if raw_better else "",
            "T": {f"{'raw' if a else 't20'}_{idm}": v for (a, idm), v in t.items()}}


def side_set(d: Path, name: str, reference: Path, max_dt: float) -> dict:
    """G2 and G3: 64 windows against the reference scores, by default the 16k model's on the same inputs."""
    if not all((d / f"{name}_{idm}.csv").exists() for idm in IDMS):
        return {"pass": False, "note": "not run"}
    g = {idm: summary(diff(per_window(d / f"{name}_{idm}.csv"), per_window(reference.with_name(f"{reference.name}_{idm}.csv")))) for idm in IDMS}
    return {**g, "pass": bool(g["idm_v2"]["n"] == 64 and g["idm_v2"]["dT"] <= max_dt)}


def gate(d: Path, net_blowups: bool = False, true_angles: bool = False, judged_only: bool = False) -> dict:
    choice = anchor_choice(d)
    sfx = choice["suffix"]
    g1 = {idm: summary(diff(per_window(d / f"full_v5{sfx}_{idm}.csv"), baseline_full(idm))) for idm in IDMS}
    ruined = g1["idm_v2"]["dino_blowups"] - (g1["idm_v2"]["dino_rescues"] if net_blowups else 0)
    G1 = {**g1, "ruined_windows": ruined,
          "pass": bool(g1["idm_v2"]["n"] == 192 and g1["idm_v2"]["dT"] <= G1_MAX_DT and g1["idm_v1"]["dT"] <= G1_MAX_DT
                       and g1["idm_v2"]["d_visual"] <= G1_MAX_VISUAL and ruined <= G1_MAX_BLOWUPS)}
    shift = side_set(d, f"shift_v5{sfx}", D1 / "shift_16k", G2_MAX_DT)
    rel = side_set(d, f"rel_v5{sfx}", D1 / "rel_16k", G3_MAX_DT)
    if true_angles:
        G2 = side_set(d, f"newer_v5{sfx}", d / f"full_v5{sfx}", G2_MAX_DT)
        complete = judged_only or all(s.get("idm_v2", {}).get("n") == 64 for s in (shift, rel))
        sets = {"G2": G2, "not_judged": {"offset_set": shift, "relative_route": rel}, "PASS": G1["pass"] and G2["pass"] and complete}
    else:
        sets = {"G2": shift, "G3": rel, "PASS": G1["pass"] and shift["pass"] and rel["pass"]}
    thresholds = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))}
    return {"anchor_choice": choice, "G1": G1, **sets,
            "thresholds": {**thresholds, "net_blowups": net_blowups, "true_angles": true_angles, **({"judged_only": True} if judged_only else {})},
            "bootstrap": BOOTSTRAP, "board_tie_band_216": 2 * 0.13 * np.sqrt(216) / 216}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--net-blowups", action="store_true", help="G1 counts much worse minus much better windows (another backbone)")
    ap.add_argument("--true-angles", action="store_true", help="the model needs true joint angles: other G2, no G3")
    ap.add_argument("--judged-only", action="store_true", help="with --true-angles: the sets that it does not judge were not made")
    args = ap.parse_args()
    if args.judged_only and not args.true_angles:
        raise SystemExit("--judged-only belongs to --true-angles: without that rule every set is judged")
    verdict = gate(args.dir, args.net_blowups, args.true_angles, args.judged_only)
    (args.dir / "verdict.json").write_text(json.dumps(verdict, indent=1))
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
