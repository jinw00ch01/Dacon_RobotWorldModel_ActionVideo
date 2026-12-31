"""Which of two arms in the picture do the commands move? Asked of the video model itself.

wmgen.arm.look sometimes lays its camera over the wrong one of two arms. The judge of wmgen.arm.match, which sees only how the arms are
bent, prefers the other one then, but it also does so where the first arm was right. The video model knows more, because it has learned
from numbers alone what the commanded arm does. There are two rough videos, and in each another arm moves as commanded. Both are covered
with the same noise, and the model says how much better it can explain each of them with the commands than without. What a rough
video has of its own, such as a badly drawn arm, counts with and without the commands and drops out. The weights are those of the likelihood
of a video under a model that predicts the velocity, (1 - s) / s at noise level s.

It is asked where the judge prefers the second arm. Where the evidence is clear, that arm moves alone, and if it is the second one, the
first one is held still (wmgen.c3.hold). In between both move.
"""
from __future__ import annotations

import torch

from wmgen.arm import rough

LEVELS = (0.95, 0.9)  # noise levels at which the model is asked: nothing of the motion is to be seen in the noise yet
SEEDS = 8
FIRST, SECOND = -200.0, -50.0  # evidence below the one speaks for the first arm, above the other for the second one


@torch.no_grad()
def evidence(model, encode, arms: list[dict[str, torch.Tensor]], feats: torch.Tensor, device, levels: tuple[float, ...] = LEVELS,
             seeds: int = SEEDS) -> list[float]:
    """How much better the commands explain the video in which the second arm moves than the one in which the first does, for each
    sample of the noise. arms: the scenes of the same clip with either arm (wmgen.c3.guide.scene). feats (T, F): what the model is
    told of the commands."""
    arms = [{k: v.to(device) for k, v in arm.items() if k != "more"} for arm in arms]
    videos = torch.cat([encode(rough.render(arm, arm["q"], arm["camera"])[0][None]) for arm in arms])
    videos[1, :, :1] = videos[0, :, :1]  # the given image
    x, still = videos[:, :, 1:].repeat(2, 1, 1, 1, 1), videos[:, :, :1].repeat(2, 1, 1, 1, 1)
    told = torch.stack([feats, feats, torch.zeros_like(feats), torch.zeros_like(feats)]).to(device)
    out = []
    for seed in range(seeds):
        noise, total = torch.randn(x.shape[1:], generator=torch.Generator().manual_seed(4242 + seed)).to(x), 0.0
        for s in levels:
            v = model.velocity(torch.cat([still, (1 - s) * x + s * noise], 2), torch.full((4,), s, device=device), told).float()
            with_first, with_second, first, second = (v - (noise - x)).pow(2).sum((1, 2, 3, 4)).tolist()
            total += (1 - s) / s * ((second - with_second) - (first - with_first))
        out.append(total)
    return out


def says(evidence: list[float]) -> str:
    """Which arm moves by the mean of the samples: "first", "second" or "both"."""
    mean = sum(evidence) / len(evidence)
    return "second" if mean > SECOND else "first" if mean < FIRST else "both"


def settled(scene: dict[str, torch.Tensor], found: dict, ask) -> dict[str, torch.Tensor]:
    """The scene of a clip in which the arm moves that the commands belong to. scene, found: of wmgen.c3.guide.Cameras.scene, where "more"
    holds the second arm if the judge prefers it; ask: the evidence for that one. What was asked is written into `found`."""
    if not scene.get("more"):
        return scene
    second = scene["more"][0]
    found["evidence"] = [round(x, 1) for x in ask([scene, second])]
    found["moves"] = says(found["evidence"])
    return {"first": {**scene, "more": []}, "second": {**second, "more": []}, "both": scene}[found["moves"]]
