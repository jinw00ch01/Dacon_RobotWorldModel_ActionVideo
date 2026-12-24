"""Cosmos3 from a local Hugging Face snapshot: tensors, prompt tokens, cached text keys/values, the Wan2.2 VAE."""
from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import torch

from wmgen.c3 import tower as tw

REPO = "nvidia/Cosmos3-Nano"  # licence OpenMDW 1.1
REVISION = "2cb71cf6eccc2a8146b1fe1de958835cdb6266d1"
NEEDED = ["transformer/*", "vae/*", "text_tokenizer/*", "model_index.json"]  # about 32GB; no sound or vision encoder
FRAMES = 17
CAPTION = "A small six-joint robot arm on a table moves its joints and gripper to handle the objects in front of it."
BRIDGE_DOMAIN = "bridge_orig_lerobot"  # a small arm filmed from outside, the closest of the released embodiments


def find_snapshot(path: Path | None = None) -> Path:
    """The given folder, or the pinned release in the Hugging Face cache (this never downloads)."""
    if path is not None:
        return Path(path)
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return Path(snapshot_download(REPO, revision=REVISION, allow_patterns=NEEDED, local_files_only=True))
    except LocalEntryNotFoundError:
        raise SystemExit(f"weights not found, get them with: python -m wmgen.fetch {REPO} --revision {REVISION} "
                         f"--include {' '.join(NEEDED)}") from None


DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64}


class Reader:
    """read(name) -> tensor of the transformer checkpoint in read-only mapped memory; clone it before changing it.

    The safetensors library maps files copy-on-write, and Windows then counts all 30GB as memory in use ("commit"), which
    leaves nothing for other programs. A read-only map counts nothing.
    """

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        index = self.folder / "diffusion_pytorch_model.safetensors.index.json"
        self.files = json.loads(index.read_text(encoding="utf-8"))["weight_map"] if index.exists() else None
        self.maps: dict[str, tuple[np.memmap, dict, int]] = {}

    def __call__(self, name: str) -> torch.Tensor:
        file = self.files[name] if self.files else "diffusion_pytorch_model.safetensors"
        if file not in self.maps:
            with (self.folder / file).open("rb") as f:  # header length, JSON header, data
                n = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(n))
            self.maps[file] = np.memmap(self.folder / file, np.uint8, mode="r"), header, 8 + n
        data, header, start = self.maps[file]
        entry = header[name]
        dtype, shape = DTYPES[entry["dtype"]], entry["shape"]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given buffer is not writable")
            return torch.frombuffer(data, dtype=dtype, count=int(np.prod(shape)), offset=start + entry["data_offsets"][0]).view(shape)


def prompt_ids(snapshot: Path, height: int, width: int, caption: str = CAPTION, fps: float = tw.FPS) -> list[int]:
    """Token ids of the structured action caption, as Cosmos3OmniPipeline.tokenize_prompt builds them."""
    from diffusers import Cosmos3OmniPipeline
    from transformers import AutoTokenizer

    text = Cosmos3OmniPipeline._build_action_json_prompt(caption, view_point="third_person_view", num_frames=FRAMES,
                                                         fps=fps, height=height, width=width)
    tok = AutoTokenizer.from_pretrained(str(Path(snapshot) / "text_tokenizer"))
    ids = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
                                  add_vision_id=False, return_dict=True)["input_ids"]
    return list(ids) + [tok.eos_token_id, tok.convert_tokens_to_ids("<|vision_start|>")]


def text_cache(snapshot: Path, cfg: tw.C3Config, read: Reader, height: int, width: int, device,
               cache_dir: Path | None = None) -> tuple[dict[str, torch.Tensor], int]:
    ids = prompt_ids(snapshot, height, width)
    path = None
    if cache_dir is not None:
        tag = hashlib.sha256(json.dumps([ids, cfg.hidden, cfg.layers]).encode()).hexdigest()[:12]
        path = Path(cache_dir) / f"text_{height}x{width}_{tag}.pt"
        if path.exists():
            return torch.load(path, map_location="cpu", weights_only=True), len(ids)
    text = tw.build_text_cache(cfg, read, ids, device, torch.bfloat16)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(text, path)
    return text, len(ids)


def action_bias(read: Reader, domain: str = BRIDGE_DOMAIN) -> torch.Tensor:
    """What the released model adds to an all-zero action of this embodiment; our projection starts there."""
    from diffusers.pipelines.cosmos.pipeline_cosmos3_omni import _EMBODIMENT_TO_DOMAIN_ID

    return read("action_proj_in.bias.weight")[_EMBODIMENT_TO_DOMAIN_ID[domain]].float()


def pick_store(device) -> str:
    device = torch.device(device)
    big = device.type != "cuda" or torch.cuda.get_device_properties(device).total_memory > 20 * 2**30
    return "resident" if big else "stream"


def load_model(snapshot: Path, height: int, width: int, device, store: str = "resident", lora: tw.LoraSet | None = None,
               features: int = 18, train_small: bool = False, slots: int = 3, cache_dir: Path | None = None,
               joint: bool = False) -> tw.GenModel:
    """store: resident (all layer weights on the device), stream (from RAM), or auto by the size of the GPU."""
    snapshot = Path(snapshot)
    cfg = tw.C3Config.from_json(snapshot / "transformer" / "config.json")
    read = Reader(snapshot / "transformer")
    text, n_text = text_cache(snapshot, cfg, read, height, width, device, cache_dir)
    if store == "auto":
        store = pick_store(device)
    if store == "resident":
        flats = []
        for i in range(cfg.layers):
            flat = torch.empty(cfg.layer_numel(), dtype=torch.bfloat16, device=device)
            at = 0
            for suffix, _ in cfg.matrices().values():
                m = read(f"layers.{i}.{suffix}")
                flat[at : at + m.numel()].copy_(m.reshape(-1))
                at += m.numel()
            flats.append(flat)
        weights = tw.ResidentStore(cfg, flats, device)
    else:
        flats = [[read(f"layers.{i}.{suffix}") for suffix, _ in cfg.matrices().values()] for i in range(cfg.layers)]
        weights = tw.StreamStore(cfg, flats, device, slots=slots)
    small = {n: read(n).clone() for n in tw.small_names(cfg)}  # these are trained, the mapped file is read-only
    init = {"weight": torch.zeros(cfg.hidden, features), "bias": action_bias(read)}
    return tw.GenModel(cfg, weights, small, text, n_text, features, lora, train_small=train_small, action_init=init,
                       joint=joint).to(device)


class Vae:
    """Wan2.2 VAE with Cosmos3's latent normalisation."""

    def __init__(self, snapshot: Path, device, dtype=torch.bfloat16, parts: str = "both"):
        from diffusers import AutoencoderKLWan

        self.vae = AutoencoderKLWan.from_pretrained(str(Path(snapshot)), subfolder="vae", torch_dtype=dtype).eval()
        self.vae.requires_grad_(False)
        if parts == "encode":
            self.vae.decoder = None
        self.vae.to(device)
        self.device, self.dtype = device, dtype
        self.mean = torch.tensor(self.vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(self.vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)

    @torch.no_grad()
    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """uint8 (B, T, H, W, 3) -> normalised latents (B, 48, T', H/16, W/16) float32, one clip at a time (memory)."""
        out = []
        for clip in frames.split(1):
            x = clip.to(self.device, non_blocking=True).permute(0, 4, 1, 2, 3).float() / 127.5 - 1
            out.append(self.vae.encode(x.to(self.dtype)).latent_dist.mode().float())
        return (torch.cat(out) - self.mean) / self.std

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """-> (B, 3, T, H, W) in [-1, 1], float32, one clip at a time."""
        z = (latents.to(self.device) * self.std + self.mean).to(self.dtype)
        return torch.cat([self.vae.decode(c, return_dict=False)[0].float().clamp(-1, 1) for c in z.split(1)])


def sample_sigma(n: int, device, shift: float = 5.0, grid_prob: float = 0.0, grid: torch.Tensor | None = None,
                 generator: torch.Generator | None = None) -> torch.Tensor:
    """Noise levels: logit-normal pushed by the flow shift, or (grid_prob) one of the sampler's own levels."""
    u = torch.sigmoid(torch.randn(n, device=device, generator=generator))
    sigma = shift * u / (1 + (shift - 1) * u)
    if grid_prob > 0 and grid is not None:
        on = torch.rand(n, device=device, generator=generator) < grid_prob
        pick = grid.to(device)[torch.randint(len(grid), (n,), device=device, generator=generator)]
        sigma = torch.where(on, pick, sigma)
    return sigma.clamp(0.005, 1.0)


def make_scheduler(steps: int, shift: float):
    """The UniPC flow sampler of Cosmos3OmniPipeline's action example (no Karras levels)."""
    from diffusers import UniPCMultistepScheduler

    s = UniPCMultistepScheduler(num_train_timesteps=1000, use_flow_sigmas=True, use_karras_sigmas=False, flow_shift=shift,
                                prediction_type="flow_prediction", solver_order=2, final_sigmas_type="zero")
    s.set_timesteps(steps)
    return s
