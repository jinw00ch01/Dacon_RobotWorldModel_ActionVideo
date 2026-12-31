"""Cosmos3 from a local Hugging Face snapshot: tensors, prompt tokens, cached text keys/values, the Wan2.2 VAE."""
from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import torch

from wmgen.c3 import tower as tw
from wmgen.c3.pose import ActionInput

REPO = "nvidia/Cosmos3-Nano"  # licence OpenMDW 1.1
REVISION = "2cb71cf6eccc2a8146b1fe1de958835cdb6266d1"
NEEDED = ["transformer/*", "vae/*", "text_tokenizer/*", "model_index.json"]  # about 32GB; no sound or vision encoder
FRAMES = 17
VIEW = "third_person_view"  # the camera sentence of the prompt
WHOLE = 24 * 30  # latent places (384x480) up to which the VAE decodes a picture in one piece
CAPTION = "A small six-joint robot arm on a table moves its joints and gripper to handle the objects in front of it."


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


def prompt_ids(snapshot: Path, height: int, width: int, caption: str = CAPTION, fps: float = tw.FPS,
               view: str = VIEW) -> list[int]:
    """Token ids of the structured action caption, as Cosmos3OmniPipeline.tokenize_prompt builds them."""
    from diffusers import Cosmos3OmniPipeline
    from transformers import AutoTokenizer

    text = Cosmos3OmniPipeline._build_action_json_prompt(caption, view_point=view, num_frames=FRAMES,
                                                         fps=fps, height=height, width=width)
    tok = AutoTokenizer.from_pretrained(str(Path(snapshot) / "text_tokenizer"))
    ids = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
                                  add_vision_id=False, return_dict=True)["input_ids"]
    return list(ids) + [tok.eos_token_id, tok.convert_tokens_to_ids("<|vision_start|>")]


def text_cache(snapshot: Path, cfg: tw.C3Config, read: Reader, height: int, width: int, device,
               cache_dir: Path | None = None, view: str = VIEW) -> tuple[dict[str, torch.Tensor], int]:
    ids = prompt_ids(snapshot, height, width, view=view)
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


def pick_store(device) -> str:
    device = torch.device(device)
    big = device.type != "cuda" or torch.cuda.get_device_properties(device).total_memory > 20 * 2**30
    return "resident" if big else "stream"


def load_model(snapshot: Path, height: int, width: int, device, store: str = "resident", lora: tw.LoraSet | None = None,
               action_input: ActionInput = ActionInput(), train_small: bool = False, slots: int = 3, cache_dir: Path | None = None,
               joint: bool = False, view: str = VIEW, rough_numbers: int = 0) -> tw.GenModel:
    """store: resident (all layer weights on the device), stream (from RAM), or auto by the size of the GPU."""
    snapshot = Path(snapshot)
    cfg = tw.C3Config.from_json(snapshot / "transformer" / "config.json")
    read = Reader(snapshot / "transformer")
    text, n_text = text_cache(snapshot, cfg, read, height, width, device, cache_dir, view)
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
    return tw.GenModel(cfg, weights, small, text, n_text, action_input.width, lora, train_small=train_small,
                       action_init=action_input.start(read), joint=joint, rough_numbers=rough_numbers).to(device)


class Vae:
    """Wan2.2 VAE with Cosmos3's latent normalisation."""

    def __init__(self, snapshot: Path, device, dtype=torch.bfloat16, parts: str = "both"):
        from diffusers import AutoencoderKLWan

        self.vae = AutoencoderKLWan.from_pretrained(str(Path(snapshot)), subfolder="vae", torch_dtype=dtype).eval()
        self.vae.requires_grad_(False)
        if parts == "encode":
            self.vae.decoder = None
            for m in self.vae.modules():  # a tenth faster on the GPU, and as close to float32 latents as the usual layout
                if isinstance(m, torch.nn.Conv3d):
                    m.to(memory_format=torch.channels_last_3d)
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
        """-> (B, 3, T, H, W) in [-1, 1], float32, one clip at a time. Pictures above WHOLE latent places are decoded in tiles,
        because a clip of 480x640 takes 3.4 GiB beside the video model and 8 GB are not enough for both."""
        z = (latents.to(self.device) * self.std + self.mean).to(self.dtype)
        if z.shape[-2] * z.shape[-1] <= WHOLE:
            return torch.cat([self.vae.decode(c, return_dict=False)[0].float().clamp(-1, 1) for c in z.split(1)])
        if self.device.type == "cuda":
            torch.cuda.empty_cache()  # the pieces that the video model has left are too small for this
        return torch.cat([in_tiles(self.vae, c).float().clamp(-1, 1) for c in z.split(1)])


def cached(conv, x: torch.Tensor, seen: list, at: list[int]) -> torch.Tensor:
    """One causal convolution of the decoder with what it remembers of the frames before, as in diffusers' WanDecoder3d.forward."""
    k = at[0]
    last = x[:, :, -2:].clone()
    if last.shape[2] < 2 and seen[k] is not None:
        last = torch.cat([seen[k][:, :, -1:], last], dim=2)
    x = conv(x, seen[k])
    seen[k] = last
    at[0] += 1
    return x


@torch.no_grad()
def in_tiles(vae, z: torch.Tensor, rows: int = 2, columns: int = 2) -> torch.Tensor:
    """The decoder's video of one clip of unnormalised latents, the same but for rounding, with less memory. Its last two blocks
    hold most of the memory and only look at near places (nothing in them averages over the picture), so they run tile by tile,
    each tile with a margin as wide as they look and with its own memory of the frames before."""
    dec = vae.decoder
    early, late = dec.up_blocks[:-2], dec.up_blocks[-2:]
    count = sum(isinstance(m, type(dec.conv_in)) for m in dec.modules())  # more than enough places to remember
    margin = 2 * len(late[0].resnets) + len(late[1].resnets) + 1  # two convolutions of 3 in each part, half as wide in the last
    x = vae.post_quant_conv(z)
    seen, tiles, frames = [None] * count, None, []
    for i in range(x.shape[2]):
        at = [0]
        h = cached(dec.conv_in, x[:, :, i : i + 1], seen, at)
        h = dec.mid_block(h, feat_cache=seen, feat_idx=at)
        for block in early:
            h = block(h, feat_cache=seen, feat_idx=at, first_chunk=i == 0)
        height, width = h.shape[-2:]
        if tiles is None:
            tops, lefts = ([size * k // parts for k in range(parts + 1)] for size, parts in ((height, rows), (width, columns)))
            tiles = [(a, b, c, d, [None] * count) for a, b in zip(tops, tops[1:]) for c, d in zip(lefts, lefts[1:])]
        whole = None
        for a, b, c, d, own in tiles:
            top, left, at = max(a - margin, 0), max(c - margin, 0), [0]
            y = h[..., top : b + margin, left : d + margin]
            for block in late:
                y = block(y, feat_cache=own, feat_idx=at, first_chunk=i == 0)
            y = cached(dec.conv_out, dec.nonlinearity(dec.norm_out(y)), own, at)
            if whole is None:
                whole = y.new_empty(*y.shape[:3], 2 * height, 2 * width)
            whole[..., 2 * a : 2 * b, 2 * c : 2 * d] = y[..., 2 * (a - top) : 2 * (b - top), 2 * (c - left) : 2 * (d - left)]
        frames.append(whole)
    x = torch.cat(frames, dim=2)
    p = vae.config.patch_size or 1
    b, c, t, h, w = x.shape
    return x.view(b, c // p**2, p, p, t, h, w).permute(0, 1, 4, 5, 3, 6, 2).reshape(b, c // p**2, t, h * p, w * p)


def sample_sigma(n: int, device, shift: float = 5.0, grid_prob: float = 0.0, grid: torch.Tensor | None = None,
                 generator: torch.Generator | None = None, below: float = 1.0) -> torch.Tensor:
    """Noise levels: logit-normal pushed by the flow shift, or (grid_prob) one of the sampler's own levels. below: the same two
    kinds, but only the levels up to this one."""
    if below < 1:
        end = torch.logit(torch.tensor(below / (shift - (shift - 1) * below), dtype=torch.float64))  # the shift turned round
        share = torch.special.ndtr(end).item()  # of the levels of the whole bell curve
        rand = torch.rand(n, device=device, dtype=torch.float64, generator=generator).clamp_min(1e-9)
        u = torch.sigmoid(torch.special.ndtri(rand * share)).float()
        grid = None if grid is None else grid[grid <= below]
    else:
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
