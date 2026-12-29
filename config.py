from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    root: Path = Path(__file__).resolve().parent
    assets: Path = root / "assets"
    vocab: Path = assets / "vocab.json"
    merges: Path = assets / "merges.txt"
    data: Path = root / "data"
    images: Path = data / "images"
    captions: Path = data / "captions.json"
    checkpoints: Path = root / "checkpoints"
    taesd_ckpt: Path = checkpoints / "taesd.pt"
    clip_ckpt: Path = checkpoints / "clip_text.pt"
    unet_ckpt: Path = checkpoints / "unet.pt"
    comfy_export: Path = checkpoints / "comfy_export"


@dataclass(frozen=True)
class ModelConfig:
    image_size: int = 256
    latent_channels: int = 4
    sd15_scale_factor: float = 0.18215
    vocab_size: int = 49408
    max_text_len: int = 77
    bos_token_id: int = 49406
    eos_token_id: int = 49407
    clip_embed_dim: int = 768
    clip_layers: int = 12
    clip_heads: int = 12
    clip_mlp_dim: int = 3072
    unet_model_channels: int = 320
    unet_channel_mult: tuple[int, ...] = (1, 2)
    unet_attn_levels: tuple[bool, ...] = (True, True)
    unet_num_res_blocks: int = 1
    unet_num_heads: int = 8
    timesteps: int = 1000
    beta_start: float = 0.00085
    beta_end: float = 0.012


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    num_workers: int = 4
    taesd_batch_size: int = 32
    taesd_epochs: int = 30
    taesd_lr: float = 2e-4
    clip_batch_size: int = 128
    clip_epochs: int = 25
    clip_lr: float = 5e-5
    unet_batch_size: int = 32
    unet_epochs: int = 150
    unet_lr: float = 5e-5
    cfg_drop_prob: float = 0.15


PATHS = Paths()
MODEL = ModelConfig()
TRAIN = TrainConfig()
