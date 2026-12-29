import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import PATHS


def cast_state_dict(state_dict: dict[str, torch.Tensor], dtype: torch.dtype = torch.float16):
    out = {}
    for k, v in state_dict.items():
        tensor = v.detach().cpu().contiguous()
        if tensor.is_floating_point():
            tensor = tensor.to(dtype)
        out[k] = tensor
    return out


def verify_comfy_keys(unet_sd: dict, clip_sd: dict, taesd_sd: dict):
    required_unet = ["input_blocks.0.0.weight", "middle_block.1.proj_in.weight", "out.2.weight"]
    required_clip = [
        "text_model.embeddings.token_embedding.weight",
        "text_model.encoder.layers.0.mlp.fc1.weight",
        "text_model.encoder.layers.11.mlp.fc1.weight",
        "text_model.final_layer_norm.weight",
    ]
    required_taesd = ["taesd_encoder.0.weight", "taesd_decoder.1.weight", "vae_scale", "vae_shift"]
    for key in required_unet:
        assert key in unet_sd, f"missing unet key: {key}"
    for key in required_clip:
        assert key in clip_sd, f"missing clip key: {key}"
    for key in required_taesd:
        assert key in taesd_sd, f"missing taesd key: {key}"


def export_split_models(unet_sd: dict, clip_sd: dict, taesd_sd: dict, output_dir: Path, prefix: str = "tiny_face"):
    verify_comfy_keys(unet_sd, clip_sd, taesd_sd)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "unet": output_dir / f"{prefix}_unet.safetensors",
        "clip": output_dir / f"{prefix}_clip.safetensors",
        "taesd": output_dir / f"{prefix}_taesd.safetensors",
    }
    save_file(cast_state_dict(unet_sd), str(paths["unet"]))
    save_file(cast_state_dict(clip_sd), str(paths["clip"]))
    save_file(cast_state_dict(taesd_sd), str(paths["taesd"]))
    return paths


def main():
    unet_sd = torch.load(PATHS.unet_ckpt, map_location="cpu", weights_only=True)
    clip_sd = torch.load(PATHS.clip_ckpt, map_location="cpu", weights_only=True)
    taesd_sd = torch.load(PATHS.taesd_ckpt, map_location="cpu", weights_only=True)
    written = export_split_models(unet_sd, clip_sd, taesd_sd, PATHS.comfy_export)
    for name, path in written.items():
        print(f"exported {name}: {path}")


if __name__ == "__main__":
    main()
