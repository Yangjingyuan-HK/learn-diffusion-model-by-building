import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import MODEL, PATHS
from models import CLIPBPETokenizer, CLIPTextModel, DiffusionSchedule, MinimalSD15UNet, TAESD
from scripts.export_comfy import export_split_models


def count_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def run_smoke_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = CLIPBPETokenizer(PATHS.vocab, PATHS.merges, max_len=MODEL.max_text_len)
    taesd = TAESD(latent_channels=MODEL.latent_channels, vae_scale=MODEL.sd15_scale_factor).to(device).eval()
    clip = CLIPTextModel(
        vocab_size=MODEL.vocab_size,
        max_len=MODEL.max_text_len,
        embed_dim=MODEL.clip_embed_dim,
        num_layers=MODEL.clip_layers,
        heads=MODEL.clip_heads,
        mlp_dim=MODEL.clip_mlp_dim,
        eos_token_id=MODEL.eos_token_id,
    ).to(device).eval()
    unet = MinimalSD15UNet(
        in_channels=MODEL.latent_channels,
        out_channels=MODEL.latent_channels,
        model_channels=MODEL.unet_model_channels,
        channel_mult=MODEL.unet_channel_mult,
        attn_levels=MODEL.unet_attn_levels,
        num_res_blocks=MODEL.unet_num_res_blocks,
        num_heads=MODEL.unet_num_heads,
        context_dim=MODEL.clip_embed_dim,
    ).to(device).eval()

    print(f"params taesd={count_params(taesd):,} clip={count_params(clip):,} unet={count_params(unet):,}")

    image = torch.rand(1, 3, MODEL.image_size, MODEL.image_size, device=device) * 2.0 - 1.0
    latent = taesd.encode(image) * MODEL.sd15_scale_factor
    tokens = tokenizer.encode_batch(["a smiling woman with glasses"]).to(device)
    context, _ = clip(tokens)
    schedule = DiffusionSchedule(MODEL.timesteps, MODEL.beta_start, MODEL.beta_end, device=device)
    t = torch.tensor([500], device=device)
    x_noisy, _ = schedule.q_sample(latent, t)
    pred = unet(x_noisy, t, context)
    rec = taesd.decode(pred / MODEL.sd15_scale_factor)
    print(f"forward ok latent={tuple(latent.shape)} context={tuple(context.shape)} pred={tuple(pred.shape)} rec={tuple(rec.shape)}")

    written = export_split_models(unet.state_dict(), clip.state_dict(), taesd.state_dict(), PATHS.comfy_export, prefix="smoke_test")
    for name, path in written.items():
        print(f"exported {name}: {path}")


if __name__ == "__main__":
    run_smoke_test()
