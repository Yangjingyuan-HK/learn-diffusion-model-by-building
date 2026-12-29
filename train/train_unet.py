import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import MODEL, PATHS, TRAIN
from models import CLIPBPETokenizer, CLIPTextModel, DiffusionSchedule, MinimalSD15UNet, TAESD
from train.dataset import FaceCaptionDataset


def load_frozen_taesd(device):
    taesd = TAESD(latent_channels=MODEL.latent_channels).to(device)
    taesd.load_state_dict(torch.load(PATHS.taesd_ckpt, map_location=device, weights_only=True))
    taesd.eval()
    for p in taesd.parameters():
        p.requires_grad_(False)
    return taesd


def load_frozen_clip(device):
    clip = CLIPTextModel(
        vocab_size=MODEL.vocab_size,
        max_len=MODEL.max_text_len,
        embed_dim=MODEL.clip_embed_dim,
        num_layers=MODEL.clip_layers,
        heads=MODEL.clip_heads,
        mlp_dim=MODEL.clip_mlp_dim,
        eos_token_id=MODEL.eos_token_id,
    ).to(device)
    clip.load_state_dict(torch.load(PATHS.clip_ckpt, map_location=device, weights_only=True))
    clip.eval()
    for p in clip.parameters():
        p.requires_grad_(False)
    return clip


def build_unet(device):
    return MinimalSD15UNet(
        in_channels=MODEL.latent_channels,
        out_channels=MODEL.latent_channels,
        model_channels=MODEL.unet_model_channels,
        channel_mult=MODEL.unet_channel_mult,
        attn_levels=MODEL.unet_attn_levels,
        num_res_blocks=MODEL.unet_num_res_blocks,
        num_heads=MODEL.unet_num_heads,
        context_dim=MODEL.clip_embed_dim,
    ).to(device)


def train_unet():
    torch.manual_seed(TRAIN.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = CLIPBPETokenizer(PATHS.vocab, PATHS.merges, max_len=MODEL.max_text_len)
    dataset = FaceCaptionDataset(PATHS.images, PATHS.captions, tokenizer, image_size=MODEL.image_size)
    loader = DataLoader(dataset, batch_size=TRAIN.unet_batch_size, shuffle=True, num_workers=TRAIN.num_workers, drop_last=True)

    taesd = load_frozen_taesd(device)
    clip = load_frozen_clip(device)
    unet = build_unet(device)
    schedule = DiffusionSchedule(MODEL.timesteps, MODEL.beta_start, MODEL.beta_end, device=device)
    empty_tokens = torch.tensor(tokenizer.encode(""), dtype=torch.long, device=device)
    optimizer = torch.optim.Adam(unet.parameters(), lr=TRAIN.unet_lr)
    use_amp = device.type == "cuda"

    for epoch in range(1, TRAIN.unet_epochs + 1):
        unet.train()
        total_loss = 0.0
        for images, tokens in loader:
            images = images.to(device) * 2.0 - 1.0
            tokens = tokens.to(device)
            drop_mask = torch.rand(tokens.shape[0], device=device) < TRAIN.cfg_drop_prob
            tokens = torch.where(drop_mask[:, None], empty_tokens[None, :], tokens)

            with torch.no_grad():
                latents = taesd.encode(images) * MODEL.sd15_scale_factor
                context, _ = clip(tokens)

            t = torch.randint(0, MODEL.timesteps, (latents.shape[0],), device=device)
            x_noisy, noise = schedule.q_sample(latents, t)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                pred = unet(x_noisy, t, context)
                loss = F.mse_loss(pred, noise)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"epoch={epoch}/{TRAIN.unet_epochs} loss={total_loss / len(loader):.5f}")

    PATHS.checkpoints.mkdir(parents=True, exist_ok=True)
    torch.save(unet.state_dict(), PATHS.unet_ckpt)


if __name__ == "__main__":
    train_unet()
