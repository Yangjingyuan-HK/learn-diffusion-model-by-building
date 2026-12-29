import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import MODEL, PATHS, TRAIN
from models import CLIPBPETokenizer, TAESD
from train.dataset import FaceCaptionDataset


def compute_loss(pred, target, z):
    rec_loss = F.l1_loss(pred, target)
    reg_loss = z.mean().pow(2) + (z.std(unbiased=False) - 1.0).pow(2)
    return rec_loss + 0.01 * reg_loss


@torch.no_grad()
def calibrate_latent_stats(model, loader, device, max_batches: int = 16):
    model.eval()
    zs = []
    for step, (images, _) in enumerate(loader):
        if step >= max_batches:
            break
        zs.append(model.encode_raw(images.to(device)).cpu())
    all_z = torch.cat(zs, dim=0)
    mean = float(all_z.mean().item())
    std = float(all_z.std(unbiased=False).item())
    model.set_latent_stats(mean, std, sd15_scale=MODEL.sd15_scale_factor)
    print(f"calibrated mean={mean:.4f} std={std:.4f}")


def train_taesd():
    torch.manual_seed(TRAIN.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = CLIPBPETokenizer(PATHS.vocab, PATHS.merges, max_len=MODEL.max_text_len)
    dataset = FaceCaptionDataset(PATHS.images, PATHS.captions, tokenizer, image_size=MODEL.image_size)
    loader = DataLoader(dataset, batch_size=TRAIN.taesd_batch_size, shuffle=True, num_workers=TRAIN.num_workers, drop_last=True)

    model = TAESD(latent_channels=MODEL.latent_channels, vae_scale=MODEL.sd15_scale_factor).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=TRAIN.taesd_lr)
    use_amp = device.type == "cuda"

    for epoch in range(1, TRAIN.taesd_epochs + 1):
        model.train()
        total_loss = 0.0
        for images, _ in loader:
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                pred, z = model(images)
                loss = compute_loss(pred, images, z)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"epoch={epoch}/{TRAIN.taesd_epochs} loss={total_loss / len(loader):.5f}")

    calibrate_latent_stats(model, loader, device)
    PATHS.checkpoints.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), PATHS.taesd_ckpt)


if __name__ == "__main__":
    train_taesd()
