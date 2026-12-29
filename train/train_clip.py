import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import MODEL, PATHS, TRAIN
from models import CLIPBPETokenizer, CLIPContrastive, CLIPTextModel, VisionEncoder
from train.dataset import FaceCaptionDataset


def build_clip(device):
    text_model = CLIPTextModel(
        vocab_size=MODEL.vocab_size,
        max_len=MODEL.max_text_len,
        embed_dim=MODEL.clip_embed_dim,
        num_layers=MODEL.clip_layers,
        heads=MODEL.clip_heads,
        mlp_dim=MODEL.clip_mlp_dim,
        eos_token_id=MODEL.eos_token_id,
    )
    vision_model = VisionEncoder(embed_dim=MODEL.clip_embed_dim)
    return CLIPContrastive(text_model, vision_model).to(device)


def train_clip():
    torch.manual_seed(TRAIN.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = CLIPBPETokenizer(PATHS.vocab, PATHS.merges, max_len=MODEL.max_text_len)
    dataset = FaceCaptionDataset(PATHS.images, PATHS.captions, tokenizer, image_size=MODEL.image_size)
    loader = DataLoader(dataset, batch_size=TRAIN.clip_batch_size, shuffle=True, num_workers=TRAIN.num_workers, drop_last=True)

    model = build_clip(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=TRAIN.clip_lr)
    use_amp = device.type == "cuda"

    for epoch in range(1, TRAIN.clip_epochs + 1):
        model.train()
        total_loss = 0.0
        for images, tokens in loader:
            images = images.to(device) * 2.0 - 1.0
            tokens = tokens.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = model(images, tokens)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"epoch={epoch}/{TRAIN.clip_epochs} loss={total_loss / len(loader):.4f}")

    PATHS.checkpoints.mkdir(parents=True, exist_ok=True)
    torch.save(model.text_model.state_dict(), PATHS.clip_ckpt)


if __name__ == "__main__":
    train_clip()
