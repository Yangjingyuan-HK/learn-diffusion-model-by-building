import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


def load_image_tensor(path: Path, image_size: int):
    with Image.open(path) as img:
        img = img.convert("RGB")
        if img.size != (image_size, image_size):
            img = img.resize((image_size, image_size), Image.Resampling.LANCZOS)
        raw = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
        return raw.view(image_size, image_size, 3).permute(2, 0, 1).float() / 255.0


class FaceCaptionDataset(Dataset):
    def __init__(self, images_dir: Path, captions_path: Path, tokenizer, image_size: int = 256):
        self.images_dir = images_dir
        with open(captions_path, "r", encoding="utf-8") as f:
            self.items = sorted(json.load(f).items(), key=lambda x: x[0])
        self.tokenizer = tokenizer
        self.image_size = image_size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        filename, caption = self.items[idx]
        image = load_image_tensor(self.images_dir / filename, self.image_size)
        tokens = torch.tensor(self.tokenizer.encode(caption), dtype=torch.long)
        return image, tokens
