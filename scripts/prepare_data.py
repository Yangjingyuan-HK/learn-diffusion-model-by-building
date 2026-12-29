import io
import json
import sys
from pathlib import Path

from datasets import load_dataset
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import MODEL, PATHS

REPO_ID = "Ryan-sjtu/celebahq-caption"
SPLIT = "train"


def decode_image(item):
    if isinstance(item, Image.Image):
        return item.convert("RGB")
    if isinstance(item, dict) and item.get("bytes") is not None:
        return Image.open(io.BytesIO(item["bytes"])).convert("RGB")
    if isinstance(item, (bytes, bytearray)):
        return Image.open(io.BytesIO(item)).convert("RGB")
    return Image.open(item).convert("RGB")


def extract_caption(row):
    for key in ("text", "caption", "captions", "prompt"):
        if key in row and row[key]:
            val = row[key]
            return val[0] if isinstance(val, list) else str(val)
    raise KeyError(f"missing caption column in {list(row.keys())}")


def prepare_celebahq():
    PATHS.images.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(REPO_ID, split=SPLIT)
    captions = {}
    for idx, row in enumerate(dataset):
        img = decode_image(row["image"])
        if img.size != (MODEL.image_size, MODEL.image_size):
            img = img.resize((MODEL.image_size, MODEL.image_size), Image.Resampling.LANCZOS)
        filename = f"{idx:05d}.png"
        img.save(PATHS.images / filename)
        captions[filename] = extract_caption(row).strip()
        if (idx + 1) % 2000 == 0:
            print(f"prepared={idx + 1}")

    with open(PATHS.captions, "w", encoding="utf-8") as f:
        json.dump(captions, f, ensure_ascii=False, indent=2)
    print(f"done total={len(captions)} images={PATHS.images} captions={PATHS.captions}")


if __name__ == "__main__":
    prepare_celebahq()
