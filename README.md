# For-comfyui

Minimal pure-PyTorch SD1.5-compatible text-to-image project (`TAESD + CLIP + MinimalSD15UNet`) built for learning by building — no engineering tricks, just the essentials, natively loadable as 3 split models in ComfyUI.

## Environment

```powershell
conda activate minicomfyui
```

## Run Order

1. Smoke test (random weights + split `.safetensors` export):
   ```powershell
   python scripts/smoke_test_random.py
   ```
2. Prepare dataset (`Ryan-sjtu/celebahq-caption` -> `256x256` PNG + `captions.json`):
   ```powershell
   python scripts/prepare_data.py
   ```
3. Train TAESD VAE:
   ```powershell
   python train/train_taesd.py
   ```
4. Train CLIP text encoder:
   ```powershell
   python train/train_clip.py
   ```
5. Train Minimal SD1.5 UNet:
   ```powershell
   python train/train_unet.py
   ```
6. Export 3 split `.safetensors` files for ComfyUI:
   ```powershell
   python scripts/export_comfy.py
   ```
   Copy from `checkpoints/comfy_export/` into ComfyUI:
   - `tiny_face_unet.safetensors` -> `ComfyUI/models/diffusion_models/` (`Load Diffusion Model`)
   - `tiny_face_clip.safetensors` -> `ComfyUI/models/clip/` (`Load CLIP`, type: `stable_diffusion`)
   - `tiny_face_taesd.safetensors` -> `ComfyUI/models/vae/` (`Load VAE`)
