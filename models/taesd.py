import torch
import torch.nn as nn


def conv3x3(in_channels: int, out_channels: int, **kwargs):
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, **kwargs)


class Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3.0) * 3.0


class Block(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            conv3x3(in_channels, out_channels),
            nn.ReLU(),
            conv3x3(out_channels, out_channels),
            nn.ReLU(),
            conv3x3(out_channels, out_channels),
        )
        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.fuse = nn.ReLU()

    def forward(self, x):
        return self.fuse(self.conv(x) + self.skip(x))


def build_taesd_encoder(latent_channels: int = 4):
    return nn.Sequential(
        conv3x3(3, 64),
        Block(64, 64),
        conv3x3(64, 64, stride=2, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        conv3x3(64, 64, stride=2, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        conv3x3(64, 64, stride=2, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        conv3x3(64, latent_channels),
    )


def build_taesd_decoder(latent_channels: int = 4):
    return nn.Sequential(
        Clamp(),
        conv3x3(latent_channels, 64),
        nn.ReLU(),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        nn.Upsample(scale_factor=2),
        conv3x3(64, 64, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        nn.Upsample(scale_factor=2),
        conv3x3(64, 64, bias=False),
        Block(64, 64),
        Block(64, 64),
        Block(64, 64),
        nn.Upsample(scale_factor=2),
        conv3x3(64, 64, bias=False),
        Block(64, 64),
        conv3x3(64, 3),
    )


class TAESD(nn.Module):
    def __init__(self, latent_channels: int = 4, vae_scale: float = 0.18215, vae_shift: float = 0.0):
        super().__init__()
        self.taesd_encoder = build_taesd_encoder(latent_channels)
        self.taesd_decoder = build_taesd_decoder(latent_channels)
        self.vae_scale = nn.Parameter(torch.tensor(float(vae_scale)), requires_grad=False)
        self.vae_shift = nn.Parameter(torch.tensor(float(vae_shift)), requires_grad=False)

    def encode_raw(self, x_01):
        return self.taesd_encoder(x_01)

    def decode_raw(self, z_enc):
        return self.taesd_decoder(z_enc)

    def encode(self, x_m11):
        return (self.taesd_encoder(x_m11 * 0.5 + 0.5) / self.vae_scale) + self.vae_shift

    def decode(self, z_comfy):
        return self.taesd_decoder((z_comfy - self.vae_shift) * self.vae_scale).sub(0.5).mul(2.0)

    def set_latent_stats(self, mean: float, std: float, sd15_scale: float = 0.18215):
        scale = sd15_scale * max(std, 1e-6)
        shift = -mean / scale
        self.vae_scale.data.fill_(scale)
        self.vae_shift.data.fill_(shift)

    def forward(self, x_01):
        z = self.encode_raw(x_01)
        return self.decode_raw(z), z
