import torch


def make_sd15_betas(timesteps: int = 1000, beta_start: float = 0.00085, beta_end: float = 0.012):
    return torch.linspace(beta_start ** 0.5, beta_end ** 0.5, timesteps, dtype=torch.float64) ** 2


class DiffusionSchedule:
    def __init__(self, timesteps: int = 1000, beta_start: float = 0.00085, beta_end: float = 0.012, device="cpu"):
        betas = make_sd15_betas(timesteps, beta_start, beta_end)
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0).float().to(device)
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

    def q_sample(self, x0, t, noise=None):
        eps = torch.randn_like(x0) if noise is None else noise
        s1 = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        s2 = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        return s1 * x0 + s2 * eps, eps
