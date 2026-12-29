import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def quick_gelu(x):
    return x * torch.sigmoid(1.702 * x)


class CLIPAttention(nn.Module):
    def __init__(self, embed_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = embed_dim // heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        b, n, c = x.shape
        q = self.q_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(n, n, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, n, c)
        return self.out_proj(out)


class CLIPMLP(nn.Module):
    def __init__(self, embed_dim: int, intermediate_size: int):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, embed_dim)

    def forward(self, x):
        return self.fc2(quick_gelu(self.fc1(x)))


class CLIPLayer(nn.Module):
    def __init__(self, embed_dim: int, heads: int, intermediate_size: int):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(embed_dim)
        self.self_attn = CLIPAttention(embed_dim, heads)
        self.layer_norm2 = nn.LayerNorm(embed_dim)
        self.mlp = CLIPMLP(embed_dim, intermediate_size)

    def forward(self, x):
        x = x + self.self_attn(self.layer_norm1(x))
        x = x + self.mlp(self.layer_norm2(x))
        return x


class CLIPEncoder(nn.Module):
    def __init__(self, num_layers: int, embed_dim: int, heads: int, intermediate_size: int):
        super().__init__()
        self.layers = nn.ModuleList(
            [CLIPLayer(embed_dim, heads, intermediate_size) for _ in range(num_layers)]
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class CLIPEmbeddings(nn.Module):
    def __init__(self, embed_dim: int, vocab_size: int = 49408, num_positions: int = 77):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(num_positions, embed_dim)

    def forward(self, input_ids):
        pos = torch.arange(input_ids.shape[1], device=input_ids.device)
        return self.token_embedding(input_ids) + self.position_embedding(pos)


class CLIPTextModelCore(nn.Module):
    def __init__(
        self,
        vocab_size: int = 49408,
        max_len: int = 77,
        embed_dim: int = 768,
        num_layers: int = 12,
        heads: int = 12,
        mlp_dim: int = 3072,
        eos_token_id: int = 49407,
    ):
        super().__init__()
        self.eos_token_id = eos_token_id
        self.embeddings = CLIPEmbeddings(embed_dim, vocab_size=vocab_size, num_positions=max_len)
        self.encoder = CLIPEncoder(num_layers, embed_dim, heads, mlp_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, input_ids):
        x = self.final_layer_norm(self.encoder(self.embeddings(input_ids)))
        eos_idx = (input_ids == self.eos_token_id).int().argmax(dim=-1)
        pooled = x[torch.arange(x.shape[0], device=x.device), eos_idx]
        return x, pooled


class CLIPTextModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 49408,
        max_len: int = 77,
        embed_dim: int = 768,
        num_layers: int = 12,
        heads: int = 12,
        mlp_dim: int = 3072,
        eos_token_id: int = 49407,
    ):
        super().__init__()
        self.text_model = CLIPTextModelCore(vocab_size, max_len, embed_dim, num_layers, heads, mlp_dim, eos_token_id)
        self.text_projection = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, input_ids):
        hidden, pooled = self.text_model(input_ids)
        return hidden, self.text_projection(pooled)


class VisionEncoder(nn.Module):
    def __init__(self, embed_dim: int = 768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 512, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, embed_dim, bias=False),
        )

    def forward(self, x):
        return self.net(x)


class CLIPContrastive(nn.Module):
    def __init__(self, text_model: CLIPTextModel, vision_model: VisionEncoder):
        super().__init__()
        self.text_model = text_model
        self.vision_model = vision_model
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def forward(self, images, input_ids):
        _, text_feat = self.text_model(input_ids)
        img_feat = self.vision_model(images)
        text_feat = F.normalize(text_feat, dim=-1)
        img_feat = F.normalize(img_feat, dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = scale * (img_feat @ text_feat.T)
        labels = torch.arange(logits.shape[0], device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
