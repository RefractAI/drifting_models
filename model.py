
import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(norm + self.eps)
        return x * self.weight


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, tokens, dim = x.shape
        qkv = self.qkv(x)
        qkv = qkv.view(bsz, tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        # QK-Norm stabilization before attention logits.
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, tokens, dim)
        return self.proj(out)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc_in = nn.Linear(dim, hidden_dim * 2)
        self.fc_out = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.fc_in(x).chunk(2, dim=-1)
        return self.fc_out(F.silu(gate) * value)


class DiTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)

        self.norm1 = RMSNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, hidden_dim)

        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim * 6),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN(cond).chunk(6, dim=-1)
        x = x + gate1.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift1, scale1))
        x = x + gate2.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift2, scale2))
        return x


class SmallDiT(nn.Module):
    """Small class-conditional DiT generator in pixel space."""

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 1,
        num_classes: int = 10,
        hidden_size: int = 256,
        depth: int = 8,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        num_register_tokens: int = 16,
    ):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(f"image_size ({image_size}) must be divisible by patch_size ({patch_size})")

        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.num_register_tokens = num_register_tokens

        grid = image_size // patch_size
        self.grid_h = grid
        self.grid_w = grid
        self.num_patches = grid * grid
        self.patch_dim = patch_size * patch_size * in_channels

        self.patch_in = nn.Linear(self.patch_dim, hidden_size)
        self.patch_pos = nn.Parameter(torch.randn(1, self.num_patches, hidden_size) * 0.02)

        self.register_tokens = nn.Parameter(torch.randn(1, num_register_tokens, hidden_size) * 0.02)
        self.register_pos = nn.Parameter(torch.randn(1, num_register_tokens, hidden_size) * 0.02)
        self.cond_to_register = nn.Linear(hidden_size, hidden_size)

        self.class_embed = nn.Embedding(num_classes, hidden_size)
        self.alpha_embed = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

        self.blocks = nn.ModuleList(
            [DiTBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth)]
        )

        self.final_norm = RMSNorm(hidden_size)
        self.final_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size * 2),
        )
        nn.init.zeros_(self.final_mod[-1].weight)
        nn.init.zeros_(self.final_mod[-1].bias)

        self.patch_out = nn.Linear(hidden_size, self.patch_dim)
        nn.init.zeros_(self.patch_out.weight)
        nn.init.zeros_(self.patch_out.bias)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        p = self.patch_size
        return rearrange(
            x,
            "b c (h p1) (w p2) -> b (h w) (p1 p2 c)",
            p1=p,
            p2=p,
        )

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        p = self.patch_size
        return rearrange(
            x,
            "b (h w) (p1 p2 c) -> b c (h p1) (w p2)",
            h=self.grid_h,
            w=self.grid_w,
            p1=p,
            p2=p,
            c=self.in_channels,
        )

    def forward(self, noise: torch.Tensor, labels: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        bsz, channels, height, width = noise.shape
        if channels != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {channels}")
        if height != self.image_size or width != self.image_size:
            raise ValueError(
                f"Expected input shape [B, C, {self.image_size}, {self.image_size}], got {noise.shape}"
            )

        if alpha.dim() == 1:
            alpha = alpha.unsqueeze(-1)

        cond = self.class_embed(labels) + self.alpha_embed(alpha)

        tokens = self.patch_in(self.patchify(noise)) + self.patch_pos

        reg = self.register_tokens + self.register_pos
        reg = reg.expand(bsz, -1, -1)
        reg = reg + self.cond_to_register(cond).unsqueeze(1)

        x = torch.cat([reg, tokens], dim=1)
        for block in self.blocks:
            x = block(x, cond)

        x = x[:, self.num_register_tokens :, :]
        shift, scale = self.final_mod(cond).chunk(2, dim=-1)
        x = modulate(self.final_norm(x), shift, scale)

        x = self.patch_out(x)
        return self.unpatchify(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
