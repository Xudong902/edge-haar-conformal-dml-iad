import torch
import torch.nn as nn
import torch.nn.functional as F


class HaarWavelet2D(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]

        ll = 0.5 * (x00 + x01 + x10 + x11)
        lh = 0.5 * (x00 - x01 + x10 - x11)
        hl = 0.5 * (x00 + x01 - x10 - x11)
        hh = 0.5 * (x00 - x01 - x10 + x11)
        high = torch.cat([lh, hl, hh], dim=1)
        return ll, high


class MultiScaleHaarTarget(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.haar = HaarWavelet2D()

    @torch.no_grad()
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        ll1, h1 = self.haar(img)
        _, h2 = self.haar(ll1)
        h1_pool = F.avg_pool2d(torch.abs(h1), kernel_size=2, stride=2)

        target = torch.cat([h1_pool, h2], dim=1)
        return target


class ConvBottleneck(nn.Module):

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class LinearAttnBottleneck(nn.Module):

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.norm = nn.BatchNorm2d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv(x).view(b, 3, self.num_heads, self.head_dim, n)
        q = F.elu(qkv[:, 0]) + 1.0
        k = F.elu(qkv[:, 1]) + 1.0
        v = qkv[:, 2]

        kv = torch.matmul(k, v.transpose(-2, -1))
        k_sum = k.sum(dim=-1, keepdim=True)
        z = 1.0 / (torch.matmul(k_sum.transpose(-2, -1), q) + 1e-6)
        out = torch.matmul(q.transpose(-2, -1), kv).transpose(-2, -1) * z
        out = out.reshape(b, c, h, w)
        return x + self.norm(self.proj(out))


class HardwareFriendlySSMBottleneck(nn.Module):

    def __init__(self, dim: int, expand: int = 2) -> None:
        super().__init__()
        hidden = dim * expand
        self.in_proj = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=False)
        self.dw_h = nn.Conv2d(hidden, hidden, kernel_size=(1, 7), padding=(0, 3), groups=hidden, bias=False)
        self.dw_v = nn.Conv2d(hidden, hidden, kernel_size=(7, 1), padding=(3, 0), groups=hidden, bias=False)
        self.out_proj = nn.Conv2d(hidden, dim, kernel_size=1, bias=False)
        self.norm = nn.BatchNorm2d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, gate = self.in_proj(x).chunk(2, dim=1)
        s = self.dw_h(u) + self.dw_v(u)
        y = s * torch.sigmoid(gate)
        return x + self.norm(self.out_proj(y))
