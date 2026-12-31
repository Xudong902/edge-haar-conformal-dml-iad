from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from wavelet_modules import (
    ConvBottleneck,
    HardwareFriendlySSMBottleneck,
    LinearAttnBottleneck,
    MultiScaleHaarTarget,
)


def make_gaussian_kernel2d(sigma: float = 4.0, kernel_size: int = 17) -> torch.Tensor:
    coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
    g1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g2d = torch.outer(g1d, g1d)
    g2d = g2d / g2d.sum()
    return g2d.view(1, 1, kernel_size, kernel_size)


class WaveletReconHead(nn.Module):

    def __init__(
        self,
        sem_dim: int = 384,
        wav_dim: int = 18,
        hidden_dim: int = 192,
        bottleneck_type: str = "conv",
        use_wavelet: bool = True,
        wavelet_mode: str = "cross_scale",
        wav_fusion_mode: str = "mse",
        num_blocks: int = 2,
        drop_prob: float = 0.40,
        wav_weight: float = 0.35,
        wav_hw: tuple[int, int] = (56, 56),
    ) -> None:
        super().__init__()
        self.sem_dim = sem_dim
        self.wav_dim = wav_dim
        self.use_wavelet = use_wavelet
        self.wavelet_mode = wavelet_mode
        self.wav_fusion_mode = wav_fusion_mode
        self.wav_weight = wav_weight

        self.in_drop = nn.Dropout(p=drop_prob)
        self.proj_in = nn.Sequential(
            nn.Conv2d(sem_dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
        )

        blocks = []
        for _ in range(num_blocks):
            if bottleneck_type == "conv":
                blocks.append(ConvBottleneck(hidden_dim))
            elif bottleneck_type == "linear_attn":
                blocks.append(LinearAttnBottleneck(hidden_dim, num_heads=4))
            elif bottleneck_type == "ssm":
                blocks.append(HardwareFriendlySSMBottleneck(hidden_dim, expand=2))
            else:
                raise ValueError(f"Unsupported bottleneck_type: {bottleneck_type}")
        self.blocks = nn.Sequential(*blocks)
        self.proj_sem = nn.Conv2d(hidden_dim, sem_dim, kernel_size=1, bias=False)

        if use_wavelet:
            self.haar_target = MultiScaleHaarTarget()
            self.proj_wav = nn.Sequential(
                nn.Upsample(size=wav_hw, mode="bilinear", align_corners=False),
                nn.Conv2d(hidden_dim, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Conv2d(64, wav_dim, kernel_size=1, bias=False),
            )
        else:
            self.haar_target = None
            self.proj_wav = None

    def forward(
        self,
        sem_feat: torch.Tensor,
        img: Optional[torch.Tensor] = None,
        wav_target: Optional[torch.Tensor] = None,
        val_stats: Optional[tuple[float, float, float, float]] = None,
    ) -> dict[str, torch.Tensor]:
        sem_norm = F.normalize(sem_feat, dim=1)
        x_in = self.in_drop(sem_norm)
        h = self.blocks(self.proj_in(x_in))
        recon_sem = F.normalize(self.proj_sem(h), dim=1)

        sem_err = 1.0 - torch.sum(recon_sem * sem_norm, dim=1, keepdim=True)
        out = {"recon_sem": recon_sem, "sem_norm": sem_norm, "sem_err": sem_err}

        if self.use_wavelet and self.proj_wav is not None:
            if wav_target is None:
                if img is None:
                    raise ValueError("Need img or precomputed wav_target when use_wavelet=True")
                wav_target = self.haar_target(img)
            pred_wav = self.proj_wav(h)
            if self.wav_fusion_mode == "zscore_cosine":
                wt_norm = F.normalize(wav_target, dim=1)
                pw_norm = F.normalize(pred_wav, dim=1)
                wav_err = 1.0 - torch.sum(pw_norm * wt_norm, dim=1, keepdim=True)
            else:
                wav_err = torch.mean((pred_wav - wav_target) ** 2, dim=1, keepdim=True)

            out["pred_wav"] = pred_wav
            out["wav_target"] = wav_target
            out["wav_err"] = wav_err

            sem_up = F.interpolate(sem_err, size=wav_err.shape[-2:], mode="bilinear", align_corners=False)
            if self.wav_fusion_mode == "zscore_cosine" and val_stats is not None:
                mu_s, sd_s, mu_w, sd_w = val_stats
                amap = (sem_up - mu_s) / sd_s + self.wav_weight * (wav_err - mu_w) / sd_w
            else:
                amap = sem_up + self.wav_weight * wav_err
        else:
            amap = sem_err

        out["amap"] = amap
        return out


def hard_mining_cosine_loss(out: dict[str, torch.Tensor], top_frac: float = 0.10, wav_loss_w: float = 0.50) -> torch.Tensor:
    sem_err = out["sem_err"].flatten(1)
    k = max(1, int(round(sem_err.shape[1] * top_frac)))
    hard_sem = torch.topk(sem_err, k=k, dim=1).values.mean()
    loss = 0.5 * sem_err.mean() + 0.5 * hard_sem

    if "wav_err" in out:
        wav_err = out["wav_err"].flatten(1)
        kw = max(1, int(round(wav_err.shape[1] * top_frac)))
        hard_wav = torch.topk(wav_err, k=kw, dim=1).values.mean()
        wav_loss = 0.5 * wav_err.mean() + 0.5 * hard_wav
        loss = loss + wav_loss_w * wav_loss
    return loss


def smooth_anomaly_map(amap: torch.Tensor, target_size: int | tuple[int, int] = 224, sigma: float = 4.0) -> torch.Tensor:
    sz = (target_size, target_size) if isinstance(target_size, int) else tuple(target_size)
    up = F.interpolate(amap, size=sz, mode="bilinear", align_corners=False)
    if sigma > 0:
        kernel = make_gaussian_kernel2d(sigma=sigma, kernel_size=17).to(up.device, up.dtype)
        up = F.conv2d(up, kernel, padding=8)
    return up


def anomaly_map_to_image_score(amap: torch.Tensor, top_frac: float = 0.01) -> torch.Tensor:
    flat = amap.flatten(1)
    k = max(1, int(round(flat.shape[1] * top_frac)))
    topk_vals, _ = torch.topk(flat, k=k, dim=1)
    return topk_vals.mean(dim=1)
