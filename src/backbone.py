from pathlib import Path
from typing import Sequence

from env_paths import configure_local_caches

configure_local_caches()

import numpy as np
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class FrozenDINOv2Extractor(nn.Module):

    def __init__(
        self,
        model_name: str = "vit_small_patch14_dinov2.lvd142m",
        img_size: int = 224,
        out_layers: Sequence[int] = (3, 6, 9, 11),
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        configure_local_caches()
        self.out_layers = tuple(out_layers)
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            img_size=img_size,
            dynamic_img_size=True,
            num_classes=0,
        )
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()
        self.embed_dim = int(self.backbone.embed_dim)
        self.patch_size = int(self.backbone.patch_embed.patch_size[0])
        self.num_prefix_tokens = int(getattr(self.backbone, "num_prefix_tokens", 1))

    @torch.no_grad()
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        b, _, h, w = img.shape
        x = self.backbone.patch_embed(img)
        x = self.backbone._pos_embed(x)
        x = self.backbone.patch_drop(x)
        x = self.backbone.norm_pre(x)

        collected = []
        for idx, blk in enumerate(self.backbone.blocks):
            x = blk(x)
            if idx in self.out_layers:
                patch_tok = x[:, self.num_prefix_tokens :, :]
                collected.append(patch_tok)

        fused = torch.stack(collected, dim=0).mean(dim=0)
        hp, wp = h // self.patch_size, w // self.patch_size
        return fused.transpose(1, 2).reshape(b, self.embed_dim, hp, wp).contiguous()


@torch.no_grad()
def extract_and_cache_split(
    extractor: FrozenDINOv2Extractor,
    loader: DataLoader,
    cache_file: Path,
    force: bool = False,
) -> dict[str, np.ndarray]:
    if cache_file.exists() and not force:
        data = np.load(cache_file, allow_pickle=False)
        return {k: data[k] for k in data.files}

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    feats, labels, masks = [], [], []
    paths = []
    for batch in loader:
        f = extractor(batch["image"]).cpu().numpy().astype(np.float16)
        feats.append(f)
        labels.append(batch["label"].numpy().astype(np.int64))
        masks.append(batch["mask"].numpy().astype(np.uint8))
        paths.extend(batch["path"])

    payload = {
        "features": np.concatenate(feats, axis=0),
        "labels": np.concatenate(labels, axis=0),
        "masks": np.concatenate(masks, axis=0),
        "paths": np.asarray(paths),
    }
    np.savez_compressed(cache_file, **payload)
    return payload
