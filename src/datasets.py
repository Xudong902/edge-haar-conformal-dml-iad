from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from splits import KolektorSDD2Stats, split_nominal_three_way

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MVTEC_CATEGORIES = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)


@dataclass(frozen=True)
class SampleRecord:
    image_path: Path
    mask_path: Optional[Path]
    label: int
    defect_type: str


def build_transforms(img_size: int = 224) -> tuple[transforms.Compose, transforms.Compose]:
    img_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    mask_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ]
    )
    return img_tf, mask_tf


class InspectionDataset(Dataset):

    def __init__(self, records: list[SampleRecord], img_size: int = 224) -> None:
        self.records = records
        self.img_size = img_size
        self.img_tf, self.mask_tf = build_transforms(img_size)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        img = Image.open(rec.image_path).convert("RGB")
        img_t = self.img_tf(img)

        if rec.mask_path is not None and rec.mask_path.exists():
            mask = Image.open(rec.mask_path).convert("L")
            mask_t = (self.mask_tf(mask) > 0.5).to(torch.uint8).squeeze(0)
        else:
            mask_t = torch.zeros((self.img_size, self.img_size), dtype=torch.uint8)

        return {
            "image": img_t,
            "mask": mask_t,
            "label": int(rec.label),
            "path": str(rec.image_path),
            "defect_type": rec.defect_type,
        }


def _collect_images(folder: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts)


def load_mvtec_category(
    root: Path,
    category: str,
    seed: int = 42,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    cal_ratio: float = 0.2,
) -> dict[str, list[SampleRecord]]:
    cat_dir = Path(root) / category
    if not cat_dir.exists():
        raise FileNotFoundError(f"MVTec category directory not found: {cat_dir}")

    train_good = _collect_images(cat_dir / "train" / "good")
    nominal_records = [SampleRecord(p, None, 0, "good") for p in train_good]
    train_recs, val_recs, cal_recs = split_nominal_three_way(
        nominal_records,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        cal_ratio=cal_ratio,
        seed=seed,
    )

    test_recs: list[SampleRecord] = []
    test_root = cat_dir / "test"
    gt_root = cat_dir / "ground_truth"
    for sub in sorted(d for d in test_root.iterdir() if d.is_dir()):
        is_normal = sub.name == "good"
        for img_p in _collect_images(sub):
            if is_normal:
                test_recs.append(SampleRecord(img_p, None, 0, "good"))
            else:
                mask_p = gt_root / sub.name / f"{img_p.stem}_mask.png"
                test_recs.append(SampleRecord(img_p, mask_p if mask_p.exists() else None, 1, sub.name))

    return {"train": train_recs, "val": val_recs, "cal": cal_recs, "test": test_recs}


def _find_ksdd2_mask(img_path: Path) -> Optional[Path]:
    candidates = [
        img_path.with_name(f"{img_path.stem}_GT.png"),
        img_path.with_name(f"{img_path.stem}_mask.png"),
        img_path.parent / "gt" / f"{img_path.stem}_GT.png",
        img_path.parent.parent / "gt" / img_path.parent.name / f"{img_path.stem}_GT.png",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _is_mask_positive(mask_path: Optional[Path]) -> bool:
    if mask_path is None or not mask_path.exists():
        return False
    arr = np.asarray(Image.open(mask_path).convert("L"))
    return bool(np.any(arr > 0))


def load_kolektorsdd2(
    root: Path,
    seed: int = 42,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    cal_ratio: float = 0.2,
    strict_count_check: bool = False,
) -> dict[str, list[SampleRecord]]:
    root_p = Path(root)
    train_dir = root_p / "train"
    test_dir = root_p / "test"
    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(f"Expected 'train/' and 'test/' under {root_p}")

    def parse_split(split_dir: Path) -> tuple[list[SampleRecord], list[SampleRecord]]:
        neg, pos = [], []
        for p in sorted(split_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                continue
            if p.stem.endswith("_GT") or p.stem.endswith("_mask") or "(copy)" in p.stem.lower():
                continue
            mask_p = _find_ksdd2_mask(p)
            has_defect = _is_mask_positive(mask_p)
            rec = SampleRecord(p, mask_p if has_defect else None, 1 if has_defect else 0, "defect" if has_defect else "good")
            if has_defect:
                pos.append(rec)
            else:
                neg.append(rec)
        return neg, pos

    tr_neg, tr_pos = parse_split(train_dir)
    te_neg, te_pos = parse_split(test_dir)

    if strict_count_check:
        expected = KolektorSDD2Stats()
        if (len(tr_neg), len(tr_pos), len(te_neg), len(te_pos)) != (
            expected.train_neg,
            expected.train_pos,
            expected.test_neg,
            expected.test_pos,
        ):
            raise RuntimeError(
                f"KolektorSDD2 count mismatch: got train=({len(tr_neg)} neg, {len(tr_pos)} pos), "
                f"test=({len(te_neg)} neg, {len(te_pos)} pos); expected "
                f"train=({expected.train_neg}, {expected.train_pos}), test=({expected.test_neg}, {expected.test_pos})."
            )

    train_recs, val_recs, cal_recs = split_nominal_three_way(
        tr_neg,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        cal_ratio=cal_ratio,
        seed=seed,
    )
    test_recs = te_neg + te_pos
    return {"train": train_recs, "val": val_recs, "cal": cal_recs, "test": test_recs}
