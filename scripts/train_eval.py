import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import yaml

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from backbone import FrozenDINOv2Extractor, extract_and_cache_split
from conformal import (
    compute_image_metrics,
    deng_tolerance_threshold,
    split_conformal_pvalues,
    split_conformal_threshold,
)
from datasets import (
    InspectionDataset,
    MVTEC_CATEGORIES,
    load_kolektorsdd2,
    load_mvtec_category,
)
from env_paths import configure_local_caches
from metrics_pixel import evaluate_anomaly_predictions
from model import (
    WaveletReconHead,
    anomaly_map_to_image_score,
    hard_mining_cosine_loss,
    smooth_anomaly_map,
)
from pack_exp import pack_experiment
from wavelet_modules import MultiScaleHaarTarget


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def precompute_wav_targets(records: list, img_size: int, cache_path: Path) -> torch.Tensor:
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        return torch.from_numpy(data["wav_targets"].astype(np.float32))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    haar = MultiScaleHaarTarget()
    ds = InspectionDataset(records, img_size=img_size)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    chunks = []
    with torch.no_grad():
        for batch in dl:
            wt = haar(batch["image"]).cpu().numpy().astype(np.float16)
            chunks.append(wt)
    arr = np.concatenate(chunks, axis=0)
    np.savez_compressed(cache_path, wav_targets=arr)
    return torch.from_numpy(arr.astype(np.float32))


def save_qualitative_grid(
    records: list,
    gt_masks: np.ndarray,
    pixel_maps: np.ndarray,
    img_scores: np.ndarray,
    out_path: Path,
    max_samples: int = 6,
) -> None:
    if len(records) == 0:
        return
    labels = np.array([r.label for r in records])
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    chosen = list(pos_idx[: max_samples // 2 + 1]) + list(neg_idx[: max_samples // 2])
    chosen = chosen[:max_samples]
    if not chosen:
        return

    fig, axes = plt.subplots(len(chosen), 3, figsize=(9, 2.5 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    ds = InspectionDataset([records[i] for i in chosen], img_size=gt_masks.shape[-1])

    for row, idx in enumerate(chosen):
        img = ds[row]["image"].permute(1, 2, 0).numpy() * std + mean
        img = np.clip(img, 0.0, 1.0)
        axes[row, 0].imshow(img)
        axes[row, 0].set_title(f"Input (y={records[idx].label}, s={img_scores[idx]:.3f})", fontsize=8)
        axes[row, 1].imshow(gt_masks[idx], cmap="gray")
        axes[row, 1].set_title("GT Mask", fontsize=8)
        axes[row, 2].imshow(pixel_maps[idx], cmap="magma")
        axes[row, 2].set_title("Anomaly Map", fontsize=8)
        for c in range(3):
            axes[row, c].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_single_split(
    name: str,
    splits: dict,
    extractor: FrozenDINOv2Extractor,
    cache_dir: Path,
    run_dir: Path,
    cfg: dict,
    seed: int,
    force: bool = False,
) -> dict:
    unit_json = run_dir / "metrics" / f"unit_{name}_seed{seed}.json"
    csv_path = run_dir / "metrics" / f"per_sample_{name}_seed{seed}.csv"
    head_path = run_dir / "artifacts" / f"{name}_seed{seed}_head.pt"
    if not force and unit_json.exists() and csv_path.exists() and head_path.exists():
        print(f"[RESUME] Skipping completed {name} seed={seed}")
        return json.loads(unit_json.read_text(encoding="utf-8"))

    set_seed(seed)
    img_size = int(cfg["img_size"])
    batch_size = int(cfg["batch_size"])
    epochs = int(cfg["epochs"])
    use_wavelet = bool(cfg.get("use_wavelet", True))

    cached = {}
    wav_by_split = {}
    for sp_name in ["train", "val", "cal", "test"]:
        ds = InspectionDataset(splits[sp_name], img_size=img_size)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        cached[sp_name] = extract_and_cache_split(
            extractor,
            dl,
            cache_dir / f"{name}_{sp_name}_seed{seed}.npz",
        )
        if use_wavelet:
            wav_by_split[sp_name] = precompute_wav_targets(
                splits[sp_name],
                img_size=img_size,
                cache_path=cache_dir / f"{name}_{sp_name}_wav_seed{seed}.npz",
            )
        else:

            wav_by_split[sp_name] = torch.zeros((len(splits[sp_name]), 1), dtype=torch.float32)

    feats_by_split = {sp: torch.from_numpy(cached[sp]["features"].astype(np.float32)) for sp in ["train", "val", "cal", "test"]}

    head = WaveletReconHead(
        sem_dim=extractor.embed_dim,
        wav_dim=int(cfg.get("wav_dim", 18)),
        hidden_dim=int(cfg.get("hidden_dim", 192)),
        bottleneck_type=cfg["bottleneck_type"],
        use_wavelet=use_wavelet,
        wavelet_mode=cfg.get("wavelet_mode", "cross_scale"),
        wav_fusion_mode=cfg.get("wav_fusion_mode", "mse"),
        num_blocks=int(cfg.get("num_blocks", 2)),
        drop_prob=float(cfg.get("drop_prob", 0.40)),
        wav_weight=float(cfg.get("wav_weight", 0.35)),
    )
    opt = torch.optim.AdamW(head.parameters(), lr=float(cfg.get("lr", 1e-3)), weight_decay=1e-4)

    tr_ds = TensorDataset(feats_by_split["train"], wav_by_split["train"])
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0

    for ep in range(1, epochs + 1):
        head.train()
        for f_b, w_b in tr_loader:
            opt.zero_grad()
            out = head(f_b, wav_target=w_b if use_wavelet else None)
            loss = hard_mining_cosine_loss(out, top_frac=0.10, wav_loss_w=float(cfg.get("wav_loss_w", 0.50)))
            loss.backward()
            opt.step()

        head.eval()
        with torch.no_grad():
            val_out = head(feats_by_split["val"], wav_target=wav_by_split["val"] if use_wavelet else None)
            val_loss = float(
                hard_mining_cosine_loss(val_out, top_frac=0.10, wav_loss_w=float(cfg.get("wav_loss_w", 0.50))).item()
            )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = ep
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}

    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()

    val_stats = None
    if use_wavelet and cfg.get("wav_fusion_mode", "mse") == "zscore_cosine":
        with torch.no_grad():
            vo = head(feats_by_split["val"], wav_target=wav_by_split["val"])
            v_sem = torch.nn.functional.interpolate(vo["sem_err"], size=vo["wav_err"].shape[-2:], mode="bilinear", align_corners=False)
            v_wav = vo["wav_err"]
            val_stats = (
                float(v_sem.mean().item()),
                float(v_sem.std().clamp_min(1e-6).item()),
                float(v_wav.mean().item()),
                float(v_wav.std().clamp_min(1e-6).item()),
            )

    @torch.no_grad()
    def infer_split(sp: str) -> tuple[np.ndarray, np.ndarray]:
        f_t = feats_by_split[sp]
        w_t = wav_by_split[sp]
        scores_list, maps_list = [], []
        for idx in range(0, f_t.shape[0], batch_size):
            out = head(
                f_t[idx : idx + batch_size],
                wav_target=w_t[idx : idx + batch_size] if use_wavelet else None,
                val_stats=val_stats,
            )
            amap_full = smooth_anomaly_map(out["amap"], target_size=img_size, sigma=float(cfg.get("smooth_sigma", 4.0)))
            sc = anomaly_map_to_image_score(amap_full, top_frac=float(cfg.get("top_frac", 0.01)))
            scores_list.append(sc.numpy())
            maps_list.append(amap_full.squeeze(1).numpy())
        return np.concatenate(scores_list, axis=0), np.concatenate(maps_list, axis=0)

    cal_scores, _ = infer_split("cal")
    test_scores, test_maps = infer_split("test")
    test_labels = cached["test"]["labels"]
    test_masks = cached["test"]["masks"]

    metrics = evaluate_anomaly_predictions(test_labels, test_scores, test_masks, test_maps)
    metrics["best_val_epoch"] = best_epoch
    metrics["best_val_loss"] = best_val_loss
    metrics["n_train"] = len(splits["train"])
    metrics["n_val"] = len(splits["val"])
    metrics["n_cal"] = len(splits["cal"])
    metrics["n_test"] = len(splits["test"])

    cal_eval = {}
    for alpha in cfg.get("alphas", [0.01, 0.05, 0.10]):
        tau_sc = split_conformal_threshold(cal_scores, alpha=float(alpha))
        sc_res = compute_image_metrics(test_labels, test_scores, threshold=tau_sc)

        tau_tol, min_n, feasible = deng_tolerance_threshold(cal_scores, alpha=float(alpha), confidence=0.95)
        tol_res = (
            compute_image_metrics(test_labels, test_scores, threshold=tau_tol)
            if feasible and tau_tol is not None
            else {"empirical_fpr": None, "empirical_tpr": None}
        )
        cal_eval[f"alpha_{alpha:.2f}"] = {
            "split_conformal_tau": tau_sc,
            "split_conformal_fpr": sc_res["empirical_fpr"],
            "split_conformal_tpr": sc_res["empirical_tpr"],
            "deng_tolerance_min_n": min_n,
            "deng_tolerance_feasible": feasible,
            "deng_tolerance_tau": tau_tol,
            "deng_tolerance_fpr": tol_res["empirical_fpr"],
            "deng_tolerance_tpr": tol_res["empirical_tpr"],
        }
    metrics["calibration"] = cal_eval

    torch.save(head.state_dict(), head_path)
    pvals = split_conformal_pvalues(cal_scores, test_scores)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "defect_type", "score", "conformal_pvalue"])
        for rec, sc, pv in zip(splits["test"], test_scores, pvals):
            w.writerow([rec.image_path.name, rec.label, rec.defect_type, f"{sc:.6f}", f"{pv:.6f}"])

    save_qualitative_grid(
        splits["test"],
        test_masks,
        test_maps,
        test_scores,
        run_dir / "artifacts" / f"qual_{name}_seed{seed}.png",
    )
    unit_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"[DONE] {name} seed={seed} | ImgAUC={metrics['image_auroc']:.4f} "
        f"ImgAP={metrics['image_ap']:.4f} PixAP={metrics['pixel_ap']:.4f} AUPRO={metrics['aupro_030']:.4f}",
        flush=True,
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable train & evaluate WaveletReconHead")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file")
    parser.add_argument("--auto-pack", action="store_true", help="Automatically pack run ZIP into archives/")
    parser.add_argument("--force", action="store_true", help="Re-run even if unit JSON already exists")
    args = parser.parse_args()

    configure_local_caches()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    torch.set_num_threads(int(cfg.get("num_threads", 4)))

    run_dir = EXP_ROOT / "runs" / cfg["experiment_name"]
    for sub in ["artifacts", "metrics", "logs"]:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (run_dir / "env_freeze.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True),
        encoding="utf-8",
    )

    extractor = FrozenDINOv2Extractor(
        model_name=cfg.get("backbone", "vit_small_patch14_dinov2.lvd142m"),
        img_size=int(cfg["img_size"]),
        pretrained=bool(cfg.get("pretrained", True)),
    )

    data_root = EXP_ROOT / "data"
    cache_root = EXP_ROOT / "feature_cache" / cfg["dataset"]
    seeds = [int(s) for s in cfg.get("seeds", [42, 100, 2026])]
    all_results = {}
    summary_path = run_dir / "metrics" / "summary.json"

    if cfg["dataset"] == "kolektorsdd2":
        for seed in seeds:
            splits = load_kolektorsdd2(
                data_root / "kolektorsdd2",
                seed=seed,
                train_ratio=cfg.get("train_ratio", 0.6),
                val_ratio=cfg.get("val_ratio", 0.2),
                cal_ratio=cfg.get("cal_ratio", 0.2),
                strict_count_check=bool(cfg.get("strict_count_check", True)),
            )
            res = run_single_split("kolektorsdd2", splits, extractor, cache_root, run_dir, cfg, seed, force=args.force)
            all_results[f"seed_{seed}"] = res
            summary_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    elif cfg["dataset"] == "mvtec_ad":
        cats = cfg.get("categories", list(MVTEC_CATEGORIES))
        for cat in cats:
            all_results[cat] = {}

        for seed in seeds:
            for cat in cats:
                splits = load_mvtec_category(
                    data_root / "mvtec_ad",
                    category=cat,
                    seed=seed,
                    train_ratio=cfg.get("train_ratio", 0.6),
                    val_ratio=cfg.get("val_ratio", 0.2),
                    cal_ratio=cfg.get("cal_ratio", 0.2),
                )
                all_results[cat][f"seed_{seed}"] = run_single_split(
                    cat, splits, extractor, cache_root, run_dir, cfg, seed, force=args.force
                )
                summary_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    else:
        raise ValueError(f"Unsupported dataset: {cfg['dataset']}")

    manifest = (
        f"# {cfg['experiment_name']}\n"
        f"- Dataset: {cfg['dataset']}\n"
        f"- Seeds: {seeds}\n"
        f"- Bottleneck: {cfg['bottleneck_type']} | Wavelet: {cfg.get('use_wavelet', True)}\n"
    )
    (run_dir / "MANIFEST.md").write_text(manifest, encoding="utf-8")
    (run_dir / "logs" / "train_stdout.log").write_text(manifest, encoding="utf-8")
    print(f"Completed: {run_dir}")

    if args.auto_pack:
        pack_experiment(run_dir, note=f"{cfg['dataset']} {cfg['bottleneck_type']} wav={cfg.get('use_wavelet', True)}")


if __name__ == "__main__":
    main()
