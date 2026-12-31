import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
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
from datasets import InspectionDataset, load_kolektorsdd2
from env_paths import configure_local_caches
from metrics_pixel import evaluate_anomaly_predictions
from model import anomaly_map_to_image_score, smooth_anomaly_map
from pack_exp import pack_experiment


def fit_eval_padim(train_feats: np.ndarray, cal_feats: np.ndarray, test_feats: np.ndarray, img_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    n, c, h, w = train_feats.shape

    rng = np.random.default_rng(0)
    ch_idx = np.sort(rng.choice(c, size=min(128, c), replace=False))
    tr = train_feats[:, ch_idx].reshape(n, len(ch_idx), h * w)
    mean = tr.mean(axis=0)
    inv_covs = []
    reg = 0.01 * np.eye(len(ch_idx), dtype=np.float64)
    for pos in range(h * w):
        x = tr[:, :, pos].astype(np.float64) - mean[:, pos][None, :]
        cov = (x.T @ x) / max(1, n - 1) + reg
        inv_covs.append(np.linalg.inv(cov))
    inv_covs = np.stack(inv_covs, axis=0)

    def score_feats(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = feats.shape[0]
        sub = feats[:, ch_idx].reshape(m, len(ch_idx), h * w).astype(np.float64)
        diff = sub - mean[None, :, :]

        d_sq = np.einsum("mcp,pcd,mdp->mp", diff, inv_covs, diff)
        d_map = np.sqrt(np.maximum(0.0, d_sq)).reshape(m, 1, h, w).astype(np.float32)
        up = smooth_anomaly_map(torch.from_numpy(d_map), target_size=img_size, sigma=4.0)
        img_sc = anomaly_map_to_image_score(up, top_frac=0.01).numpy()
        return img_sc, up.squeeze(1).numpy()

    cal_sc, _ = score_feats(cal_feats)
    test_sc, test_maps = score_feats(test_feats)
    return cal_sc, test_sc, test_maps


def fit_eval_patchcore(
    train_feats: np.ndarray,
    cal_feats: np.ndarray,
    test_feats: np.ndarray,
    img_size: int,
    coreset_ratio: float = 0.05,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, c, h, w = train_feats.shape
    bank = torch.from_numpy(train_feats.transpose(0, 2, 3, 1).reshape(-1, c).astype(np.float32))
    bank = F.normalize(bank, dim=1)

    rng = np.random.default_rng(seed)
    m_keep = max(256, min(4096, int(round(bank.shape[0] * coreset_ratio))))
    idx = rng.choice(bank.shape[0], size=m_keep, replace=False)
    coreset = bank[idx]

    def score_feats(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = feats.shape[0]
        maps = []
        for i in range(0, m, 32):
            q = torch.from_numpy(feats[i : i + 32].transpose(0, 2, 3, 1).reshape(-1, c).astype(np.float32))
            q = F.normalize(q, dim=1)

            sim = torch.matmul(q, coreset.T)
            min_dist = 1.0 - sim.max(dim=1).values
            d_map = min_dist.view(-1, 1, h, w)
            up = smooth_anomaly_map(d_map, target_size=img_size, sigma=4.0)
            maps.append(up.squeeze(1).numpy())
        maps_np = np.concatenate(maps, axis=0)
        img_sc = anomaly_map_to_image_score(torch.from_numpy(maps_np).unsqueeze(1), top_frac=0.01).numpy()
        return img_sc, maps_np

    cal_sc, _ = score_feats(cal_feats)
    test_sc, test_maps = score_feats(test_feats)
    return cal_sc, test_sc, test_maps


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PaDiM & PatchCore baselines on KolektorSDD2")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026])
    parser.add_argument("--auto-pack", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    configure_local_caches()
    run_dir = EXP_ROOT / "runs" / "exp_00b_ksdd2_baselines"
    for sub in ["artifacts", "metrics", "logs"]:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    cfg = {"experiment_name": run_dir.name, "dataset": "kolektorsdd2", "methods": ["padim", "patchcore"], "seeds": args.seeds}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (run_dir / "env_freeze.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True),
        encoding="utf-8",
    )

    extractor = FrozenDINOv2Extractor(img_size=224, pretrained=True)
    cache_root = EXP_ROOT / "feature_cache" / "kolektorsdd2"
    summary_path = run_dir / "metrics" / "summary.json"
    all_res = {"padim": {}, "patchcore": {}}

    for seed in args.seeds:
        splits = load_kolektorsdd2(EXP_ROOT / "data" / "kolektorsdd2", seed=seed, strict_count_check=True)
        cached = {}
        for sp in ["train", "val", "cal", "test"]:
            ds = InspectionDataset(splits[sp], img_size=224)
            dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
            cached[sp] = extract_and_cache_split(extractor, dl, cache_root / f"kolektorsdd2_{sp}_seed{seed}.npz")

        tr_f = cached["train"]["features"].astype(np.float32)
        cal_f = cached["cal"]["features"].astype(np.float32)
        te_f = cached["test"]["features"].astype(np.float32)
        te_y = cached["test"]["labels"]
        te_m = cached["test"]["masks"]

        for method_name in ["padim", "patchcore"]:
            unit_json = run_dir / "metrics" / f"unit_{method_name}_seed{seed}.json"
            if not args.force and unit_json.exists():
                print(f"[RESUME] Skipping {method_name} seed={seed}")
                all_res[method_name][f"seed_{seed}"] = json.loads(unit_json.read_text(encoding="utf-8"))
                continue

            if method_name == "padim":
                cal_sc, te_sc, te_maps = fit_eval_padim(tr_f, cal_f, te_f, img_size=224)
            else:
                cal_sc, te_sc, te_maps = fit_eval_patchcore(tr_f, cal_f, te_f, img_size=224, seed=seed)

            m = evaluate_anomaly_predictions(te_y, te_sc, te_m, te_maps)
            cal_eval = {}
            for alpha in [0.01, 0.05, 0.10]:
                tau_sc = split_conformal_threshold(cal_sc, alpha=alpha)
                sc_res = compute_image_metrics(te_y, te_sc, threshold=tau_sc)
                tau_tol, min_n, feasible = deng_tolerance_threshold(cal_sc, alpha=alpha, confidence=0.95)
                tol_res = (
                    compute_image_metrics(te_y, te_sc, threshold=tau_tol)
                    if feasible and tau_tol is not None
                    else {"empirical_fpr": None, "empirical_tpr": None}
                )
                cal_eval[f"alpha_{alpha:.2f}"] = {
                    "split_conformal_fpr": sc_res["empirical_fpr"],
                    "split_conformal_tpr": sc_res["empirical_tpr"],
                    "deng_tolerance_feasible": feasible,
                    "deng_tolerance_fpr": tol_res["empirical_fpr"],
                    "deng_tolerance_tpr": tol_res["empirical_tpr"],
                }
            m["calibration"] = cal_eval

            pvals = split_conformal_pvalues(cal_sc, te_sc)
            csv_path = run_dir / "metrics" / f"per_sample_{method_name}_seed{seed}.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["path", "label", "defect_type", "score", "conformal_pvalue"])
                for rec, sc, pv in zip(splits["test"], te_sc, pvals):
                    w.writerow([rec.image_path.name, rec.label, rec.defect_type, f"{sc:.6f}", f"{pv:.6f}"])

            unit_json.write_text(json.dumps(m, indent=2), encoding="utf-8")
            all_res[method_name][f"seed_{seed}"] = m
            summary_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
            print(
                f"[DONE] {method_name} seed={seed} | ImgAUC={m['image_auroc']:.4f} "
                f"ImgAP={m['image_ap']:.4f} PixAP={m['pixel_ap']:.4f} AUPRO={m['aupro_030']:.4f}",
                flush=True,
            )

    (run_dir / "MANIFEST.md").write_text(
        f"# {run_dir.name}\n- PaDiM & PatchCore baselines on KolektorSDD2 (DINOv2-S cached features, seeds={args.seeds})\n",
        encoding="utf-8",
    )
    (run_dir / "logs" / "train_stdout.log").write_text("Completed baselines.", encoding="utf-8")
    if args.auto_pack:
        pack_experiment(run_dir, note="KolektorSDD2 PaDiM + PatchCore baselines (3 seeds)")


if __name__ == "__main__":
    main()
