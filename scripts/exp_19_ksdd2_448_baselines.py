import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from conformal import compute_image_metrics, deng_tolerance_threshold, split_conformal_threshold
from env_paths import configure_local_caches
from metrics_pixel import evaluate_anomaly_predictions
from model import anomaly_map_to_image_score, smooth_anomaly_map
from pack_exp import pack_experiment


def fit_eval_padim_hw(tr_f: np.ndarray, cal_f: np.ndarray, te_f: np.ndarray, out_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    n, c, h, w = tr_f.shape
    rng = np.random.default_rng(0)
    ch_idx = np.sort(rng.choice(c, size=min(128, c), replace=False))
    tr = tr_f[:, ch_idx].reshape(n, len(ch_idx), h * w)
    mean = tr.mean(axis=0)
    reg = 0.01 * np.eye(len(ch_idx), dtype=np.float64)
    inv_covs = []
    for pos in range(h * w):
        x = tr[:, :, pos].astype(np.float64) - mean[:, pos][None, :]
        cov = (x.T @ x) / max(1, n - 1) + reg
        inv_covs.append(np.linalg.inv(cov))
    inv_covs = np.stack(inv_covs, axis=0)
    state_mb = float((h * w * len(ch_idx) + h * w * len(ch_idx) ** 2) * 4 / (1024.0 ** 2))

    def score(feats: np.ndarray):
        m = feats.shape[0]
        maps = []
        for i in range(0, m, 64):
            sub = feats[i : i + 64, ch_idx].reshape(-1, len(ch_idx), h * w).astype(np.float64)
            diff = sub - mean[None, :, :]
            d_sq = np.einsum("mcp,pcd,mdp->mp", diff, inv_covs, diff)
            d_map = np.sqrt(np.maximum(0.0, d_sq)).reshape(-1, 1, h, w).astype(np.float32)
            up = smooth_anomaly_map(torch.from_numpy(d_map), target_size=out_hw, sigma=4.0)
            maps.append(up.squeeze(1).numpy())
        maps_np = np.concatenate(maps, axis=0)
        sc = anomaly_map_to_image_score(torch.from_numpy(maps_np).unsqueeze(1), top_frac=0.01).numpy()
        return sc, maps_np

    cal_sc, _ = score(cal_f)
    te_sc, te_maps = score(te_f)
    return cal_sc, te_sc, te_maps, state_mb


def fit_eval_patchcore_hw(tr_f: np.ndarray, cal_f: np.ndarray, te_f: np.ndarray, out_hw: tuple[int, int], coreset_ratio: float = 0.05, max_coreset: int = 4096, seed: int = 42):
    n, c, h, w = tr_f.shape
    bank = F.normalize(torch.from_numpy(tr_f.transpose(0, 2, 3, 1).reshape(-1, c).astype(np.float32)), dim=1)
    rng = np.random.default_rng(seed)
    m_keep = max(256, min(max_coreset, int(round(bank.shape[0] * coreset_ratio))))
    idx = rng.choice(bank.shape[0], size=m_keep, replace=False)
    coreset = bank[idx]
    state_mb = float(coreset.numel() * 4 / (1024.0 ** 2))

    def score(feats: np.ndarray):
        m = feats.shape[0]
        maps = []
        for i in range(0, m, 32):
            q = F.normalize(torch.from_numpy(feats[i : i + 32].transpose(0, 2, 3, 1).reshape(-1, c).astype(np.float32)), dim=1)
            sim = torch.matmul(q, coreset.T)
            min_dist = 1.0 - sim.max(dim=1).values
            d_map = min_dist.view(-1, 1, h, w)
            up = smooth_anomaly_map(d_map, target_size=out_hw, sigma=4.0)
            maps.append(up.squeeze(1).numpy())
        maps_np = np.concatenate(maps, axis=0)
        sc = anomaly_map_to_image_score(torch.from_numpy(maps_np).unsqueeze(1), top_frac=0.01).numpy()
        return sc, maps_np

    cal_sc, _ = score(cal_f)
    te_sc, te_maps = score(te_f)
    return cal_sc, te_sc, te_maps, state_mb, m_keep


def main() -> None:
    configure_local_caches()
    torch.set_num_threads(4)
    run_dir = EXP_ROOT / "runs" / "exp_19_ksdd2_448_baselines"
    for sub in ["metrics", "logs"]:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    cdir = EXP_ROOT / "feature_cache" / "kolektorsdd2_448x168"
    tr = np.load(cdir / "ksdd2_train_seed42.npz")
    ca = np.load(cdir / "ksdd2_cal_seed42.npz")
    te = np.load(cdir / "ksdd2_test_seed42.npz")
    tr_f = tr["features"].astype(np.float32)
    ca_f = ca["features"].astype(np.float32)
    te_f = te["features"].astype(np.float32)
    te_y = te["labels"]
    te_m = te["masks"]
    out_hw = (448, 168)
    print(f"[448x168 baselines] tr={tr_f.shape} ca={ca_f.shape} te={te_f.shape}", flush=True)

    res = {"resolution": "448x168", "seed": 42}

    t0 = time.perf_counter()
    p_cal, p_te, p_maps, p_mb = fit_eval_padim_hw(tr_f, ca_f, te_f, out_hw)
    p_met = evaluate_anomaly_predictions(te_y, p_te, te_m, p_maps)
    p_met["state_mb_per_class"] = p_mb
    p_met["elapsed_s"] = float(time.perf_counter() - t0)
    res["padim_d128_448x168"] = p_met
    print(f"[PaDiM 448x168] ImgAUC={p_met['image_auroc']:.4f} ImgAP={p_met['image_ap']:.4f} F1={p_met['image_f1_max']:.4f} PixAP={p_met['pixel_ap']:.4f} AUPRO={p_met['aupro_030']:.4f} Mem={p_mb:.2f}MB ({p_met['elapsed_s']:.1f}s)", flush=True)


    t0 = time.perf_counter()
    c_cal, c_te, c_maps, c_mb, m_keep = fit_eval_patchcore_hw(tr_f, ca_f, te_f, out_hw, coreset_ratio=0.05, max_coreset=4096, seed=42)
    c_met = evaluate_anomaly_predictions(te_y, c_te, te_m, c_maps)
    c_met["state_mb_per_class"] = c_mb
    c_met["coreset_size"] = int(m_keep)
    c_met["elapsed_s"] = float(time.perf_counter() - t0)
    res["patchcore_4096_448x168"] = c_met
    print(f"[PatchCore 448x168] ImgAUC={c_met['image_auroc']:.4f} ImgAP={c_met['image_ap']:.4f} F1={c_met['image_f1_max']:.4f} PixAP={c_met['pixel_ap']:.4f} AUPRO={c_met['aupro_030']:.4f} Mem={c_mb:.2f}MB ({c_met['elapsed_s']:.1f}s)", flush=True)

    (run_dir / "metrics" / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (run_dir / "MANIFEST.md").write_text("# exp_19_ksdd2_448_baselines\n- Same-resolution PaDiM (d=128) and PatchCore on KolektorSDD2 448x168 (seed=42).\n", encoding="utf-8")
    (run_dir / "logs" / "stdout.log").write_text("Completed exp_19_ksdd2_448_baselines.", encoding="utf-8")
    pack_experiment(run_dir, note="Same-resolution 448x168 PaDiM and PatchCore baselines on KolektorSDD2")


if __name__ == "__main__":
    main()
