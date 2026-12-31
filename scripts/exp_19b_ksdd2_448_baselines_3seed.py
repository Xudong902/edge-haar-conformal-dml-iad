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

from env_paths import configure_local_caches
from metrics_pixel import evaluate_anomaly_predictions
from model import anomaly_map_to_image_score, smooth_anomaly_map
from pack_exp import pack_experiment


def fast_padim_hw(tr_f: np.ndarray, te_f: np.ndarray, out_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, float]:
    n, c, h, w = tr_f.shape
    p = h * w
    rng = np.random.default_rng(0)
    ch_idx = np.sort(rng.choice(c, size=min(128, c), replace=False))
    d = len(ch_idx)
    tr = torch.from_numpy(tr_f[:, ch_idx].reshape(n, d, p).astype(np.float32)).permute(2, 0, 1)
    mean = tr.mean(dim=1, keepdim=True)
    xc = tr - mean
    cov = torch.bmm(xc.transpose(1, 2), xc) / max(1, n - 1) + 0.01 * torch.eye(d).unsqueeze(0)
    inv_cov = torch.linalg.inv(cov)
    mean_p = mean.squeeze(1)
    state_mb = float((p * d + p * d * d) * 4 / (1024.0 ** 2))

    maps = []
    for i in range(0, te_f.shape[0], 64):
        sub = torch.from_numpy(te_f[i : i + 64, ch_idx].reshape(-1, d, p).astype(np.float32)).permute(2, 0, 1)
        diff = sub - mean_p.unsqueeze(1)
        d2 = (torch.bmm(diff, inv_cov) * diff).sum(dim=-1).clamp_min(0.0).sqrt()
        d_map = d2.T.view(-1, 1, h, w)
        up = smooth_anomaly_map(d_map, target_size=out_hw, sigma=4.0)
        maps.append(up.squeeze(1).numpy())
    maps_np = np.concatenate(maps, axis=0)
    sc = anomaly_map_to_image_score(torch.from_numpy(maps_np).unsqueeze(1), top_frac=0.01).numpy()
    return sc, maps_np, state_mb


def patchcore_hw(tr_f: np.ndarray, te_f: np.ndarray, out_hw: tuple[int, int], seed: int, coreset_ratio: float = 0.05, max_coreset: int = 4096) -> tuple[np.ndarray, np.ndarray, float]:
    n, c, h, w = tr_f.shape
    bank = F.normalize(torch.from_numpy(tr_f.transpose(0, 2, 3, 1).reshape(-1, c).astype(np.float32)), dim=1)
    rng = np.random.default_rng(seed)
    m_keep = max(256, min(max_coreset, int(round(bank.shape[0] * coreset_ratio))))
    coreset = bank[rng.choice(bank.shape[0], size=m_keep, replace=False)]
    state_mb = float(coreset.numel() * 4 / (1024.0 ** 2))
    maps = []
    for i in range(0, te_f.shape[0], 32):
        q = F.normalize(torch.from_numpy(te_f[i : i + 32].transpose(0, 2, 3, 1).reshape(-1, c).astype(np.float32)), dim=1)
        min_dist = 1.0 - torch.matmul(q, coreset.T).max(dim=1).values
        up = smooth_anomaly_map(min_dist.view(-1, 1, h, w), target_size=out_hw, sigma=4.0)
        maps.append(up.squeeze(1).numpy())
    maps_np = np.concatenate(maps, axis=0)
    sc = anomaly_map_to_image_score(torch.from_numpy(maps_np).unsqueeze(1), top_frac=0.01).numpy()
    return sc, maps_np, state_mb


def main() -> None:
    configure_local_caches()
    torch.set_num_threads(6)
    run_dir = EXP_ROOT / "runs" / "exp_19_ksdd2_448_baselines"
    (run_dir / "metrics").mkdir(parents=True, exist_ok=True)
    cdir = EXP_ROOT / "feature_cache" / "kolektorsdd2_448x168"
    out_hw = (448, 168)


    prev = json.loads((run_dir / "metrics" / "summary.json").read_text(encoding="utf-8"))
    res = {
        "resolution": "448x168",
        "padim_d128": {"seed_42": prev["padim_d128_448x168"]},
        "patchcore_4096": {"seed_42": prev["patchcore_4096_448x168"]},
    }
    for seed in [100, 2026]:
        tr_f = np.load(cdir / f"ksdd2_train_seed{seed}.npz")["features"].astype(np.float32)
        te = np.load(cdir / f"ksdd2_test_seed{seed}.npz")
        te_f, te_y, te_m = te["features"].astype(np.float32), te["labels"], te["masks"]

        t0 = time.perf_counter()
        p_te, p_maps, p_mb = fast_padim_hw(tr_f, te_f, out_hw)
        pm = evaluate_anomaly_predictions(te_y, p_te, te_m, p_maps)
        pm["state_mb_per_class"] = p_mb
        pm["elapsed_s"] = float(time.perf_counter() - t0)
        res["padim_d128"][f"seed_{seed}"] = pm
        print(f"[PaDiM 448 s={seed}] ImgAUC={pm['image_auroc']:.4f} ImgAP={pm['image_ap']:.4f} F1={pm['image_f1_max']:.4f} PixAP={pm['pixel_ap']:.4f} AUPRO={pm['aupro_030']:.4f} ({pm['elapsed_s']:.1f}s)", flush=True)

        t0 = time.perf_counter()
        c_te, c_maps, c_mb = patchcore_hw(tr_f, te_f, out_hw, seed=seed)
        cm = evaluate_anomaly_predictions(te_y, c_te, te_m, c_maps)
        cm["state_mb_per_class"] = c_mb
        cm["elapsed_s"] = float(time.perf_counter() - t0)
        res["patchcore_4096"][f"seed_{seed}"] = cm
        print(f"[PatchC 448 s={seed}] ImgAUC={cm['image_auroc']:.4f} ImgAP={cm['image_ap']:.4f} F1={cm['image_f1_max']:.4f} PixAP={cm['pixel_ap']:.4f} AUPRO={cm['aupro_030']:.4f} ({cm['elapsed_s']:.1f}s)", flush=True)

    (run_dir / "metrics" / "summary_3seed.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    pack_experiment(run_dir, note="Full 3-seed same-resolution 448x168 PaDiM and PatchCore baselines on KolektorSDD2")


if __name__ == "__main__":
    main()
