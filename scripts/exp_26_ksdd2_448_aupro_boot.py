import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from env_paths import configure_local_caches
from exp_19b_ksdd2_448_baselines_3seed import fast_padim_hw, patchcore_hw
from metrics_pixel import compute_aupro
from model import WaveletReconHead, anomaly_map_to_image_score, smooth_anomaly_map


def infer_head(ckpt_p: Path, te_f: torch.Tensor, te_w: torch.Tensor | None, use_wav: bool) -> np.ndarray:
    head = WaveletReconHead(
        384, 18, 192, bottleneck_type="linear_attn", use_wavelet=use_wav,
        wav_fusion_mode="mse", wav_weight=0.35 if use_wav else 0.0, wav_hw=(112, 42),
    ).eval()
    head.load_state_dict(torch.load(ckpt_p, map_location="cpu"))
    maps = []
    with torch.no_grad():
        for i in range(0, te_f.shape[0], 32):
            o = head(te_f[i : i + 32], wav_target=te_w[i : i + 32] if use_wav else None)
            am = smooth_anomaly_map(o["amap"], target_size=(448, 168), sigma=4.0)
            maps.append(am.squeeze(1).numpy())
    return np.concatenate(maps, axis=0)


def precompute_region_stats(maps: np.ndarray, masks: np.ndarray, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_img = masks.shape[0]
    n_t = thresholds.size

    neg_masks = masks == 0
    neg_counts = neg_masks.sum(axis=(1, 2)).astype(np.float64)
    fp_mat = np.zeros((n_img, n_t), dtype=np.float64)
    pro_sum_mat = np.zeros((n_img, n_t), dtype=np.float64)
    reg_counts = np.zeros(n_img, dtype=np.float64)

    for i in range(n_img):
        am = maps[i]

        neg_scores = np.sort(am[neg_masks[i]])
        idx = np.searchsorted(neg_scores, thresholds, side="left")
        fp_mat[i] = neg_scores.size - idx
        if masks[i].sum() > 0:
            labeled, n_reg = ndimage.label(masks[i] > 0, structure=np.ones((3, 3)))
            reg_counts[i] = float(n_reg)
            for r in range(1, n_reg + 1):
                r_scores = np.sort(am[labeled == r])
                r_idx = np.searchsorted(r_scores, thresholds, side="left")
                pro_sum_mat[i] += (r_scores.size - r_idx) / float(r_scores.size)
    return fp_mat, neg_counts, pro_sum_mat, reg_counts


def aupro_from_stats(fp_mat, neg_counts, pro_sum_mat, reg_counts, idx: np.ndarray, fpr_limit: float = 0.30) -> float:
    fpr = fp_mat[idx].sum(axis=0) / max(1.0, neg_counts[idx].sum())
    pro = pro_sum_mat[idx].sum(axis=0) / max(1.0, reg_counts[idx].sum())

    order = np.argsort(fpr)
    fpr_s, pro_s = fpr[order], pro[order]
    mask = fpr_s <= fpr_limit
    if mask.sum() < 2:
        return 0.0
    fpr_c, pro_c = fpr_s[mask], pro_s[mask]
    return float(np.trapezoid(pro_c, fpr_c) / fpr_limit)


def precompute_def_pix_ap_bins(maps_def: np.ndarray, masks_def: np.ndarray, n_bins: int = 2048) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo, hi = float(maps_def.min()), float(maps_def.max())
    edges = np.linspace(lo, hi + 1e-12, n_bins + 1)
    pos_h = np.zeros((maps_def.shape[0], n_bins), dtype=np.int64)
    neg_h = np.zeros((maps_def.shape[0], n_bins), dtype=np.int64)
    for i in range(maps_def.shape[0]):
        m = masks_def[i] > 0
        pos_h[i] = np.histogram(maps_def[i][m], bins=edges)[0]
        neg_h[i] = np.histogram(maps_def[i][~m], bins=edges)[0]
    return pos_h, neg_h


def ap_from_bins(pos_h: np.ndarray, neg_h: np.ndarray, idx: np.ndarray) -> float:
    p = pos_h[idx].sum(axis=0)[::-1].astype(np.float64)
    n = neg_h[idx].sum(axis=0)[::-1].astype(np.float64)
    tp = np.cumsum(p)
    fp = np.cumsum(n)
    tot_p = tp[-1]
    if tot_p <= 0:
        return 0.0
    rec = tp / tot_p
    prec = tp / np.maximum(tp + fp, 1e-12)
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def main() -> None:
    t0 = time.perf_counter()
    configure_local_caches()
    torch.set_num_threads(4)
    seed = 42
    cdir = EXP_ROOT / "feature_cache" / "kolektorsdd2_448x168"
    art = EXP_ROOT / "runs" / "exp_22_ksdd2_448_bootstrap" / "artifacts"
    out_p = EXP_ROOT / "runs" / "exp_22_ksdd2_448_bootstrap" / "metrics" / "bootstrap_448_seed42_upgraded.json"

    tr_f = np.load(cdir / f"ksdd2_train_seed{seed}.npz")["features"].astype(np.float32)
    te = np.load(cdir / f"ksdd2_test_seed{seed}.npz")
    te_f, te_w = torch.from_numpy(te["features"].astype(np.float32)), torch.from_numpy(te["wav_targets"].astype(np.float32))
    te_y, te_m = te["labels"], te["masks"]

    wav_maps = infer_head(art / "wav_448x168_seed42_head.pt", te_f, te_w, True)
    nw_maps = infer_head(art / "nowav_448x168_seed42_head.pt", te_f, None, False)
    _, pad_maps, _ = fast_padim_hw(tr_f, te["features"].astype(np.float32), (448, 168))
    _, pc_maps, _ = patchcore_hw(tr_f, te["features"].astype(np.float32), (448, 168), seed=seed)


    def_idx = np.where(te_y == 1)[0]
    neg_idx = np.where(te_y == 0)[0]
    n_boot = 2000
    rng = np.random.default_rng(42)
    strat_idxs = [np.concatenate([rng.choice(def_idx, len(def_idx), True), rng.choice(neg_idx, len(neg_idx), True)]) for _ in range(n_boot)]
    def_boot_idxs = [rng.choice(np.arange(len(def_idx)), len(def_idx), True) for _ in range(n_boot)]


    all_models = {"wav": wav_maps, "nowav": nw_maps, "padim": pad_maps, "patchcore": pc_maps}
    aupro_stats = {}
    def_bins = {}
    full_bins = {}
    obs = {}
    for k, mp in all_models.items():
        ts = np.quantile(mp.reshape(-1), np.linspace(0.50, 0.9999, 250))
        ts = np.unique(np.concatenate([[mp.min()], ts, [mp.max() + 1e-6]]))
        aupro_stats[k] = precompute_region_stats(mp, te_m, ts)
        def_bins[k] = precompute_def_pix_ap_bins(mp[def_idx], te_m[def_idx], n_bins=2048)
        full_bins[k] = precompute_def_pix_ap_bins(mp, te_m, n_bins=2048)
        exact_pro = compute_aupro(te_m, mp, max_fpr=0.30)
        exact_fap = average_precision_score(te_m.reshape(-1), mp.reshape(-1))
        exact_dap = average_precision_score(te_m[def_idx].reshape(-1), mp[def_idx].reshape(-1))
        obs[k] = {"aupro_exact": float(exact_pro), "full_pix_ap_exact": float(exact_fap), "def_pix_ap_exact": float(exact_dap),
                  "aupro_grid": aupro_from_stats(*aupro_stats[k], np.arange(len(te_y)))}
        print(f"[OBS {k:10s}] full_pix_ap={exact_fap:.4f} def_pix_ap={exact_dap:.4f} aupro_exact={exact_pro:.4f} (grid={obs[k]['aupro_grid']:.4f})", flush=True)

    def summarize(arr):
        a = np.asarray(arr, dtype=np.float64)
        lo, hi = np.percentile(a, [2.5, 97.5])
        p = min(1.0, float(2.0 * min(np.mean(a <= 0.0), np.mean(a >= 0.0))))
        return {"delta": float(a.mean()), "ci95": [float(lo), float(hi)], "p_two_sided": p}

    pairs = [("wav", "padim"), ("wav", "patchcore"), ("wav", "nowav")]
    out = {"seed": seed, "n_boot": n_boot, "obs": obs, "comparisons": {}}
    for a, b in pairs:
        d_full_ap = [ap_from_bins(*full_bins[a], idx) - ap_from_bins(*full_bins[b], idx) for idx in strat_idxs]
        d_def_ap = [ap_from_bins(*def_bins[a], idx) - ap_from_bins(*def_bins[b], idx) for idx in def_boot_idxs]
        d_pro = [aupro_from_stats(*aupro_stats[a], idx) - aupro_from_stats(*aupro_stats[b], idx) for idx in strat_idxs]
        s_fa = summarize(d_full_ap); s_fa["obs_delta"] = obs[a]["full_pix_ap_exact"] - obs[b]["full_pix_ap_exact"]
        s_da = summarize(d_def_ap); s_da["obs_delta"] = obs[a]["def_pix_ap_exact"] - obs[b]["def_pix_ap_exact"]
        s_pr = summarize(d_pro); s_pr["obs_delta"] = obs[a]["aupro_exact"] - obs[b]["aupro_exact"]
        out["comparisons"][f"{a}_vs_{b}"] = {"full_pix_ap_2000": s_fa, "def_pix_ap_2000": s_da, "aupro_2000": s_pr}
        print(f"[{a}_vs_{b}] full_pix_ap={s_fa['obs_delta']:+.4f} {s_fa['ci95']} p={s_fa['p_two_sided']:.4f} | def_pix_ap={s_da['obs_delta']:+.4f} p={s_da['p_two_sided']:.4f} | aupro={s_pr['obs_delta']:+.4f} p={s_pr['p_two_sided']:.4f}", flush=True)

    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_p} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
