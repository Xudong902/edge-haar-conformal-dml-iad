import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from env_paths import configure_local_caches
from exp_19b_ksdd2_448_baselines_3seed import fast_padim_hw, patchcore_hw
from metrics_pixel import evaluate_anomaly_predictions
from model import WaveletReconHead, anomaly_map_to_image_score, hard_mining_cosine_loss, smooth_anomaly_map


def f1_max(y: np.ndarray, s: np.ndarray) -> float:
    p, r, _ = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(np.max(f))


def paired_stratified_bootstrap(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    d_auc, d_ap, d_f1 = [], [], []
    obs_auc = float(roc_auc_score(y, s_a) - roc_auc_score(y, s_b))
    obs_ap = float(average_precision_score(y, s_a) - average_precision_score(y, s_b))
    obs_f1 = float(f1_max(y, s_a) - f1_max(y, s_b))
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        yb = y[idx]
        d_auc.append(roc_auc_score(yb, s_a[idx]) - roc_auc_score(yb, s_b[idx]))
        d_ap.append(average_precision_score(yb, s_a[idx]) - average_precision_score(yb, s_b[idx]))
        d_f1.append(f1_max(yb, s_a[idx]) - f1_max(yb, s_b[idx]))

    def pack(obs: float, arr: list[float]) -> dict:
        a = np.asarray(arr, dtype=np.float64)
        lo, hi = np.percentile(a, [2.5, 97.5])
        p_two = float(2.0 * min(np.mean(a <= 0.0), np.mean(a >= 0.0)))
        return {"delta": obs, "ci95": [float(lo), float(hi)], "p_two_sided": min(1.0, p_two)}

    return {"img_auc": pack(obs_auc, d_auc), "img_ap": pack(obs_ap, d_ap), "f1_max": pack(obs_f1, d_f1)}


def train_and_infer_448(cdir: Path, seed: int, use_wavelet: bool, out_dir: Path, epochs: int = 25, batch_size: int = 16) -> tuple[np.ndarray, np.ndarray, dict, np.ndarray, np.ndarray]:
    tr = np.load(cdir / f"ksdd2_train_seed{seed}.npz")
    val = np.load(cdir / f"ksdd2_val_seed{seed}.npz")
    te = np.load(cdir / f"ksdd2_test_seed{seed}.npz")
    tr_f = torch.from_numpy(tr["features"].astype(np.float32))
    val_f = torch.from_numpy(val["features"].astype(np.float32))
    te_f = torch.from_numpy(te["features"].astype(np.float32))
    tr_w = torch.from_numpy(tr["wav_targets"].astype(np.float32)) if use_wavelet else None
    val_w = torch.from_numpy(val["wav_targets"].astype(np.float32)) if use_wavelet else None
    te_w = torch.from_numpy(te["wav_targets"].astype(np.float32)) if use_wavelet else None
    te_y, te_m = te["labels"], te["masks"]

    tag = "wav" if use_wavelet else "nowav"
    ckpt_p = out_dir / f"{tag}_448x168_seed{seed}_head.pt"
    head = WaveletReconHead(
        sem_dim=384, wav_dim=18, hidden_dim=192, bottleneck_type="linear_attn",
        use_wavelet=use_wavelet, wav_fusion_mode="mse",
        wav_weight=0.35 if use_wavelet else 0.0, wav_hw=(112, 42),
    )
    if ckpt_p.exists():
        head.load_state_dict(torch.load(ckpt_p, map_location="cpu"))
    else:
        torch.manual_seed(seed)
        np.random.seed(seed)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
        best_v, best_st = 1e9, None
        n_tr = tr_f.shape[0]
        t0 = time.perf_counter()
        for ep in range(epochs):
            head.train()
            perm = torch.randperm(n_tr)
            for i in range(0, n_tr, batch_size):
                idx = perm[i : i + batch_size]
                opt.zero_grad()
                out = head(tr_f[idx], wav_target=tr_w[idx] if use_wavelet else None)
                loss = hard_mining_cosine_loss(out, top_frac=0.10, wav_loss_w=0.50)
                loss.backward()
                opt.step()
            head.eval()
            with torch.no_grad():
                vl = float(hard_mining_cosine_loss(head(val_f, wav_target=val_w if use_wavelet else None), top_frac=0.10, wav_loss_w=0.50).item())
            if vl < best_v:
                best_v = vl
                best_st = {k: v.cpu().clone() for k, v in head.state_dict().items()}
        torch.save(best_st, ckpt_p)
        head.load_state_dict(best_st)
        print(f"[TRAINED {tag} 448x168 s={seed}] {time.perf_counter()-t0:.1f}s best_vl={best_v:.4f}", flush=True)

    head.eval()
    sc_l, m_l = [], []
    with torch.no_grad():
        for i in range(0, te_f.shape[0], 32):
            o = head(te_f[i : i + 32], wav_target=te_w[i : i + 32] if use_wavelet else None)
            am = smooth_anomaly_map(o["amap"], target_size=(448, 168), sigma=4.0)
            sc_l.append(anomaly_map_to_image_score(am, top_frac=0.01).numpy())
            m_l.append(am.squeeze(1).numpy())
    scores = np.concatenate(sc_l, axis=0)
    maps = np.concatenate(m_l, axis=0)
    met = evaluate_anomaly_predictions(te_y, scores, te_m, maps)
    print(f"[EVAL {tag} 448x168 s={seed}] ImgAUC={met['image_auroc']:.4f} ImgAP={met['image_ap']:.4f} F1={met['image_f1_max']:.4f} PixAP={met['pixel_ap']:.4f} AUPRO={met['aupro_030']:.4f}", flush=True)
    return scores, maps, met, te_y, te_m


def main() -> None:
    configure_local_caches()
    torch.set_num_threads(6)
    seed = 42
    cdir = EXP_ROOT / "feature_cache" / "kolektorsdd2_448x168"
    out_dir = EXP_ROOT / "runs" / "exp_22_ksdd2_448_bootstrap"
    (out_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)

    wav_sc, wav_maps, wav_met, te_y, te_m = train_and_infer_448(cdir, seed, True, out_dir / "artifacts")
    nw_sc, _, nw_met, _, _ = train_and_infer_448(cdir, seed, False, out_dir / "artifacts")

    tr_f = np.load(cdir / f"ksdd2_train_seed{seed}.npz")["features"].astype(np.float32)
    te_f = np.load(cdir / f"ksdd2_test_seed{seed}.npz")["features"].astype(np.float32)
    pad_sc, pad_maps, _ = fast_padim_hw(tr_f, te_f, (448, 168))
    pad_met = evaluate_anomaly_predictions(te_y, pad_sc, te_m, pad_maps)
    print(f"[EVAL padim 448x168 s={seed}] ImgAUC={pad_met['image_auroc']:.4f} ImgAP={pad_met['image_ap']:.4f} F1={pad_met['image_f1_max']:.4f} PixAP={pad_met['pixel_ap']:.4f} AUPRO={pad_met['aupro_030']:.4f}", flush=True)

    pc_sc, pc_maps, _ = patchcore_hw(tr_f, te_f, (448, 168), seed=seed)
    pc_met = evaluate_anomaly_predictions(te_y, pc_sc, te_m, pc_maps)
    print(f"[EVAL patchcore 448x168 s={seed}] ImgAUC={pc_met['image_auroc']:.4f} ImgAP={pc_met['image_ap']:.4f} F1={pc_met['image_f1_max']:.4f} PixAP={pc_met['pixel_ap']:.4f} AUPRO={pc_met['aupro_030']:.4f}", flush=True)


    def_idx = np.where(te_y == 1)[0]
    rng = np.random.default_rng(42)
    def compute_pix_ap_subset(maps_a: np.ndarray, maps_b: np.ndarray, idxs: list[np.ndarray]) -> dict:
        obs_a = average_precision_score(te_m[def_idx].reshape(-1), maps_a[def_idx].reshape(-1))
        obs_b = average_precision_score(te_m[def_idx].reshape(-1), maps_b[def_idx].reshape(-1))
        deltas = []
        for idx in idxs:

            ya = te_m[idx].reshape(-1)
            deltas.append(
                average_precision_score(ya, maps_a[idx].reshape(-1))
                - average_precision_score(ya, maps_b[idx].reshape(-1))
            )
        arr = np.asarray(deltas, dtype=np.float64)
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p_two = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
        return {"delta": float(obs_a - obs_b), "ci95": [float(lo), float(hi)], "p_two_sided": min(1.0, p_two)}

    res = {
        "seed": seed,
        "n_boot": 2000,
        "metrics": {"wav_448": wav_met, "nowav_448": nw_met, "padim_448": pad_met, "patchcore_448": pc_met},
        "paired_bootstrap": {
            "wav_vs_padim": paired_stratified_bootstrap(te_y, wav_sc, pad_sc, 2000, 42),
            "wav_vs_patchcore": paired_stratified_bootstrap(te_y, wav_sc, pc_sc, 2000, 42),
            "wav_vs_nowav": paired_stratified_bootstrap(te_y, wav_sc, nw_sc, 2000, 42),
        },
    }

    sub_idxs = [rng.choice(def_idx, size=len(def_idx), replace=True) for _ in range(200)]
    res["paired_bootstrap"]["wav_vs_padim"]["defective_pix_ap_200boot"] = compute_pix_ap_subset(wav_maps, pad_maps, sub_idxs)
    res["paired_bootstrap"]["wav_vs_patchcore"]["defective_pix_ap_200boot"] = compute_pix_ap_subset(wav_maps, pc_maps, sub_idxs)


    np.savez_compressed(out_dir / "artifacts" / "scores_448_seed42.npz", y=te_y, wav=wav_sc, nowav=nw_sc, padim=pad_sc, patchcore=pc_sc)
    out_p = out_dir / "metrics" / "bootstrap_448_seed42.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res["paired_bootstrap"], indent=2), flush=True)
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
