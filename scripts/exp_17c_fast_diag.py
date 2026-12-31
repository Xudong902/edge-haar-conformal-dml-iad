import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from env_paths import configure_local_caches
from model import WaveletReconHead, anomaly_map_to_image_score, smooth_anomaly_map
from pack_exp import pack_experiment
from run_ksdd2_baselines import fit_eval_patchcore


def exact_sc_threshold(cal_scores: np.ndarray, alpha: float) -> tuple[float, int, bool]:
    s = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = s.size
    k_raw = math.ceil((n + 1) * (1.0 - alpha) - 1e-12)
    return float(s[min(n, max(1, k_raw)) - 1]), int(min(n, max(1, k_raw))), bool(k_raw <= n)


def fast_padim_scores(tr_f: np.ndarray, cal_f: np.ndarray, te_f: np.ndarray, img_size: int = 224) -> tuple[np.ndarray, np.ndarray]:
    n, c, h, w = tr_f.shape
    p = h * w
    rng = np.random.default_rng(0)
    ch_idx = np.sort(rng.choice(c, size=min(128, c), replace=False))
    d = len(ch_idx)
    tr = torch.from_numpy(tr_f[:, ch_idx].reshape(n, d, p).astype(np.float32)).permute(2, 0, 1)
    mean = tr.mean(dim=1, keepdim=True)
    xc = tr - mean
    cov = torch.bmm(xc.transpose(1, 2), xc) / max(1, n - 1)
    cov = cov + 0.01 * torch.eye(d, dtype=torch.float32).unsqueeze(0)
    inv_cov = torch.linalg.inv(cov)
    mean_p = mean.squeeze(1)

    def score(feats: np.ndarray) -> np.ndarray:
        m = feats.shape[0]
        scs = []
        for i in range(0, m, 64):
            sub = torch.from_numpy(feats[i : i + 64, ch_idx].reshape(-1, d, p).astype(np.float32)).permute(2, 0, 1)
            diff = sub - mean_p.unsqueeze(1)
            tmp = torch.bmm(diff, inv_cov)
            d2 = (tmp * diff).sum(dim=-1).clamp_min(0.0).sqrt()
            d_map = d2.T.view(-1, 1, h, w)
            up = smooth_anomaly_map(d_map, target_size=img_size, sigma=4.0)
            scs.append(anomaly_map_to_image_score(up, top_frac=0.01).numpy())
        return np.concatenate(scs, axis=0)

    return score(cal_f), score(te_f)


def paired_bootstrap_delta(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    d_auc, d_ap = [], []
    for _ in range(n_boot):
        bi = np.concatenate([rng.choice(idx0, size=len(idx0), replace=True), rng.choice(idx1, size=len(idx1), replace=True)])
        yb = y[bi]
        d_auc.append(roc_auc_score(yb, s_a[bi]) - roc_auc_score(yb, s_b[bi]))
        d_ap.append(average_precision_score(yb, s_a[bi]) - average_precision_score(yb, s_b[bi]))
    da, dp = np.asarray(d_auc), np.asarray(d_ap)
    return {
        "auc_a": float(roc_auc_score(y, s_a)),
        "auc_b": float(roc_auc_score(y, s_b)),
        "delta_auc": float(roc_auc_score(y, s_a) - roc_auc_score(y, s_b)),
        "delta_auc_ci95": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
        "delta_auc_p": float(2.0 * min(np.mean(da <= 0), np.mean(da >= 0))),
        "ap_a": float(average_precision_score(y, s_a)),
        "ap_b": float(average_precision_score(y, s_b)),
        "delta_ap": float(average_precision_score(y, s_a) - average_precision_score(y, s_b)),
        "delta_ap_ci95": [float(np.percentile(dp, 2.5)), float(np.percentile(dp, 97.5))],
        "delta_ap_p": float(2.0 * min(np.mean(dp <= 0), np.mean(dp >= 0))),
    }


def main() -> None:
    configure_local_caches()
    torch.set_num_threads(4)
    run_dir = EXP_ROOT / "runs" / "exp_17_unified_calib"
    (run_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)


    mv_cdir = EXP_ROOT / "feature_cache" / "mvtec_ad"
    mv_mdir = EXP_ROOT / "runs" / "exp_06_mvtec15_linear_attn" / "metrics"
    cats = sorted({u.name.split("_seed")[0].replace("unit_", "") for u in mv_mdir.glob("unit_*.json")})
    pool_res = {}
    n_base_feas, n_pool_feas = 0, 0
    for cat in cats:
        tr_f = np.load(mv_cdir / f"{cat}_train_seed42.npz")["features"].astype(np.float32)
        va_f = np.load(mv_cdir / f"{cat}_val_seed42.npz")["features"].astype(np.float32)
        ca_f = np.load(mv_cdir / f"{cat}_cal_seed42.npz")["features"].astype(np.float32)
        te_npz = np.load(mv_cdir / f"{cat}_test_seed42.npz")
        te_f, te_y = te_npz["features"].astype(np.float32), te_npz["labels"]
        vc_f = np.concatenate([va_f, ca_f], axis=0)
        nc, nvc = len(ca_f), len(vc_f)
        if nc >= 99:
            n_base_feas += 1
        if nvc >= 99:
            n_pool_feas += 1
        sc_c, sc_te = fast_padim_scores(tr_f, ca_f, te_f)
        sc_vc, _ = fast_padim_scores(tr_f, vc_f, te_f)
        tau_c, _, _ = exact_sc_threshold(sc_c, 0.01)
        tau_vc, _, _ = exact_sc_threshold(sc_vc, 0.01)
        pv_c = (1.0 + np.sum(sc_c[None, :] >= sc_te[:, None], axis=1)) / (nc + 1.0)
        pv_vc = (1.0 + np.sum(sc_vc[None, :] >= sc_te[:, None], axis=1)) / (nvc + 1.0)
        pool_res[cat] = {
            "n_cal_only": int(nc),
            "n_val_plus_cal": int(nvc),
            "feasible_cal_only": bool(nc >= 99),
            "feasible_pooled": bool(nvc >= 99),
            "fpr_cal_only": float(np.mean(sc_te[te_y == 0] > tau_c)),
            "tpr_cal_only": float(np.mean(sc_te[te_y == 1] > tau_c)),
            "fpr_pooled": float(np.mean(sc_te[te_y == 0] > tau_vc)),
            "tpr_pooled": float(np.mean(sc_te[te_y == 1] > tau_vc)),
            "pval_tpr_cal_only": float(np.mean(pv_c[te_y == 1] <= 0.01)),
            "pval_tpr_pooled": float(np.mean(pv_vc[te_y == 1] <= 0.01)),
        }
        print(f"[Pool {cat:10s}] n={nc:2d}->{nvc:3d} feas={pool_res[cat]['feasible_pooled']} | FPR={pool_res[cat]['fpr_cal_only']:.3f}->{pool_res[cat]['fpr_pooled']:.3f} | p<=.01 TPR=0.000->{pool_res[cat]['pval_tpr_pooled']:.3f}", flush=True)


    nowav_h = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=False).eval()
    wav_h = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="mse", wav_weight=0.35).eval()
    sd = torch.randn(1, 384, 16, 16)
    id_ = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        for _ in range(20):
            nowav_h(sd)
            wav_h(sd, img=id_)
        t0 = time.perf_counter()
        for _ in range(200):
            nowav_h(sd)
        ms_nw = (time.perf_counter() - t0) * 1000.0 / 200.0
        t0 = time.perf_counter()
        for _ in range(200):
            wav_h(sd, img=id_)
        ms_w = (time.perf_counter() - t0) * 1000.0 / 200.0
    print(f"[Scorer CPU 4t] No-Wav={ms_nw:.2f}ms (params={sum(p.numel() for p in nowav_h.parameters())}) | Wav={ms_w:.2f}ms", flush=True)


    ks_cdir = EXP_ROOT / "feature_cache" / "kolektorsdd2"
    ks_tr_f = np.load(ks_cdir / "kolektorsdd2_train_seed42.npz")["features"].astype(np.float32)
    ks_ca_f = np.load(ks_cdir / "kolektorsdd2_cal_seed42.npz")["features"].astype(np.float32)
    ks_te_npz = np.load(ks_cdir / "kolektorsdd2_test_seed42.npz")
    ks_te_f, ks_te_y = ks_te_npz["features"].astype(np.float32), ks_te_npz["labels"]
    _, p_te = fast_padim_scores(ks_tr_f, ks_ca_f, ks_te_f)
    _, c_te, _ = fit_eval_patchcore(ks_tr_f, ks_ca_f, ks_te_f, 224, coreset_ratio=0.05, seed=42)
    ks_rows = list(csv.DictReader((EXP_ROOT / "runs/exp_03_ksdd2_linear_attn/metrics/per_sample_kolektorsdd2_seed42.csv").open(encoding="utf-8")))
    s_wav = np.array([float(r["score"]) for r in ks_rows])
    y_wav = np.array([int(r["label"]) for r in ks_rows])
    nw_csv = EXP_ROOT / "runs/exp_08_ksdd2_linear_attn_nowav/metrics/per_sample_kolektorsdd2_seed42.csv"
    s_nw = np.array([float(r["score"]) for r in csv.DictReader(nw_csv.open(encoding="utf-8"))])

    pairs = {
        "wav_vs_nowav_linattn_224": paired_bootstrap_delta(y_wav, s_wav, s_nw),
        "wav_vs_padim_224": paired_bootstrap_delta(y_wav, s_wav, p_te),
        "wav_vs_patchcore_224": paired_bootstrap_delta(y_wav, s_wav, c_te),
    }
    for k, v in pairs.items():
        print(f"[Boot {k:24s}] dAUC={v['delta_auc']:+.4f} CI={v['delta_auc_ci95']} p={v['delta_auc_p']:.4g} | dAP={v['delta_ap']:+.4f} p={v['delta_ap_p']:.4g}", flush=True)


    mv_adir = EXP_ROOT / "runs" / "exp_06_mvtec15_linear_attn" / "artifacts"
    ks_ckpt = EXP_ROOT / "runs" / "exp_03_ksdd2_linear_attn" / "artifacts" / "kolektorsdd2_seed42_head.pt"
    val_ratios = {}
    with torch.no_grad():
        kh = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="mse", wav_weight=0.35).eval()
        kh.load_state_dict(torch.load(ks_ckpt, map_location="cpu"))
        vf = torch.from_numpy(np.load(ks_cdir / "kolektorsdd2_val_seed42.npz")["features"].astype(np.float32))
        vw = torch.from_numpy(np.load(ks_cdir / "kolektorsdd2_val_wav_seed42.npz")["wav_targets"].astype(np.float32))
        vo = kh(vf, wav_target=vw)
        vs = F.interpolate(vo["sem_err"], size=vo["wav_err"].shape[-2:], mode="bilinear", align_corners=False)
        val_ratios["kolektorsdd2"] = {
            "mu_sem": float(vs.mean()), "sd_sem": float(vs.std()),
            "mu_wav_mse": float(vo["wav_err"].mean()), "sd_wav_mse": float(vo["wav_err"].std()),
            "ratio_mu_mse_sem": float(vo["wav_err"].mean() / vs.mean()),
            "ratio_sd_mse_sem": float(vo["wav_err"].std() / vs.std()),
        }
        for cat in cats:
            h = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="zscore_cosine", wav_weight=0.25).eval()
            h.load_state_dict(torch.load(mv_adir / f"{cat}_seed42_head.pt", map_location="cpu"))
            vf = torch.from_numpy(np.load(mv_cdir / f"{cat}_val_seed42.npz")["features"].astype(np.float32))
            vw = torch.from_numpy(np.load(mv_cdir / f"{cat}_val_wav_seed42.npz")["wav_targets"].astype(np.float32))
            vo = h(vf, wav_target=vw)
            vs = F.interpolate(vo["sem_err"], size=vo["wav_err"].shape[-2:], mode="bilinear", align_corners=False)
            raw_mse = torch.mean((vo["pred_wav"] - vw) ** 2, dim=1, keepdim=True)
            val_ratios[cat] = {
                "mu_sem": float(vs.mean()), "sd_sem": float(vs.std()),
                "mu_wav_cos": float(vo["wav_err"].mean()), "sd_wav_cos": float(vo["wav_err"].std()),
                "mu_wav_mse": float(raw_mse.mean()), "sd_wav_mse": float(raw_mse.std()),
                "ratio_mu_mse_sem": float(raw_mse.mean() / vs.mean()),
                "ratio_sd_mse_sem": float(raw_mse.std() / vs.std()),
                "ratio_mu_cos_sem": float(vo["wav_err"].mean() / vs.mean()),
                "ratio_sd_cos_sem": float(vo["wav_err"].std() / vs.std()),
            }

    out = {
        "val_cal_pooling_padim": {
            "n_feasible_cal_only": n_base_feas,
            "n_feasible_pooled": n_pool_feas,
            "mean_fpr_cal_only": float(np.mean([v["fpr_cal_only"] for v in pool_res.values()])),
            "mean_fpr_pooled": float(np.mean([v["fpr_pooled"] for v in pool_res.values()])),
            "mean_pval_tpr_newly_feasible": float(np.mean([v["pval_tpr_pooled"] for v in pool_res.values() if v["feasible_pooled"]])),
            "per_category": pool_res,
        },
        "cpu_4t_scorer_latency": {
            "nowav_linattn_params": int(sum(p.numel() for p in nowav_h.parameters())),
            "nowav_linattn_mb": float(sum(p.numel() for p in nowav_h.parameters()) * 4 / (1024.0 ** 2)),
            "nowav_linattn_cpu_4t_ms": float(ms_nw),
            "wav_linattn_cpu_4t_ms": float(ms_w),
        },
        "ksdd2_paired_bootstrap_seed42": pairs,
        "val_only_fusion_ratios_16ds": val_ratios,
    }
    (run_dir / "metrics" / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (run_dir / "MANIFEST.md").write_text("# exp_17_unified_calib\n- Val+Cal pooling, No-Wav scorer latency, KSDD2 paired bootstrap, 16-dataset Val-only fusion ratios.\n", encoding="utf-8")
    (run_dir / "logs" / "stdout.log").write_text("Completed exp_17c.", encoding="utf-8")
    pack_experiment(run_dir, note="Val+Cal pooling, scorer latency, KSDD2 bootstrap, and 16-dataset Val-only fusion ratios")


if __name__ == "__main__":
    main()
