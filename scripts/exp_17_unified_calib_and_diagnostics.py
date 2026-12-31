import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import beta as beta_dist, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from conformal import deng_tolerance_threshold, split_conformal_threshold
from env_paths import configure_local_caches
from model import WaveletReconHead, anomaly_map_to_image_score, smooth_anomaly_map
from pack_exp import pack_experiment
from run_ksdd2_baselines import fit_eval_padim, fit_eval_patchcore


def ieee_safe_rank(n_cal: int, alpha: float, tol: float = 1e-12) -> int:
    return int(math.ceil((n_cal + 1) * (1.0 - alpha) - tol))


def analytical_beta_stats(n_cal: int, alpha: float, delta: float = 0.05) -> dict:
    k_raw = ieee_safe_rank(n_cal, alpha)
    feasible_sc = k_raw <= n_cal
    k_eff = min(k_raw, n_cal)
    a_param = n_cal + 1 - k_eff
    b_param = k_eff
    rv = beta_dist(a_param, b_param)


    k_uni = None
    for k in range(1, n_cal + 1):
        if beta_dist.cdf(alpha, n_cal + 1 - k, k) >= 1.0 - delta:
            k_uni = k
            break
    return {
        "n_cal": int(n_cal),
        "alpha": float(alpha),
        "k_raw_ieee_safe": int(k_raw),
        "k_raw_naive": int(math.ceil((n_cal + 1) * (1.0 - alpha))),
        "k_eff": int(k_eff),
        "sc_feasible": bool(feasible_sc),
        "exact_mean_fpr": float(rv.mean()),
        "exact_std_fpr": float(rv.std()),
        "exact_p95_fpr": float(rv.ppf(0.95)),
        "exact_exceed_alpha_prob": float(1.0 - rv.cdf(alpha)),
        "exact_achieved_conf_at_alpha": float(rv.cdf(alpha)),
        "unified_delta_feasible": k_uni is not None,
        "unified_k_star": int(k_uni) if k_uni is not None else None,
        "unified_exact_mean_fpr": float((n_cal + 1 - k_uni) / (n_cal + 1)) if k_uni is not None else None,
        "unified_exceed_alpha_prob": float(1.0 - beta_dist.cdf(alpha, n_cal + 1 - k_uni, k_uni)) if k_uni is not None else None,
    }


def paired_bootstrap_delta(
    y: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    d_auc, d_ap = [], []
    for _ in range(n_boot):
        b0 = rng.choice(idx0, size=len(idx0), replace=True)
        b1 = rng.choice(idx1, size=len(idx1), replace=True)
        bi = np.concatenate([b0, b1])
        yb = y[bi]
        d_auc.append(roc_auc_score(yb, s_a[bi]) - roc_auc_score(yb, s_b[bi]))
        d_ap.append(average_precision_score(yb, s_a[bi]) - average_precision_score(yb, s_b[bi]))
    da = np.asarray(d_auc)
    dp = np.asarray(d_ap)
    p_auc = float(2.0 * min(np.mean(da <= 0), np.mean(da >= 0)))
    p_ap = float(2.0 * min(np.mean(dp <= 0), np.mean(dp >= 0)))
    return {
        "auc_a": float(roc_auc_score(y, s_a)),
        "auc_b": float(roc_auc_score(y, s_b)),
        "delta_auc": float(roc_auc_score(y, s_a) - roc_auc_score(y, s_b)),
        "delta_auc_ci95": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
        "delta_auc_p": p_auc,
        "ap_a": float(average_precision_score(y, s_a)),
        "ap_b": float(average_precision_score(y, s_b)),
        "delta_ap": float(average_precision_score(y, s_a) - average_precision_score(y, s_b)),
        "delta_ap_ci95": [float(np.percentile(dp, 2.5)), float(np.percentile(dp, 97.5))],
        "delta_ap_p": p_ap,
    }


def main() -> None:
    configure_local_caches()
    torch.set_num_threads(4)
    run_dir = EXP_ROOT / "runs" / "exp_17_unified_calib"
    for sub in ["metrics", "logs"]:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    out: dict = {}


    exp13 = json.loads((EXP_ROOT / "runs" / "exp_13_conformal_mc" / "metrics" / "summary.json").read_text(encoding="utf-8"))
    beta_vs_mc = {}
    for nc in [12, 42, 78, 150, 299, 417]:
        for alpha in [0.01, 0.05]:
            key = f"n_{nc}_a_{alpha:.2f}"
            b = analytical_beta_stats(nc, alpha, delta=0.05)
            mc = exp13["kolektorsdd2"]["mc_ncal_sweep"][f"n_{nc}"][f"alpha_{alpha:.2f}"]

            _, deng_min_n, deng_feas = deng_tolerance_threshold(np.zeros(nc), alpha=alpha, confidence=0.95)
            b["deng_min_n"] = int(deng_min_n)
            b["deng_feasible"] = bool(deng_feas)
            b["matches_deng_feasibility"] = bool(b["unified_delta_feasible"] == deng_feas)
            b["mc_mean_fpr"] = mc["rule_tau_mean_fpr"]
            b["mc_p95_fpr"] = mc["rule_tau_p95_fpr"]
            b["mc_exceed_alpha"] = mc["rule_tau_exceed_alpha_rate"]
            beta_vs_mc[key] = b
            print(
                f"[Beta vs MC n={nc:3d} a={alpha:.2f}] k_safe={b['k_raw_ieee_safe']} (naive={b['k_raw_naive']}) | "
                f"mean={b['exact_mean_fpr']:.4f}/{mc['rule_tau_mean_fpr']:.4f} "
                f"P95={b['exact_p95_fpr']:.4f}/{mc['rule_tau_p95_fpr']:.4f} "
                f"P(>a)={b['exact_exceed_alpha_prob']:.3f}/{mc['rule_tau_exceed_alpha_rate']:.3f} | "
                f"uni_feas={b['unified_delta_feasible']}",
                flush=True,
            )
    out["beta_vs_mc_ksdd2"] = beta_vs_mc


    ks_cdir = EXP_ROOT / "feature_cache" / "kolektorsdd2"
    ks_ckpt = EXP_ROOT / "runs" / "exp_03_ksdd2_linear_attn" / "artifacts" / "kolektorsdd2_seed42_head.pt"
    ks_head = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="mse", wav_weight=0.35).eval()
    ks_head.load_state_dict(torch.load(ks_ckpt, map_location="cpu"))
    with torch.no_grad():
        cf = torch.from_numpy(np.load(ks_cdir / "kolektorsdd2_cal_seed42.npz")["features"].astype(np.float32))
        cw = torch.from_numpy(np.load(ks_cdir / "kolektorsdd2_cal_wav_seed42.npz")["wav_targets"].astype(np.float32))
        cal_ks = anomaly_map_to_image_score(smooth_anomaly_map(ks_head(cf, wav_target=cw)["amap"], 224, 4.0), 0.01).numpy()
    ks_rows = list(csv.DictReader((EXP_ROOT / "runs/exp_03_ksdd2_linear_attn/metrics/per_sample_kolektorsdd2_seed42.csv").open(encoding="utf-8")))
    ks_te_g = np.array([float(r["score"]) for r in ks_rows if int(r["label"]) == 0])
    ks_te_d = np.array([float(r["score"]) for r in ks_rows if int(r["label"]) == 1])
    ks_pool = np.concatenate([cal_ks, ks_te_g])

    rng = np.random.default_rng(42)
    fpr_naive, fpr_safe = [], []
    for _ in range(1000):
        perm = rng.permutation(len(ks_pool))
        cal = np.sort(ks_pool[perm[:299]])
        te_g = ks_pool[perm[299:]]
        kn = math.ceil(300 * (1.0 - 0.01))
        ks = ieee_safe_rank(299, 0.01)
        fpr_naive.append(float(np.mean(te_g > cal[kn - 1])))
        fpr_safe.append(float(np.mean(te_g > cal[ks - 1])))
    out["ieee754_fix_n299_a001"] = {
        "naive_k": int(math.ceil(300 * (1.0 - 0.01))),
        "safe_k": int(ieee_safe_rank(299, 0.01)),
        "naive_mean_fpr": float(np.mean(fpr_naive)),
        "safe_mean_fpr": float(np.mean(fpr_safe)),
        "exact_beta_mean_safe": float((299 + 1 - 297) / 300.0),
        "exact_beta_mean_naive": float((299 + 1 - 298) / 300.0),
    }
    print(f"[IEEE-754 Fix n=299 a=0.01] naive_k={out['ieee754_fix_n299_a001']['naive_k']} FPR={np.mean(fpr_naive):.4f} vs safe_k={out['ieee754_fix_n299_a001']['safe_k']} FPR={np.mean(fpr_safe):.4f}", flush=True)


    mv_cdir = EXP_ROOT / "feature_cache" / "mvtec_ad"
    mv_adir = EXP_ROOT / "runs" / "exp_06_mvtec15_linear_attn" / "artifacts"
    mv_mdir = EXP_ROOT / "runs" / "exp_06_mvtec15_linear_attn" / "metrics"
    cats = sorted({u.name.split("_seed")[0].replace("unit_", "") for u in mv_mdir.glob("unit_*.json")})

    fusion_audit = {}
    with torch.no_grad():

        vf = torch.from_numpy(np.load(ks_cdir / "kolektorsdd2_val_seed42.npz")["features"].astype(np.float32))
        vw = torch.from_numpy(np.load(ks_cdir / "kolektorsdd2_val_wav_seed42.npz")["wav_targets"].astype(np.float32))
        vo = ks_head(vf, wav_target=vw)
        vs = F.interpolate(vo["sem_err"], size=vo["wav_err"].shape[-2:], mode="bilinear", align_corners=False)
        fusion_audit["kolektorsdd2"] = {
            "mode_trained": "mse",
            "mu_sem": float(vs.mean()), "sd_sem": float(vs.std()),
            "mu_wav": float(vo["wav_err"].mean()), "sd_wav": float(vo["wav_err"].std()),
            "ratio_mu_wav_sem": float(vo["wav_err"].mean() / vs.mean()),
            "ratio_sd_wav_sem": float(vo["wav_err"].std() / vs.std()),
        }

        ks_z_ckpt = EXP_ROOT / "runs" / "exp_07_ksdd2_linear_attn_zscore" / "artifacts" / "kolektorsdd2_seed42_head.pt"
        if ks_z_ckpt.exists():
            hz = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="zscore_cosine", wav_weight=0.25).eval()
            hz.load_state_dict(torch.load(ks_z_ckpt, map_location="cpu"))
            vo_z = hz(vf, wav_target=vw)
            vs_z = F.interpolate(vo_z["sem_err"], size=vo_z["wav_err"].shape[-2:], mode="bilinear", align_corners=False)
            fusion_audit["kolektorsdd2_zcos_exp07"] = {
                "mode_trained": "zscore_cosine",
                "mu_sem": float(vs_z.mean()), "sd_sem": float(vs_z.std()),
                "mu_wav": float(vo_z["wav_err"].mean()), "sd_wav": float(vo_z["wav_err"].std()),
                "ratio_mu_wav_sem": float(vo_z["wav_err"].mean() / vs_z.mean()),
                "ratio_sd_wav_sem": float(vo_z["wav_err"].std() / vs_z.std()),
            }

        for cat in cats:
            h = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="zscore_cosine", wav_weight=0.25).eval()
            h.load_state_dict(torch.load(mv_adir / f"{cat}_seed42_head.pt", map_location="cpu"))
            vf = torch.from_numpy(np.load(mv_cdir / f"{cat}_val_seed42.npz")["features"].astype(np.float32))
            vw = torch.from_numpy(np.load(mv_cdir / f"{cat}_val_wav_seed42.npz")["wav_targets"].astype(np.float32))
            vo = h(vf, wav_target=vw)
            vs = F.interpolate(vo["sem_err"], size=vo["wav_err"].shape[-2:], mode="bilinear", align_corners=False)
            raw_mse = torch.mean((vo["pred_wav"] - vw) ** 2, dim=1, keepdim=True)
            fusion_audit[cat] = {
                "mode_trained": "zscore_cosine",
                "mu_sem": float(vs.mean()), "sd_sem": float(vs.std()),
                "mu_wav_cos": float(vo["wav_err"].mean()), "sd_wav_cos": float(vo["wav_err"].std()),
                "mu_wav_mse": float(raw_mse.mean()), "sd_wav_mse": float(raw_mse.std()),
                "ratio_mu_mse_over_sem": float(raw_mse.mean() / vs.mean()),
                "ratio_sd_mse_over_sem": float(raw_mse.std() / vs.std()),
                "ratio_mu_cos_over_sem": float(vo["wav_err"].mean() / vs.mean()),
                "ratio_sd_cos_over_sem": float(vo["wav_err"].std() / vs.std()),
            }
            print(
                f"[ValRatio {cat:10s}] MSE/Sem: mu={fusion_audit[cat]['ratio_mu_mse_over_sem']:6.2f} sd={fusion_audit[cat]['ratio_sd_mse_over_sem']:6.2f} | "
                f"Cos/Sem: mu={fusion_audit[cat]['ratio_mu_cos_over_sem']:5.2f} sd={fusion_audit[cat]['ratio_sd_cos_over_sem']:5.2f}",
                flush=True,
            )
    print(
        f"[ValRatio {'ksdd2':10s}] MSE/Sem: mu={fusion_audit['kolektorsdd2']['ratio_mu_wav_sem']:6.2f} sd={fusion_audit['kolektorsdd2']['ratio_sd_wav_sem']:6.2f}",
        flush=True,
    )
    out["val_only_fusion_audit_16ds"] = fusion_audit


    val_cal_pool = {}
    n_cross_99_base, n_cross_99_pool = 0, 0
    for cat in cats:
        tr_f = np.load(mv_cdir / f"{cat}_train_seed42.npz")["features"].astype(np.float32)
        va_f = np.load(mv_cdir / f"{cat}_val_seed42.npz")["features"].astype(np.float32)
        ca_f = np.load(mv_cdir / f"{cat}_cal_seed42.npz")["features"].astype(np.float32)
        te_npz = np.load(mv_cdir / f"{cat}_test_seed42.npz")
        te_f, te_y = te_npz["features"].astype(np.float32), te_npz["labels"]
        vc_f = np.concatenate([va_f, ca_f], axis=0)
        n_c = len(ca_f)
        n_vc = len(vc_f)
        if n_c >= 99:
            n_cross_99_base += 1
        if n_vc >= 99:
            n_cross_99_pool += 1

        p_cal, p_te, _ = fit_eval_padim(tr_f, ca_f, te_f, 224)
        p_vc, _, _ = fit_eval_padim(tr_f, vc_f, te_f, 224)
        tau_c = split_conformal_threshold(p_cal, 0.01)
        tau_vc = split_conformal_threshold(p_vc, 0.01)

        p_cnt_c = np.sum(p_cal[None, :] >= p_te[:, None], axis=1)
        pv_c = (1.0 + p_cnt_c) / (n_c + 1.0)
        p_cnt_vc = np.sum(p_vc[None, :] >= p_te[:, None], axis=1)
        pv_vc = (1.0 + p_cnt_vc) / (n_vc + 1.0)

        b_c = analytical_beta_stats(n_c, 0.01)
        b_vc = analytical_beta_stats(n_vc, 0.01)
        val_cal_pool[cat] = {
            "n_cal_only": int(n_c),
            "n_val_plus_cal": int(n_vc),
            "feasible_a001_cal_only": bool(n_c >= 99),
            "feasible_a001_pooled": bool(n_vc >= 99),
            "exact_mean_fpr_cal_only": b_c["exact_mean_fpr"],
            "exact_mean_fpr_pooled": b_vc["exact_mean_fpr"],
            "exact_p_exceed_cal_only": b_c["exact_exceed_alpha_prob"],
            "exact_p_exceed_pooled": b_vc["exact_exceed_alpha_prob"],
            "padim_official_fpr_cal_only": float(np.mean(p_te[te_y == 0] > tau_c)),
            "padim_official_tpr_cal_only": float(np.mean(p_te[te_y == 1] > tau_c)),
            "padim_official_fpr_pooled": float(np.mean(p_te[te_y == 0] > tau_vc)),
            "padim_official_tpr_pooled": float(np.mean(p_te[te_y == 1] > tau_vc)),
            "padim_pval_tpr_cal_only": float(np.mean(pv_c[te_y == 1] <= 0.01)),
            "padim_pval_tpr_pooled": float(np.mean(pv_vc[te_y == 1] <= 0.01)),
        }
    out["val_cal_pooling_padim"] = {
        "n_classes_feasible_a001_cal_only": int(n_cross_99_base),
        "n_classes_feasible_a001_pooled": int(n_cross_99_pool),
        "mean_cal_only_fpr": float(np.mean([v["padim_official_fpr_cal_only"] for v in val_cal_pool.values()])),
        "mean_pooled_fpr": float(np.mean([v["padim_official_fpr_pooled"] for v in val_cal_pool.values()])),
        "mean_pooled_pval_tpr_on_newly_feasible": float(np.mean([v["padim_pval_tpr_pooled"] for v in val_cal_pool.values() if v["feasible_a001_pooled"]])),
        "per_category": val_cal_pool,
    }
    print(
        f"[Val+Cal Pooling PaDiM a=0.01] feasible classes: {n_cross_99_base}/15 -> {n_cross_99_pool}/15 | "
        f"mean official FPR: {out['val_cal_pooling_padim']['mean_cal_only_fpr']:.4f} -> {out['val_cal_pooling_padim']['mean_pooled_fpr']:.4f}",
        flush=True,
    )


    nowav_head = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=False).eval()
    wav_head = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="mse", wav_weight=0.35).eval()
    sem_d = torch.randn(1, 384, 16, 16)
    img_d = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        for _ in range(20):
            nowav_head(sem_d)
            wav_head(sem_d, img=img_d)
        t0 = time.perf_counter()
        for _ in range(200):
            nowav_head(sem_d)
        ms_nowav_4t = (time.perf_counter() - t0) * 1000.0 / 200.0
        t0 = time.perf_counter()
        for _ in range(200):
            wav_head(sem_d, img=img_d)
        ms_wav_4t = (time.perf_counter() - t0) * 1000.0 / 200.0
    out["cpu_4t_scorer_latency"] = {
        "nowav_linattn_params": int(sum(p.numel() for p in nowav_head.parameters())),
        "nowav_linattn_mb": float(sum(p.numel() for p in nowav_head.parameters()) * 4 / (1024.0 ** 2)),
        "nowav_linattn_cpu_4t_ms": float(ms_nowav_4t),
        "wav_linattn_cpu_4t_ms": float(ms_wav_4t),
    }
    print(f"[Scorer CPU 4t] No-Wav LinAttn: {ms_nowav_4t:.2f} ms | Wav LinAttn: {ms_wav_4t:.2f} ms", flush=True)


    ks_te_npz = np.load(ks_cdir / "kolektorsdd2_test_seed42.npz")
    ks_tr_f = np.load(ks_cdir / "kolektorsdd2_train_seed42.npz")["features"].astype(np.float32)
    ks_ca_f = np.load(ks_cdir / "kolektorsdd2_cal_seed42.npz")["features"].astype(np.float32)
    ks_te_f = ks_te_npz["features"].astype(np.float32)
    ks_te_y = ks_te_npz["labels"]

    _, padim_te_ks, _ = fit_eval_padim(ks_tr_f, ks_ca_f, ks_te_f, 224)
    _, patch_te_ks, _ = fit_eval_patchcore(ks_tr_f, ks_ca_f, ks_te_f, 224, coreset_ratio=0.05, max_coreset=4096, seed=42)

    s_wav = np.array([float(r["score"]) for r in ks_rows])
    y_wav = np.array([int(r["label"]) for r in ks_rows])


    nw_csv = EXP_ROOT / "runs/exp_08_ksdd2_linear_attn_nowav/metrics/per_sample_kolektorsdd2_seed42.csv"
    s_nw = np.array([float(r["score"]) for r in csv.DictReader(nw_csv.open(encoding="utf-8"))]) if nw_csv.exists() else None
    pairs = {
        "wav_vs_padim_224": paired_bootstrap_delta(y_wav, s_wav, padim_te_ks),
        "wav_vs_patchcore_224": paired_bootstrap_delta(y_wav, s_wav, patch_te_ks),
    }
    if s_nw is not None:
        pairs["wav_vs_nowav_linattn_224"] = paired_bootstrap_delta(y_wav, s_wav, s_nw)
    out["ksdd2_paired_bootstrap_seed42"] = pairs
    for k, v in pairs.items():
        print(f"[Bootstrap {k}] dAUC={v['delta_auc']:+.4f} CI={v['delta_auc_ci95']} p={v['delta_auc_p']:.4g} | dAP={v['delta_ap']:+.4f} p={v['delta_ap_p']:.4g}", flush=True)

    (run_dir / "metrics" / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (run_dir / "MANIFEST.md").write_text("# exp_17_unified_calib\n- Exact Beta law vs MC, IEEE-754 rank fix, 16-dataset Val-only fusion ratio audit, Val+Cal pooling, No-Wav scorer timing, and KSDD2 paired bootstrap.\n", encoding="utf-8")
    (run_dir / "logs" / "stdout.log").write_text("Completed exp_17_unified_calib.", encoding="utf-8")
    pack_experiment(run_dir, note="Unified Beta-law conformal theory, IEEE-754 fix, Val+Cal pooling, Val-only fusion audit, and KSDD2 bootstrap")


if __name__ == "__main__":
    main()
