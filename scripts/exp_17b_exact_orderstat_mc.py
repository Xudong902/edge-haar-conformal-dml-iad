import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import beta as beta_dist

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from conformal import deng_tolerance_threshold, split_conformal_pvalues
from env_paths import configure_local_caches
from model import WaveletReconHead, anomaly_map_to_image_score, smooth_anomaly_map
from pack_exp import pack_experiment


def exact_sc_threshold(cal_scores: np.ndarray, alpha: float) -> tuple[float, int, bool]:
    s = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = s.size
    k_raw = math.ceil((n + 1) * (1.0 - alpha) - 1e-12)
    feasible = k_raw <= n
    k = min(n, max(1, k_raw))
    return float(s[k - 1]), int(k), bool(feasible)


def qbug_sc_threshold(cal_scores: np.ndarray, alpha: float) -> float:
    s = np.asarray(cal_scores, dtype=np.float64)
    n = s.size
    lvl = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(s, lvl, method="higher"))


def main() -> None:
    configure_local_caches()
    torch.set_num_threads(4)
    run_dir = EXP_ROOT / "runs" / "exp_17b_exact_conformal"
    (run_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)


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
    n_rep = 1000
    ks_sweep = []
    for nc in [12, 42, 78, 150, 299, 417]:
        for alpha in [0.01, 0.05]:
            fpr_ex, fpr_pv, fpr_qb, fpr_d, tpr_ex, tpr_d = [], [], [], [], [], []
            _, d_min, d_feas = deng_tolerance_threshold(ks_pool[:nc], alpha=alpha, confidence=0.95)
            for _ in range(n_rep):
                perm = rng.permutation(len(ks_pool))
                cal = ks_pool[perm[:nc]]
                tg = ks_pool[perm[nc:]]
                tau_ex, k_ex, sc_feas = exact_sc_threshold(cal, alpha)
                tau_qb = qbug_sc_threshold(cal, alpha)
                pv = split_conformal_pvalues(cal, tg)
                fpr_ex.append(float(np.mean(tg > tau_ex)))
                fpr_pv.append(float(np.mean(pv <= alpha)))
                fpr_qb.append(float(np.mean(tg > tau_qb)))
                tpr_ex.append(float(np.mean(ks_te_d > tau_ex)))
                if d_feas:
                    td, _, _ = deng_tolerance_threshold(cal, alpha=alpha, confidence=0.95)
                    fpr_d.append(float(np.mean(tg > td)))
                    tpr_d.append(float(np.mean(ks_te_d > td)))
            rv = beta_dist(nc + 1 - k_ex, k_ex)
            a_ex, a_pv, a_qb = np.asarray(fpr_ex), np.asarray(fpr_pv), np.asarray(fpr_qb)
            rec = {
                "n_cal": nc,
                "alpha": alpha,
                "sc_feasible": sc_feas,
                "k_exact": k_ex,
                "beta_mean": float(rv.mean()),
                "beta_p95": float(rv.ppf(0.95)),
                "beta_exceed": float(1.0 - rv.cdf(alpha)),
                "mc_exact_mean": float(a_ex.mean()),
                "mc_exact_p95": float(np.percentile(a_ex, 95)),
                "mc_exact_exceed": float(np.mean(a_ex > alpha)),
                "mc_pval_mean": float(a_pv.mean()),
                "mc_qbug_mean": float(a_qb.mean()),
                "mc_qbug_exceed": float(np.mean(a_qb > alpha)),
                "mc_exact_tpr": float(np.mean(tpr_ex)),
                "deng_feasible": bool(d_feas),
                "deng_mean": float(np.mean(fpr_d)) if d_feas else None,
                "deng_exceed": float(np.mean(np.asarray(fpr_d) > alpha)) if d_feas else None,
                "deng_tpr": float(np.mean(tpr_d)) if d_feas else None,
            }
            ks_sweep.append(rec)
            print(
                f"[EXACT n={nc:3d} a={alpha:.2f}] k={k_ex:3d} | Beta={rec['beta_mean']:.4f} MC_ex={rec['mc_exact_mean']:.4f} "
                f"MC_pv={rec['mc_pval_mean']:.4f} MC_qb={rec['mc_qbug_mean']:.4f} | "
                f"P>a Beta={rec['beta_exceed']:.3f} MC_ex={rec['mc_exact_exceed']:.3f} MC_qb={rec['mc_qbug_exceed']:.3f}",
                flush=True,
            )


    sc_par, deng_par = [], []
    for a in [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]:
        ts, _, _ = exact_sc_threshold(cal_ks, a)
        sc_par.append({"alpha": a, "fpr": float(np.mean(ks_te_g > ts)), "tpr": float(np.mean(ks_te_d > ts))})
        td, _, df = deng_tolerance_threshold(cal_ks, a, confidence=0.95)
        if df and td is not None:
            deng_par.append({"alpha": a, "fpr": float(np.mean(ks_te_g > td)), "tpr": float(np.mean(ks_te_d > td))})


    mv_cdir = EXP_ROOT / "feature_cache" / "mvtec_ad"
    mv_adir = EXP_ROOT / "runs" / "exp_06_mvtec15_linear_attn" / "artifacts"
    mv_mdir = EXP_ROOT / "runs" / "exp_06_mvtec15_linear_attn" / "metrics"
    cats = sorted({u.name.split("_seed")[0].replace("unit_", "") for u in mv_mdir.glob("unit_*.json")})
    mv_05 = {}
    for cat in cats:
        h = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="zscore_cosine", wav_weight=0.25).eval()
        h.load_state_dict(torch.load(mv_adir / f"{cat}_seed42_head.pt", map_location="cpu"))
        with torch.no_grad():
            vf = torch.from_numpy(np.load(mv_cdir / f"{cat}_val_seed42.npz")["features"].astype(np.float32))
            vw = torch.from_numpy(np.load(mv_cdir / f"{cat}_val_wav_seed42.npz")["wav_targets"].astype(np.float32))
            vo = h(vf, wav_target=vw)
            vs = F.interpolate(vo["sem_err"], size=vo["wav_err"].shape[-2:], mode="bilinear", align_corners=False)
            vstats = (float(vs.mean()), float(vs.std().clamp_min(1e-6)), float(vo["wav_err"].mean()), float(vo["wav_err"].std().clamp_min(1e-6)))
            cf = torch.from_numpy(np.load(mv_cdir / f"{cat}_cal_seed42.npz")["features"].astype(np.float32))
            cw = torch.from_numpy(np.load(mv_cdir / f"{cat}_cal_wav_seed42.npz")["wav_targets"].astype(np.float32))
            cal_sc = anomaly_map_to_image_score(smooth_anomaly_map(h(cf, wav_target=cw, val_stats=vstats)["amap"], 224, 4.0), 0.01).numpy()
        rows = list(csv.DictReader((mv_mdir / f"per_sample_{cat}_seed42.csv").open(encoding="utf-8")))
        te_g = np.array([float(r["score"]) for r in rows if int(r["label"]) == 0])
        pool = np.concatenate([cal_sc, te_g])
        nc = len(cal_sc)
        fe, fq, fp = [], [], []
        for _ in range(1000):
            perm = rng.permutation(len(pool))
            c_, g_ = pool[perm[:nc]], pool[perm[nc:]]
            te, _, _ = exact_sc_threshold(c_, 0.05)
            tq = qbug_sc_threshold(c_, 0.05)
            fe.append(float(np.mean(g_ > te)))
            fq.append(float(np.mean(g_ > tq)))
            fp.append(float(np.mean(split_conformal_pvalues(c_, g_) <= 0.05)))
        _, k_ex, _ = exact_sc_threshold(cal_sc, 0.05)
        rv = beta_dist(nc + 1 - k_ex, k_ex)
        mv_05[cat] = {
            "n_cal": nc,
            "k_exact": k_ex,
            "beta_mean_a05": float(rv.mean()),
            "mc_exact_a05": float(np.mean(fe)),
            "mc_pval_a05": float(np.mean(fp)),
            "mc_qbug_a05": float(np.mean(fq)),
            "off_exact_a05": float(np.mean(te_g > exact_sc_threshold(cal_sc, 0.05)[0])),
            "off_qbug_a05": float(np.mean(te_g > qbug_sc_threshold(cal_sc, 0.05))),
        }


    phase_curve = []
    for nc in range(10, 451, 5):
        k_ex = min(nc, math.ceil((nc + 1) * 0.99 - 1e-12))
        rv = beta_dist(nc + 1 - k_ex, k_ex)
        phase_curve.append({
            "n_cal": nc,
            "exact_mean": float(rv.mean()),
            "exact_p95": float(rv.ppf(0.95)),
            "exact_exceed_001": float(1.0 - rv.cdf(0.01)),
        })

    out = {
        "ksdd2_exact_vs_qbug": ks_sweep,
        "ksdd2_exact_pareto_n417": {"split_conformal": sc_par, "deng_tolerance_95": deng_par},
        "mvtec_a005_exact_vs_qbug": mv_05,
        "phase_curve_a001": phase_curve,
    }
    (run_dir / "metrics" / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (run_dir / "MANIFEST.md").write_text("# exp_17b_exact_conformal\n- Bug-free exact S_{(k)} vs np.quantile(k/n,'higher') off-by-one audit, exact Beta law, Pareto, and MVTec a=0.05 verification.\n", encoding="utf-8")
    (run_dir / "logs" / "stdout.log").write_text("Completed exp_17b_exact_conformal.", encoding="utf-8")
    pack_experiment(run_dir, note="Exact S_(k) vs np.quantile off-by-one audit and Beta-law verification")


if __name__ == "__main__":
    main()
