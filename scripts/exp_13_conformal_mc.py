import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import ks_2samp

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from conformal import deng_tolerance_threshold, split_conformal_pvalues, split_conformal_threshold
from env_paths import configure_local_caches
from model import WaveletReconHead, anomaly_map_to_image_score, smooth_anomaly_map
from pack_exp import pack_experiment
from run_ksdd2_baselines import fit_eval_padim, fit_eval_patchcore


def mc_eval_pool(
    nominal_pool: np.ndarray,
    defect_scores: np.ndarray,
    n_cal: int,
    alphas: list[float],
    n_rep: int = 1000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n_tot = len(nominal_pool)
    assert n_cal < n_tot, f"Need n_cal < {n_tot}, got {n_cal}"
    out = {}
    for alpha in alphas:
        min_n_sc = math.ceil(1.0 / alpha) - 1
        sc_feasible = n_cal >= min_n_sc
        _, min_n_deng, deng_feasible = deng_tolerance_threshold(nominal_pool[:n_cal], alpha=alpha, confidence=0.95)

        fpr_tau, fpr_pval, tpr_tau = [], [], []
        fpr_deng, tpr_deng = [], []
        for _ in range(n_rep):
            perm = rng.permutation(n_tot)
            cal = nominal_pool[perm[:n_cal]]
            te_g = nominal_pool[perm[n_cal:]]


            tau_sc = split_conformal_threshold(cal, alpha=alpha)
            fpr_tau.append(float(np.mean(te_g > tau_sc)))
            tpr_tau.append(float(np.mean(defect_scores > tau_sc)))


            p_g = split_conformal_pvalues(cal, te_g)
            fpr_pval.append(float(np.mean(p_g <= alpha)))

            if deng_feasible:
                tau_d, _, _ = deng_tolerance_threshold(cal, alpha=alpha, confidence=0.95)
                fpr_deng.append(float(np.mean(te_g > tau_d)))
                tpr_deng.append(float(np.mean(defect_scores > tau_d)))

        arr_tau = np.asarray(fpr_tau)
        arr_pval = np.asarray(fpr_pval)
        entry = {
            "n_cal": int(n_cal),
            "n_test_good": int(n_tot - n_cal),
            "sc_min_n_exact": int(min_n_sc),
            "sc_exact_feasible": bool(sc_feasible),
            "theoretical_cap_1_over_n1": float(1.0 / (n_cal + 1)),
            "rule_tau_mean_fpr": float(arr_tau.mean()),
            "rule_tau_std_fpr": float(arr_tau.std()),
            "rule_tau_p95_fpr": float(np.percentile(arr_tau, 95)),
            "rule_tau_exceed_alpha_rate": float(np.mean(arr_tau > alpha)),
            "rule_tau_mean_tpr": float(np.mean(tpr_tau)),
            "rule_pval_mean_fpr": float(arr_pval.mean()),
            "rule_pval_exceed_alpha_rate": float(np.mean(arr_pval > alpha)),
            "deng_min_n": int(min_n_deng),
            "deng_feasible": bool(deng_feasible),
        }
        if deng_feasible:
            arr_d = np.asarray(fpr_deng)
            entry["deng_mean_fpr"] = float(arr_d.mean())
            entry["deng_p95_fpr"] = float(np.percentile(arr_d, 95))
            entry["deng_exceed_alpha_rate"] = float(np.mean(arr_d > alpha))
            entry["deng_mean_tpr"] = float(np.mean(tpr_deng))
        out[f"alpha_{alpha:.2f}"] = entry
    return out


def matched_fpr_pareto(cal_scores: np.ndarray, te_good: np.ndarray, te_def: np.ndarray) -> dict:
    sc_curve, deng_curve = [], []
    for a in [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]:
        tau_s = split_conformal_threshold(cal_scores, alpha=a)
        sc_curve.append({
            "alpha": a,
            "fpr": float(np.mean(te_good > tau_s)),
            "tpr": float(np.mean(te_def > tau_s)),
        })
        tau_d, _, feas = deng_tolerance_threshold(cal_scores, alpha=a, confidence=0.95)
        if feas and tau_d is not None:
            deng_curve.append({
                "alpha": a,
                "fpr": float(np.mean(te_good > tau_d)),
                "tpr": float(np.mean(te_def > tau_d)),
            })
    return {"split_conformal": sc_curve, "deng_tolerance_95": deng_curve}


def main() -> None:
    configure_local_caches()
    torch.set_num_threads(4)
    run_dir = EXP_ROOT / "runs" / "exp_13_conformal_mc"
    for sub in ["artifacts", "metrics", "logs"]:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    results = {"kolektorsdd2": {}, "mvtec_mc": {}, "mvtec_shift_audit": {}}


    ks_cdir = EXP_ROOT / "feature_cache" / "kolektorsdd2"
    ks_ckpt = EXP_ROOT / "runs" / "exp_03_ksdd2_linear_attn" / "artifacts" / "kolektorsdd2_seed42_head.pt"
    ks_head = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="mse", wav_weight=0.35)
    ks_head.load_state_dict(torch.load(ks_ckpt, map_location="cpu"))
    ks_head.eval()
    with torch.no_grad():
        cf = torch.from_numpy(np.load(ks_cdir / "kolektorsdd2_cal_seed42.npz")["features"].astype(np.float32))
        cw = torch.from_numpy(np.load(ks_cdir / "kolektorsdd2_cal_wav_seed42.npz")["wav_targets"].astype(np.float32))
        cal_ks = anomaly_map_to_image_score(smooth_anomaly_map(ks_head(cf, wav_target=cw)["amap"], 224, 4.0), 0.01).numpy()

    ks_rows = list(csv.DictReader((EXP_ROOT / "runs/exp_03_ksdd2_linear_attn/metrics/per_sample_kolektorsdd2_seed42.csv").open(encoding="utf-8")))
    ks_te_g = np.array([float(r["score"]) for r in ks_rows if int(r["label"]) == 0])
    ks_te_d = np.array([float(r["score"]) for r in ks_rows if int(r["label"]) == 1])
    _, ks_p_shift = ks_2samp(cal_ks, ks_te_g)
    ks_pool = np.concatenate([cal_ks, ks_te_g])

    results["kolektorsdd2"]["ks_test_cal_vs_test_good"] = {
        "n_cal": len(cal_ks),
        "n_test_good": len(ks_te_g),
        "cal_mean": float(cal_ks.mean()),
        "test_good_mean": float(ks_te_g.mean()),
        "ks_pvalue": float(ks_p_shift),
    }
    results["kolektorsdd2"]["matched_fpr_pareto"] = matched_fpr_pareto(cal_ks, ks_te_g, ks_te_d)
    results["kolektorsdd2"]["mc_ncal_sweep"] = {}
    for nc in [12, 42, 78, 150, 299, 417]:
        results["kolektorsdd2"]["mc_ncal_sweep"][f"n_{nc}"] = mc_eval_pool(
            ks_pool, ks_te_d, n_cal=nc, alphas=[0.01, 0.05, 0.10], n_rep=1000, seed=42
        )
        e05 = results["kolektorsdd2"]["mc_ncal_sweep"][f"n_{nc}"]["alpha_0.05"]
        e01 = results["kolektorsdd2"]["mc_ncal_sweep"][f"n_{nc}"]["alpha_0.01"]
        print(
            f"[KSDD2 MC n_cal={nc:3d}] a=0.05: meanFPR={e05['rule_tau_mean_fpr']:.4f} P(>a)={e05['rule_tau_exceed_alpha_rate']:.3f} | "
            f"a=0.01: tau_FPR={e01['rule_tau_mean_fpr']:.4f} pval_FPR={e01['rule_pval_mean_fpr']:.4f} P(>a)={e01['rule_tau_exceed_alpha_rate']:.3f}",
            flush=True,
        )


    mv_cdir = EXP_ROOT / "feature_cache" / "mvtec_ad"
    mv_mdir = EXP_ROOT / "runs" / "exp_06_mvtec15_linear_attn" / "metrics"
    mv_adir = EXP_ROOT / "runs" / "exp_06_mvtec15_linear_attn" / "artifacts"
    cats = sorted({u.name.split("_seed")[0].replace("unit_", "") for u in mv_mdir.glob("unit_*.json")})

    for cat in cats:
        head = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="zscore_cosine", wav_weight=0.25)
        head.load_state_dict(torch.load(mv_adir / f"{cat}_seed42_head.pt", map_location="cpu"))
        head.eval()
        with torch.no_grad():
            vf = torch.from_numpy(np.load(mv_cdir / f"{cat}_val_seed42.npz")["features"].astype(np.float32))
            vw = torch.from_numpy(np.load(mv_cdir / f"{cat}_val_wav_seed42.npz")["wav_targets"].astype(np.float32))
            vo = head(vf, wav_target=vw)
            vs = F.interpolate(vo["sem_err"], size=vo["wav_err"].shape[-2:], mode="bilinear", align_corners=False)
            vstats = (float(vs.mean()), float(vs.std().clamp_min(1e-6)), float(vo["wav_err"].mean()), float(vo["wav_err"].std().clamp_min(1e-6)))

            cf = torch.from_numpy(np.load(mv_cdir / f"{cat}_cal_seed42.npz")["features"].astype(np.float32))
            cw = torch.from_numpy(np.load(mv_cdir / f"{cat}_cal_wav_seed42.npz")["wav_targets"].astype(np.float32))
            cal_sc = anomaly_map_to_image_score(smooth_anomaly_map(head(cf, wav_target=cw, val_stats=vstats)["amap"], 224, 4.0), 0.01).numpy()

        rows = list(csv.DictReader((mv_mdir / f"per_sample_{cat}_seed42.csv").open(encoding="utf-8")))
        te_g = np.array([float(r["score"]) for r in rows if int(r["label"]) == 0])
        te_d = np.array([float(r["score"]) for r in rows if int(r["label"]) == 1])
        pool = np.concatenate([cal_sc, te_g])
        results["mvtec_mc"][cat] = mc_eval_pool(pool, te_d, n_cal=len(cal_sc), alphas=[0.01, 0.05, 0.10], n_rep=1000, seed=42)


        tr_f = np.load(mv_cdir / f"{cat}_train_seed42.npz")["features"].astype(np.float32)
        cal_f = np.load(mv_cdir / f"{cat}_cal_seed42.npz")["features"].astype(np.float32)
        te_npz = np.load(mv_cdir / f"{cat}_test_seed42.npz")
        te_f, te_y = te_npz["features"].astype(np.float32), te_npz["labels"]
        p_cal, p_te, _ = fit_eval_padim(tr_f, cal_f, te_f, 224)
        c_cal, c_te, _ = fit_eval_patchcore(tr_f, cal_f, te_f, 224, coreset_ratio=0.10, seed=42)

        _, ks_ours = ks_2samp(cal_sc, te_g)
        _, ks_padim = ks_2samp(p_cal, p_te[te_y == 0])
        _, ks_patch = ks_2samp(c_cal, c_te[te_y == 0])
        results["mvtec_shift_audit"][cat] = {
            "n_cal": len(cal_sc),
            "n_test_good": len(te_g),
            "ours_cal_mean": float(cal_sc.mean()),
            "ours_test_good_mean": float(te_g.mean()),
            "ours_ks_p": float(ks_ours),
            "padim_ks_p": float(ks_padim),
            "patchcore_ks_p": float(ks_patch),
        }
        print(
            f"[MVTec {cat:10s}] MC@0.05={results['mvtec_mc'][cat]['alpha_0.05']['rule_tau_mean_fpr']:.4f} "
            f"MC@0.01={results['mvtec_mc'][cat]['alpha_0.01']['rule_tau_mean_fpr']:.4f} | "
            f"KS_p(Ours/PaDiM/PatchC)=({ks_ours:.3f}/{ks_padim:.3f}/{ks_patch:.3f})",
            flush=True,
        )

    (run_dir / "metrics" / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (run_dir / "MANIFEST.md").write_text("# exp_13_conformal_mc\n- 1,000x MC conformal validation, finite-n feasibility cliff, matched-FPR Pareto, and MVTec shift audit.\n", encoding="utf-8")
    (run_dir / "logs" / "stdout.log").write_text("Completed exp_13_conformal_mc.", encoding="utf-8")
    pack_experiment(run_dir, note="1000x Monte Carlo conformal validity, matched-FPR Pareto, and MVTec shift audit")


if __name__ == "__main__":
    main()
