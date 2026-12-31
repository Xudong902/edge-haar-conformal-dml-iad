import math
import json
from pathlib import Path
import numpy as np
from scipy.stats import beta as beta_dist

EXP_ROOT = Path(__file__).resolve().parent.parent
exp13 = json.loads((EXP_ROOT / "runs" / "exp_13_conformal_mc" / "metrics" / "summary.json").read_text(encoding="utf-8"))

print(f"{'n':>3} {'a':>4} | {'k_exact':>7} {'k_qbug':>6} | {'Beta_ex':>7} {'Beta_qb':>7} {'MC_tau':>7} | {'P>a_ex':>6} {'P>a_qb':>6} {'P>a_MC':>6} | {'Deng_m':>6}")
rows = []
for nc in [12, 42, 78, 150, 299, 417]:
    for alpha in [0.01, 0.05]:
        k_raw_exact = math.ceil((nc + 1) * (1.0 - alpha) - 1e-12)
        k_ex = min(nc, k_raw_exact)

        lvl = min(1.0, math.ceil((nc + 1) * (1.0 - alpha)) / nc)
        idx0_q = math.ceil(lvl * (nc - 1))
        k_qb = min(nc, idx0_q + 1)

        rv_ex = beta_dist(nc + 1 - k_ex, k_ex)
        rv_qb = beta_dist(nc + 1 - k_qb, k_qb)
        mc = exp13["kolektorsdd2"]["mc_ncal_sweep"][f"n_{nc}"][f"alpha_{alpha:.2f}"]
        deng_m = mc.get("deng_mean_fpr", None)
        ds = f"{deng_m:.4f}" if deng_m is not None else "  --  "
        print(f"{nc:3d} {alpha:4.2f} | {k_ex:7d} {k_qb:6d} | {rv_ex.mean():7.4f} {rv_qb.mean():7.4f} {mc['rule_tau_mean_fpr']:7.4f} | {1-rv_ex.cdf(alpha):6.3f} {1-rv_qb.cdf(alpha):6.3f} {mc['rule_tau_exceed_alpha_rate']:6.3f} | {ds}")
        rows.append({
            "n_cal": nc, "alpha": alpha, "k_exact": k_ex, "k_qbug": k_qb,
            "beta_exact_mean": float(rv_ex.mean()), "beta_exact_p95": float(rv_ex.ppf(0.95)), "beta_exact_exceed": float(1-rv_ex.cdf(alpha)),
            "beta_qbug_mean": float(rv_qb.mean()), "beta_qbug_p95": float(rv_qb.ppf(0.95)), "beta_qbug_exceed": float(1-rv_qb.cdf(alpha)),
            "mc_mean": mc["rule_tau_mean_fpr"], "mc_p95": mc["rule_tau_p95_fpr"], "mc_exceed": mc["rule_tau_exceed_alpha_rate"],
            "deng_mean": deng_m,
            "deng_exceed": mc.get("deng_exceed_alpha_rate", None),
        })
out_p = EXP_ROOT / "runs" / "exp_17_unified_calib" / "metrics" / "beta_qbug_table.json"
out_p.parent.mkdir(parents=True, exist_ok=True)
out_p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
