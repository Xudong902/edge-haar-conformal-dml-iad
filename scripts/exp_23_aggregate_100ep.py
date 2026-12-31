import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
from datasets import MVTEC_CATEGORIES

SEEDS = [42, 100, 2026]
MET_KEYS = ["image_auroc", "image_ap", "image_f1_max", "pixel_auroc", "pixel_ap", "aupro_030"]


def main() -> None:
    m100_dir = EXP_ROOT / "runs" / "exp_16_mvtec15_100ep" / "metrics"
    m35_p = EXP_ROOT / "runs" / "exp_06_mvtec15_linear_attn" / "metrics" / "summary.json"
    d35 = json.loads(m35_p.read_text(encoding="utf-8"))

    per_cat_100 = {}
    missing = []
    for c in MVTEC_CATEGORIES:
        per_cat_100[c] = {}
        for s in SEEDS:
            p = m100_dir / f"unit_wav_linear_attn_100ep_{c}_seed{s}.json"
            if p.exists():
                per_cat_100[c][f"seed_{s}"] = json.loads(p.read_text(encoding="utf-8"))
            else:
                missing.append(f"{c}_seed{s}")

    if missing:
        print(f"MISSING {len(missing)} units: {missing[:10]}")
        return

    macro_100 = {}
    macro_35 = {}
    wilc = {}
    per_cat_table = {}

    src35 = d35.get("per_category", d35)

    print(f"{'Category':12s} | {'35ep AUC':8s} {'100ep AUC':9s} {'dAUC':7s} | {'35ep PixAP':10s} {'100ep PixAP':11s} | {'35ep PRO':8s} {'100ep PRO':9s} | {'FPR@.01(100ep)':14s}")
    for c in MVTEC_CATEGORIES:
        c35 = src35[c]
        row = {}
        for k in MET_KEYS:
            v100 = [per_cat_100[c][f"seed_{s}"][k] for s in SEEDS]
            v35 = [c35[f"seed_{s}"][k] for s in SEEDS]
            row[f"100_{k}"] = float(np.mean(v100))
            row[f"100_{k}_std"] = float(np.std(v100))
            row[f"35_{k}"] = float(np.mean(v35))
        fprs = [per_cat_100[c][f"seed_{s}"]["sc_alpha_0.01"]["empirical_fpr"] for s in SEEDS]
        tprs = [per_cat_100[c][f"seed_{s}"]["sc_alpha_0.01"]["empirical_tpr"] for s in SEEDS]
        row["100_off_fpr_a001"] = float(np.mean(fprs))
        row["100_off_tpr_a001"] = float(np.mean(tprs))
        per_cat_table[c] = row
        print(
            f"{c:12s} | {row['35_image_auroc']:.4f}   {row['100_image_auroc']:.4f}    {row['100_image_auroc']-row['35_image_auroc']:+.4f} | "
            f"{row['35_pixel_ap']:.4f}     {row['100_pixel_ap']:.4f}      | {row['35_aupro_030']:.4f}   {row['100_aupro_030']:.4f}    | {row['100_off_fpr_a001']:.4f}"
        )

    for k in MET_KEYS:
        a100 = np.array([per_cat_table[c][f"100_{k}"] for c in MVTEC_CATEGORIES])
        a35 = np.array([per_cat_table[c][f"35_{k}"] for c in MVTEC_CATEGORIES])
        macro_100[k] = float(a100.mean())
        macro_35[k] = float(a35.mean())
        stat, pval = wilcoxon(a100, a35)
        wilc[k] = {"delta": float((a100 - a35).mean()), "stat": float(stat), "p_two_sided": float(pval)}


    b_p = EXP_ROOT / "runs" / "exp_06b_mvtec15_baselines" / "metrics" / "summary.json"
    vs_baselines = {}
    if b_p.exists():
        bd = json.loads(b_p.read_text(encoding="utf-8"))
        for bname in ["padim_d128", "patchcore_10pct"]:
            if bname in bd:
                bsrc = bd[bname].get("per_category", bd[bname])
                vs_baselines[bname] = {}
                for k in ["image_auroc", "pixel_ap", "aupro_030"]:
                    a100 = np.array([per_cat_table[c][f"100_{k}"] for c in MVTEC_CATEGORIES])
                    ab = np.array([bsrc[c][k] if k in bsrc[c] else float(np.mean([bsrc[c][f"seed_{s}"][k] for s in SEEDS])) for c in MVTEC_CATEGORIES])
                    stat, pval = wilcoxon(a100, ab)
                    vs_baselines[bname][k] = {"100ep_mean": float(a100.mean()), "base_mean": float(ab.mean()), "delta": float((a100 - ab).mean()), "p_two_sided": float(pval)}

    out = {
        "n_units": 45,
        "macro_35ep": macro_35,
        "macro_100ep": macro_100,
        "wilcoxon_100ep_vs_35ep": wilc,
        "vs_baselines_wilcoxon": vs_baselines,
        "per_category": per_cat_table,
    }
    out_p = m100_dir / "summary_15x3_wav_100ep.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nMACRO 35ep :", {k: round(v, 4) for k, v in macro_35.items()})
    print("MACRO 100ep:", {k: round(v, 4) for k, v in macro_100.items()})
    print("WILCOXON 100 vs 35:", {k: (round(v["delta"], 4), round(v["p_two_sided"], 5)) for k, v in wilc.items()})
    if vs_baselines:
        print("VS BASELINES:", json.dumps(vs_baselines, indent=2))
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
