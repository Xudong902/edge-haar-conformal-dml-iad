import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from backbone import FrozenDINOv2Extractor, extract_and_cache_split
from conformal import (
    compute_image_metrics,
    deng_tolerance_threshold,
    split_conformal_pvalues,
    split_conformal_threshold,
)
from datasets import InspectionDataset, MVTEC_CATEGORIES, load_mvtec_category
from env_paths import configure_local_caches
from metrics_pixel import evaluate_anomaly_predictions
from pack_exp import pack_experiment
from run_ksdd2_baselines import fit_eval_padim, fit_eval_patchcore
from torch.utils.data import DataLoader


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PaDiM & PatchCore baselines on MVTec AD 15 categories")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026])
    parser.add_argument("--auto-pack", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    configure_local_caches()
    torch.set_num_threads(4)

    run_dir = EXP_ROOT / "runs" / "exp_06b_mvtec15_baselines"
    for sub in ["artifacts", "metrics", "logs"]:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    cfg = {
        "experiment_name": run_dir.name,
        "dataset": "mvtec_ad",
        "methods": ["padim", "patchcore"],
        "seeds": args.seeds,
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (run_dir / "env_freeze.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True),
        encoding="utf-8",
    )

    extractor = FrozenDINOv2Extractor(img_size=224, pretrained=True)
    cache_root = EXP_ROOT / "feature_cache" / "mvtec_ad"
    summary_path = run_dir / "metrics" / "summary.json"
    all_res = {"padim": {c: {} for c in MVTEC_CATEGORIES}, "patchcore": {c: {} for c in MVTEC_CATEGORIES}}

    for seed in args.seeds:
        for cat in MVTEC_CATEGORIES:
            splits = load_mvtec_category(EXP_ROOT / "data" / "mvtec_ad", cat, seed=seed)
            cached = {}
            for sp in ["train", "val", "cal", "test"]:
                ds = InspectionDataset(splits[sp], img_size=224)
                dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
                cached[sp] = extract_and_cache_split(extractor, dl, cache_root / f"{cat}_{sp}_seed{seed}.npz")

            tr_f = cached["train"]["features"].astype(np.float32)
            cal_f = cached["cal"]["features"].astype(np.float32)
            te_f = cached["test"]["features"].astype(np.float32)
            te_y = cached["test"]["labels"]
            te_m = cached["test"]["masks"]

            for method_name in ["padim", "patchcore"]:
                unit_json = run_dir / "metrics" / f"unit_{method_name}_{cat}_seed{seed}.json"
                if not args.force and unit_json.exists():
                    print(f"[RESUME] Skipping {method_name} {cat} seed={seed}")
                    all_res[method_name][cat][f"seed_{seed}"] = json.loads(unit_json.read_text(encoding="utf-8"))
                    continue

                if method_name == "padim":
                    cal_sc, te_sc, te_maps = fit_eval_padim(tr_f, cal_f, te_f, img_size=224)
                else:
                    cal_sc, te_sc, te_maps = fit_eval_patchcore(tr_f, cal_f, te_f, img_size=224, seed=seed)

                m = evaluate_anomaly_predictions(te_y, te_sc, te_m, te_maps)
                cal_eval = {}
                for alpha in [0.01, 0.05, 0.10]:
                    tau_sc = split_conformal_threshold(cal_sc, alpha=alpha)
                    sc_res = compute_image_metrics(te_y, te_sc, threshold=tau_sc)
                    tau_tol, min_n, feasible = deng_tolerance_threshold(cal_sc, alpha=alpha, confidence=0.95)
                    tol_res = (
                        compute_image_metrics(te_y, te_sc, threshold=tau_tol)
                        if feasible and tau_tol is not None
                        else {"empirical_fpr": None, "empirical_tpr": None}
                    )
                    cal_eval[f"alpha_{alpha:.2f}"] = {
                        "split_conformal_fpr": sc_res["empirical_fpr"],
                        "split_conformal_tpr": sc_res["empirical_tpr"],
                        "deng_tolerance_min_n": min_n,
                        "deng_tolerance_feasible": feasible,
                        "deng_tolerance_fpr": tol_res["empirical_fpr"],
                        "deng_tolerance_tpr": tol_res["empirical_tpr"],
                    }
                m["calibration"] = cal_eval

                pvals = split_conformal_pvalues(cal_sc, te_sc)
                csv_path = run_dir / "metrics" / f"per_sample_{method_name}_{cat}_seed{seed}.csv"
                with csv_path.open("w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["path", "label", "defect_type", "score", "conformal_pvalue"])
                    for rec, sc, pv in zip(splits["test"], te_sc, pvals):
                        w.writerow([rec.image_path.name, rec.label, rec.defect_type, f"{sc:.6f}", f"{pv:.6f}"])

                unit_json.write_text(json.dumps(m, indent=2), encoding="utf-8")
                all_res[method_name][cat][f"seed_{seed}"] = m
                summary_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
                print(
                    f"[DONE] {method_name:9s} {cat:11s} seed={seed} | ImgAUC={m['image_auroc']:.4f} "
                    f"PixAP={m['pixel_ap']:.4f} AUPRO={m['aupro_030']:.4f}",
                    flush=True,
                )

    (run_dir / "MANIFEST.md").write_text(
        f"# {run_dir.name}\n- PaDiM & PatchCore baselines on MVTec AD 15 categories (seeds={args.seeds})\n",
        encoding="utf-8",
    )
    (run_dir / "logs" / "train_stdout.log").write_text("Completed MVTec 15 baselines.", encoding="utf-8")
    if args.auto_pack:
        pack_experiment(run_dir, note="MVTec15 PaDiM + PatchCore baselines")


if __name__ == "__main__":
    main()
