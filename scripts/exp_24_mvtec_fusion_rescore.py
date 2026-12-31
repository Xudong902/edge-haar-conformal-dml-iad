import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
from datasets import MVTEC_CATEGORIES
from env_paths import configure_local_caches
from metrics_pixel import evaluate_anomaly_predictions
from model import WaveletReconHead, anomaly_map_to_image_score, smooth_anomaly_map

SEEDS = [42, 100, 2026]
MODES = [
    ("zscore_cos_w025", "zscore_cosine", 0.25, True),
    ("zscore_mse_w025", "zscore_mse", 0.25, True),
    ("zscore_mse_w035", "zscore_mse", 0.35, True),
    ("raw_mse_w035", "raw_mse", 0.35, False),
    ("sem_only", "sem_only", 0.0, False),
]


@torch.no_grad()
def forward_maps(head: WaveletReconHead, feats: torch.Tensor, wavs: torch.Tensor, mode: str, weight: float, vs=None) -> tuple[np.ndarray, np.ndarray]:
    sc_l, m_l = [], []
    for i in range(0, feats.shape[0], 32):
        f_b, w_b = feats[i : i + 32], wavs[i : i + 32]
        sem_norm = F.normalize(f_b, dim=1)
        h = head.blocks(head.proj_in(sem_norm))
        recon_sem = F.normalize(head.proj_sem(h), dim=1)
        sem_err = 1.0 - torch.sum(recon_sem * sem_norm, dim=1, keepdim=True)
        sem_up = F.interpolate(sem_err, size=(56, 56), mode="bilinear", align_corners=False)
        if mode == "sem_only":
            amap = sem_err
        else:
            pred_wav = head.proj_wav(h)
            if mode == "zscore_cosine":
                wav_err = 1.0 - torch.sum(F.normalize(pred_wav, dim=1) * F.normalize(w_b, dim=1), dim=1, keepdim=True)
                mu_s, sd_s, mu_w, sd_w = vs
                amap = (sem_up - mu_s) / sd_s + weight * (wav_err - mu_w) / sd_w
            elif mode == "zscore_mse":
                wav_err = torch.mean((pred_wav - w_b) ** 2, dim=1, keepdim=True)
                mu_s, sd_s, mu_w, sd_w = vs
                amap = (sem_up - mu_s) / sd_s + weight * (wav_err - mu_w) / sd_w
            elif mode == "raw_mse":
                wav_err = torch.mean((pred_wav - w_b) ** 2, dim=1, keepdim=True)
                amap = sem_up + weight * wav_err
            else:
                raise ValueError(mode)
        am = smooth_anomaly_map(amap, target_size=224, sigma=4.0)
        sc_l.append(anomaly_map_to_image_score(am, top_frac=0.01).numpy())
        m_l.append(am.squeeze(1).numpy())
    return np.concatenate(sc_l, axis=0), np.concatenate(m_l, axis=0)


@torch.no_grad()
def compute_val_stats_pair(head: WaveletReconHead, val_f: torch.Tensor, val_w: torch.Tensor) -> dict:
    sems, wcos, wmse = [], [], []
    for i in range(0, val_f.shape[0], 32):
        f_b, w_b = val_f[i : i + 32], val_w[i : i + 32]
        sem_norm = F.normalize(f_b, dim=1)
        h = head.blocks(head.proj_in(sem_norm))
        recon_sem = F.normalize(head.proj_sem(h), dim=1)
        sem_err = 1.0 - torch.sum(recon_sem * sem_norm, dim=1, keepdim=True)
        sem_up = F.interpolate(sem_err, size=(56, 56), mode="bilinear", align_corners=False)
        pred_wav = head.proj_wav(h)
        sems.append(sem_up)
        wcos.append(1.0 - torch.sum(F.normalize(pred_wav, dim=1) * F.normalize(w_b, dim=1), dim=1, keepdim=True))
        wmse.append(torch.mean((pred_wav - w_b) ** 2, dim=1, keepdim=True))
    s = torch.cat(sems, 0)
    wc = torch.cat(wcos, 0)
    wm = torch.cat(wmse, 0)
    return {
        "cos": (float(s.mean()), float(s.std().clamp_min(1e-6)), float(wc.mean()), float(wc.std().clamp_min(1e-6))),
        "mse": (float(s.mean()), float(s.std().clamp_min(1e-6)), float(wm.mean()), float(wm.std().clamp_min(1e-6))),
    }


def eval_ckpt_set(tag: str, ckpt_fn, cdir: Path) -> dict:
    t0 = time.perf_counter()
    res = {m[0]: {} for m in MODES}
    ratios = {}
    for cat in MVTEC_CATEGORIES:
        cat_r = []
        for s in SEEDS:
            val_f = torch.from_numpy(np.load(cdir / f"{cat}_val_seed{s}.npz")["features"].astype(np.float32))
            val_w = torch.from_numpy(np.load(cdir / f"{cat}_val_wav_seed{s}.npz")["wav_targets"].astype(np.float32))
            te_d = np.load(cdir / f"{cat}_test_seed{s}.npz")
            te_f = torch.from_numpy(te_d["features"].astype(np.float32))
            te_w = torch.from_numpy(np.load(cdir / f"{cat}_test_wav_seed{s}.npz")["wav_targets"].astype(np.float32))
            te_y, te_m = te_d["labels"], te_d["masks"]

            head = WaveletReconHead(384, 18, 192, bottleneck_type="linear_attn", use_wavelet=True, wav_fusion_mode="zscore_cosine", wav_weight=0.25).eval()
            head.load_state_dict(torch.load(ckpt_fn(cat, s), map_location="cpu"))
            st = compute_val_stats_pair(head, val_f, val_w)
            ms_s, sd_s, mu_wm, sd_wm = st["mse"]
            _, _, mu_wc, sd_wc = st["cos"]
            cat_r.append({
                "r_mu_mse": mu_wm / max(ms_s, 1e-8), "r_sig_mse": sd_wm / max(sd_s, 1e-8),
                "r_mu_cos": mu_wc / max(ms_s, 1e-8), "r_sig_cos": sd_wc / max(sd_s, 1e-8),
            })

            for mname, mode, w, use_vs in MODES:
                vs = st["cos"] if mode == "zscore_cosine" else (st["mse"] if mode == "zscore_mse" else None)
                sc, mp = forward_maps(head, te_f, te_w, mode, w, vs)
                met = evaluate_anomaly_predictions(te_y, sc, te_m, mp)
                res[mname].setdefault(cat, {})[f"seed_{s}"] = {k: float(met[k]) for k in ["image_auroc", "image_ap", "image_f1_max", "pixel_auroc", "pixel_ap", "aupro_030"]}
        ratios[cat] = {k: float(np.mean([x[k] for x in cat_r])) for k in cat_r[0]}
        print(f"[{tag} | {cat:10s}] zcos={np.mean([res['zscore_cos_w025'][cat][f'seed_{s}']['pixel_ap'] for s in SEEDS]):.4f} | zmse35={np.mean([res['zscore_mse_w035'][cat][f'seed_{s}']['pixel_ap'] for s in SEEDS]):.4f} | rawmse={np.mean([res['raw_mse_w035'][cat][f'seed_{s}']['pixel_ap'] for s in SEEDS]):.4f} | sem={np.mean([res['sem_only'][cat][f'seed_{s}']['pixel_ap'] for s in SEEDS]):.4f}", flush=True)

    macro = {}
    for mname, *_ in MODES:
        macro[mname] = {}
        for k in ["image_auroc", "image_ap", "image_f1_max", "pixel_auroc", "pixel_ap", "aupro_030"]:
            cat_means = [np.mean([res[mname][c][f"seed_{s}"][k] for s in SEEDS]) for c in MVTEC_CATEGORIES]
            macro[mname][k] = float(np.mean(cat_means))

    wilc = {}
    for mname in ["zscore_mse_w025", "zscore_mse_w035", "raw_mse_w035", "sem_only"]:
        wilc[f"{mname}_vs_zcos"] = {}
        wilc[f"{mname}_vs_sem"] = {}
        for k in ["image_auroc", "pixel_ap", "aupro_030"]:
            a = np.array([np.mean([res[mname][c][f"seed_{s}"][k] for s in SEEDS]) for c in MVTEC_CATEGORIES])
            zc = np.array([np.mean([res["zscore_cos_w025"][c][f"seed_{s}"][k] for s in SEEDS]) for c in MVTEC_CATEGORIES])
            sm = np.array([np.mean([res["sem_only"][c][f"seed_{s}"][k] for s in SEEDS]) for c in MVTEC_CATEGORIES])
            wilc[f"{mname}_vs_zcos"][k] = {"delta": float((a - zc).mean()), "p": float(wilcoxon(a, zc).pvalue)}
            if mname != "sem_only":
                wilc[f"{mname}_vs_sem"][k] = {"delta": float((a - sm).mean()), "p": float(wilcoxon(a, sm).pvalue)}
    print(f"[{tag}] DONE in {time.perf_counter()-t0:.1f}s")
    for mname, vals in macro.items():
        print(f"  {tag} {mname:16s}: ImgAUC={vals['image_auroc']:.4f} ImgAP={vals['image_ap']:.4f} F1={vals['image_f1_max']:.4f} PixAP={vals['pixel_ap']:.4f} AUPRO={vals['aupro_030']:.4f}")
    return {"macro": macro, "wilcoxon": wilc, "val_ratios": ratios, "per_category": res}


def main() -> None:
    configure_local_caches()
    torch.set_num_threads(6)
    cdir = EXP_ROOT / "feature_cache" / "mvtec_ad"
    out_dir = EXP_ROOT / "runs" / "exp_24_mvtec_fusion_rescore" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    r35 = eval_ckpt_set(
        "35ep",
        lambda c, s: EXP_ROOT / "runs/exp_06_mvtec15_linear_attn/artifacts" / f"{c}_seed{s}_head.pt",
        cdir,
    )
    r100 = eval_ckpt_set(
        "100ep",
        lambda c, s: EXP_ROOT / "runs/exp_16_mvtec15_100ep/artifacts" / f"wav_linear_attn_100ep_{c}_seed{s}_head.pt",
        cdir,
    )
    out = {"mvtec_35ep": r35, "mvtec_100ep": r100}
    (out_dir / "fusion_rescore_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved fusion_rescore_summary.json")


if __name__ == "__main__":
    main()
